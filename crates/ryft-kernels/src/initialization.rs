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
//! [`RegionRefKernelInitializationExtension::validate_kernel_initialization`] checks the attached body against
//! the [`KernelCallOperation`] that launches it. [`VerifiedKernel::new`](crate::VerifiedKernel::new) requires this
//! proof before compiler admission. [`KernelDefinition::interpret`](crate::KernelDefinition::interpret) and
//! [`KernelDefinition::interpret_interleavings`](crate::KernelDefinition::interpret_interleavings) run the same
//! checks and reuse the returned [`KernelReferenceSummary`] when they replay the body.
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

use std::collections::{BTreeMap, BTreeSet};
use std::mem::{replace, take};
use std::ops::Range;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArraySliceAxis, ArrayType,
    Atom, AtomId, ComparisonDirection, DataType, Dimension, DimensionOperation, DimensionValue, InstructionId,
    Operation, ProgramError, ReferenceAccessMode, ReferenceEffect, ReferenceRoot, ReferenceType, ReferenceViewOverlap,
    RegionId, RegionRef, Type, Typed, TypedProgram, ValueId,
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

/// Checks definite initialization and launch safety for a [`RegionRef`] containing [`KernelOperation`]s.
/// The analysis uses the concrete array constants and the memory semantics of each operation in the body.
pub trait RegionRefKernelInitializationExtension {
    /// Validates this body and the launch described by `call` before allocation or execution. Returns the
    /// [`KernelReferenceSummary`] of the body so that replay can reuse its access facts and swap lowerings.
    /// This check uses the attached region as given, so diagnostics refer to its instructions.
    /// A [`KernelDefinition`](crate::KernelDefinition) already holds a simplified body.
    ///
    /// Read-only and read-write parameters start initialized. Each write-only parameter must be initialized before
    /// a read and complete when the body returns. A sequential step may inherit the complete window written by its
    /// predecessor. The launch must cover the full output, and unordered grid points may overlap on mutable storage
    /// only for exclusively atomic accumulation. See [`initialization`](crate::initialization) for the rules for masked
    /// windows, control flow, asynchronous copies and empty launches.
    ///
    /// `maximum_programs` limits the number of grid points to enumerate and, separately, the number of combinations of
    /// first and later steps to check when there is more than one. A zero budget still admits a single body analysis
    /// and launches whose windows can be qualified without enumeration. The budget does not affect the semantic key
    /// of a kernel.
    ///
    /// # Errors
    ///
    /// Returns [`KernelInitializationError`] if the body violates its signature, reference boundary or memory
    /// protocols, if the launch needs specialization or exceeds the qualification budget, or if initialization,
    /// bounds, output coverage or race freedom cannot be proved.
    fn validate_kernel_initialization(
        self,
        call: &KernelCallOperation,
        maximum_programs: usize,
    ) -> Result<KernelReferenceSummary, KernelInitializationError>;
}

impl<Extension: KernelExtension> RegionRefKernelInitializationExtension
    for RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>
{
    fn validate_kernel_initialization(
        self,
        call: &KernelCallOperation,
        maximum_programs: usize,
    ) -> Result<KernelReferenceSummary, KernelInitializationError> {
        // The body and its structure are validated before a launch is deferred, because they depend on neither the
        // scalar prefetch values nor the grid extents.
        let references = call.validate_body(self)?;
        let extensions = validate_structure(self, &references)?;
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
        let carried_axes =
            carry_axes.iter().flatten().copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();

        // A write-only parameter carries its window when its separable mapping leaves exactly one varying grid axis
        // unused and that axis is sequential. Distinct coordinates on the used axes select disjoint windows, so all
        // points sharing a window differ only in the carry coordinate. The sequential axis orders those points into a
        // chain `k = 0, 1, 2, ...`.
        //
        // The body is analyzed once for every assignment of a first or a later case to each carry axis. In the first
        // case, the carry coordinate is zero and every parameter carried along that axis starts empty. In the later
        // case, every parameter carried along that axis starts complete. Every analysis requires every write-only
        // parameter to end complete, and the coverage of an entering root never shrinks during a body, because writes
        // only add coverage and branch joins intersect states that each contain the entering coverage. By induction
        // along each chain, the step at `k = 0` leaves its window complete, and every step at `k > 0` enters with the
        // window that its predecessor left complete, which is the later case. Masked windows reload the valid elements
        // that their predecessor published and keep zero padding, so their tiles are deterministic too.
        //
        // Every combination of cases occurs at some grid point, and because every carry axis has an extent of at least
        // 2, a launch with grid points has at most as many cases as grid points. Each case is one body analysis, so
        // more than one case must fit `maximum_programs` even when no parameter is enumerated, and otherwise the launch
        // fails with `QualificationLimit`. A grid axis with extent 1 always has coordinate zero, which every case
        // knows. An empty launch runs no body, so no case is analyzed, even though its carry axes may be too many to
        // count their cases. The structural extension declarations were already validated above, independently of the
        // cases.
        let cases = if points.len() == 0 {
            0
        } else {
            // The limit reports the cases that would be analyzed rather than the grid points.
            let cases = carry_case_count(carried_axes.len());
            if cases > maximum_programs.max(1) {
                return Err(KernelInitializationError::QualificationLimit {
                    programs: cases,
                    maximum: maximum_programs,
                });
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
            let root = ReferenceRoot::RegionInput { region: self.id(), input_index: parameter };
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
                .map(|(axis, _)| ValueId::new(self.id(), self.input_ids()[call.parameters().len() + axis]))
                .collect();
            let mut states = BTreeMap::new();
            let mut addressings = BTreeMap::new();
            for (parameter, declaration) in call.parameters().iter().enumerate() {
                let root = ReferenceRoot::RegionInput { region: self.id(), input_index: parameter };
                let addressing = body_addressings[parameter].clone();
                let count = addressing.element_count();
                let empty = declaration.access() == KernelParameterAccess::WriteOnly
                    && !carry_axes[parameter].is_some_and(later);
                // A fully initialized nonempty array is represented by a single interval covering all its elements.
                #[allow(clippy::single_range_in_vec_init)]
                states.insert(root, if empty || count == 0 { vec![] } else { vec![0..count] });
                addressings.insert(root, addressing);
            }

            let mut initialization =
                Initialization::new(&references, &extensions, states, addressings, zero_coordinates, true);
            initialization.region(self, &bindings)?;

            for (parameter, declaration) in call.parameters().iter().enumerate() {
                let root = ReferenceRoot::RegionInput { region: self.id(), input_index: parameter };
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
            let root = ReferenceRoot::RegionInput { region: self.id(), input_index: parameter };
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
                    // Points with equal windows differ only on unused axes. One sequential axis totally orders
                    // these points. Two varying sequential axes admit incomparable moves in opposite directions.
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
                if mutable && !atomic_only {
                    for (previous_point, previous_window) in &previous_windows {
                        if !call.grid().points_are_ordered(previous_point, &point)
                            && previous_window.overlap(&window) != ReferenceViewOverlap::Disjoint
                        {
                            return Err(KernelInitializationError::OverlappingWindows { parameter });
                        }
                    }
                }
                // Read-write inputs already cover the full array. Enumerating their individual rows can cost far
                // more than enumerating the grid and contributes nothing to the output coverage proof.
                if declaration.access() == KernelParameterAccess::WriteOnly {
                    for range in logical_element_ranges(addressing, window.valid_axes())? {
                        insert(&mut covered, range);
                    }
                }
                if mutable && !atomic_only {
                    previous_windows.push((point, window));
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
}

impl KernelCallOperation {
    /// Returns whether static qualification of this call may exceed `maximum_programs` and fail with
    /// [`KernelInitializationError::QualificationLimit`]. Calls with dynamic grids or prefetched scalars are
    /// qualified after specialization.
    ///
    /// A consumer with a larger budget can uncover an initialization error that staging could not reach.
    /// [`KernelCallOperation::effects`] therefore keeps an assertion on such a call even when its results are unused.
    pub(crate) fn may_exceed_qualification_limit(&self, maximum_programs: usize) -> bool {
        let Some(extents) = self.grid().static_extents().filter(|_| self.prefetch_types().is_empty()) else {
            return false;
        };
        let Ok(points) = self.grid().points(&extents) else {
            return false;
        };
        if points.len() == 0 {
            return false;
        }

        let tiling_axes = separable_tiling_axes(self);
        let is_enumerated = |(declaration, tiling_axes): (&KernelParameter, &Option<Vec<Option<usize>>>)| {
            if tiling_axes.is_some() {
                return false;
            }
            // Only the body can establish that a read-write parameter is untouched or updated exclusively
            // by atomic operations. Assume non-atomic writes when checking whether its windows need enumeration.
            // `KernelParameter::new` has already validated the full array's addressing.
            let addressing = ArrayAddressing::new(declaration.r#type().into_owned()).unwrap();
            !has_qualified_affine_windows(
                self,
                &extents,
                declaration,
                &addressing,
                declaration.access() == KernelParameterAccess::ReadWrite,
            )
        };

        let carried_axes = carry_axes(self, &extents, &tiling_axes).into_iter().flatten().collect::<BTreeSet<_>>();
        (points.len() > maximum_programs && self.parameters().iter().zip(&tiling_axes).any(is_enumerated))
            || carry_case_count(carried_axes.len()) > maximum_programs.max(1)
    }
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

/// Returns whether two unit-stride slices of the same root select at least one common element.
pub(crate) fn slice_axes_overlap(first: &[ArraySliceAxis], second: &[ArraySliceAxis]) -> bool {
    first.len() == second.len()
        && !first.iter().any(|axis| axis.size() == 0)
        && !second.iter().any(|axis| axis.size() == 0)
        && first.iter().zip(second).all(|(left, right)| {
            left.start() < right.start() + right.size() && right.start() < left.start() + left.size()
        })
}

/// Validated memory timing and reference accesses of one extension instruction, in declaration order.
type ExtensionDeclaration = (KernelExtensionMemorySemantics, Vec<(usize, ReferenceAccessMode)>);

/// Ordered coverage state, keyed by canonical roots after substituting the inputs of each particular attachment.
struct Initialization<'o> {
    /// Canonical access and view analysis of the whole closure of the body.
    references: &'o KernelReferenceSummary,

    /// Prevalidated structural declarations for every extension instruction in the body closure.
    extensions: &'o BTreeMap<InstructionId, ExtensionDeclaration>,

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

    /// Attachments checked independently of incoming coverage. Each pass has its own set, so protocol checks
    /// never suppress the checks of local scratch reads in untaken branches.
    checked_attachments: BTreeSet<(RegionId, BTreeMap<ReferenceRoot, ReferenceRoot>, BTreeMap<ValueId, ValueId>)>,

    /// Whether to check definite initialization and collect unmasked accesses in addition to copy protocols.
    check_coverage: bool,
}

impl<'o> Initialization<'o> {
    /// Creates an initialization pass over `references` and `extensions` starting from `states` and `addressings`.
    #[inline]
    fn new(
        references: &'o KernelReferenceSummary,
        extensions: &'o BTreeMap<InstructionId, ExtensionDeclaration>,
        states: BTreeMap<ReferenceRoot, Vec<Range<usize>>>,
        addressings: BTreeMap<ReferenceRoot, ArrayAddressing>,
        zero_coordinates: BTreeSet<ValueId>,
        check_coverage: bool,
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
            checked_attachments: BTreeSet::new(),
            check_coverage,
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
        // The structural pass has no incoming coverage to distinguish. The caller already rejected any
        // transitive conflict with its pending copies, and this region must complete all its own copies.
        if !self.check_coverage
            && !self.checked_attachments.insert((region.id(), bindings.clone(), self.value_bindings.clone()))
        {
            return Ok(());
        }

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
                                        if self.checked_attachments.insert((
                                            nested,
                                            nested_bindings.clone(),
                                            self.value_bindings.clone(),
                                        )) {
                                            let saved_states = self.states.clone();
                                            let saved_zero_coordinates = take(&mut self.zero_coordinates);
                                            let saved_unmasked_count = self.unmasked_accesses.len();
                                            #[allow(clippy::single_range_in_vec_init)]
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
                                // Each sibling gets only its own invariant inputs. Either region can also be
                                // attached inside the other, with different arguments at that attachment.
                                let mut condition_values = self.value_bindings.clone();
                                let mut body_values = self.value_bindings.clone();
                                let mut passthrough = BTreeMap::new();
                                for (input_index, &caller_input) in instruction.inputs().iter().enumerate() {
                                    let body_input = body_region.input_ids()[input_index];
                                    let body_output = body_region.output_ids()[input_index];
                                    let is_invariant =
                                        is_passthrough_atom(body_region, body_output, body_input, &mut passthrough)
                                            || matches!(
                                                body_region.atoms()[body_input.index()].r#type().as_ref(),
                                                ArrayIrType::Dimension(r#type) if r#type.extent().is_some(),
                                            )
                                            || body_region.atoms()[body_input.index()].r#type().is_reference();
                                    if is_invariant {
                                        let origin = self.resolve_value(ValueId::new(region.id(), caller_input));
                                        let condition_input = condition_region.input_ids()[input_index];
                                        condition_values
                                            .insert(ValueId::new(condition_region.id(), condition_input), origin);
                                        body_values.insert(ValueId::new(body_region.id(), body_input), origin);
                                    }
                                }

                                let saved_values = replace(&mut self.value_bindings, condition_values);
                                let condition_bindings = self.bindings(instruction_id, 0, bindings);
                                self.region(condition_region, &condition_bindings)?;
                                let condition_state = self.states.clone();
                                self.value_bindings = body_values;
                                let body_bindings = self.bindings(instruction_id, 1, bindings);
                                self.region(body_region, &body_bindings)?;
                                self.value_bindings = saved_values;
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
                        #[allow(clippy::single_range_in_vec_init)]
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
                    #[allow(clippy::single_range_in_vec_init)]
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
                let first_axes = first_axes.clone().unwrap_or_else(|| self.whole(*first_root));
                let second_axes = second_axes.clone().unwrap_or_else(|| self.whole(*second_root));
                if slice_axes_overlap(&first_axes, &second_axes) {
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
        if !self.check_coverage {
            return Ok(());
        }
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
                if self.check_coverage && mask.is_none() && !writes_only {
                    let whole = self.whole(root);
                    self.unmasked_accesses.push((root, instruction.operation().name(), whole));
                }
                let count = self.addressings[&root].element_count();
                if count != 0 {
                    self.validate_reservations(root, &(0..count), access.mode(), instruction_id)?;
                }
                if self.check_coverage && !writes_only && !contains(&self.states[&root], &(0..count)) {
                    return Err(KernelInitializationError::UnknownSelection {
                        instruction: instruction_id,
                        input_index: access.input_index(),
                    });
                }
                continue;
            };
            if self.check_coverage && mask.is_none() && !writes_only {
                self.unmasked_accesses.push((root, instruction.operation().name(), axes.clone()));
            }

            if !self.check_coverage && self.pending_copies.is_empty() {
                continue;
            }
            let establishes_write = self.check_coverage
                && writes_only
                && !deferred
                && (known_mask.is_some()
                    || mask.is_none_or(|mask| {
                        self.writes_whole_selection(region, instruction_id, mask, root, &axes, bindings)
                    }));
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
                    if self.check_coverage && !writes_only && !contains(&self.states[&root], &range) {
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

/// Validates operations, loop bounds and extension declarations once per instruction. Then checks completion
/// protocols with the actual reference aliases and forwarded masks of each attachment, even on empty launches
/// and before deferring a launch that still needs specialization.
fn validate_structure<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    references: &KernelReferenceSummary,
) -> Result<BTreeMap<InstructionId, ExtensionDeclaration>, KernelInitializationError> {
    /// Checks instructions in program order, visiting each attached region at its first use.
    fn visit<Extension: KernelExtension>(
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        visited: &mut BTreeSet<RegionId>,
        extensions: &mut BTreeMap<InstructionId, ExtensionDeclaration>,
    ) -> Result<(), KernelInitializationError> {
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
                    visit(region.with_id(nested).unwrap(), visited, extensions)?;
                }
            }
        }
        Ok(())
    }

    let mut extensions = BTreeMap::new();
    visit(region, &mut BTreeSet::from([region.id()]), &mut extensions)?;

    // A shared region can receive two different roots at one call site and the same root twice at another.
    // Starting at the entry also lets a statically false mask suppress a conflicting access in a nested region.
    let mut states = BTreeMap::new();
    let mut addressings = BTreeMap::new();
    for (input_index, &input) in region.input_ids().iter().enumerate() {
        let r#type = region.atoms()[input.index()].r#type();
        if let ArrayIrType::Reference(reference) = r#type.as_ref() {
            let root = ReferenceRoot::RegionInput { region: region.id(), input_index };
            states.insert(root, Vec::new());
            addressings.insert(root, ArrayAddressing::new(reference.referent().clone())?);
        }
    }
    let mut initialization = Initialization::new(references, &extensions, states, addressings, BTreeSet::new(), false);
    initialization.region(region, &BTreeMap::new())?;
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
) -> Result<ExtensionDeclaration, KernelInitializationError> {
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

/// Returns whether `atom` always forwards `input` of the same region. Shared branches and successive conditions
/// can ask the same question on both sides of an attachment. Reuse each answer within this loop analysis so
/// the work follows distinct pairs of values rather than the number of paths through a shared region graph.
fn is_passthrough_atom<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    input: AtomId,
    passthrough: &mut BTreeMap<(ValueId, AtomId), bool>,
) -> bool {
    if atom == input {
        return true;
    }
    let key = (ValueId::new(region.id(), atom), input);
    if let Some(&result) = passthrough.get(&key) {
        return result;
    }
    let Some(instruction) = region.instructions().iter().find(|instruction| instruction.outputs().contains(&atom))
    else {
        return false;
    };
    let output_index = instruction.outputs().iter().position(|&output| output == atom).unwrap();
    let result = match instruction.operation() {
        KernelOperation::Portable(ArrayIrOperation::Condition(_)) => instruction.regions().iter().all(|&branch_id| {
            let branch = region.with_id(branch_id).unwrap();
            let output = branch.output_ids()[output_index];
            branch.input_ids().iter().enumerate().any(|(index, &branch_input)| {
                is_passthrough_atom(branch, output, branch_input, passthrough)
                    && is_passthrough_atom(region, instruction.inputs()[1 + index], input, passthrough)
            })
        }),
        KernelOperation::Portable(ArrayIrOperation::While(_)) => {
            let body = region.with_id(instruction.regions()[1]).unwrap();
            is_passthrough_atom(region, instruction.inputs()[output_index], input, passthrough)
                && is_passthrough_atom(
                    body,
                    body.output_ids()[output_index],
                    body.input_ids()[output_index],
                    passthrough,
                )
        }
        _ => false,
    };
    passthrough.insert(key, result);
    result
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
        #[allow(clippy::single_range_in_vec_init)]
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
            // Both lists are sorted and disjoint. Once an interval ends, it cannot intersect any later
            // interval of the other list, even for masks with many separate runs.
            let mut right = right.get(&root).into_iter().flatten().peekable();
            for left in ranges {
                while let Some(&other) = right.peek() {
                    if other.start >= left.end {
                        break;
                    }
                    if other.end > left.start {
                        intersection.push(left.start.max(other.start)..left.end.min(other.end));
                    }
                    if other.end > left.end {
                        break;
                    }
                    right.next();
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
        AXIS_INDEX_OPERATION_NAME, AddOperation, ArrayReferenceTransform, ArrayReferenceTransformIndex,
        AxisIndexOperation, BroadcastOperation, COMPOSITE_OPERATION_NAME, COMPOSITE_TRANSPOSE_OPERATION_NAME,
        CONSTRAIN_SHARDING_OPERATION_NAME, CallOperation, CollectiveOptions, CompareOperation, CompositeJvpRule,
        CompositeOperation, CompositeTransposeOperation, ConditionOperation, ConstantOperation,
        ConstrainShardingOperation, CustomRuleDefinition, CustomRuleRegistration, DimensionAddOperation,
        DimensionBounds, DimensionFromScalarOperation, DimensionMulOperation, DimensionType, DimensionVariable,
        EagerContext, EffectClasses, Effects, FlatProgram, Instruction, Layout, LiftedCustomRules, LinearCallOperation,
        LogicalMesh, MeshAxis, MeshAxisType, NotOperation, NothingSavable, OneOperation,
        PARALLEL_ALL_GATHER_OPERATION_NAME, PARALLEL_REDUCE_OPERATION_NAME, PLACE_OPERATION_NAME,
        ParallelAllGatherOperation, ParallelAllGatherOutputVariance, ParallelAllToAllOperation,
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

    /// Concrete values of the array IR used by the body and its mappings.
    type TestValue = ArrayIrValue<Array>;

    /// Builder for programs computing the start of each window.
    type MappingBuilder = ProgramBuilder<TestValue, ArrayIrOperation<Array>>;

    /// Builder for a kernel body or one of its nested regions.
    type TestBuilder<Extension = NoKernelExtension> = ProgramBuilder<TestValue, KernelOperation<Extension>>;

    /// Flat program accepted by the kernel initialization checks.
    type TestProgram<Extension = NoKernelExtension> = FlatProgram<EagerContext<TestValue, KernelOperation<Extension>>>;

    /// Extension declarations used to vary the agreement between reference effects and memory semantics.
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

        /// Synchronous extension that attempts to consume a local reference.
        SynchronousConsume,

        /// Allocation extension omitting its `Allocate` reference effect.
        AllocationWithoutEffect,

        /// Allocation extension that also aliases a reference input on a second output.
        AliasedAllocation,

        /// Ordinary allocation extension that also declares a reading reference access.
        AllocationWithAccess,

        /// Asynchronous extension that declares a consuming reference access.
        AsynchronousConsume,

        /// Asynchronous extension with an explicitly chosen completion referent.
        AsynchronousOutput(ArrayType),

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
                Self::SynchronousConsume => "test_synchronous_consume",
                Self::AllocationWithoutEffect => "test_allocation_without_effect",
                Self::AliasedAllocation => "test_aliased_allocation",
                Self::AllocationWithAccess => "test_allocation_with_access",
                Self::AsynchronousConsume => "test_asynchronous_consume",
                Self::AsynchronousOutput(_) => "test_asynchronous_output",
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
                | Self::SynchronousConsume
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
                Self::AllocationWithAccess => vec![scalar_i32_reference],
                Self::AsynchronousOutput(referent) => {
                    vec![ArrayIrType::Reference(ReferenceType::new(referent.clone()))]
                }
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
                Self::AliasedAllocation | Self::AsynchronousOutput(_) => {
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
                Self::SynchronousConsume => {
                    vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }]
                }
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
                Self::SynchronousAlias | Self::SynchronousShapeMismatchAlias | Self::SynchronousNonReferenceAlias => {
                    (output_index == 0).then_some(0)
                }
                Self::AliasedAllocation => (output_index == 1).then_some(0),
                _ => None,
            }
        }
    }

    impl ReferenceAccessOperation for DeclarationExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::WithNestedRegion | Self::AllocationWithoutEffect | Self::AsynchronousOutput(_) => 0,
                Self::SynchronousAlias
                | Self::SynchronousShapeMismatchAlias
                | Self::SynchronousNonReferenceAlias
                | Self::SynchronousNonAccess
                | Self::SynchronousConsume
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
                | Self::SynchronousNonAccess
                | Self::SynchronousConsume => KernelExtensionMemorySemantics::Synchronous,
                Self::AllocationWithoutEffect | Self::AliasedAllocation | Self::AllocationWithAccess => {
                    KernelExtensionMemorySemantics::Allocation { output_index: 0 }
                }
                Self::AsynchronousConsume | Self::AsynchronousOutput(_) => {
                    KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }
                }
                Self::CommitWriteAccess | Self::TransformedCommit(_) => {
                    KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }
                }
                Self::WaitReadAccess => KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol },
                Self::ReleaseReadAccess => KernelExtensionMemorySemantics::Release { input_index: 0 },
            })
        }
    }

    /// Builds one static write-only vector parameter whose blocks advance by their logical size.
    fn call(extent: usize, block: usize, programs: usize) -> KernelCallOperation {
        let mut mapping = ProgramBuilder::new();
        let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
        let coordinate = mapping.add_input(coordinate_type.clone().into());
        let size = DimensionValue::constant(block).unwrap();
        let constant = mapping.add_constant(TestValue::Dimension(size.clone()));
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
        let mut mapping = MappingBuilder::new();
        for _ in executions {
            let coordinate_type = DimensionType::new("coordinate", DimensionBounds::non_negative(None).unwrap());
            let coordinate = mapping.add_input(coordinate_type.clone().into());
            if !separable {
                let zero = DimensionValue::constant(0).unwrap();
                let zero_id = mapping.add_constant(TestValue::Dimension(zero.clone()));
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
    fn repeated_body(call: &KernelCallOperation, modes: &[ReferenceAccessMode]) -> TestProgram {
        build_body(call, |builder, inputs| {
            let reference = inputs[0];
            let update = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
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
    fn contents(call: &KernelCallOperation) -> TestValue {
        let size = call.parameters()[0].mapping().block_shape()[0];
        TestValue::Array(Array::new(ArrayType::new_static(DataType::I32, vec![size]), vec![0; size * 4]).unwrap())
    }

    /// Builds a body program whose inputs match `call.body_input_types()`.
    fn build_body<Extension: Operation<Type = ArrayIrType>>(
        call: &KernelCallOperation,
        build: impl FnOnce(&mut TestBuilder<Extension>, &[AtomId]),
    ) -> TestProgram<Extension> {
        let mut builder = TestBuilder::<Extension>::new();
        let input_types = call.body_input_types();
        let inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        build(&mut builder, &inputs);
        builder.build(vec![], vec![Placeholder; inputs.len()], vec![]).unwrap()
    }

    /// Stages a boolean vector mask of `size` elements driven by `coordinate == 0` so it varies across a non-unit grid.
    fn runtime_mask(builder: &mut TestBuilder, coordinate: AtomId, size: usize) -> AtomId {
        let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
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

    /// Writes the whole window of the first parameter.
    fn write_body(call: &KernelCallOperation) -> TestProgram {
        build_body(call, |builder, inputs| {
            let value = builder.add_constant(contents(call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
        })
    }

    /// Starts a copy into the output and optionally waits for its completion.
    fn copy_body(call: &KernelCallOperation, access: Option<(bool, bool)>, wait: bool) -> TestProgram {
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
        builder: &mut TestBuilder<TestExtension>,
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
            let mut mapping = MappingBuilder::new();
            let coordinate_types = (0..rank)
                .map(|axis| {
                    DimensionType::new(format!("coordinate_{axis}"), DimensionBounds::non_negative(None).unwrap())
                })
                .collect::<Vec<_>>();
            let coordinates =
                coordinate_types.iter().map(|r#type| mapping.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let start = if input {
                let size = DimensionValue::constant(2).unwrap();
                let size_id = mapping.add_constant(TestValue::Dimension(size.clone()));
                mapping
                    .add_instruction(
                        DimensionMulOperation::new(&coordinate_types[rank - 1], size.r#type().as_ref()).unwrap(),
                        vec![],
                        vec![coordinates[rank - 1], size_id],
                        None,
                    )
                    .unwrap()[0]
            } else {
                mapping.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()))
            };
            BlockMapping::new(
                mapping.build(vec![coordinates[0], start], vec![Placeholder; rank], vec![Placeholder; 2]).unwrap(),
                vec![1, 2],
                BoundaryPolicy::InBounds,
            )
            .unwrap()
        });
        let [output, input] = mappings;
        let mut grid = vec![GridAxis::parallel(2)];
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
    fn carried_body(call: &KernelCallOperation, first: usize, partial: bool) -> TestProgram {
        let parameter = &call.parameters()[0];
        let [mut write, skip] = write_and_skip_regions(parameter);
        if partial {
            write = control_flow_region(&[parameter.body_type()], |builder, inputs| {
                let first = ArrayReferenceTransform::Index { axis: 1, index: ArrayReferenceTransformIndex::Static(0) };
                let operation = ReferenceWriteOperation::new().with_transforms(vec![first]);
                let value = builder.add_constant(TestValue::Array(Array::vector(vec![0i32]).unwrap()));
                builder.add_instruction(operation, vec![], vec![inputs[0], value], None).unwrap();
                vec![]
            });
        }

        accumulation_body(call, |builder, output, coordinate| {
            let first = builder.add_constant(TestValue::Dimension(DimensionValue::constant(first).unwrap()));
            let predicate = builder
                .add_instruction(
                    ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                    vec![],
                    vec![coordinate, first],
                    None,
                )
                .unwrap()[0];
            add_reference_condition(builder, predicate, output, [&write, &skip]);
        })
    }

    /// Allocates an `i32[2]` scratch buffer and initializes only the first element.
    fn partially_initialized_scratch(builder: &mut TestBuilder) -> AtomId {
        let allocation = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
        let scratch = builder.add_instruction(allocation, vec![], vec![], None).unwrap()[0];
        let first = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        let value = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
        builder
            .add_instruction(
                ReferenceWriteOperation::new().with_transforms(vec![first]),
                vec![],
                vec![scratch, value],
                None,
            )
            .unwrap();
        scratch
    }

    /// Loads a vector tile at offset zero with a scalar fallback for elements outside the selected view.
    fn add_tile_load(builder: &mut TestBuilder, source: AtomId, load: TileLoadOperation) -> AtomId {
        let start = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        let pad = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        builder.add_instruction(load, vec![], vec![source, start, pad], None).unwrap()[0]
    }

    /// Stores a one-element tile at offset zero while a copy reserves the second element of the destination.
    fn tile_store_during_copy(call: &KernelCallOperation, store: TileStoreOperation) -> TestProgram {
        build_body(call, |builder, inputs| {
            let single = builder.add_constant(TestValue::Array(Array::vector(vec![1i32]).unwrap()));
            let tile = builder.add_constant(contents(call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![single], None).unwrap()[0];
            let destination =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![tile], None).unwrap()[0];
            let second = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 1, 1)] };
            let copy = AsyncCopyOperation::new().with_destination_transforms(vec![second]);
            let token = builder.add_instruction(copy, vec![], vec![source, destination], None).unwrap()[0];
            let start = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            builder.add_instruction(store, vec![], vec![destination, start, single], None).unwrap();
            builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], tile], None)
                .unwrap();
        })
    }

    /// Writes a diagonal into the middle two columns of scratch and reads one element of the second row.
    fn masked_slice_body(call: &KernelCallOperation, read_start: usize) -> TestProgram {
        build_body(call, |builder, inputs| {
            let allocation = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2, 4]), 4).unwrap();
            let scratch = builder.add_instruction(allocation, vec![], vec![], None).unwrap()[0];
            let written = ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(1, 2, 1)],
            };
            let values = builder.add_constant(TestValue::Array(Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap()));
            let mask =
                builder.add_constant(TestValue::Array(Array::matrix(2, 2, vec![true, false, false, true]).unwrap()));
            builder
                .add_instruction(
                    MaskedStoreOperation::new().with_transforms(vec![written]),
                    vec![],
                    vec![scratch, values, mask],
                    None,
                )
                .unwrap();

            let row = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
            let columns = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(read_start, 2, 1)] };
            let mask = builder.add_constant(TestValue::Array(Array::vector(vec![false, true]).unwrap()));
            let fallback = builder.add_constant(contents(call));
            let loaded = builder
                .add_instruction(
                    MaskedLoadOperation::new().with_transforms(vec![row, columns]),
                    vec![],
                    vec![scratch, mask, fallback],
                    None,
                )
                .unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], loaded], None)
                .unwrap();
        })
    }

    /// Writes the output under a mask computed by the body.
    fn store_with_mask(call: &KernelCallOperation, build_mask: impl FnOnce(&mut TestBuilder) -> AtomId) -> TestProgram {
        build_body(call, |builder, inputs| {
            let value = builder.add_constant(contents(call));
            let mask = build_mask(builder);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                .unwrap();
        })
    }

    /// Loads from fresh scratch so that any active element of the mask requires an uninitialized read.
    fn load_with_mask(call: &KernelCallOperation, build_mask: impl FnOnce(&mut TestBuilder) -> AtomId) -> TestProgram {
        build_body(call, |builder, inputs| {
            let scratch = ScratchOperation::new(call.parameters()[0].referent_type().clone(), 4).unwrap();
            let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
            let fallback = builder.add_constant(contents(call));
            let mask = build_mask(builder);
            let loaded = builder
                .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, mask, fallback], None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], loaded], None)
                .unwrap();
        })
    }

    /// Broadcasts a scalar constant operation to a mask without materializing its elements.
    fn broadcast_mask(builder: &mut TestBuilder, value: bool, output_type: ArrayType) -> AtomId {
        let constant = ArrayOperation::Constant(ConstantOperation::new(Array::scalar(value).unwrap()));
        let scalar = builder.add_instruction(constant, vec![], vec![], None).unwrap()[0];
        let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(output_type, vec![]));
        builder.add_instruction(broadcast, vec![], vec![scalar], None).unwrap()[0]
    }

    /// Declares branch and loop inputs with the masks between the output reference and the value to write.
    fn mask_region_types(call: &KernelCallOperation, masks: usize) -> Vec<ArrayIrType> {
        let parameter = &call.parameters()[0];
        let mask = ArrayType::new(DataType::Boolean, parameter.referent_type().shape().clone());
        let mut types = vec![parameter.body_type()];
        types.extend(std::iter::repeat_n(ArrayIrType::Array(mask), masks));
        types.push(parameter.referent_type().clone().into());
        types
    }

    /// Carries an output reference, its masks and the value to write through a bounded loop.
    fn add_mask_loop(builder: &mut TestBuilder, condition: &TestProgram, body: TestProgram, inputs: Vec<AtomId>) {
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_program(body);
        let operation = WhileOperation::new().with_iteration_bound(2).unwrap();
        builder.add_instruction(operation, vec![condition, body], inputs, None).unwrap();
    }

    /// Applies one extension to no inputs or to a local reference initialized with `value`.
    fn extension_body<Extension: KernelExtension>(
        operation: Extension,
        value: Option<Array>,
    ) -> TestProgram<Extension> {
        let mut builder = TestBuilder::<Extension>::new();
        let inputs = if let Some(value) = value {
            let value = builder.add_constant(TestValue::Array(value));
            builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap().to_vec()
        } else {
            vec![]
        };
        builder.add_instruction(KernelOperation::Extension(operation), vec![], inputs, None).unwrap();
        builder.build(vec![], vec![], vec![]).unwrap()
    }

    /// Starts a portable copy and passes its pending token to `operation`. Only a non-consuming operation can
    /// leave the token available for the ordinary wait.
    fn pending_token_body<Extension: KernelExtension>(
        call: &KernelCallOperation,
        operation: Extension,
    ) -> TestProgram<Extension> {
        build_body(call, |builder, inputs| {
            let value = builder.add_constant(contents(call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let token =
                builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, inputs[0]], None).unwrap()[0];
            let consumes = operation.effects().reference_accesses().any(|(_, mode)| mode.is_consuming());
            builder.add_instruction(KernelOperation::Extension(operation), vec![], vec![token], None).unwrap();
            if !consumes {
                builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            }
        })
    }

    /// Writes a prefix of an output before copying its elements `1..3` into `2..4` in one instruction.
    fn overlapping_copy_body(
        call: &KernelCallOperation,
        written: usize,
        source_first: bool,
    ) -> TestProgram<TestExtension> {
        build_body(call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(TestValue::Array(Array::vector(vec![1i32; written]).unwrap()));
            let prefix = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, written, 1)] }];
            builder
                .add_instruction(
                    ReferenceWriteOperation::new().with_transforms(prefix),
                    vec![],
                    vec![output, value],
                    None,
                )
                .unwrap();
            add_copy_into(builder, source_first, (output, Some(2)), (output, Some(1)));
        })
    }

    /// Starts an asynchronous update that reads the same source twice. Runs `before_wait` on the source and
    /// destination after committing, then waits, publishes the destination and releases it.
    fn async_update_body(
        call: &KernelCallOperation,
        initialize_source: bool,
        before_wait: impl FnOnce(&mut TestBuilder<TestExtension>, AtomId, AtomId),
    ) -> TestProgram<TestExtension> {
        build_body(call, |builder, inputs| {
            let allocate =
                KernelOperation::Extension(TestExtension::Allocate(ArrayType::new_static(DataType::I32, [1])));
            let source = builder.add_instruction(allocate.clone(), vec![], vec![], None).unwrap()[0];
            let destination = builder.add_instruction(allocate, vec![], vec![], None).unwrap()[0];
            if initialize_source {
                let value = builder.add_constant(contents(call));
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![source, value], None).unwrap();
            }
            let update = KernelOperation::Extension(TestExtension::Update { strict: false });
            let token = builder.add_instruction(update, vec![], vec![source, source, destination], None).unwrap()[0];
            let commit = KernelOperation::Extension(TestExtension::Commit { strict: false });
            builder.add_instruction(commit, vec![], vec![token], None).unwrap();
            before_wait(builder, source, destination);
            let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
            builder.add_instruction(wait, vec![], vec![token], None).unwrap();
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![destination], None).unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
            builder
                .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![destination], None)
                .unwrap();
        })
    }

    /// Builds a nested region with the given input types and the outputs returned by `build`.
    fn control_flow_region(
        input_types: &[ArrayIrType],
        build: impl FnOnce(&mut TestBuilder, &[AtomId]) -> Vec<AtomId>,
    ) -> TestProgram {
        let mut builder: TestBuilder = ProgramBuilder::new();
        let inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        let outputs = build(&mut builder, &inputs);
        let results = vec![Placeholder; outputs.len()];
        builder.build(outputs, vec![Placeholder; inputs.len()], results).unwrap()
    }

    /// Builds two branches over a single reference. One initializes its whole window and the other leaves it alone.
    fn write_and_skip_regions(parameter: &KernelParameter) -> [TestProgram; 2] {
        let inputs = [parameter.body_type()];
        let write = control_flow_region(&inputs, |builder, inputs| {
            let zeros = ZeroOperation::new(parameter.referent_type().clone());
            let value = builder.add_instruction(zeros, vec![], vec![], None).unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
            vec![]
        });
        let skip = control_flow_region(&inputs, |_, _| vec![]);
        [write, skip]
    }

    /// Applies the selected branch to a single reference, with no ordinary results.
    fn add_reference_condition(
        builder: &mut TestBuilder,
        predicate: AtomId,
        reference: AtomId,
        branches: [&TestProgram; 2],
    ) {
        let regions = branches.map(|branch| builder.import_region(branch.entry_region_ref()));
        builder
            .add_instruction(ConditionOperation::new(), regions.to_vec(), vec![predicate, reference], None)
            .unwrap();
    }

    /// Places a loop with a false condition around a complete write. Only a write in the condition can initialize
    /// the output when the loop body executes zero times.
    fn zero_iteration_loop(
        call: &KernelCallOperation,
        condition_writes: bool,
        iteration_bound: Option<usize>,
    ) -> TestProgram {
        let inputs = [call.parameters()[0].body_type()];
        let condition = control_flow_region(&inputs, |builder, inputs| {
            if condition_writes {
                let value = builder.add_constant(contents(call));
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                    .unwrap();
            }
            vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
        });
        let body = control_flow_region(&inputs, |builder, inputs| {
            let value = builder.add_constant(contents(call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
            inputs.to_vec()
        });
        build_body(call, |builder, inputs| {
            let condition = builder.import_region(condition.entry_region_ref());
            let body = builder.import_region(body.entry_region_ref());
            let operation = WhileOperation::new().with_iteration_bound(iteration_bound).unwrap();
            builder.add_instruction(operation, vec![condition, body], vec![inputs[0]], None).unwrap();
        })
    }

    /// Initializes the two outputs on the first step of their respective axes before accumulating into both.
    /// The caller chooses which coordinate guards each write so the same body can test a mismatched pair.
    fn two_axis_accumulation(call: &KernelCallOperation, axes: [usize; 2]) -> TestProgram {
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        build_body(call, |builder, inputs| {
            let (outputs, coordinates) = inputs.split_at(2);
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let write = builder.import_region(write.entry_region_ref());
            let skip = builder.import_region(skip.entry_region_ref());
            for (&output, axis) in outputs.iter().zip(axes) {
                let predicate = builder
                    .add_instruction(
                        CompareOperation::new(ComparisonDirection::Equal),
                        vec![],
                        vec![coordinates[axis], zero],
                        None,
                    )
                    .unwrap()[0];
                builder
                    .add_instruction(ConditionOperation::new(), vec![write, skip], vec![predicate, output], None)
                    .unwrap();
            }
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![1i32]).unwrap()));
            for &output in outputs {
                builder
                    .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, update], None)
                    .unwrap();
            }
        })
    }

    /// Tests whether `initialize` writes the output of [`carried_call`] before the first accumulation. The closure
    /// receives the output reference and the coordinate of the last axis.
    fn accumulation_body(
        call: &KernelCallOperation,
        initialize: impl FnOnce(&mut TestBuilder, AtomId, AtomId),
    ) -> TestProgram {
        build_body(call, |builder, inputs| {
            initialize(builder, inputs[0], *inputs.last().unwrap());
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[1]], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
        })
    }

    /// Checks the first-step predicate with the write on either branch. Exactly the branch selected at zero
    /// must establish the initialization required by the accumulation.
    fn check_first_step_predicate(
        call: &KernelCallOperation,
        expected: bool,
        predicate: impl Fn(&mut TestBuilder, AtomId) -> AtomId,
    ) {
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        for write_on_true in [true, false] {
            let body = accumulation_body(call, |builder, output, coordinate| {
                let predicate = predicate(builder, coordinate);
                let branches = if write_on_true { [&write, &skip] } else { [&skip, &write] };
                add_reference_condition(builder, predicate, output, branches);
            });
            let region = body.entry_region_ref();
            let result = region.validate_kernel_initialization(call, 2);
            if write_on_true == expected {
                result.unwrap();
            } else {
                assert_eq!(
                    result,
                    Err(KernelInitializationError::UninitializedRead {
                        instruction: InstructionId::new(region.id(), region.instructions().len() - 1),
                        root: ReferenceRoot::RegionInput { region: region.id(), input_index: 0 },
                    }),
                );
            }
        }
    }

    /// Guards the write in a loop condition with a predicate computed outside the loop. The loop body returns
    /// the predicate through a chain of conditions or negates it, depending on `mutate`.
    fn loop_with_carried_predicate(call: &KernelCallOperation, mutate: bool) -> TestProgram {
        let boolean: ArrayIrType = ArrayType::scalar(DataType::Boolean).into();
        let inputs = [call.parameters()[0].body_type(), boolean.clone()];
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        let condition = control_flow_region(&inputs, |builder, inputs| {
            add_reference_condition(builder, inputs[1], inputs[0], [&write, &skip]);
            vec![inputs[1]]
        });
        let body = control_flow_region(&inputs, |builder, inputs| {
            let mut predicate = inputs[1];
            if mutate {
                predicate = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![predicate], None)
                    .unwrap()[0];
            } else {
                // Both branches forward the same value. A traversal that repeats the proof for each branch
                // would visit the first predicate 2^64 times.
                let identity = control_flow_region(&[boolean], |_, inputs| inputs.to_vec());
                let branch = builder.import_region(identity.entry_region_ref());
                for _ in 0..64 {
                    predicate = builder
                        .add_instruction(
                            ConditionOperation::new(),
                            vec![branch, branch],
                            vec![inputs[1], predicate],
                            None,
                        )
                        .unwrap()[0];
                }
            }
            vec![inputs[0], predicate]
        });
        accumulation_body(call, |builder, output, coordinate| {
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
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
            let operation = WhileOperation::new().with_iteration_bound(Some(2)).unwrap();
            builder.add_instruction(operation, vec![condition, body], vec![output, predicate], None).unwrap();
        })
    }

    /// Checks the diagnostic for an unsupported operation with constant inputs and no attached regions.
    fn assert_unsupported_operation(operation: ArrayIrOperation<Array>, inputs: Vec<TestValue>, name: &'static str) {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let body = build_body::<NoKernelExtension>(&call, |builder, _| {
            let inputs = inputs.into_iter().map(|value| builder.add_constant(value)).collect::<Vec<_>>();
            builder.add_instruction(operation, vec![], inputs, None).unwrap();
        });
        let entry = body.entry_region_ref();
        assert_eq!(
            entry.validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::UnsupportedOperation {
                operation: name,
                instruction: InstructionId::new(entry.id(), 0),
            }),
        );
    }

    /// Writes the output of a [`carried_call`] on the first step and passes both references to `build_untaken` on
    /// later steps. A singleton last axis makes the second branch unreachable.
    fn body_with_untaken_branch(
        call: &KernelCallOperation,
        build_untaken: impl FnOnce(&mut TestBuilder<TestExtension>, AtomId, AtomId),
    ) -> TestProgram<TestExtension> {
        let mut write = TestBuilder::<TestExtension>::new();
        let output = write.add_input(call.parameters()[0].body_type());
        write.add_input(call.parameters()[1].body_type());
        let zeros = write.add_constant(TestValue::Array(Array::matrix(1, 2, vec![0i32, 0]).unwrap()));
        write.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, zeros], None).unwrap();
        let write: TestProgram<TestExtension> = write.build(vec![], vec![Placeholder; 2], vec![]).unwrap();

        let mut untaken = TestBuilder::<TestExtension>::new();
        let output = untaken.add_input(call.parameters()[0].body_type());
        let input = untaken.add_input(call.parameters()[1].body_type());
        build_untaken(&mut untaken, output, input);
        let untaken: TestProgram<TestExtension> = untaken.build(vec![], vec![Placeholder; 2], vec![]).unwrap();

        build_body(call, |builder, inputs| {
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let predicate = builder
                .add_instruction(
                    CompareOperation::new(ComparisonDirection::Equal),
                    vec![],
                    vec![*inputs.last().unwrap(), zero],
                    None,
                )
                .unwrap()[0];
            let write = builder.import_program(write);
            let untaken = builder.import_program(untaken);
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![write, untaken],
                    vec![predicate, inputs[0], inputs[1]],
                    None,
                )
                .unwrap();
        })
    }

    /// Checks that the same structural error surfaces in a nested region on an empty launch and inside an untaken
    /// branch on a non-empty launch. Each import assigns the region its own [`RegionId`].
    fn assert_inactive_region_error(
        build: impl FnOnce(&mut TestBuilder<TestExtension>),
        expected: impl Fn(RegionId) -> KernelInitializationError,
    ) {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let branch = build_body::<TestExtension>(&call, |builder, _| build(builder));
        let skip = build_body::<TestExtension>(&call, |_, _| {});
        let attach = |builder: &mut TestBuilder<TestExtension>| {
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(branch.entry_region_ref());
            let skip = builder.import_region(skip.entry_region_ref());
            builder
                .add_instruction(ConditionOperation::new(), vec![branch, skip], vec![predicate], None)
                .unwrap();
        };

        let empty = KernelCallOperation::new(Grid::new(vec![GridAxis::parallel(0)]).unwrap(), vec![]).unwrap();
        let body = build_body::<TestExtension>(&empty, |builder, _| attach(builder));
        let entry = body.entry_region_ref();
        let nested = entry.instructions()[0].regions()[0];
        assert_eq!(entry.validate_kernel_initialization(&empty, 1), Err(expected(nested)));

        let singleton = carried_call(&[(1, GridExecution::Sequential)]);
        let body = body_with_untaken_branch(&singleton, |builder, _, _| attach(builder));
        let entry = body.entry_region_ref();
        let untaken = entry.with_id(entry.instructions()[1].regions()[1]).unwrap();
        let nested = untaken.instructions()[0].regions()[0];
        assert_eq!(entry.validate_kernel_initialization(&singleton, 0), Err(expected(nested)));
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
    fn test_region_ref_validate_kernel_initialization() {
        let call = call(8, 2, 4);
        let valid_body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let scalar = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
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
        let summary = region.validate_kernel_initialization(&call, 0).unwrap();
        assert_eq!(summary, call.validate_body(region).unwrap());
        assert_eq!(summary.swap_lowering(InstructionId::new(region.id(), 0)), Some(KernelSwapLowering::Store));
        assert_eq!(
            summary.parameter(0).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite]),
        );
        assert_eq!(summary.parameter(1), None);
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_checks_each_call() {
        let output = whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![output.clone()]).unwrap();
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let zero = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], zero], None)
                .unwrap();
        });
        let region = body.entry_region_ref();
        region.validate_kernel_initialization(&call, 0).unwrap();

        // The same region must satisfy the access declarations of each call that attaches it.
        let read_only =
            KernelCallOperation::new(Grid::empty(), vec![output.with_access(KernelParameterAccess::ReadOnly)]).unwrap();
        assert_eq!(
            region.validate_kernel_initialization(&read_only, 0),
            Err(KernelInitializationError::Call(KernelError::Validation(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: InstructionId::new(region.id(), 0),
            }))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_deferred_launch() {
        // A launch with an unspecialized scalar prefetch and a launch with a dynamic grid are both qualified when they
        // run. Both `call.validate_body` and the structure of their bodies depend on neither, so they are validated
        // before the launch is deferred.
        let input_type = ArrayType::new_static(DataType::I32, vec![4]);
        let parameters = vec![
            (input_type, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
        ];
        let prefetched =
            mapped_call(Grid::empty(), parameters.clone(), vec![ArrayType::scalar(DataType::I32)]).unwrap();
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic = mapped_call(Grid::new(vec![GridAxis::parallel(tiles)]).unwrap(), parameters, vec![]).unwrap();

        for (call, boundary) in [(prefetched, "unspecialized scalar prefetch"), (dynamic, "grid extents")] {
            let disallowed = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let zeros = builder.add_constant(TestValue::Array(Array::vector(vec![0i32; 4]).unwrap()));
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], zeros], None)
                    .unwrap();
            });
            assert_eq!(
                disallowed.entry_region_ref().validate_kernel_initialization(&call, 64),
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
            let looping = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let types = [ArrayType::scalar(DataType::I32).into()];
                let condition = control_flow_region(&types, |builder, _| {
                    vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
                });
                let step = control_flow_region(&types, |_, inputs| inputs.to_vec());
                let regions = vec![builder.import_program(condition), builder.import_program(step)];
                let zero = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
                let operation = ArrayIrOperation::While(WhileOperation::new());
                let value = builder.add_instruction(operation, regions, vec![zero], None).unwrap()[0];
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
                    .unwrap();
            });
            assert_eq!(
                looping.entry_region_ref().validate_kernel_initialization(&call, 64),
                Err(KernelInitializationError::UnboundedLoop {
                    instruction: InstructionId::new(looping.entry_region_ref().id(), 0),
                }),
            );
            let direct = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let zero = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], zero], None)
                    .unwrap();
            });
            assert_eq!(
                direct.entry_region_ref().validate_kernel_initialization(&call, 64),
                Err(KernelInitializationError::UnsupportedLaunch { boundary }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_partial_and_missing_writes() {
        let call = call(2, 2, 1);
        let missing = build_body::<NoKernelExtension>(&call, |_, _| {});
        let partial = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let first = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
            let write = ReferenceWriteOperation::new().with_transforms(vec![first]);
            let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
            builder.add_instruction(write, vec![], vec![inputs[0], value], None).unwrap();
        });
        let error = KernelInitializationError::IncompleteBody { parameter: 0 };
        assert_eq!(missing.entry_region_ref().validate_kernel_initialization(&call, 64), Err(error.clone()));
        assert_eq!(partial.entry_region_ref().validate_kernel_initialization(&call, 64), Err(error));
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_write_only_reads_after_writes() {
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
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_write_only_reads_require_writes() {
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
                    let scalar = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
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
                body.entry_region_ref().validate_kernel_initialization(&call, 64),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, usize::from(partial)),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_combines_element_writes_and_dead_swaps() {
        let call = call(2, 2, 1);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
            for index in 0..2 {
                let operation = ReferenceSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(index),
                }]);
                builder.add_instruction(operation, vec![], vec![reference, value], None).unwrap();
            }
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_tile_store_does_not_establish_coverage() {
        let call = call(2, 2, 1);

        // Initialization gives no credit for a tile store even when its start and shape cover the whole window.
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let start = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let tile = builder.add_constant(contents(&call));
            let store = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
            builder.add_instruction(store, vec![], vec![inputs[0], start, tile], None).unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_tile_store_respects_pending_copies() {
        let call = call(2, 2, 1);
        let store = TileStoreOperation::new(vec![1], BoundaryPolicy::InBounds).unwrap();

        // The reservation check covers the destination view even when the tile starts at a constant offset.
        let conflict = tile_store_during_copy(&call, store.clone());
        let region = conflict.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region.id(), 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 2), output_index: 0 },
            }),
        );

        let first = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] };
        let disjoint = tile_store_during_copy(&call, store.with_transforms(vec![first]));
        disjoint.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_tile_load_requires_initialized_view() {
        let call = call(2, 2, 1);
        let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let whole = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let scratch = partially_initialized_scratch(builder);
            let value = add_tile_load(builder, scratch, load.clone());
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
        });
        let region = whole.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );

        // Slicing to the initialized prefix makes the second tile element come from the fallback.
        let prefix = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let scratch = partially_initialized_scratch(builder);
            let first = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] };
            let value = add_tile_load(builder, scratch, load.with_transforms(vec![first]));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
        });
        prefix.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_tile_load_rejects_window_padding() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let load = TileLoadOperation::new(vec![1], BoundaryPolicy::Masked).unwrap();

        // The tile's own boundary policy cannot mask padding inside the parameter window.
        let whole = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            add_tile_load(builder, inputs[0], load.clone());
        });
        assert_eq!(
            whole.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: TILE_LOAD_OPERATION_NAME,
            })),
        );

        let prefix = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let first = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] };
            add_tile_load(builder, inputs[0], load.with_transforms(vec![first]));
        });
        prefix.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_transforms() {
        let call = call(2, 2, 1);

        // The mask advances across the gap between rows. It writes (0, 1) and (1, 2), leaving (1, 1) uninitialized.
        let unwritten = masked_slice_body(&call, 0);
        let region = unwritten.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );
        let written = masked_slice_body(&call, 1);
        written.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_stores_and_dead_swaps() {
        let call = call(2, 2, 1);

        // A swap with an unused result establishes exactly the same coverage as a store.
        for (mask, expected) in [
            (vec![true, false], Err(KernelInitializationError::IncompleteBody { parameter: 0 })),
            (vec![true, true], Ok(())),
        ] {
            let mask = TestValue::Array(Array::vector(mask).unwrap());
            let store = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value = builder.add_constant(contents(&call));
                let mask = builder.add_constant(mask.clone());
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                    .unwrap();
            });
            assert_eq!(store.entry_region_ref().validate_kernel_initialization(&call, 0).map(drop), expected);

            let swap = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value = builder.add_constant(contents(&call));
                let mask = builder.add_constant(mask);
                builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![inputs[0], value, mask, value], None)
                    .unwrap();
            });
            assert_eq!(swap.entry_region_ref().validate_kernel_initialization(&call, 0).map(drop), expected);
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_live_masked_swap() {
        let call = call(2, 2, 1);
        let swap = |mask: Vec<bool>| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let scratch = partially_initialized_scratch(builder);
                let value = builder.add_constant(contents(&call));
                let mask = builder.add_constant(TestValue::Array(Array::vector(mask).unwrap()));
                let old = builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![scratch, value, mask, value], None)
                    .unwrap()[0];
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], old], None).unwrap();
            })
        };

        // A live result requires the swap to read every active element and use the fallback for inactive ones.
        let first = swap(vec![true, false]);
        first.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let both = swap(vec![true, true]);
        let region = both.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_atomic_add_update() {
        let call = call(2, 2, 1);
        let update = |mask: Vec<bool>| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let scratch = partially_initialized_scratch(builder);
                let value = builder.add_constant(TestValue::Array(Array::vector(vec![2i32, 3]).unwrap()));
                let mask = builder.add_constant(TestValue::Array(Array::vector(mask).unwrap()));
                builder
                    .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![scratch, value, mask], None)
                    .unwrap();
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                    .unwrap();
            })
        };

        let first = update(vec![true, false]);
        first.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let both = update(vec![true, true]);
        let region = both.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_atomic_add_update_runtime_mask() {
        let call = call(4, 2, 2);

        // The mask varies with the grid coordinate and can activate both elements.
        let partial = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let scratch = partially_initialized_scratch(builder);
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![2i32, 3]).unwrap()));
            let mask = runtime_mask(builder, inputs[1], 2);
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![scratch, update, mask], None)
                .unwrap();
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], update], None)
                .unwrap();
        });
        let region = partial.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );

        let complete = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let allocation = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
            let scratch = builder.add_instruction(allocation, vec![], vec![], None).unwrap()[0];
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![2i32, 3]).unwrap()));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![scratch, update], None)
                .unwrap();
            let mask = runtime_mask(builder, inputs[1], 2);
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![scratch, update, mask], None)
                .unwrap();
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], update], None)
                .unwrap();
        });
        complete.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_atomic_add_update_parallel_overlap() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Parallel], separable);
            let atomic_body = |with_read: bool| {
                build_body::<NoKernelExtension>(&call, |builder, inputs| {
                    let reference = inputs[0];
                    if with_read {
                        builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
                    }
                    let update = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
                    let mask = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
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
            let atomic = atomic_body(false);
            atomic.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
            let mixed = atomic_body(true);
            assert_eq!(
                mixed.entry_region_ref().validate_kernel_initialization(&call, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_atomic_add_update_affine_overlap() {
        // Neighboring windows share one element. A zero enumeration budget forces the affine proof.
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(16)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [20]),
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
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let mask = runtime_mask(builder, inputs[1], 2);
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![inputs[0], update, mask], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_atomic_add_update_edge_windows() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);

        // The window validity mask excludes the padding even when every explicit mask bit is set.
        let masked = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            let mask = builder.add_constant(TestValue::Array(Array::vector(vec![true, true]).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![inputs[0], update, mask], None)
                .unwrap();
        });
        masked.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        let unmasked = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            builder
                .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![inputs[0], update], None)
                .unwrap();
        });
        assert_eq!(
            unmasked.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_ATOMIC_ADD_UPDATE_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_constant_masks() {
        let call = call(2, 2, 1);
        // Keep the constant as an instruction so the analysis must resolve its producer.
        let partial = store_with_mask(&call, |builder| {
            let mask = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![true, false]).unwrap()));
            builder.add_instruction(mask, vec![], vec![], None).unwrap()[0]
        });
        assert_eq!(
            partial.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let full = store_with_mask(&call, |builder| {
            let mask = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![true, true]).unwrap()));
            builder.add_instruction(mask, vec![], vec![], None).unwrap()[0]
        });
        full.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        let empty = load_with_mask(&call, |builder| {
            let mask = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![false, false]).unwrap()));
            builder.add_instruction(mask, vec![], vec![], None).unwrap()[0]
        });
        empty.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // Negation also resolves elementwise for an explicit array of mask values.
        let inverted = load_with_mask(&call, |builder| {
            let mask = builder.add_constant(TestValue::Array(Array::vector(vec![true, true]).unwrap()));
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0]
        });
        inverted.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_uniform_masks() {
        let call = call(2, 2, 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, [2]);
        let zero = |builder: &mut TestBuilder| {
            builder.add_instruction(ZeroOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0]
        };
        let one = |builder: &mut TestBuilder| {
            builder.add_instruction(OneOperation::new(mask_type.clone()), vec![], vec![], None).unwrap()[0]
        };

        // A false mask leaves the output unwritten and permits a load from empty scratch.
        let zero_store = store_with_mask(&call, zero);
        assert_eq!(
            zero_store.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let zero_load = load_with_mask(&call, zero);
        zero_load.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let one_store = store_with_mask(&call, one);
        one_store.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // Negation exchanges the two uniform masks.
        let negated_zero = store_with_mask(&call, |builder| {
            let mask = zero(builder);
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0]
        });
        negated_zero.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let negated_one = |builder: &mut TestBuilder| {
            let mask = one(builder);
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0]
        };
        let store = store_with_mask(&call, negated_one);
        assert_eq!(
            store.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let load = load_with_mask(&call, negated_one);
        load.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_broadcast_masks() {
        let call = call(2, 2, 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, [2]);
        // The broadcast source can itself be a uniform mask or an explicit scalar constant.
        let full = store_with_mask(&call, |builder| {
            let one = OneOperation::new(ArrayType::scalar(DataType::Boolean));
            let scalar = builder.add_instruction(one, vec![], vec![], None).unwrap()[0];
            let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(mask_type.clone(), vec![]));
            builder.add_instruction(broadcast, vec![], vec![scalar], None).unwrap()[0]
        });
        full.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let empty = store_with_mask(&call, |builder| broadcast_mask(builder, false, mask_type.clone()));
        assert_eq!(
            empty.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let load = load_with_mask(&call, |builder| broadcast_mask(builder, false, mask_type.clone()));
        load.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let negated = store_with_mask(&call, |builder| {
            let mask = broadcast_mask(builder, false, mask_type.clone());
            builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0]
        });
        negated.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // A length-one vector still has rank one. Only a scalar broadcast establishes a uniform mask.
        let vector = store_with_mask(&call, |builder| {
            let vector = builder.add_constant(TestValue::Array(Array::vector(vec![true]).unwrap()));
            let broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(mask_type, vec![0]));
            builder.add_instruction(broadcast, vec![], vec![vector], None).unwrap()[0]
        });
        assert_eq!(
            vector.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_large_uniform_masks() {
        // A scalar broadcast covers a billion logical elements even if the physical layout reverses or permutes them.
        for r#type in [
            ArrayType::new_static(DataType::I8, [1_000_000_000]),
            ArrayType::new_static(DataType::I8, [1_000_000_000])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-2]))),
            ArrayType::new_static(DataType::I8, [1_000, 1_000_000])
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]))),
        ] {
            let mask_type = ArrayType::new(DataType::Boolean, r#type.shape().clone());
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    whole_array_parameter(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    whole_array_parameter(r#type, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value =
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
                let mask = broadcast_mask(builder, true, mask_type);
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[1], value, mask], None)
                    .unwrap();
            });
            body.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_known_mask_in_condition() {
        let call = call(2, 2, 1);
        let branch = control_flow_region(&mask_region_types(&call, 1), |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
            vec![]
        });
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let zeros = ZeroOperation::new(ArrayType::new_static(DataType::Boolean, [2]));
            let zeros = builder.add_instruction(zeros, vec![], vec![], None).unwrap()[0];
            let mask = builder
                .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![zeros], None)
                .unwrap()[0];
            let value = builder.add_constant(contents(&call));
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_program(branch);
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, inputs[0], mask, value],
                    None,
                )
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_known_mask_in_while() {
        let call = call(2, 2, 1);
        let types = mask_region_types(&call, 1);
        let condition = control_flow_region(&types, |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
            vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
        });
        let masked_loop = |change_mask: bool, load_scratch: bool| {
            let body = control_flow_region(&types, |builder, inputs| {
                let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
                let scratch = load_scratch.then(|| {
                    let allocation = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
                    builder.add_instruction(allocation, vec![], vec![], None).unwrap()[0]
                });
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                if let Some(scratch) = scratch {
                    builder
                        .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, complement, value], None)
                        .unwrap();
                }
                let next = if change_mask { complement } else { mask };
                vec![output, next, value]
            });
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let zeros = ZeroOperation::new(ArrayType::new_static(DataType::Boolean, [2]));
                let zeros = builder.add_instruction(zeros, vec![], vec![], None).unwrap()[0];
                let mask = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![zeros], None)
                    .unwrap()[0];
                let value = builder.add_constant(contents(&call));
                add_mask_loop(builder, &condition, body, vec![inputs[0], mask, value]);
            })
        };

        // A loop-invariant true mask covers the output in the condition and disables the scratch load in the body.
        let invariant = masked_loop(false, true);
        invariant.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // A changing mask proves neither that the store covers the output nor that the load skips scratch.
        let changing = masked_loop(true, false);
        assert_eq!(
            changing.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let load = masked_loop(true, true);
        let entry = load.entry_region_ref();
        let region = entry.instructions()[2].regions()[1];
        assert_eq!(
            entry.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_unknown_mask_cannot_establish_writes() {
        let call = call(4, 2, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let value = builder.add_constant(contents(&call));
            let mask = runtime_mask(builder, inputs[1], 2);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                .unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_unknown_mask_requires_full_read_initialization() {
        let call = call(4, 2, 2);
        // A runtime mask can select either element, so the initial store must cover both.
        let masked_body = |initialized: Vec<bool>| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
                let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
                let value = builder.add_constant(contents(&call));
                let mask = builder.add_constant(TestValue::Array(Array::vector(initialized).unwrap()));
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, value, mask], None)
                    .unwrap();
                let unknown = runtime_mask(builder, inputs[1], 2);
                let loaded = builder
                    .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, unknown, value], None)
                    .unwrap()[0];
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], loaded], None)
                    .unwrap();
            })
        };
        let partial = masked_body(vec![true, false]);
        let region = partial.entry_region_ref().id();
        assert_eq!(
            partial.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        let complete = masked_body(vec![true, true]);
        complete.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_store() {
        // A store under its own window mask writes every valid element, including at a padded edge.
        let call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_store_rejects_derived_mask() {
        // Double negation preserves every bit but loses the direct link to the validity mask.
        let call = call(4, 2, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
            let not = ArrayOperation::Not(NotOperation::new());
            let complement = builder.add_instruction(not.clone(), vec![], vec![mask], None).unwrap()[0];
            let mask = builder.add_instruction(not, vec![], vec![complement], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_store_rejects_other_references() {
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
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_store_requires_matching_transforms() {
        // A whole-window slice still requires a mask with the same transform.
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
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_store_matching_views() {
        // Each half needs the validity mask of its own view, even though the masks have identical types.
        let call = masked_call(3, 4, 1, KernelParameterAccess::WriteOnly);
        let first_slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let second_slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] }];
        let view_body = |second_mask_slice: Vec<ArrayReferenceTransform>| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let first_mask = builder
                    .add_instruction(
                        WindowMaskOperation::new().with_transforms(first_slice.clone()),
                        vec![],
                        vec![output],
                        None,
                    )
                    .unwrap()[0];
                let second_mask = builder
                    .add_instruction(
                        WindowMaskOperation::new().with_transforms(second_mask_slice),
                        vec![],
                        vec![output],
                        None,
                    )
                    .unwrap()[0];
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
        let matching = view_body(second_slice.clone());
        matching.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let mismatched = view_body(first_slice.clone());
        assert_eq!(
            mismatched.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_swap() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let swap = |use_result: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(contents(&call));
                let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
                let old = builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                    .unwrap()[0];
                if use_result {
                    builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, old], None).unwrap();
                }
            })
        };

        // Discarding the old value makes the swap a pure store. Using it requires an initialized window.
        let dead = swap(false);
        dead.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let live = swap(true);
        let region = live.entry_region_ref().id();
        assert_eq!(
            live.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::RegionInput { region, input_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_stores() {
        let call = call(4, 2, 2);
        let stores = |complement_first: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value = builder.add_constant(contents(&call));
                let mask = runtime_mask(builder, inputs[1], 2);
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                let masks = if complement_first { [complement, mask] } else { [mask, complement] };
                for mask in masks {
                    builder
                        .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                        .unwrap();
                }
            })
        };
        let forward = stores(false);
        forward.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let reversed = stores(true);
        reversed.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_swaps() {
        // A dead swap can supply either half of the pair, including when the other half is another dead swap.
        let call = call(4, 2, 2);
        for (first_swap, second_swap) in [(true, true), (true, false), (false, true)] {
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(contents(&call));
                let mask = runtime_mask(builder, inputs[1], 2);
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                for (swap, mask) in [(first_swap, mask), (second_swap, complement)] {
                    if swap {
                        builder
                            .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                            .unwrap();
                    } else {
                        builder
                            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                            .unwrap();
                    }
                }
            });
            body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_stores_reject_repeated_masks() {
        let call = call(4, 2, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let value = builder.add_constant(contents(&call));
            let mask = runtime_mask(builder, inputs[1], 2);
            for _ in 0..2 {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                    .unwrap();
            }
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_stores_reject_different_roots() {
        // Identically shaped scratch and output selections still refer to separate storage.
        let call = call(4, 2, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
            let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
            let value = builder.add_constant(contents(&call));
            let mask = runtime_mask(builder, inputs[1], 2);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, value, mask], None)
                .unwrap();
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, complement], None)
                .unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_stores_reject_different_selections() {
        let call = call(8, 4, 2);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let value = builder.add_constant(TestValue::Array(Array::vector(vec![0i32, 0]).unwrap()));
            let mask = runtime_mask(builder, inputs[1], 2);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            // Cover the first half independently. A mistaken pairing would then credit the entire second half.
            let first = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
            let initialize = ReferenceWriteOperation::new().with_transforms(vec![first]);
            builder.add_instruction(initialize, vec![], vec![inputs[0], value], None).unwrap();
            for (start, mask) in [(0, mask), (2, complement)] {
                let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(start, 2, 1)] };
                let store = MaskedStoreOperation::new().with_transforms(vec![slice]);
                builder.add_instruction(store, vec![], vec![inputs[0], value, mask], None).unwrap();
            }
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masked_stores_reject_split_regions() {
        // Writes in a branch cannot pair with writes in its enclosing region, even for a shared branch.
        let call = call(4, 2, 2);
        let branch = control_flow_region(&mask_region_types(&call, 1), |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, complement], None)
                .unwrap();
            vec![]
        });
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let output = inputs[0];
            let value = builder.add_constant(contents(&call));
            let mask = runtime_mask(builder, inputs[1], 2);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_program(branch);
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, output, mask, value],
                    None,
                )
                .unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_in_condition() {
        let edge = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let call = KernelCallOperation::new(edge.grid().clone(), vec![edge.parameters()[0].clone(); 2]).unwrap();
        let types = mask_region_types(&call, 1);
        let store = control_flow_region(&types, |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
                .unwrap();
            vec![]
        });
        let swap = control_flow_region(&types, |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            builder
                .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                .unwrap();
            vec![]
        });
        let forwarded = |mask_parameter: usize| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let mask = builder
                    .add_instruction(WindowMaskOperation::new(), vec![], vec![inputs[mask_parameter]], None)
                    .unwrap()[0];
                let value = builder.add_constant(contents(&call));
                let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
                let predicate = builder
                    .add_instruction(
                        CompareOperation::new(ComparisonDirection::Equal),
                        vec![],
                        vec![inputs[2], zero],
                        None,
                    )
                    .unwrap()[0];
                let first = builder.import_region(store.entry_region_ref());
                let second = builder.import_region(swap.entry_region_ref());
                builder
                    .add_instruction(
                        ConditionOperation::new(),
                        vec![first, second],
                        vec![predicate, inputs[0], mask, value],
                        None,
                    )
                    .unwrap();
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
                    .unwrap();
            })
        };

        // Both branches must resolve the mask to the reference they update, even for identical windows.
        let matching = forwarded(0);
        matching.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let mismatched = forwarded(1);
        assert_eq!(
            mismatched.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masks_in_condition() {
        let call = call(4, 2, 2);
        let types = mask_region_types(&call, 2);
        let stores = control_flow_region(&types, |builder, inputs| {
            for &mask in &inputs[1..3] {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], inputs[3], mask], None)
                    .unwrap();
            }
            vec![]
        });
        let swaps = control_flow_region(&types, |builder, inputs| {
            let (output, value) = (inputs[0], inputs[3]);
            for &mask in inputs[1..3].iter().rev() {
                builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                    .unwrap();
            }
            vec![]
        });

        // Both branches inherit the same complementary masks but use them in opposite orders.
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let mask = runtime_mask(builder, inputs[1], 2);
            let complement =
                builder.add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None).unwrap()[0];
            let value = builder.add_constant(contents(&call));
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let predicate = builder
                .add_instruction(CompareOperation::new(ComparisonDirection::Equal), vec![], vec![inputs[1], zero], None)
                .unwrap()[0];
            let stores = builder.import_program(stores);
            let swaps = builder.import_program(swaps);
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![stores, swaps],
                    vec![predicate, inputs[0], mask, complement, value],
                    None,
                )
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_in_while() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::WriteOnly);
        let types = mask_region_types(&call, 1);
        let condition = control_flow_region(&types, |builder, inputs| {
            let (output, mask, value) = (inputs[0], inputs[1], inputs[2]);
            builder
                .add_instruction(MaskedSwapOperation::new(), vec![], vec![output, value, mask, value], None)
                .unwrap();
            vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
        });
        let masked_loop = |change_mask: bool| {
            let body = control_flow_region(&types, |builder, inputs| {
                let mut outputs = inputs.to_vec();
                if change_mask {
                    outputs[1] = builder
                        .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![inputs[1]], None)
                        .unwrap()[0];
                }
                outputs
            });
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap()[0];
                let value = builder.add_constant(contents(&call));
                add_mask_loop(builder, &condition, body, vec![output, mask, value]);
            })
        };

        // Only a mask carried unchanged still describes the window in the condition.
        let invariant = masked_loop(false);
        invariant.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let changing = masked_loop(true);
        assert_eq!(
            changing.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_complementary_masks_in_while() {
        let call = call(4, 2, 2);
        let types = mask_region_types(&call, 2);
        let condition = control_flow_region(&types, |builder, inputs| {
            for &mask in &inputs[1..3] {
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], inputs[3], mask], None)
                    .unwrap();
            }
            vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
        });
        let masked_loop = |change_complement: bool| {
            let body = control_flow_region(&types, |builder, inputs| {
                let (mask, complement, value) = (inputs[1], inputs[2], inputs[3]);
                let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
                let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
                builder
                    .add_instruction(MaskedSwapOperation::new(), vec![], vec![scratch, value, mask, value], None)
                    .unwrap();
                builder
                    .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, value, complement], None)
                    .unwrap();
                builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
                let mut outputs = inputs.to_vec();
                if change_complement {
                    outputs[2] = builder
                        .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![complement], None)
                        .unwrap()[0];
                }
                outputs
            });
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let mask = runtime_mask(builder, inputs[1], 2);
                let complement = builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![mask], None)
                    .unwrap()[0];
                let value = builder.add_constant(contents(&call));
                add_mask_loop(builder, &condition, body, vec![inputs[0], mask, complement, value]);
            })
        };

        // Changing even one mask loses the proof that the two writes initialize all of scratch.
        let invariant = masked_loop(false);
        invariant.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let changing = masked_loop(true);
        let entry = changing.entry_region_ref();
        let region = entry.instructions()[3].regions()[1];
        assert_eq!(
            entry.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 3),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_dynamic_writes_establish_no_coverage() {
        // A dynamically indexed write is admitted but may select any element, so it covers none, whether or not a
        // static write of the other element precedes it.
        let call = call(2, 2, 1);
        for static_write in [false, true] {
            let mut builder: TestBuilder = ProgramBuilder::new();
            let reference = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
            let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
            let index = builder.add_constant(TestValue::Array(Array::scalar(1i64).unwrap()));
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
            let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 64),
                Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_dynamic_reads() {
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
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let input = builder.add_input(call.parameters()[1].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let value = builder.add_constant(contents(&call));
        let index = builder.add_constant(TestValue::Array(Array::scalar(1i64).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 3], vec![]).unwrap();
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_dynamic_reads_require_initialized_roots() {
        // A dynamically indexed read may select the element that the static write left uninitialized.
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let scalar = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        let index = builder.add_constant(TestValue::Array(Array::scalar(0i64).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let result = body.entry_region_ref().validate_kernel_initialization(&call, 64);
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
    fn test_region_ref_validate_kernel_initialization_dynamic_access_conflicts_with_pending_copy() {
        // A dynamic selection counts as its whole root, which the pending copy reserves as its destination.
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let index = builder.add_constant(TestValue::Array(Array::scalar(0i64).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region.id(), 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 2), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy() {
        let call = call(2, 2, 1);
        let body = copy_body(&call, None, true);
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
        let body = copy_body(&call, Some((true, false)), true);
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_reserves_references() {
        let call = call(2, 2, 1);
        for access in [(true, true), (false, true)] {
            let body = copy_body(&call, Some(access), true);
            let region = body.entry_region_ref();
            assert_eq!(
                region.validate_kernel_initialization(&call, 64),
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
    fn test_region_ref_validate_kernel_initialization_async_copy_reserves_only_selected_views() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2, 3, 4, 5, 6]).unwrap()));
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
        let update = builder.add_constant(TestValue::Array(Array::vector(vec![7i32, 8]).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_rejects_consuming_empty_reservations() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let empty = builder.add_constant(TestValue::Array(Array::vector(Vec::<f32>::new()).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region.id(), 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 2), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_does_not_initialize_before_wait() {
        // Waiting on an async copy into a slice of scratch storage initializes only the copied slice, so reading that
        // slice succeeds whereas reading the uncopied slice fails with `UninitializedRead`.
        let call = call(1, 1, 1);
        let partial_copy = |read_index: usize| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(TestValue::Array(Array::vector(vec![7i32]).unwrap()));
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
        partial_copy(0).entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
        let uncopied = partial_copy(1);
        let region = uncopied.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 4),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_requires_wait() {
        let call = call(2, 2, 1);
        let body = copy_body(&call, None, false);
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_rejects_overlapping_storage() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, source], None).unwrap()[0];
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region.id(), 1) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_rejects_generic_token_access() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![token], None).unwrap();
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(region.id(), 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_wait_requires_copy_provenance() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let token =
            builder.add_constant(TestValue::Array(Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap()));
        let token = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![token], None).unwrap()[0];
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, contents], None)
            .unwrap();
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        let error = region.validate_kernel_initialization(&call, 64).unwrap_err();
        assert_eq!(error, KernelInitializationError::InvalidCopyToken { value: ValueId::new(region.id(), token) });
        assert_eq!(
            error.to_string(),
            format!("reference {token} in {} is not a pending async copy token from this region", region.id()),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_window_mask_ignores_pending_copies() {
        // Taking the validity of a reserved destination or source accesses no storage, so it neither conflicts with the
        // pending copy nor requires the uninitialized destination to be written.
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(ArrayIrType::Dimension(call.coordinate_types()[0].clone()));
        let contents = builder.add_constant(contents(&call));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![output], None).unwrap();
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![source], None).unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_requires_same_region_wait() {
        let call = call(2, 2, 1);
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        let coordinate = builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![contents], None).unwrap()[0];
        let token = builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        let first = builder.import_region(write_body(&call).entry_region_ref());
        let second = builder.import_region(write_body(&call).entry_region_ref());
        builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![first, second],
                vec![predicate, output, coordinate],
                None,
            )
            .unwrap();
        builder.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(region.id(), 2) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_across_independent_regions() {
        // A condition whose branches only access storage that the pending copy does not reserve may run before the
        // wait. A copy that a branch starts must also complete in that branch.
        let call = call(2, 2, 1);
        let branch_body = |nested_wait: bool| {
            let mut branch: TestBuilder = ProgramBuilder::new();
            let destination = branch.add_input(call.parameters()[0].body_type());
            let values = branch.add_constant(contents(&call));
            let source = branch.add_instruction(ReferenceNewOperation::new(), vec![], vec![values], None).unwrap()[0];
            let token =
                branch.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
            if nested_wait {
                branch.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
            }
            let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();
            let mut builder: TestBuilder = ProgramBuilder::new();
            let output = builder.add_input(call.parameters()[0].body_type());
            builder.add_input(call.coordinate_types()[0].clone().into());
            let contents = builder.add_constant(contents(&call));
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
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
            builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap()
        };
        let waited = branch_body(true);
        waited.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
        let unwaited = branch_body(false);
        let region = unwaited.entry_region_ref();
        let branch = region.instructions()[3].regions()[0];
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(branch, 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_rejects_regions_reading_reservations() {
        // Reservations are checked at root granularity, so even a read of the copy source inside a branch is rejected.
        let call = call(2, 2, 1);
        let mut branch: TestBuilder = ProgramBuilder::new();
        let reference = branch.add_input(call.parameters()[0].body_type());
        branch.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
        let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder], vec![]).unwrap();
        let mut builder: TestBuilder = ProgramBuilder::new();
        let output = builder.add_input(call.parameters()[0].body_type());
        builder.add_input(call.coordinate_types()[0].clone().into());
        let contents = builder.add_constant(contents(&call));
        let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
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
        let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(region.id(), 2) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_respects_forwarded_masks() {
        let call = call(2, 2, 1);
        let mut branch: TestBuilder = ProgramBuilder::new();
        let output = branch.add_input(call.parameters()[0].body_type());
        let mask = branch.add_input(ArrayType::new_static(DataType::Boolean, vec![2]).into());
        let value = branch.add_constant(contents(&call));
        let source = branch.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
        let token = branch.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, output], None).unwrap()[0];
        branch
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![output, value, mask], None)
            .unwrap();
        branch.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();

        // Only the caller knows whether the masked store touches the pending destination.
        let body = |active| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
                let mask = builder.add_constant(TestValue::Array(Array::vector(vec![active, false]).unwrap()));
                let branch = builder.import_region(branch.entry_region_ref());
                builder
                    .add_instruction(
                        ConditionOperation::new(),
                        vec![branch, branch],
                        vec![predicate, inputs[0], mask],
                        None,
                    )
                    .unwrap();
            })
        };
        let inactive = body(false);
        inactive.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();

        let active = body(true);
        let region = active.entry_region_ref();
        let branch = region.instructions()[0].regions()[0];
        assert_eq!(
            region.validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(branch, 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(branch, 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_async_copy_rejects_aliased_branch_inputs_on_empty_launch() {
        let call = KernelCallOperation::new(Grid::new(vec![GridAxis::parallel(0)]).unwrap(), vec![]).unwrap();
        let mut branch: TestBuilder = ProgramBuilder::new();
        let reference = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let source = branch.add_input(reference.clone());
        let destination = branch.add_input(reference);
        let token =
            branch.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0];
        branch.add_instruction(WaitOperation, vec![], vec![token], None).unwrap();
        let branch = branch.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();

        // The same branch receives distinct allocations at its first attachment and one allocation twice at its second.
        let body = build_body::<NoKernelExtension>(&call, |builder, _| {
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let value = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
            let first = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let second = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let branch = builder.import_region(branch.entry_region_ref());
            builder
                .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate, first, second], None)
                .unwrap();
            builder
                .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate, first, first], None)
                .unwrap();
        });
        let region = body.entry_region_ref();
        let branch = region.instructions()[3].regions()[0];
        assert_eq!(
            region.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(branch, 0) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_scratch() {
        for extent in [0, 2] {
            let call = call(extent, extent, 1);
            let mut builder: TestBuilder = ProgramBuilder::new();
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
            let body = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
            body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_scratch_rejects_missing_and_partial_writes() {
        let call = call(2, 2, 1);
        // Reads a scratch allocation that has not been written, or whose first element only has been written.
        let scratch_body = |partial: bool| {
            let mut builder: TestBuilder = ProgramBuilder::new();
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
                let value = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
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
            builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap()
        };
        let missing = scratch_body(false);
        let region = missing.entry_region_ref().id();
        assert_eq!(
            missing.entry_region_ref().validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
        let partial = scratch_body(true);
        let region = partial.entry_region_ref().id();
        assert_eq!(
            partial.entry_region_ref().validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_classification() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let synchronous = extension_body(TestExtension::Synchronous, None);
        synchronous.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();

        let missing = extension_body(TestExtension::HiddenKey { key: 0, exact: false }, None);
        assert_eq!(
            missing.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(missing.entry_region_ref().id(), 0),
                message: "kernel extension `hidden_key_extension` has no initialization contract".to_owned(),
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_rejects_nested_regions() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let nested: TestProgram<DeclarationExtension> = build_body(&call, |_, _| {});
        let body = build_body(&call, |builder, _| {
            let region = builder.import_program(nested);
            let operation = KernelOperation::Extension(DeclarationExtension::WithNestedRegion);
            builder.add_instruction(operation, vec![region], vec![], None).unwrap();
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(body.entry_region_ref().id(), 0),
                message: "nested extension regions are unsupported".to_owned(),
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_synchronous_lifetimes() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let allocation = extension_body(TestExtension::MisclassifiedAllocation, None);
        assert_eq!(
            allocation.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(allocation.entry_region_ref().id(), 0),
                message: "synchronous operations cannot allocate or consume references".to_owned(),
            }),
        );

        let consume = extension_body(DeclarationExtension::SynchronousConsume, Some(Array::scalar(0i32).unwrap()));
        assert_eq!(
            consume.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(consume.entry_region_ref().id(), 1),
                message: "synchronous operations cannot allocate or consume references".to_owned(),
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_synchronous_aliases() {
        // Writing through the alias must initialize its original output.
        let call = call(2, 2, 1);
        let body = build_body(&call, |builder, inputs| {
            let operation = KernelOperation::Extension(DeclarationExtension::SynchronousAlias);
            let alias = builder.add_instruction(operation, vec![], vec![inputs[0]], None).unwrap()[0];
            let value = builder.add_constant(contents(&call));
            builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![alias, value], None).unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();

        let empty = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        for (operation, message) in [
            (
                DeclarationExtension::SynchronousShapeMismatchAlias,
                "synchronous reference aliases must preserve the referent shape",
            ),
            (
                DeclarationExtension::SynchronousNonReferenceAlias,
                "synchronous reference aliases must pair reference inputs and outputs",
            ),
        ] {
            let body = extension_body(operation, Some(Array::scalar(0i32).unwrap()));
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&empty, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: message.to_owned(),
                }),
            );
        }

        for (data_type, message) in [
            (DataType::Token, "synchronous operations cannot alias token references"),
            (DataType::Zero, "synchronous extensions require physical non-token reference aliases"),
        ] {
            let value = Array::new(ArrayType::scalar(data_type), vec![]).unwrap();
            let body = extension_body(DeclarationExtension::SynchronousAlias, Some(value));
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&empty, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: message.to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_allocation_effects() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let missing = extension_body(DeclarationExtension::AllocationWithoutEffect, None);
        assert_eq!(
            missing.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(missing.entry_region_ref().id(), 0),
                message: "classification requires exactly its declared allocation and no aliases".to_owned(),
            }),
        );

        let alias = extension_body(DeclarationExtension::AliasedAllocation, Some(Array::scalar(0i32).unwrap()));
        assert_eq!(
            alias.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(alias.entry_region_ref().id(), 1),
                message: "classification requires exactly its declared allocation and no aliases".to_owned(),
            }),
        );

        // Ordinary allocations allow no accesses. Asynchronous operations may access references without consuming them.
        for operation in [DeclarationExtension::AllocationWithAccess, DeclarationExtension::AsynchronousConsume] {
            let body = extension_body(operation, Some(Array::scalar(0i32).unwrap()));
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: "allocation accesses do not match its initialization contract".to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_allocation_referents() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        for data_type in [DataType::Token, DataType::Zero] {
            let body = extension_body(TestExtension::Allocate(ArrayType::scalar(data_type)), None);
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 0),
                    message: "ordinary extension allocations require a physical non-token referent".to_owned(),
                }),
            );
        }
        for referent in [ArrayType::scalar(DataType::I32), ArrayType::new_static(DataType::Token, [1])] {
            let body = extension_body(DeclarationExtension::AsynchronousOutput(referent), None);
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 0),
                    message: "completion allocation must reference a scalar token".to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_completion_accesses() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        for (operation, message) in [
            (DeclarationExtension::CommitWriteAccess, "commit must read exactly its declared completion reference"),
            (
                DeclarationExtension::TransformedCommit(vec![ArrayReferenceTransform::Slice { axes: vec![] }]),
                "commit completion access cannot apply reference transforms",
            ),
            (DeclarationExtension::WaitReadAccess, "wait or release must consume exactly its declared reference"),
        ] {
            let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
            let body = extension_body(operation, Some(token));
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: message.to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_release() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let body = extension_body(DeclarationExtension::ReleaseReadAccess, Some(Array::scalar(0i32).unwrap()));
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                message: "wait or release must consume exactly its declared reference".to_owned(),
            }),
        );

        for data_type in [DataType::Token, DataType::Zero] {
            let value = Array::new(ArrayType::scalar(data_type), vec![]).unwrap();
            let body = extension_body(TestExtension::Release, Some(value));
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidExtension {
                    instruction: InstructionId::new(body.entry_region_ref().id(), 1),
                    message: "release requires a physical non-token allocation".to_owned(),
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_pending_token_access() {
        // Merely passing a reference without declaring an access is legal only while its token is idle.
        let empty = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
        let idle = extension_body(DeclarationExtension::SynchronousNonAccess, Some(token));
        idle.entry_region_ref().validate_kernel_initialization(&empty, 1).unwrap();

        let call = call(2, 2, 1);
        let pending = pending_token_body(&call, DeclarationExtension::SynchronousNonAccess);
        let region = pending.entry_region_ref().id();
        assert_eq!(
            pending.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(region, 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
            }),
        );

        // A release cannot stand in for the wait of a pending token.
        let release = pending_token_body(&call, TestExtension::Release);
        let region = release.entry_region_ref().id();
        assert_eq!(
            release.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::InvalidCopyTokenAccess {
                instruction: InstructionId::new(region, 2),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_completion_requires_copy_provenance() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        for completion in [TestExtension::Wait { strict: false }, TestExtension::Commit { strict: false }] {
            let token = Array::new(ArrayType::scalar(DataType::Token), vec![]).unwrap();
            let body = extension_body(completion, Some(token));
            let region = body.entry_region_ref();
            let value = ValueId::new(region.id(), region.instructions()[0].outputs()[0]);
            assert_eq!(
                region.validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::InvalidCopyToken { value }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_commit_requires_same_region() {
        let mut branch = TestBuilder::<TestExtension>::new();
        let token = branch.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token))));
        let empty: TestProgram<TestExtension> = branch.clone().build(vec![], vec![Placeholder], vec![]).unwrap();
        let commit = KernelOperation::Extension(TestExtension::Commit { strict: false });
        branch.add_instruction(commit, vec![], vec![token], None).unwrap();
        let branch: TestProgram<TestExtension> = branch.build(vec![], vec![Placeholder], vec![]).unwrap();

        let call = call(2, 2, 1);
        let body = build_body(&call, |builder, inputs| {
            let value = builder.add_constant(contents(&call));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let update = KernelOperation::Extension(TestExtension::Update { strict: false });
            let token = builder.add_instruction(update, vec![], vec![source, source, inputs[0]], None).unwrap()[0];
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let commit = builder.import_program(branch);
            let empty = builder.import_program(empty);
            builder
                .add_instruction(ConditionOperation::new(), vec![commit, empty], vec![predicate, token], None)
                .unwrap();
            let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
            builder.add_instruction(wait, vec![], vec![token], None).unwrap();
        });
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::CrossRegionCopy { instruction: InstructionId::new(region.id(), 2) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_classification_shared_regions() {
        thread_local! {
            static COUNTED_SEMANTICS: Cell<usize> = const { Cell::new(0) };
        }

        /// Counts each query of the extension's memory semantics during structural validation.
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

        // The nested conditions have 256 paths to one extension. An empty launch still checks the declaration once.
        let grid = Grid::new(vec![GridAxis::parallel(0)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let inner = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let mut body = extension_body(CountingExtension, None);
        for level in 1..=8 {
            let signature = if level == 8 { &call } else { &inner };
            body = build_body(signature, |builder, _| {
                let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
                let branch = builder.import_program(body);
                builder
                    .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate], None)
                    .unwrap();
            });
        }
        COUNTED_SEMANTICS.with(|count| count.set(0));
        body.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();
        assert_eq!(COUNTED_SEMANTICS.with(Cell::get), 1);
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_completion_token_types() {
        // Even on an empty launch, a completion must reference a scalar token.
        for programs in [0, 1] {
            let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
            let call = KernelCallOperation::new(grid, vec![]).unwrap();
            for completion in [TestExtension::Commit { strict: false }, TestExtension::Wait { strict: false }] {
                let body = build_body(&call, |builder, _| {
                    let scratch = ScratchOperation::new(ArrayType::scalar(DataType::I32), 4).unwrap();
                    let reference = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
                    let operation = KernelOperation::Extension(completion);
                    builder.add_instruction(operation, vec![], vec![reference], None).unwrap();
                });
                let region = body.entry_region_ref();
                let value = ValueId::new(region.id(), region.instructions()[0].outputs()[0]);
                assert_eq!(
                    region.validate_kernel_initialization(&call, 1),
                    Err(KernelInitializationError::InvalidCopyToken { value }),
                );
            }
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_reads_precede_instruction_writes() {
        // Copying an uninitialized scalar into itself must fail in either declaration order.
        let parameter =
            whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        for source_first in [false, true] {
            let body = build_body(&call, |builder, inputs| {
                add_copy_into(builder, source_first, (inputs[0], None), (inputs[0], None));
            });
            let region = body.entry_region_ref().id();
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 0),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_reads_precede_overlapping_instruction_writes() {
        // The copy reads element 2 before it writes it. Only a prefix of at least three elements suffices.
        let call = call(4, 4, 1);
        for source_first in [false, true] {
            let uninitialized = overlapping_copy_body(&call, 2, source_first);
            let region = uninitialized.entry_region_ref().id();
            assert_eq!(
                uninitialized.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 1),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );

            let initialized = overlapping_copy_body(&call, 3, source_first);
            initialized.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_initialized_instruction_reads() {
        let call = call(4, 4, 1);
        for source_first in [false, true] {
            let body = build_body(&call, |builder, inputs| {
                let value = builder.add_constant(contents(&call));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                add_copy_into(builder, source_first, (source, None), (source, None));
                add_copy_into(builder, source_first, (inputs[0], None), (source, None));
            });
            body.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_completion_protocols() {
        // Every token follows the protocol of its producer. The portable protocol admits no commits, the relaxed
        // test protocol admits any number, and the strict test protocol requires exactly one commit before the wait.
        let call = call(2, 2, 1);
        let wait = KernelOperation::<TestExtension>::Wait(WaitOperation);
        let commit = |strict| KernelOperation::Extension(TestExtension::Commit { strict });
        let extension_wait = |strict| KernelOperation::Extension(TestExtension::Wait { strict });
        // Each row gives the producer, the completion sequence and the first incompatible instruction, if any.
        let portable = None;
        let relaxed = Some(false);
        let strict = Some(true);
        let cases = [
            (portable, vec![wait.clone()], None),
            (relaxed, vec![extension_wait(false)], None),
            (relaxed, vec![commit(false), extension_wait(false)], None),
            (relaxed, vec![commit(false), commit(false), extension_wait(false)], None),
            (strict, vec![commit(true), extension_wait(true)], None),
            (strict, vec![extension_wait(true)], Some(2)),
            (strict, vec![commit(true), commit(true), extension_wait(true)], Some(3)),
            (portable, vec![extension_wait(false)], Some(2)),
            (portable, vec![commit(false), wait.clone()], Some(2)),
            (relaxed, vec![wait.clone()], Some(2)),
            (relaxed, vec![commit(false), wait], Some(3)),
            (relaxed, vec![commit(true), extension_wait(false)], Some(2)),
            (relaxed, vec![commit(false), extension_wait(true)], Some(3)),
            (strict, vec![commit(false), extension_wait(false)], Some(2)),
            (strict, vec![commit(true), extension_wait(false)], Some(3)),
        ];
        for (producer, completions, incompatible_at) in cases {
            let body = build_body(&call, |builder, inputs| {
                let output = inputs[0];
                let contents = builder.add_constant(contents(&call));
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
            let region = body.entry_region_ref().id();
            let expected = match incompatible_at {
                None => Ok(()),
                Some(index) => Err(KernelInitializationError::IncompatibleCompletion {
                    instruction: InstructionId::new(region, index),
                    token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 1), output_index: 0 },
                }),
            };
            assert_eq!(body.entry_region_ref().validate_kernel_initialization(&call, 1).map(drop), expected);
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_async_update() {
        // Repeated reads of the source are legal. The wait publishes the destination before it is read.
        let call = call(1, 1, 1);
        let initialized = async_update_body(&call, true, |_, _, _| {});
        initialized.entry_region_ref().validate_kernel_initialization(&call, 1).unwrap();

        // The update reads its source as soon as it starts.
        let missing = async_update_body(&call, false, |_, _, _| {});
        let region = missing.entry_region_ref().id();
        assert_eq!(
            missing.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 2),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_commit_preserves_reservations() {
        let call = call(1, 1, 1);
        let read = async_update_body(&call, true, |builder, _, destination| {
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![destination], None).unwrap();
        });
        let region = read.entry_region_ref().id();
        assert_eq!(
            read.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 5),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            }),
        );

        let release = async_update_body(&call, true, |builder, source, _| {
            builder
                .add_instruction(KernelOperation::Extension(TestExtension::Release), vec![], vec![source], None)
                .unwrap();
        });
        let region = release.entry_region_ref().id();
        assert_eq!(
            release.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::PendingCopyAccess {
                instruction: InstructionId::new(region, 5),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 3), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_extension_async_update_rejects_overlap() {
        // Either source overlapping the destination is enough to reject the update, even when all three alias.
        let call = call(1, 1, 1);
        for (first_overlaps, second_overlaps) in [(true, false), (false, true), (true, true)] {
            let body = build_body(&call, |builder, inputs| {
                let output = inputs[0];
                let value = builder.add_constant(contents(&call));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
                let first = if first_overlaps { output } else { source };
                let second = if second_overlaps { output } else { source };
                let update = KernelOperation::Extension(TestExtension::Update { strict: false });
                let token = builder.add_instruction(update, vec![], vec![first, second, output], None).unwrap()[0];
                let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
                builder.add_instruction(wait, vec![], vec![token], None).unwrap();
            });
            let region = body.entry_region_ref().id();
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 1),
                Err(KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region, 2) }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_intersects_condition_branches() {
        let call = call(2, 2, 1);
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        // The analysis specializes coordinate comparisons only. A literal predicate still joins both branches.
        let incomplete = Err(KernelInitializationError::IncompleteBody { parameter: 0 });
        for (branches, expected) in
            [([&write, &skip], incomplete.clone()), ([&skip, &write], incomplete), ([&write, &write], Ok(()))]
        {
            let body = build_body(&call, |builder, inputs| {
                let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
                add_reference_condition(builder, predicate, inputs[0], branches);
            });
            assert_eq!(body.entry_region_ref().validate_kernel_initialization(&call, 64).map(drop), expected);
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_combines_outer_and_branch_writes() {
        let call = call(4, 4, 1);
        let types = [call.parameters()[0].body_type(), ArrayType::new_static(DataType::I32, [2]).into()];
        let branch = control_flow_region(&types, |builder, inputs| {
            let second_half = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(2, 2, 1)] };
            let write = ReferenceWriteOperation::new().with_transforms(vec![second_half]);
            builder.add_instruction(write, vec![], inputs.to_vec(), None).unwrap();
            vec![]
        });
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let value = builder.add_constant(TestValue::Array(Array::vector(vec![3i32, 7]).unwrap()));
            let first_half = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] };
            let write = ReferenceWriteOperation::new().with_transforms(vec![first_half]);
            builder.add_instruction(write, vec![], vec![inputs[0], value], None).unwrap();
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, inputs[0], value],
                    None,
                )
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_shared_while_condition_mask() {
        // The outer loop keeps its mask false, so the condition returns the fallback and enters the body. The inner
        // loop calls the same condition with a changing mask that starts true, exposing the uninitialized scratch.
        let boolean = ArrayType::scalar(DataType::Boolean);
        let mut condition: TestBuilder = ProgramBuilder::new();
        let mask = condition.add_input(boolean.clone().into());
        let scratch = condition
            .add_instruction(ScratchOperation::new(boolean.clone(), 1).unwrap(), vec![], vec![], None)
            .unwrap()[0];
        let fallback = condition.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let predicate = condition
            .add_instruction(MaskedLoadOperation::new(), vec![], vec![scratch, mask, fallback], None)
            .unwrap()[0];
        let condition = condition
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![predicate], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut inner_body: TestBuilder = ProgramBuilder::new();
        inner_body.add_input(boolean.clone().into());
        let next_mask = inner_body.add_constant(TestValue::Array(Array::scalar(false).unwrap()));
        let inner_body = inner_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![next_mask], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut outer_body: TestBuilder = ProgramBuilder::new();
        let outer_mask = outer_body.add_input(boolean.into());
        let inner_mask = outer_body.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
        let condition = outer_body.import_program(condition);
        let inner_body = outer_body.import_program(inner_body);
        let bounded_loop = WhileOperation::new().with_iteration_bound(1).unwrap();
        outer_body
            .add_instruction(bounded_loop, vec![condition, inner_body], vec![inner_mask], None)
            .unwrap();
        let outer_body = outer_body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![outer_mask], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let call = call(1, 1, 1);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let outer_body = builder.import_program(outer_body);
            let condition = builder.region_ref(outer_body).unwrap().instructions()[0].regions()[0];
            let mask = builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()));
            builder.add_instruction(bounded_loop, vec![condition, outer_body], vec![mask], None).unwrap();
            let value = builder.add_constant(contents(&call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                .unwrap();
        });
        let entry = body.entry_region_ref();
        let condition = entry.instructions()[0].regions()[0];
        assert_eq!(
            entry.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(condition, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(condition, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_while_condition_and_zero_body_path() {
        let call = call(2, 2, 1);
        let body_writes = zero_iteration_loop(&call, false, Some(1));
        assert_eq!(
            body_writes.entry_region_ref().validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let condition_writes = zero_iteration_loop(&call, true, Some(1));
        condition_writes.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_unbounded_while() {
        let call = call(2, 2, 1);
        let body = zero_iteration_loop(&call, true, None);
        let region = body.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UnboundedLoop { instruction: InstructionId::new(region.id(), 0) }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_while_cannot_use_later_iteration_writes() {
        let call = call(2, 2, 1);
        let types = [call.parameters()[0].body_type()];
        let condition = control_flow_region(&types, |builder, _| {
            vec![builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()))]
        });
        let loop_body = control_flow_region(&types, |builder, inputs| {
            let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
            let read = ReferenceReadOperation::new().with_transforms(vec![index.clone()]);
            builder.add_instruction(read, vec![], inputs.to_vec(), None).unwrap();
            let update = builder.add_constant(TestValue::Array(Array::scalar(1i32).unwrap()));
            let write = ReferenceWriteOperation::new().with_transforms(vec![index]);
            builder.add_instruction(write, vec![], vec![inputs[0], update], None).unwrap();
            inputs.to_vec()
        });
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let scratch = ScratchOperation::new(call.parameters()[0].referent_type().clone(), 4).unwrap();
            let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
            let condition = builder.import_region(condition.entry_region_ref());
            let loop_body = builder.import_region(loop_body.entry_region_ref());
            let operation = WhileOperation::new().with_iteration_bound(Some(2)).unwrap();
            builder.add_instruction(operation, vec![condition, loop_body], vec![scratch], None).unwrap();
            let update = builder.add_constant(contents(&call));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], update], None)
                .unwrap();
        });
        let region = body.entry_region_ref();
        let loop_body = region.instructions()[1].regions()[1];
        assert_eq!(
            region.validate_kernel_initialization(&call, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(loop_body, 0),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_coordinate_condition_without_carry_axis() {
        // The output follows the only grid axis. A write at coordinate zero leaves every other window uncovered.
        let call = call(4, 2, 2);
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        let body = build_body(&call, |builder, inputs| {
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let predicate = builder
                .add_instruction(CompareOperation::new(ComparisonDirection::Equal), vec![], vec![inputs[1], zero], None)
                .unwrap()[0];
            add_reference_condition(builder, predicate, inputs[0], [&write, &skip]);
        });
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_first_step_initialization() {
        // A singleton axis has no later step, so its only coordinate is known without a case split.
        let call = carried_call(&[(1, GridExecution::Sequential)]);
        let body = carried_body(&call, 0, false);
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // A longer axis still requires just two analyses, one for the first step and one for all later steps.
        let call = carried_call(&[(100, GridExecution::Sequential)]);
        let body = carried_body(&call, 0, false);
        body.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_combines_carry_axes() {
        // The first output follows the second axis and the second output follows the first. Each therefore needs
        // its own first-step guard, and the two independent guards produce four combinations of first and later steps.
        let grid = Grid::new(vec![GridAxis::sequential(2); 2]).unwrap();
        let parameters = [1, 0].map(|axis| {
            (
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(axis)],
                },
            )
        });
        let call = mapped_call(grid, parameters.to_vec(), vec![]).unwrap();
        let carry_axes = two_axis_accumulation(&call, [0, 1]);
        carry_axes.entry_region_ref().validate_kernel_initialization(&call, 4).unwrap();
        assert_eq!(
            carry_axes.entry_region_ref().validate_kernel_initialization(&call, 3),
            Err(KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
        );

        let swapped_axes = two_axis_accumulation(&call, [1, 0]);
        let region = swapped_axes.entry_region_ref().id();
        assert_eq!(
            swapped_axes.entry_region_ref().validate_kernel_initialization(&call, 4),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 5),
                root: ReferenceRoot::RegionInput { region, input_index: 1 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_requires_complete_first_step() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let late = carried_body(&call, 1, false);
        let partial = carried_body(&call, 0, true);
        for body in [late, partial] {
            let region = body.entry_region_ref();
            assert_eq!(
                region.validate_kernel_initialization(&call, 2),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region.id(), 3),
                    root: ReferenceRoot::RegionInput { region: region.id(), input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_requires_one_sequential_carry_axis() {
        // A window repeated along a parallel axis or two axes has no unique sequential carry axis. The accumulation
        // therefore fails the read check before launch qualification considers overlap between programs.
        for axes in
            [vec![(3, GridExecution::Parallel)], vec![(2, GridExecution::Sequential), (3, GridExecution::Sequential)]]
        {
            let call = carried_call(&axes);
            let body = carried_body(&call, 0, false);
            let region = body.entry_region_ref().id();
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 0),
                Err(KernelInitializationError::UninitializedRead {
                    instruction: InstructionId::new(region, 3),
                    root: ReferenceRoot::RegionInput { region, input_index: 0 },
                }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_first_step_comparisons() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        // At the first step the coordinate is zero. The three columns give the expected results for equal,
        // increasing, and decreasing input pairs, respectively.
        for (direction, equal, less, greater) in [
            (ComparisonDirection::Equal, true, false, false),
            (ComparisonDirection::NotEqual, false, true, true),
            (ComparisonDirection::LessThan, false, true, false),
            (ComparisonDirection::LessThanOrEqual, true, true, false),
            (ComparisonDirection::GreaterThan, false, false, true),
            (ComparisonDirection::GreaterThanOrEqual, true, false, true),
        ] {
            check_first_step_predicate(&call, equal, |builder, coordinate| {
                let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
                builder
                    .add_instruction(CompareOperation::new(direction), vec![], vec![coordinate, zero], None)
                    .unwrap()[0]
            });
            check_first_step_predicate(&call, less, |builder, coordinate| {
                let one = ConstantOperation::new(DimensionValue::constant(1).unwrap());
                let one = builder.add_instruction(one, vec![], vec![], None).unwrap()[0];
                builder
                    .add_instruction(CompareOperation::new(direction), vec![], vec![coordinate, one], None)
                    .unwrap()[0]
            });
            check_first_step_predicate(&call, greater, |builder, coordinate| {
                let one = builder.add_constant(TestValue::Dimension(DimensionValue::constant(1).unwrap()));
                builder
                    .add_instruction(CompareOperation::new(direction), vec![], vec![one, coordinate], None)
                    .unwrap()[0]
            });
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_negated_first_step_comparison() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        for (extent, expected) in [(0, false), (1, true)] {
            check_first_step_predicate(&call, expected, |builder, coordinate| {
                let constant = ConstantOperation::new(DimensionValue::constant(extent).unwrap());
                let constant = builder.add_instruction(constant, vec![], vec![], None).unwrap()[0];
                let equal = CompareOperation::new(ComparisonDirection::Equal);
                let predicate = builder.add_instruction(equal, vec![], vec![constant, coordinate], None).unwrap()[0];
                builder
                    .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![predicate], None)
                    .unwrap()[0]
            });
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_forwards_coordinate_and_constant_into_condition() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        let zero = DimensionValue::constant(0).unwrap();
        let types = [
            call.parameters()[0].body_type(),
            call.coordinate_types().last().unwrap().clone().into(),
            zero.r#type().into_owned().into(),
        ];
        let branch = control_flow_region(&types, |builder, inputs| {
            // Both the zero constant and the coordinate come from the enclosing region.
            let compare = CompareOperation::new(ComparisonDirection::GreaterThanOrEqual);
            let predicate = builder.add_instruction(compare, vec![], vec![inputs[2], inputs[1]], None).unwrap()[0];
            add_reference_condition(builder, predicate, inputs[0], [&write, &skip]);
            vec![]
        });
        let body = accumulation_body(&call, |builder, output, coordinate| {
            let zero = builder.add_instruction(ConstantOperation::new(zero), vec![], vec![], None).unwrap()[0];
            let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
            let branch = builder.import_region(branch.entry_region_ref());
            builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![branch, branch],
                    vec![predicate, output, coordinate, zero],
                    None,
                )
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_forwards_invariant_coordinate_and_constant_into_while() {
        let call = carried_call(&[(1, GridExecution::Sequential)]);
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        let zero = DimensionValue::constant(0).unwrap();
        let types = [
            call.parameters()[0].body_type(),
            call.coordinate_types().last().unwrap().clone().into(),
            zero.r#type().into_owned().into(),
        ];

        // Both regions need the invariant inputs. The condition initializes the output used after the loop,
        // and the body separately initializes scratch storage before reading it.
        let condition = control_flow_region(&types, |builder, inputs| {
            let equal = CompareOperation::new(ComparisonDirection::Equal);
            let predicate = builder.add_instruction(equal, vec![], vec![inputs[1], inputs[2]], None).unwrap()[0];
            add_reference_condition(builder, predicate, inputs[0], [&write, &skip]);
            vec![builder.add_constant(TestValue::Array(Array::scalar(false).unwrap()))]
        });
        let loop_body = control_flow_region(&types, |builder, inputs| {
            let scratch = ScratchOperation::new(call.parameters()[0].referent_type().clone(), 4).unwrap();
            let scratch = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
            let equal = CompareOperation::new(ComparisonDirection::Equal);
            let predicate = builder.add_instruction(equal, vec![], vec![inputs[2], inputs[1]], None).unwrap()[0];
            add_reference_condition(builder, predicate, scratch, [&write, &skip]);
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
            inputs.to_vec()
        });
        let body = accumulation_body(&call, |builder, output, coordinate| {
            let zero = builder.add_instruction(ConstantOperation::new(zero), vec![], vec![], None).unwrap()[0];
            let condition = builder.import_region(condition.entry_region_ref());
            let loop_body = builder.import_region(loop_body.entry_region_ref());
            let operation = WhileOperation::new().with_iteration_bound(Some(2)).unwrap();
            builder
                .add_instruction(operation, vec![condition, loop_body], vec![output, coordinate, zero], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_while_requires_invariant_predicate() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let forwarded = loop_with_carried_predicate(&call, false);
        forwarded.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();

        let mutated = loop_with_carried_predicate(&call, true);
        let region = mutated.entry_region_ref();
        assert_eq!(
            region.validate_kernel_initialization(&call, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region.id(), 3),
                root: ReferenceRoot::RegionInput { region: region.id(), input_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_while_rejects_read_after_step_changes() {
        let call = carried_call(&[(3, GridExecution::Sequential)]);
        let [write, skip] = write_and_skip_regions(&call.parameters()[0]);
        let read = control_flow_region(&[call.parameters()[0].body_type()], |builder, inputs| {
            builder.add_instruction(ReferenceReadOperation::new(), vec![], inputs.to_vec(), None).unwrap();
            vec![]
        });

        // Updating the step to one preserves its symbolic type. The initial zero coordinate therefore cannot
        // rule out the read guarded by `step == 1` on the next iteration.
        let bounds = call.coordinate_types().last().unwrap().bounds();
        let step_type = DimensionType::from(DimensionVariable::new("step", bounds));
        let types = [call.parameters()[0].body_type(), step_type.clone().into()];
        let advance = control_flow_region(&[DimensionType::new("branch_step", bounds).into()], |builder, _| {
            let one = builder.add_constant(TestValue::Array(Array::scalar(1u32).unwrap()));
            let decode = DimensionFromScalarOperation::new(step_type);
            builder.add_instruction(decode, vec![], vec![one], None).unwrap().to_vec()
        });
        let condition = control_flow_region(&types, |builder, inputs| {
            let two = builder.add_constant(TestValue::Dimension(DimensionValue::constant(2).unwrap()));
            let compare = CompareOperation::new(ComparisonDirection::LessThan);
            builder.add_instruction(compare, vec![], vec![inputs[1], two], None).unwrap().to_vec()
        });
        let loop_body = control_flow_region(&types, |builder, inputs| {
            let one = builder.add_constant(TestValue::Dimension(DimensionValue::constant(1).unwrap()));
            let equal = CompareOperation::new(ComparisonDirection::Equal);
            let is_one = builder.add_instruction(equal, vec![], vec![inputs[1], one], None).unwrap()[0];
            add_reference_condition(builder, is_one, inputs[0], [&read, &skip]);
            let advance_true = builder.import_region(advance.entry_region_ref());
            let advance_false = builder.import_region(advance.entry_region_ref());
            let next = builder
                .add_instruction(
                    ConditionOperation::new(),
                    vec![advance_true, advance_false],
                    vec![is_one, inputs[1]],
                    None,
                )
                .unwrap()[0];
            vec![inputs[0], next]
        });
        let body = accumulation_body(&call, |builder, output, coordinate| {
            let condition = builder.import_region(condition.entry_region_ref());
            let loop_body = builder.import_region(loop_body.entry_region_ref());
            let operation = WhileOperation::new().with_iteration_bound(Some(2)).unwrap();
            builder
                .add_instruction(operation, vec![condition, loop_body], vec![output, coordinate], None)
                .unwrap();

            // The usual first-step write comes too late to justify the loop's read.
            let zero = builder.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
            let equal = CompareOperation::new(ComparisonDirection::Equal);
            let is_first = builder.add_instruction(equal, vec![], vec![coordinate, zero], None).unwrap()[0];
            add_reference_condition(builder, is_first, output, [&write, &skip]);
        });
        let region = body.entry_region_ref();
        let loop_body = region.with_id(region.instructions()[0].regions()[1]).unwrap();
        let read = loop_body.instructions()[1].regions()[0];
        assert_eq!(
            region.validate_kernel_initialization(&call, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(read, 0),
                root: ReferenceRoot::RegionInput { region: region.id(), input_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_empty_launch() {
        // When a program runs, the first step must initialize the output before accumulating into it.
        let non_empty = carried_call(&[(1, GridExecution::Parallel), (3, GridExecution::Sequential)]);
        let early = carried_body(&non_empty, 0, false);
        early.entry_region_ref().validate_kernel_initialization(&non_empty, 2).unwrap();
        let late = carried_body(&non_empty, 1, false);
        let region = late.entry_region_ref().id();
        assert_eq!(
            late.entry_region_ref().validate_kernel_initialization(&non_empty, 2),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 3),
                root: ReferenceRoot::RegionInput { region, input_index: 0 },
            }),
        );

        // An empty launch skips the read but still leaves every element of the non-empty output unwritten.
        let empty = carried_call(&[(0, GridExecution::Parallel), (3, GridExecution::Sequential)]);
        let late = carried_body(&empty, 1, false);
        assert_eq!(
            late.entry_region_ref().validate_kernel_initialization(&empty, 0),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_empty_launch_skips_scratch_reads() {
        let freeze_scratch = |call: &KernelCallOperation| {
            build_body::<NoKernelExtension>(call, |builder, _| {
                let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
                let reference = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
                builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![reference], None).unwrap();
            })
        };

        // An empty output isolates the effect of the launch size on the read of uninitialized scratch.
        let active = call(0, 0, 1);
        let body = freeze_scratch(&active);
        let region = body.entry_region_ref().id();
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&active, 64),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(region, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 0), output_index: 0 },
            }),
        );

        let empty = call(0, 0, 0);
        let body = freeze_scratch(&empty);
        body.entry_region_ref().validate_kernel_initialization(&empty, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_collectives() {
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::AxisIndex(AxisIndexOperation::new("x".to_owned()))),
            vec![],
            AXIS_INDEX_OPERATION_NAME,
        );

        let scalar = TestValue::Array(Array::scalar(1i32).unwrap());
        let reduce = ParallelReduceOperation::new(ReductionKind::Sum, "x".to_owned());
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::ParallelReduce(reduce)),
            vec![scalar.clone()],
            PARALLEL_REDUCE_OPERATION_NAME,
        );

        let all_gather = ParallelAllGatherOperation::new(
            "x",
            2,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Invariant,
        );
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::ParallelAllGather(all_gather.clone())),
            vec![scalar.clone()],
            PARALLEL_ALL_GATHER_OPERATION_NAME,
        );
        assert_unsupported_operation(
            ArrayIrOperation::ParallelAllGather(all_gather),
            vec![scalar, TestValue::Dimension(DimensionValue::constant(2).unwrap())],
            PARALLEL_ALL_GATHER_OPERATION_NAME,
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_placement_and_sharding() {
        let scalar = TestValue::Array(Array::scalar(1i32).unwrap());
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::Place(PlaceOperation::new(None, None))),
            vec![scalar.clone()],
            PLACE_OPERATION_NAME,
        );

        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let reshard = ReshardOperation::new(Sharding::replicated(explicit_mesh, 0));
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::Reshard(reshard)),
            vec![scalar.clone()],
            RESHARD_OPERATION_NAME,
        );

        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let constrain = ConstrainShardingOperation::new(Sharding::replicated(auto_mesh, 0));
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::ConstrainSharding(constrain)),
            vec![scalar],
            CONSTRAIN_SHARDING_OPERATION_NAME,
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_composite_transposes() {
        let scalar = TestValue::Array(Array::scalar(1i32).unwrap());
        let scalar_type = ArrayType::scalar(DataType::I32);
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("member"));
        assert_unsupported_operation(
            ArrayIrOperation::Array(ArrayOperation::CompositeTranspose(CompositeTransposeOperation::new(
                member_rules.reference(),
                0,
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
            ))),
            vec![scalar.clone()],
            COMPOSITE_TRANSPOSE_OPERATION_NAME,
        );

        let array_ir_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<TestValue, ArrayIrOperation<Array>>::new("array_ir"));
        assert_unsupported_operation(
            ArrayIrOperation::CompositeTranspose(CompositeTransposeOperation::new(
                array_ir_rules.reference(),
                0,
                vec![scalar_type.clone().into()],
                vec![scalar_type.into()],
            )),
            vec![scalar],
            COMPOSITE_TRANSPOSE_OPERATION_NAME,
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_nested_kernel_calls() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let inner = build_body::<NoKernelExtension>(&call, |_, _| {});
        let outer = build_body::<NoKernelExtension>(&call, |builder, _| {
            let region = builder.import_program(inner);
            builder.add_instruction(KernelOperation::Call(call.clone()), vec![region], vec![], None).unwrap();
        });
        let entry = outer.entry_region_ref();
        assert_eq!(
            entry.validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::UnsupportedOperation {
                operation: KERNEL_CALL_OPERATION_NAME,
                instruction: InstructionId::new(entry.id(), 0),
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_composite_before_visiting_dormant_rule() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let primal = build_body::<TestExtension>(&call, |_, _| {});
        let rule = build_body::<TestExtension>(&call, |builder, _| {
            // Omit the allocation result deliberately. Body validation skips dormant rules, so initialization
            // must reject the enclosing composite before relying on validation of this instruction.
            builder.add_instruction_unchecked(Instruction::new(
                KernelOperation::Extension(TestExtension::Allocate(ArrayType::scalar(DataType::I32))),
                vec![],
                vec![],
                vec![],
            ));
        });
        let composite = CompositeOperation::<TestValue, ArrayIrOperation<Array>>::from_rule_regions(
            CompositeJvpRule::Explicit,
            false,
        );
        assert_eq!(composite.region_role(1), Some(RegionRole::Rule));
        let body = build_body::<TestExtension>(&call, |builder, _| {
            let primal = builder.import_program(primal);
            let rule = builder.import_program(rule);
            builder.add_instruction(composite, vec![primal, rule], vec![], None).unwrap();
        });
        let entry = body.entry_region_ref();
        assert_eq!(
            entry.validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::UnsupportedOperation {
                operation: COMPOSITE_OPERATION_NAME,
                instruction: InstructionId::new(entry.id(), 0),
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_unbounded_loops_in_inactive_regions() {
        assert_inactive_region_error(
            |builder| {
                let mut condition = TestBuilder::<TestExtension>::new();
                let predicate = condition.add_constant(TestValue::Array(Array::scalar(false).unwrap()));
                let condition: TestProgram<TestExtension> =
                    condition.build(vec![predicate], vec![], vec![Placeholder]).unwrap();
                let body: TestProgram<TestExtension> =
                    TestBuilder::<TestExtension>::new().build(vec![], vec![], vec![]).unwrap();
                let condition = builder.import_program(condition);
                let body = builder.import_program(body);
                builder.add_instruction(WhileOperation::new(), vec![condition, body], vec![], None).unwrap();
            },
            |region| KernelInitializationError::UnboundedLoop { instruction: InstructionId::new(region, 0) },
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_scans_in_inactive_regions() {
        assert_inactive_region_error(
            |builder| {
                let mut step = TestBuilder::<TestExtension>::new();
                step.add_input(ArrayType::scalar(DataType::I64).into());
                let carry = step.add_input(ArrayType::scalar(DataType::I32).into());
                let step: TestProgram<TestExtension> =
                    step.build(vec![carry], vec![Placeholder; 2], vec![Placeholder]).unwrap();
                let step = builder.import_program(step);
                let initial = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
                builder.add_instruction(ScanOperation::new(1, 2usize), vec![step], vec![initial], None).unwrap();
            },
            |region| KernelInitializationError::UnsupportedOperation {
                operation: SCAN_OPERATION_NAME,
                instruction: InstructionId::new(region, 0),
            },
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_invalid_extensions_in_inactive_regions() {
        assert_inactive_region_error(
            |builder| {
                let operation = KernelOperation::Extension(TestExtension::MisclassifiedAllocation);
                builder.add_instruction(operation, vec![], vec![], None).unwrap();
            },
            |region| KernelInitializationError::InvalidExtension {
                instruction: InstructionId::new(region, 0),
                message: "synchronous operations cannot allocate or consume references".to_owned(),
            },
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_rejects_overlapping_copies_in_inactive_regions() {
        assert_inactive_region_error(
            |builder| {
                let value = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
                let source =
                    builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
                let token =
                    builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, source], None).unwrap()[0];
                builder.add_instruction(WaitOperation::new(), vec![], vec![token], None).unwrap();
            },
            |region| KernelInitializationError::OverlappingCopy { instruction: InstructionId::new(region, 1) },
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_requires_compatible_wait_in_inactive_regions() {
        let start_copy = |builder: &mut TestBuilder<TestExtension>| {
            let value = builder.add_constant(TestValue::Array(Array::vector(vec![1i32, 2]).unwrap()));
            let source = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            let destination =
                builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![value], None).unwrap()[0];
            builder.add_instruction(AsyncCopyOperation::new(), vec![], vec![source, destination], None).unwrap()[0]
        };

        assert_inactive_region_error(
            |builder| {
                start_copy(builder);
            },
            |region| KernelInitializationError::UnwaitedCopy {
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 2), output_index: 0 },
            },
        );

        assert_inactive_region_error(
            |builder| {
                let token = start_copy(builder);
                let wait = KernelOperation::Extension(TestExtension::Wait { strict: false });
                builder.add_instruction(wait, vec![], vec![token], None).unwrap();
            },
            |region| KernelInitializationError::IncompatibleCompletion {
                instruction: InstructionId::new(region, 3),
                token: ReferenceRoot::Allocation { instruction: InstructionId::new(region, 2), output_index: 0 },
            },
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_untaken_branch_checks_local_scratch() {
        let call = carried_call(&[(1, GridExecution::Sequential)]);

        // The branch never runs, so its update cannot read the incoming output before the first write.
        let body = body_with_untaken_branch(&call, |builder, output, input| {
            let step = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![input], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, step], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();

        // A reference allocated inside the branch still needs its own initializing write.
        let body = body_with_untaken_branch(&call, |builder, output, _| {
            let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [1, 2]), 4).unwrap();
            let local = builder.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
            let step = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![local], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![output, step], None)
                .unwrap();
        });
        let entry = body.entry_region_ref();
        let untaken = entry.instructions()[1].regions()[1];
        assert_eq!(
            entry.validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::UninitializedRead {
                instruction: InstructionId::new(untaken, 1),
                root: ReferenceRoot::Allocation { instruction: InstructionId::new(untaken, 0), output_index: 0 },
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_untaken_branch_shared_intermediate_region() {
        // The untaken branch stores through a mask computed from the caller's input. Reusing a successful
        // initialization check for the same region under a different mask could hide an uninitialized read.
        let call = call(2, 2, 1);
        let mask_type = ArrayType::new_static(DataType::Boolean, [2]);
        let coordinate_type: ArrayIrType = call.coordinate_types()[0].clone().into();

        let mut taken_leaf: TestBuilder = ProgramBuilder::new();
        taken_leaf.add_input(mask_type.clone().into());
        let taken_leaf: TestProgram = taken_leaf.build(vec![], vec![Placeholder], vec![]).unwrap();

        let mut untaken_leaf: TestBuilder = ProgramBuilder::new();
        let nested_mask = untaken_leaf.add_input(mask_type.clone().into());
        let scratch = ScratchOperation::new(ArrayType::new_static(DataType::I32, [2]), 4).unwrap();
        let scratch = untaken_leaf.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
        let tile = untaken_leaf.add_constant(contents(&call));
        untaken_leaf
            .add_instruction(MaskedStoreOperation::new(), vec![], vec![scratch, tile, nested_mask], None)
            .unwrap();
        untaken_leaf.add_instruction(ReferenceReadOperation::new(), vec![], vec![scratch], None).unwrap();
        let untaken_leaf: TestProgram = untaken_leaf.build(vec![], vec![Placeholder], vec![]).unwrap();

        let mut intermediate: TestBuilder = ProgramBuilder::new();
        let intermediate_coordinate = intermediate.add_input(coordinate_type);
        let base_mask = intermediate.add_input(mask_type.into());
        let negated_mask = intermediate
            .add_instruction(ArrayOperation::Not(NotOperation::new()), vec![], vec![base_mask], None)
            .unwrap()[0];
        let zero = intermediate.add_constant(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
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
        let intermediate: TestProgram = intermediate.build(vec![], vec![Placeholder; 2], vec![]).unwrap();

        let shared_calls_body = |first_base: bool, second_base: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let output = inputs[0];
                let coordinate = inputs[1];
                let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
                let shared = builder.import_region(intermediate.entry_region_ref());
                for base in [first_base, second_base] {
                    let mask = builder.add_constant(TestValue::Array(Array::vector(vec![base; 2]).unwrap()));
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

        // Negation turns a false base mask into a full store. A true base mask leaves scratch unwritten.
        let initialized = shared_calls_body(false, false);
        initialized.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        for (first_base, second_base) in [(false, true), (true, false)] {
            let rejected = shared_calls_body(first_base, second_base);
            let entry = rejected.entry_region_ref();
            let shared_region = entry.instructions()[0].regions()[0];
            let untaken_region = entry.with_id(shared_region).unwrap().instructions()[2].regions()[1];
            assert_eq!(
                entry.validate_kernel_initialization(&call, 0),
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
    fn test_region_ref_validate_kernel_initialization_empty_launch_carry_axes() {
        // The leading empty axis leaves the grid with no points. Each output uses every sequential coordinate
        // except its own carry axis, so enumerating the carry cases would require `2^(usize::BITS - 1)` analyses.
        let carried = usize::BITS as usize - 1;
        let mut axes = vec![GridAxis::parallel(0)];
        axes.extend((0..carried).map(|_| GridAxis::sequential(2)));
        let grid = Grid::new(axes).unwrap();
        let carried_axes_call = |first_extent| {
            let parameters = (1..=carried)
                .map(|carry_axis| {
                    let starts = once(MappingExpression::Constant(0))
                        .chain((1..=carried).filter(|&axis| axis != carry_axis).map(MappingExpression::GridCoordinate))
                        .collect();
                    let mut shape = vec![1; carried];
                    shape[0] = if carry_axis == 1 { first_extent } else { 0 };
                    (
                        ArrayType::new_static(DataType::I32, shape.clone()),
                        KernelParameterAccess::WriteOnly,
                        ParameterWindow::ElementStarts {
                            block_shape: shape,
                            boundary: BoundaryPolicy::InBounds,
                            starts,
                        },
                    )
                })
                .collect();
            mapped_call(grid.clone(), parameters, vec![]).unwrap()
        };

        let empty = carried_axes_call(0);
        let empty_body = build_body::<NoKernelExtension>(&empty, |_, _| {});
        empty_body.entry_region_ref().validate_kernel_initialization(&empty, 0).unwrap();

        // Even without a body analysis, the first output needs a covering window when it contains an element.
        let uncovered = carried_axes_call(1);
        let uncovered_body = build_body::<NoKernelExtension>(&uncovered, |_, _| {});
        assert_eq!(
            uncovered_body.entry_region_ref().validate_kernel_initialization(&uncovered, 0),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_enumeration_limit() {
        // The addition prevents the tiling proof, so even a single write-only window requires enumeration.
        let non_empty = mapped_call(
            Grid::new(vec![GridAxis::parallel(1)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![1]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Constant(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        assert_eq!(non_empty.parameters()[0].mapping().tiling_axes(), None);
        let non_empty_body = write_body(&non_empty);
        assert_eq!(
            non_empty_body.entry_region_ref().validate_kernel_initialization(&non_empty, 0),
            Err(KernelInitializationError::QualificationLimit { programs: 1, maximum: 0 }),
        );
        non_empty_body.entry_region_ref().validate_kernel_initialization(&non_empty, 1).unwrap();

        let empty = call(0, 0, 0);
        assert_eq!(empty.parameters()[0].mapping().tiling_axes(), None);
        let empty_body = build_body::<NoKernelExtension>(&empty, |_, _| {});
        empty_body.entry_region_ref().validate_kernel_initialization(&empty, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_separable_tiling_does_not_enumerate() {
        let call = call(1_000_000, 1, 1_000_000);
        let body = write_body(&call);
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_separable_tiling_checks_maximal_bounds() {
        let call = call(3, 2, 2);
        let body = write_body(&call);
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Mapping(BlockMappingError::OutOfBounds {
                axis: 0,
                start: 2,
                limit: 4,
                extent: 3,
            })),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_separable_and_repeated_axes() {
        let writes = |grid, column_axis| {
            let call = mapped_call(
                grid,
                vec![(
                    ArrayType::new_static(DataType::I32, vec![2, 2]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1, 1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![
                            MappingExpression::GridCoordinate(0),
                            MappingExpression::GridCoordinate(column_axis),
                        ],
                    },
                )],
                vec![],
            )
            .unwrap();
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value = builder.add_constant(TestValue::Array(Array::matrix(1, 1, vec![0i32]).unwrap()));
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                    .unwrap();
            });
            (call, body)
        };

        // Independent coordinates cover the whole matrix without enumeration.
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap();
        let (separable_call, separable) = writes(grid, 1);
        separable.entry_region_ref().validate_kernel_initialization(&separable_call, 0).unwrap();

        // Reusing the row coordinate for the column writes only the diagonal. Enumeration exposes the missing cells.
        let (diagonal_call, diagonal) = writes(Grid::new(vec![GridAxis::parallel(2)]).unwrap(), 0);
        assert_eq!(
            diagonal.entry_region_ref().validate_kernel_initialization(&diagonal_call, 0),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 0 }),
        );
        assert_eq!(
            diagonal.entry_region_ref().validate_kernel_initialization(&diagonal_call, 2),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_affine_windows_incomparable_coordinates() {
        // The constant start selects the same element at (0, 1) and (1, 0). Neither point precedes the other.
        let call = mapped_call(
            Grid::new(vec![GridAxis::sequential(2), GridAxis::sequential(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(1)],
                },
            )],
            vec![],
        )
        .unwrap();
        let body = write_body(&call);
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 3),
            Err(KernelInitializationError::QualificationLimit { programs: 4, maximum: 3 }),
        );
        assert_eq!(
            body.entry_region_ref().validate_kernel_initialization(&call, 4),
            Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_affine_windows_clipped_at_boundary() {
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![2]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::Masked,
                    starts: vec![MappingExpression::Constant(1) + MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();

        // The logical windows overlap, but clipping leaves `[1, 2)` and an empty window. A store needs enumeration
        // to prove that the parallel writes are disjoint.
        let store = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
            let value = builder.add_constant(contents(&call));
            builder
                .add_instruction(MaskedStoreOperation::new(), vec![], vec![inputs[0], value, mask], None)
                .unwrap();
        });
        assert_eq!(
            store.entry_region_ref().validate_kernel_initialization(&call, 1),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );
        store.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();

        // A read-write parameter used only for loads qualifies without enumeration. The load still needs a mask.
        let masked = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let mask = builder.add_instruction(WindowMaskOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
            let other = builder.add_constant(contents(&call));
            builder
                .add_instruction(MaskedLoadOperation::new(), vec![], vec![inputs[0], mask, other], None)
                .unwrap();
        });
        masked.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let unmasked = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap();
        });
        assert_eq!(
            unmasked.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_affine_windows_separated_writes() {
        // Neighboring parallel points may read overlapping halos. Their writes are separated by a stride of four,
        // and the sequential axis orders writes to the same window.
        let programs = 100_000;
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs), GridAxis::sequential(2)]).unwrap(),
            vec![
                (
                    ArrayType::new_static(DataType::I32, vec![programs * 2 + 4]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![4],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![programs * 4 + 4]),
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
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap();
            let update = builder.add_constant(TestValue::Array(Array::vector(vec![0i32, 0]).unwrap()));
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], update], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_enumerated_read_write_columns() {
        // Visiting columns in reverse order requires enumeration. Each column selects a separate interval per row.
        let columns = |column_count, width| {
            let call = mapped_call(
                Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, vec![3, column_count]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![3, width],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![
                            MappingExpression::Constant(0),
                            MappingExpression::Constant(1) - MappingExpression::GridCoordinate(0),
                        ],
                    },
                )],
                vec![],
            )
            .unwrap();
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value =
                    builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
                builder
                    .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], value], None)
                    .unwrap();
            });
            (call, body)
        };

        let (reversed, writes) = columns(2, 1);
        assert_eq!(
            writes.entry_region_ref().validate_kernel_initialization(&reversed, 1),
            Err(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 }),
        );
        writes.entry_region_ref().validate_kernel_initialization(&reversed, 2).unwrap();

        // A read-write array can retain a third column from its input, but parallel writes must remain disjoint.
        let (partial, writes) = columns(3, 1);
        writes.entry_region_ref().validate_kernel_initialization(&partial, 2).unwrap();
        let (overlapping, writes) = columns(3, 2);
        assert_eq!(
            writes.entry_region_ref().validate_kernel_initialization(&overlapping, 2),
            Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_requires_global_output_coverage() {
        let partial = call(8, 2, 3);
        let partial_body = write_body(&partial);
        assert_eq!(
            partial_body.entry_region_ref().validate_kernel_initialization(&partial, 64),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );

        // A launch with no points covers only an empty output.
        let uncovered = call(8, 2, 0);
        let uncovered_body = write_body(&uncovered);
        assert_eq!(
            uncovered_body.entry_region_ref().validate_kernel_initialization(&uncovered, 64),
            Err(KernelInitializationError::IncompleteOutput { parameter: 0 }),
        );
        let empty = call(0, 1, 0);
        assert_eq!(empty.parameters()[0].mapping().tiling_axes(), Some(vec![Some(0)]));
        let empty_body = build_body::<NoKernelExtension>(&empty, |_, _| {});
        empty_body.entry_region_ref().validate_kernel_initialization(&empty, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_masked_policy_and_overlapping_windows() {
        let masked = masked_call(4, 2, 2, KernelParameterAccess::WriteOnly);
        let masked_body = write_body(&masked);
        masked_body.entry_region_ref().validate_kernel_initialization(&masked, 64).unwrap();

        // Both parallel points write the first two elements. The race takes precedence over missing coverage.
        let overlapping = mapped_call(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let overlapping_body = write_body(&overlapping);
        assert_eq!(
            overlapping_body.entry_region_ref().validate_kernel_initialization(&overlapping, 64),
            Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_ordered_repeated_writes() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Sequential], separable);
            let writes = repeated_body(&call, &[ReferenceAccessMode::Write, ReferenceAccessMode::Write]);
            writes.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
            let accumulation = repeated_body(&call, &[ReferenceAccessMode::Accumulate]);
            accumulation.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
            let parallel = repeated_call(&[GridExecution::Parallel], separable);
            let writes = repeated_body(&parallel, &[ReferenceAccessMode::Write]);
            assert_eq!(
                writes.entry_region_ref().validate_kernel_initialization(&parallel, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_parallel_atomic_accumulation() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Parallel], separable);
            let atomic = repeated_body(&call, &[ReferenceAccessMode::AtomicAccumulate]);
            atomic.entry_region_ref().validate_kernel_initialization(&call, 2).unwrap();
            let mixed = repeated_body(&call, &[ReferenceAccessMode::Read, ReferenceAccessMode::AtomicAccumulate]);
            assert_eq!(
                mixed.entry_region_ref().validate_kernel_initialization(&call, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
            let non_atomic = repeated_body(&call, &[ReferenceAccessMode::Accumulate]);
            assert_eq!(
                non_atomic.entry_region_ref().validate_kernel_initialization(&call, 2),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_parallel_disjoint_accumulation() {
        // Every parallel grid point accumulates into its own window of size 1.
        let original = call(2, 1, 2);
        let parameter = original.parameters()[0].clone().with_access(KernelParameterAccess::ReadWrite);
        let call = KernelCallOperation::new(original.grid().clone(), vec![parameter]).unwrap();
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let update = builder.add_constant(contents(&call));
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![inputs[0], update], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 64).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_incomparable_sequential_coordinates() {
        for separable in [true, false] {
            let call = repeated_call(&[GridExecution::Sequential, GridExecution::Sequential], separable);
            let body = repeated_body(&call, &[ReferenceAccessMode::Write]);
            assert_eq!(
                body.entry_region_ref().validate_kernel_initialization(&call, 4),
                Err(KernelInitializationError::OverlappingWindows { parameter: 0 }),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_edge_windows_require_masked_reads() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let element = |index| {
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(index) }]
        };
        let read = |transforms| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let read = ReferenceReadOperation::new().with_transforms(transforms);
                builder.add_instruction(read, vec![], vec![inputs[0]], None).unwrap();
            })
        };

        // Only the first element of the edge window is valid at every grid point.
        let whole_read = read(vec![]);
        assert_eq!(
            whole_read.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        let valid_read = read(element(0));
        valid_read.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let padding_read = read(element(1));
        assert_eq!(
            padding_read.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );

        // A swap whose old value is unused lowers to a store, which never reads the padded window.
        let swap = |transforms: Vec<ArrayReferenceTransform>, use_old: bool| {
            build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let value = builder.add_constant(if transforms.is_empty() {
                    contents(&call)
                } else {
                    TestValue::Array(Array::scalar(0i32).unwrap())
                });
                let swap = ReferenceSwapOperation::new().with_transforms(transforms.clone());
                let old = builder.add_instruction(swap, vec![], vec![inputs[0], value], None).unwrap()[0];
                if use_old {
                    let write = ReferenceWriteOperation::new().with_transforms(transforms);
                    builder.add_instruction(write, vec![], vec![inputs[0], old], None).unwrap();
                }
            })
        };
        let dead_swap = swap(vec![], false);
        dead_swap.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
        let live_swap = swap(vec![], true);
        assert_eq!(
            live_swap.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_SWAP_OPERATION_NAME,
            })),
        );
        let valid_swap = swap(element(0), true);
        valid_swap.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_edge_windows_reject_dynamic_reads() {
        // An unmasked dynamic read may select any element of its tile. Extent 3 leaves padding in the last tile,
        // while extent 4 fills both tiles.
        let dynamic_read = |extent: usize| {
            let call = masked_call(extent, 2, 2, KernelParameterAccess::ReadWrite);
            let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
                let reference = inputs[0];
                let index = builder.add_constant(TestValue::Array(Array::scalar(0i64).unwrap()));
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
            padded.entry_region_ref().validate_kernel_initialization(&padded_call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
        let (exact_call, exact) = dynamic_read(4);
        exact.entry_region_ref().validate_kernel_initialization(&exact_call, 0).unwrap();
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_write_only_edge_windows_require_masked_reads() {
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
            body.entry_region_ref().validate_kernel_initialization(&call, 0),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: REFERENCE_READ_OPERATION_NAME,
            })),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_initialization_edge_windows_admit_masked_fallback() {
        let call = masked_call(3, 2, 2, KernelParameterAccess::ReadWrite);
        let body = build_body::<NoKernelExtension>(&call, |builder, inputs| {
            let reference = inputs[0];
            let mask = builder.add_constant(TestValue::Array(Array::vector(vec![true, true]).unwrap()));
            let other = builder.add_constant(contents(&call));
            builder
                .add_instruction(MaskedLoadOperation::new(), vec![], vec![reference, mask, other], None)
                .unwrap();
        });
        body.entry_region_ref().validate_kernel_initialization(&call, 0).unwrap();
    }

    #[test]
    fn test_kernel_call_operation_may_exceed_qualification_limit() {
        // A separable tiling can qualify without enumerating even a large launch.
        assert!(!call(1_000_000, 1, 1_000_000).may_exceed_qualification_limit(0));

        let non_separable_write_window = ParameterWindow::ElementStarts {
            block_shape: vec![2],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![
                MappingExpression::GridCoordinate(0) * MappingExpression::Constant(2) + MappingExpression::Constant(0),
            ],
        };

        // Non-separable `WriteOnly` mappings always require enumeration above `maximum_programs`.
        let non_separable_write_only = mapped_call(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![],
        )
        .unwrap();
        assert!(non_separable_write_only.may_exceed_qualification_limit(0));
        assert!(non_separable_write_only.may_exceed_qualification_limit(1));
        assert!(!non_separable_write_only.may_exceed_qualification_limit(2));

        // The same windows defer qualification until the launch is fully specialized.
        let tiles = DimensionVariable::new("tiles", DimensionBounds::non_negative(Some(8)).unwrap());
        let dynamic_call = mapped_call(
            Grid::new(vec![GridAxis::parallel(tiles)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![16]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![],
        )
        .unwrap();
        assert!(!dynamic_call.may_exceed_qualification_limit(0));

        let prefetched_call = mapped_call(
            Grid::new(vec![GridAxis::parallel(4)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![8]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window.clone(),
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        assert!(!prefetched_call.may_exceed_qualification_limit(0));

        // Empty static grids run no programs and analyze no carry cases.
        let empty_call = mapped_call(
            Grid::new(vec![GridAxis::parallel(0), GridAxis::sequential(4), GridAxis::sequential(4)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![2]),
                KernelParameterAccess::WriteOnly,
                non_separable_write_window,
            )],
            vec![],
        )
        .unwrap();
        assert!(!empty_call.may_exceed_qualification_limit(0));
    }

    #[test]
    fn test_kernel_call_operation_may_exceed_qualification_limit_affine_windows() {
        // Affine `ReadOnly` windows and separated affine `ReadWrite` windows qualify at `maximum_programs = 0`.
        let separated_affine = mapped_call(
            Grid::new(vec![GridAxis::parallel(100), GridAxis::sequential(2)]).unwrap(),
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
        assert!(!separated_affine.may_exceed_qualification_limit(0));

        // Unordered non-empty affine `ReadWrite` windows require enumeration above `maximum_programs`, whereas empty
        // windows do not.
        let unordered_affine_read_write = mapped_call(
            Grid::new(vec![GridAxis::parallel(4)]).unwrap(),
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
        assert!(unordered_affine_read_write.may_exceed_qualification_limit(3));
        assert!(!unordered_affine_read_write.may_exceed_qualification_limit(4));

        let empty_affine_read_write = mapped_call(
            Grid::new(vec![GridAxis::parallel(4)]).unwrap(),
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
        assert!(!empty_affine_read_write.may_exceed_qualification_limit(0));
    }

    #[test]
    fn test_kernel_call_operation_may_exceed_qualification_limit_carry_axes() {
        let single_carry = carried_call(&[(10, GridExecution::Sequential)]);
        assert!(single_carry.may_exceed_qualification_limit(0));
        assert!(single_carry.may_exceed_qualification_limit(1));
        assert!(!single_carry.may_exceed_qualification_limit(2));

        let two_carries = mapped_call(
            Grid::new(vec![GridAxis::sequential(2); 2]).unwrap(),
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
        assert!(two_carries.may_exceed_qualification_limit(3));
        assert!(!two_carries.may_exceed_qualification_limit(4));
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
        let array_ir_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<TestValue, ArrayIrOperation<Array>>::new("array_ir"));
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
        let empty_program =
            MappingBuilder::new().build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![], vec![]).unwrap();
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
    fn test_slice_axes_overlap() {
        let whole = [ArraySliceAxis::new(0, 3, 1)];
        let prefix = [ArraySliceAxis::new(0, 2, 1)];
        let suffix = [ArraySliceAxis::new(2, 1, 1)];
        assert!(slice_axes_overlap(&[], &[]));
        assert!(slice_axes_overlap(&whole, &suffix));
        assert!(!slice_axes_overlap(&prefix, &suffix));

        // An empty slice in the interior of another reservation shares no elements with it.
        let empty = [ArraySliceAxis::new(1, 0, 1)];
        assert!(!slice_axes_overlap(&whole, &empty));
        assert!(!slice_axes_overlap(&empty, &whole));
    }

    #[test]
    fn test_is_passthrough_atom() {
        // Each condition attaches one shared branch twice. Every path forwards the second input, and a proof for
        // that input must not leak into the query about the first input of the same type.
        let types = [ArrayType::scalar(DataType::I32).into(), ArrayType::scalar(DataType::I32).into()];
        let mut program = control_flow_region(&types, |_, inputs| vec![inputs[1]]);
        for _ in 0..12 {
            program = control_flow_region(&types, |builder, inputs| {
                let branch = builder.import_region(program.entry_region_ref());
                let predicate = builder.add_constant(TestValue::Array(Array::scalar(true).unwrap()));
                let inputs = vec![predicate, inputs[0], inputs[1]];
                builder
                    .add_instruction(ConditionOperation::new(), vec![branch, branch], inputs, None)
                    .unwrap()
                    .to_vec()
            });
        }
        let region = program.entry_region_ref();
        let output = region.output_ids()[0];
        let mut passthrough = BTreeMap::new();
        assert!(is_passthrough_atom(region, output, region.input_ids()[1], &mut passthrough));
        assert!(!is_passthrough_atom(region, output, region.input_ids()[0], &mut passthrough));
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

        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
        assert_eq!(
            logical_element_ranges(&contiguous, &[ArraySliceAxis::new(3, 0, 1), ArraySliceAxis::new(1, 2, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![],
        );
        assert!(matches!(
            logical_element_ranges(&contiguous, &[ArraySliceAxis::new(4, 0, 1), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "empty array selection starts at 4 on axis 0, past dimension size 3",
        ));
        assert!(matches!(
            logical_element_ranges(&contiguous, &[ArraySliceAxis::new(0, 1, 0), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection stride must be positive on axis 0",
        ));
    }

    #[test]
    fn test_logical_element_ranges_layouts() {
        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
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
        for addressing in [&contiguous, &strided, &tiled] {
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
    }

    #[test]
    fn test_logical_element_ranges_strided_selections() {
        // Logical offsets must match the default layout even when physical storage has gaps, reverses axes,
        // or tiles columns. Include empty selections and strides that skip across rows.
        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2])).unwrap();
        let strided = ArrayAddressing::new(
            ArrayType::new_static(DataType::I8, [2, 3, 2])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-32, -8, -2]))),
        )
        .unwrap();
        let tiled = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2]).with_layout(Layout::Tiled(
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
                    let expected = contiguous.ranges(&axes).unwrap().map(|range| range.elements()).collect::<Vec<_>>();
                    for addressing in [&contiguous, &strided, &tiled] {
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
        let left = BTreeMap::from([(root, vec![0..4, 6..10, 12..14])]);
        let right = BTreeMap::from([(root, vec![2..8, 9..12, 14..16])]);
        let expected = BTreeMap::from([(root, vec![2..4, 6..8, 9..10])]);
        assert_eq!(intersect_states(left.clone(), &right), expected);
        assert_eq!(intersect_states(right, &left), expected);
        assert_eq!(intersect_states(left, &BTreeMap::new()), BTreeMap::from([(root, vec![])]));
    }

    #[test]
    fn test_carry_case_count() {
        assert_eq!(carry_case_count(0), 1);
        assert_eq!(carry_case_count(3), 8);
        assert_eq!(carry_case_count(usize::BITS as usize), usize::MAX);
        assert_eq!(carry_case_count(usize::MAX), usize::MAX);
    }
}
