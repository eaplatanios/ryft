//! Validation of the reference accesses of kernel bodies, independent of any backend.
//!
//! A kernel declares how its body may access each array parameter.
//! [`RegionRefKernelValidationExtension::validate_kernel_body`] checks those declarations before the body is retained,
//! interpreted, or lowered. It returns a [`KernelReferenceSummary`] so that initialization analysis, the host
//! interpreter, and lowering can share access facts and swap classifications. Ordinary programs outside kernels do not
//! need these checks.
//!
//! # Preserved Reference Boundaries
//!
//! Array parameters enter the body as references. The body reads and updates them through ordinary reference operations
//! and transforms, and the kernel publishes the updated arrays at its outer boundary. Validation reuses the
//! [`ArrayReferenceAnalysis`] from the region's transform cache through [`RegionRef::reference_view_analysis`]. A
//! [`KernelBoundaryContract`] holds one entry per body input. Each reference input has a [`KernelParameterAccess`]
//! declaration. All other inputs (e.g., grid coordinates and scalar prefetch values) have a [`None`] entry.
//!
//!   - A read-only input contains its entering value and publishes nothing, so the body may only read it.
//!   - A write-only input starts uninitialized and publishes its final value. The body may read elements after it has
//!     written them. Initialization analysis verifies that each such read follows a definite write.
//!   - A read-write input contains its entering value and publishes its final value. If it receives an additive
//!     [tile reduction](crate::TileStoreOperation::with_reduce_sum), every access to it must be such a reduction.
//!     This permits the compiler to defer updates until the kernel completes.
//!
//! [`KernelOperation`] recognizes [`ReferenceSwapOperation`](ryft_core::ReferenceSwapOperation) and
//! [`MaskedSwapOperation`](crate::MaskedSwapOperation) as swaps. Each swap returns the previous value of the selected
//! view as its only output. Both operations declare a single read-write access at input `0`. Validation checks the
//! instruction's output count and type because sealing a region does not repeat operation type inference. If the region
//! neither uses nor returns the previous value, the swap can omit the read and lower to a
//! [`store`](KernelSwapLowering::Store). Otherwise, it must read the previous value and lower to an
//! [`exchange`](KernelSwapLowering::Exchange). [`KernelReferenceSummary::swap_lowering`] records this decision for each
//! swap, including swaps of local references. An extension keeps its declared accesses even when it returns an
//! unused value.
//!
//! A kernel body can neither capture references from outside its inputs nor return a reference. The generic reference
//! analysis also prevents consumption of entering references. A nested call can bind captures explicitly through its
//! own inputs. Validation attributes accesses in a shared computation to every kernel input that can supply the
//! accessed reference. It classifies each swap in the region that contains it.
//!
//! Dormant [`RegionRole::Rule`] and [`RegionRole::DeferredRule`] regions contribute no accesses or swap lowerings. The
//! array view analysis still checks the layout of each reference access in those regions and records its path.
//!
//! # Local Storage and Initialization
//!
//! References allocated inside the body belong to no kernel input. The generic analysis checks their lifetimes and
//! prevents allocations from escaping nested regions. At the kernel boundary this module rejects all reference outputs,
//! including local allocations.
//!
//! [`ScratchOperation`](crate::ScratchOperation) allocates logically uninitialized storage. A valid access declaration
//! alone cannot establish that a read sees initialized data. The [initialization analysis](crate::initialization)
//! checks reads of scratch storage and write-only outputs, complete initialization of outputs, and the coverage and
//! overlap of grid windows.
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::new`](crate::KernelDefinition::new) validates every kernel body before retaining it. The
//!     call operation derives the contract from its parameters through
//!     [`KernelCallOperation::boundary_contract`](crate::KernelCallOperation::boundary_contract) and validates the
//!     attached body through its internal `validate_body` function. The definition keeps the resulting
//!     [`KernelReferenceSummary`].
//!   - [`RegionRefKernelValidationExtension::validate_kernel_body`] validates a body region against an explicit
//!     [`KernelBoundaryContract`] and returns its [`KernelReferenceSummary`], whose [`KernelParameterSummary`] entries
//!     report the access modes observed on each reference input.
//!   - The [initialization check](crate::RegionRefKernelInitializationExtension::validate_kernel_initialization) also
//!     verifies completion protocols, output coverage and race freedom for a concrete
//!     [`KernelCallOperation`](crate::KernelCallOperation).

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::{
    ArrayIrType, ArrayReferenceAnalysis, ArrayReferenceTransformPath, AtomId, InstructionId, Operation,
    ReferenceAccessMode, ReferenceAnalysis, ReferenceAnalysisError, ReferenceMemberType, ReferenceRoot,
    ReferenceViewAnalysisError, RegionRef, RegionRole, Typed, Value, ValueId,
};

use crate::operations::{KernelExtension, KernelOperation};

/// Failure to validate a kernel body against its [`KernelBoundaryContract`]. [`Self::Analysis`] wraps errors from
/// reference analysis, view validation, and kernel checks on reference uses and swap outputs. Boxing
/// [`ReferenceViewAnalysisError`] keeps this error and the errors that embed it compact.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelValidationError {
    #[error(transparent)]
    Analysis(#[from] Box<ReferenceViewAnalysisError>),

    #[error("kernel boundary contract declares {actual} parameters but the kernel body has {expected} inputs")]
    ParameterCountMismatch { expected: usize, actual: usize },

    #[error("kernel body input {input_index} is a reference but the boundary contract declares no access for it")]
    UndeclaredReferenceParameter { input_index: usize },

    #[error("kernel boundary contract declares {access} access for input {input_index}, which is not a reference")]
    NonReferenceParameter { input_index: usize, access: KernelParameterAccess },

    #[error("kernel body output {output_index} cannot be a reference")]
    ReferenceOutput { output_index: usize },

    #[error("tile reduction destination {root} must be a read-write kernel parameter accessed only by tile reductions")]
    InvalidReduction { root: ReferenceRoot },

    #[error(
        "operation `{operation}` at {instruction} performs a `{mode}` access on kernel input {input_index}, which the \
         boundary contract declares {access}"
    )]
    DisallowedAccess {
        input_index: usize,
        access: KernelParameterAccess,
        mode: ReferenceAccessMode,
        operation: &'static str,
        instruction: InstructionId,
    },
}

impl From<ReferenceViewAnalysisError> for KernelValidationError {
    #[inline]
    fn from(error: ReferenceViewAnalysisError) -> Self {
        Self::Analysis(Box::new(error))
    }
}

/// Access that a kernel declares for one reference input of its body.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KernelParameterAccess {
    /// The input contains its entering value and publishes nothing, so the body may only read it.
    ReadOnly,

    /// The input starts uninitialized and publishes its final value. The
    /// [initialization analysis](crate::initialization) checks that each read follows a definite write of the
    /// elements it reads. Tile reductions require [`Self::ReadWrite`].
    WriteOnly,

    /// The input contains its entering value and publishes its final value. If it receives a tile reduction,
    /// every access to it must be a tile reduction.
    ReadWrite,
}

impl Display for KernelParameterAccess {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReadOnly => formatter.write_str("read-only"),
            Self::WriteOnly => formatter.write_str("write-only"),
            Self::ReadWrite => formatter.write_str("read-write"),
        }
    }
}

/// Declared accesses of one kernel body, with [`Some`] for each reference input and [`None`] for each ordinary array or
/// scalar input. [`RegionRefKernelValidationExtension::validate_kernel_body`] checks the declaration against the body.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelBoundaryContract {
    /// Declared access per body input.
    parameters: Vec<Option<KernelParameterAccess>>,
}

impl KernelBoundaryContract {
    /// Creates a new [`KernelBoundaryContract`] from the declared access of each body input, in input order.
    /// [`RegionRefKernelValidationExtension::validate_kernel_body`] checks the declaration against a body.
    #[inline]
    pub fn new(parameters: Vec<Option<KernelParameterAccess>>) -> Self {
        Self { parameters }
    }

    /// Returns the number of body inputs declared in this [`KernelBoundaryContract`].
    #[inline]
    pub fn len(&self) -> usize {
        self.parameters.len()
    }

    /// Returns whether this [`KernelBoundaryContract`] declares no body inputs.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    /// Returns the declared access of the body input at `index`, or [`None`] when `index` is out of range. A
    /// `Some(None)` entry for an index within bounds denotes an ordinary non-reference input.
    #[inline]
    pub fn parameter(&self, index: usize) -> Option<Option<KernelParameterAccess>> {
        self.parameters.get(index).copied()
    }

    /// Returns the declared access per body input, in input order.
    #[inline]
    pub fn parameters(&self) -> &[Option<KernelParameterAccess>] {
        self.parameters.as_slice()
    }
}

/// Lowering of a [`ReferenceSwapOperation`](ryft_core::ReferenceSwapOperation) or
/// [`MaskedSwapOperation`](crate::MaskedSwapOperation) according to whether the kernel uses the previous value.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelSwapLowering {
    /// The old value result is provably dead, so the swap is a plain store that never reads the reference.
    Store,

    /// The old value result is live, so the swap reads the reference before replacing it.
    Exchange,
}

/// Validated facts about one reference kernel input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelParameterSummary {
    /// [`ReferenceRoot`] of the input in the body region.
    root: ReferenceRoot,

    /// Declared [`KernelParameterAccess`] of the input.
    access: KernelParameterAccess,

    /// Declared [`ReferenceAccessMode`]s observed on the input, directly or inside nested regions, recorded before
    /// swaps with dead old value results are lowered to stores by [`KernelReferenceSummary::swap_lowering`].
    modes: BTreeSet<ReferenceAccessMode>,
}

impl KernelParameterSummary {
    /// Returns the [`ReferenceRoot`] of the input in the body region.
    #[inline]
    pub fn root(&self) -> ReferenceRoot {
        self.root
    }

    /// Returns the declared [`KernelParameterAccess`] of the input.
    #[inline]
    pub fn access(&self) -> KernelParameterAccess {
        self.access
    }

    /// Returns every declared [`ReferenceAccessMode`] observed on the input, directly or inside nested regions, in
    /// [`ReferenceAccessMode`] declaration order. Swaps record [`ReferenceAccessMode::ReadWrite`] even when
    /// [`KernelReferenceSummary::swap_lowering`] classifies their dead old value results as
    /// [`KernelSwapLowering::Store`].
    #[inline]
    pub fn modes(&self) -> &BTreeSet<ReferenceAccessMode> {
        &self.modes
    }

    /// Returns whether any observed access writes, swaps, or accumulates into the input.
    #[inline]
    pub fn is_mutated(&self) -> bool {
        self.modes.iter().any(|mode| {
            matches!(
                mode,
                ReferenceAccessMode::Write
                    | ReferenceAccessMode::ReadWrite
                    | ReferenceAccessMode::Accumulate
                    | ReferenceAccessMode::AtomicAccumulate,
            )
        })
    }

    /// Returns whether the input is mutated and every observed access to it is a
    /// [`ReferenceAccessMode::AtomicAccumulate`]. Qualification waives the disjointness of parallel windows for such an
    /// input, and in exchange the input admits no other access (e.g., a plain read).
    #[inline]
    pub fn is_atomic_only(&self) -> bool {
        self.modes.len() == 1 && self.modes.contains(&ReferenceAccessMode::AtomicAccumulate)
    }
}

/// Reference facts returned by [`RegionRefKernelValidationExtension::validate_kernel_body`] and
/// [`validate_kernel_initialization`](crate::RegionRefKernelInitializationExtension::validate_kernel_initialization).
/// Holds the array view overlay of the body, the summary of each input, and the lowering of each swap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelReferenceSummary {
    /// [`ArrayReferenceAnalysis`] of the body, shared with the region's transform cache.
    analysis: Arc<ArrayReferenceAnalysis>,

    /// [`KernelParameterSummary`] per body input, with [`None`] for non-reference inputs.
    parameters: Vec<Option<KernelParameterSummary>>,

    /// [`KernelSwapLowering`] of every swap in the body, keyed by [`InstructionId`].
    swap_lowerings: BTreeMap<InstructionId, KernelSwapLowering>,
}

impl KernelReferenceSummary {
    /// Returns the [`ArrayReferenceAnalysis`] of the body.
    #[inline]
    pub fn analysis(&self) -> &ArrayReferenceAnalysis {
        &self.analysis
    }

    /// Returns the [`KernelParameterSummary`] of the input at `input_index`, or [`None`] when that input is not a
    /// reference or is out of range.
    #[inline]
    pub fn parameter(&self, input_index: usize) -> Option<&KernelParameterSummary> {
        self.parameters.get(input_index).and_then(Option::as_ref)
    }

    /// Returns the [`KernelParameterSummary`] per body input, with [`None`] for non-reference inputs.
    #[inline]
    pub fn parameters(&self) -> &[Option<KernelParameterSummary>] {
        self.parameters.as_slice()
    }

    /// Returns the [`ArrayReferenceTransformPath`] selected by the reference access at `input_index` of `instruction`,
    /// or [`None`] when that input is not a reference access or the instruction is outside the body closure. Empty
    /// paths select complete roots. [`ArrayReferenceAnalysis::path`] also records the paths of structurally attached
    /// rule regions, even when those regions contribute no accesses to the kernel.
    #[inline]
    pub fn path(&self, instruction: InstructionId, input_index: usize) -> Option<&ArrayReferenceTransformPath> {
        self.analysis.path(instruction, input_index)
    }

    /// Returns the [`KernelSwapLowering`] of the swap at `instruction`. Returns [`None`] for other operations,
    /// instructions outside the body, and swaps that appear only in dormant rule regions.
    #[inline]
    pub fn swap_lowering(&self, instruction: InstructionId) -> Option<KernelSwapLowering> {
        self.swap_lowerings.get(&instruction).copied()
    }
}

/// Checks reference accesses in a kernel body against a [`KernelBoundaryContract`]. The [`RegionRef`] must contain
/// [`KernelOperation`]s, including any operations supplied by the selected [`KernelExtension`]. For ordinary programs,
/// use [`RegionRef::reference_view_analysis`] to check reference lifetimes and access paths.
pub trait RegionRefKernelValidationExtension {
    /// Validates this region as a kernel body against the given [`KernelBoundaryContract`] and returns its
    /// [`KernelReferenceSummary`].
    ///
    /// The region's cached [`ArrayReferenceAnalysis`] first checks roots, lifetimes, and access paths with no captures
    /// at the kernel boundary. Validation then checks swap outputs and uses of consumed references in the active
    /// computation regions, visiting shared regions once. It classifies swaps using the instructions and outputs of
    /// their own region. Dormant rule regions contribute no uses.
    ///
    /// Next, the contract must declare an access for every reference input and only those inputs. The body may return
    /// ordinary values but no references. Reads are the only accesses permitted on read-only inputs. A tile reduction
    /// requires a read-write parameter used exclusively for tile reductions. The
    /// [initialization check](crate::RegionRefKernelInitializationExtension::validate_kernel_initialization)
    /// verifies that each read of a write-only input follows a definite write of the elements it reads.
    ///
    /// # Errors
    ///
    /// Returns the first [`KernelValidationError`] in the validation order above, reporting instruction diagnostics in
    /// program order within each region. When a shared access violates multiple read-only declarations, the diagnostic
    /// names the lowest affected input index.
    fn validate_kernel_body(
        self,
        contract: &KernelBoundaryContract,
    ) -> Result<KernelReferenceSummary, KernelValidationError>;
}

impl<V: Value<Type = ArrayIrType>, Extension: KernelExtension> RegionRefKernelValidationExtension
    for RegionRef<'_, V, KernelOperation<Extension>>
{
    fn validate_kernel_body(
        self,
        contract: &KernelBoundaryContract,
    ) -> Result<KernelReferenceSummary, KernelValidationError> {
        let analysis = self.reference_view_analysis(0)?;
        let swap_lowerings = validate_reference_uses(self, &analysis)?;
        let generic = analysis.analysis();
        let entry = self.id();
        let inputs = self.input_ids();

        if contract.len() != inputs.len() {
            return Err(KernelValidationError::ParameterCountMismatch {
                expected: inputs.len(),
                actual: contract.len(),
            });
        }

        let mut parameters = Vec::with_capacity(inputs.len());
        for (input_index, (&input, &access)) in inputs.iter().zip(contract.parameters()).enumerate() {
            match (generic.root_of(ValueId::new(entry, input)), access) {
                (Some(root), Some(access)) => {
                    parameters.push(Some(KernelParameterSummary {
                        root,
                        access,
                        modes: generic.access_modes_for(root).collect(),
                    }));
                }
                (Some(_), None) => return Err(KernelValidationError::UndeclaredReferenceParameter { input_index }),
                (None, Some(access)) => {
                    return Err(KernelValidationError::NonReferenceParameter { input_index, access });
                }
                (None, None) => parameters.push(None),
            }
        }

        if let Some(output_index) = generic.output_roots().iter().position(Option::is_some) {
            return Err(KernelValidationError::ReferenceOutput { output_index });
        }

        // Generic analysis rejects consumption of all entering roots. Both kinds of writable input therefore admit
        // every remaining mode. Read-only inputs admit only reads.
        if parameters.iter().flatten().any(|parameter| {
            parameter.access == KernelParameterAccess::ReadOnly
                && parameter.modes.iter().any(|&mode| mode != ReferenceAccessMode::Read)
        }) {
            return Err(disallowed_access(self, generic, &parameters));
        }

        validate_reductions(self, generic, contract)?;

        Ok(KernelReferenceSummary { analysis, parameters, swap_lowerings })
    }
}

/// Checks swap outputs and reference uses that have no access effect (e.g., a window mask). Returns the
/// [`KernelSwapLowering`] of every swap in the active computation regions. The generic analysis already checks the
/// lifetimes of declared accesses and resolves all reference atoms to roots.
fn validate_reference_uses<V: Value<Type = ArrayIrType>, Extension: KernelExtension>(
    region: RegionRef<'_, V, KernelOperation<Extension>>,
    analysis: &ArrayReferenceAnalysis,
) -> Result<BTreeMap<InstructionId, KernelSwapLowering>, KernelValidationError> {
    let generic = analysis.analysis();
    let mut swap_lowerings = BTreeMap::new();
    let mut visited = BTreeSet::new();
    let mut pending = vec![region.id()];

    while let Some(region_id) = pending.pop() {
        if !visited.insert(region_id) {
            continue;
        }

        // The cached analysis has already resolved every active attachment in this arena.
        let current = region.with_id(region_id).unwrap();
        let mut consumed = BTreeMap::new();
        let mut used_atoms = None;
        let first_child = pending.len();

        for (index, instruction) in current.instructions().iter().enumerate() {
            let id = InstructionId::new(region_id, index);
            let operation = instruction.operation();
            if operation.is_swap() {
                let output = validate_swap_output(current, id, analysis)?;

                // Compute use information once, and only for regions containing a swap. Every instruction input counts
                // as a use, even when the consuming instruction's own outputs are dead.
                let used = used_atoms.get_or_insert_with(|| {
                    let mut used = vec![false; current.atoms().len()];

                    for atom in current
                        .output_ids()
                        .iter()
                        .chain(current.instructions().iter().flat_map(|instruction| instruction.inputs()))
                    {
                        used[atom.index()] = true;
                    }
                    used
                });

                let lowering =
                    if used[output.index()] { KernelSwapLowering::Exchange } else { KernelSwapLowering::Store };
                swap_lowerings.insert(id, lowering);
            }

            if !consumed.is_empty() {
                for &atom in instruction.inputs() {
                    if let Some(root) = generic.root_of(ValueId::new(region_id, atom))
                        && let Some(&(consumer, consumer_operation)) = consumed.get(&root)
                    {
                        let error = ReferenceAnalysisError::UseAfterConsume {
                            operation: operation.name(),
                            instruction: id,
                            root,
                            consumer,
                            consumer_operation,
                        };
                        return Err(ReferenceViewAnalysisError::Analysis(error).into());
                    }
                }
            }

            for (input_index, mode) in operation.effects().reference_accesses() {
                if !mode.is_consuming() {
                    continue;
                }

                // The consuming input must be the only use of its root in this instruction, including aliases passed to
                // inputs that do not declare an access. Input order does not establish a lifetime order.
                let root = generic.root_of(ValueId::new(region_id, instruction.inputs()[input_index])).unwrap();
                if instruction.inputs().iter().enumerate().any(|(other_index, &atom)| {
                    other_index != input_index && generic.root_of(ValueId::new(region_id, atom)) == Some(root)
                }) {
                    let error = ReferenceAnalysisError::UseAfterConsume {
                        operation: operation.name(),
                        instruction: id,
                        root,
                        consumer: id,
                        consumer_operation: operation.name(),
                    };
                    return Err(ReferenceViewAnalysisError::Analysis(error).into());
                }

                consumed.insert(root, (id, operation.name()));
            }

            for (region_index, &attached) in instruction.regions().iter().enumerate() {
                if !matches!(operation.region_role(region_index), Some(RegionRole::Rule | RegionRole::DeferredRule)) {
                    pending.push(attached);
                }
            }
        }

        // Visit the children of this region in instruction order, then in attachment order within an instruction.
        pending[first_child..].reverse();
    }

    Ok(swap_lowerings)
}

/// Returns the atom holding the previous value of the selected view. Both swaps recognized by
/// [`KernelOperation::is_swap`] read and write input `0`. Check the instruction's actual output against that view
/// because [`Program::map_operations`](ryft_core::Program::map_operations) preserves the original output atoms.
fn validate_swap_output<V: Value<Type = ArrayIrType>, Extension: KernelExtension>(
    region: RegionRef<'_, V, KernelOperation<Extension>>,
    id: InstructionId,
    analysis: &ArrayReferenceAnalysis,
) -> Result<AtomId, KernelValidationError> {
    let instruction = &region.instructions()[id.index()];
    let message = if let [output] = instruction.outputs() {
        // The view analysis has checked the reference input and its path. For a read-write access it also rejects
        // dynamic indices that would introduce additional manual variation, so the path determines the exact type.
        let input_type = region.atoms()[instruction.inputs()[0].index()].r#type();
        let path = analysis.path(id, 0).unwrap();
        let expected = path.output_type(input_type.referent().unwrap()).unwrap();
        let actual = region.atoms()[output.index()].r#type();
        if actual.as_referent() == Some(&expected) {
            return Ok(*output);
        }
        format!("swap output has type `{actual}` but the selected reference value has type `{expected}`")
    } else {
        format!("swap requires exactly one output but has {}", instruction.outputs().len())
    };

    Err(ReferenceViewAnalysisError::Analysis(ReferenceAnalysisError::InvalidReferenceDeclaration {
        operation: instruction.operation().name(),
        instruction: id,
        message,
    })
    .into())
}

/// Atomic additions and reductions share one reference effect. Distinguish them here so that deferred writes cannot
/// race with an ordinary update or be observed through another view of the same parameter.
fn validate_reductions<V: Value<Type = ArrayIrType>, Extension: KernelExtension>(
    region: RegionRef<'_, V, KernelOperation<Extension>>,
    analysis: &ReferenceAnalysis,
    contract: &KernelBoundaryContract,
) -> Result<(), KernelValidationError> {
    let is_reduction = |id: InstructionId| {
        let containing = region.with_id(id.region()).unwrap();
        let operation = containing.instructions()[id.index()].operation();
        matches!(operation, KernelOperation::TileStore(store) if store.is_reduction())
    };
    if !analysis
        .access_modes()
        .iter()
        .any(|access| access.mode() == ReferenceAccessMode::AtomicAccumulate && is_reduction(access.instruction()))
    {
        return Ok(());
    }

    // Each active attachment of a shared region supplies its own root. Propagate both kinds of access back to every
    // caller, visiting each root only once even when several paths lead to it.
    let mut callers = BTreeMap::<ReferenceRoot, Vec<ReferenceRoot>>::new();
    for binding in analysis.region_input_bindings() {
        let input = analysis.root_of(binding.input()).unwrap();
        callers.entry(input).or_default().push(binding.root());
    }

    let mut reductions = BTreeMap::new();
    let mut pending = Vec::new();
    for access in analysis.access_modes() {
        let reduction = is_reduction(access.instruction());
        pending.push(access.root());
        while let Some(root) = pending.pop() {
            if let Some(previous) = reductions.insert(root, reduction) {
                if previous != reduction {
                    return Err(KernelValidationError::InvalidReduction { root });
                }
                continue;
            }

            if let Some(parents) = callers.get(&root) {
                pending.extend(parents);
            } else if reduction {
                // A nested kernel owns its parameter references and checks them against its own contract.
                let ReferenceRoot::RegionInput { region: entry, input_index } = root else {
                    return Err(KernelValidationError::InvalidReduction { root });
                };

                if entry == region.id() && contract.parameters()[input_index] != Some(KernelParameterAccess::ReadWrite)
                {
                    return Err(KernelValidationError::InvalidReduction { root });
                }
            }
        }
    }

    Ok(())
}

/// Locates the first direct access that violates a read-only declaration. Only the error path needs the binding graph
/// because the cached analysis already summarizes transitive modes for each input.
fn disallowed_access<V: Value<Type = ArrayIrType>, Extension: KernelExtension>(
    region: RegionRef<'_, V, KernelOperation<Extension>>,
    analysis: &ReferenceAnalysis,
    parameters: &[Option<KernelParameterSummary>],
) -> KernelValidationError {
    let mut bindings = BTreeMap::<ReferenceRoot, Vec<ReferenceRoot>>::new();

    for binding in analysis.region_input_bindings() {
        let nested = analysis.root_of(binding.input()).unwrap();
        bindings.entry(binding.root()).or_default().push(nested);
    }

    // A shared region can receive several body inputs at the same position. Propagate in input order so that the lowest
    // read-only input index wins a tie, and expand each root only once even along a diamond.
    let mut inputs = BTreeMap::new();
    for (input_index, parameter) in parameters.iter().enumerate() {
        let Some(parameter) = parameter else { continue };
        if parameter.access != KernelParameterAccess::ReadOnly {
            continue;
        }

        let mut pending = vec![parameter.root()];
        while let Some(root) = pending.pop() {
            if let Entry::Vacant(entry) = inputs.entry(root) {
                entry.insert(input_index);
                if let Some(children) = bindings.get(&root) {
                    pending.extend(children);
                }
            }
        }
    }

    // Every transitive access mode comes from a direct access in the computation closure.
    let (access, &input_index) = analysis
        .access_modes()
        .iter()
        .filter(|access| access.mode() != ReferenceAccessMode::Read)
        .find_map(|access| inputs.get(&access.root()).map(|index| (access, index)))
        .unwrap();
    let instruction = access.instruction();
    let containing = region.with_id(instruction.region()).unwrap();

    KernelValidationError::DisallowedAccess {
        input_index,
        access: KernelParameterAccess::ReadOnly,
        mode: access.mode(),
        operation: containing.instructions()[instruction.index()].operation().name(),
        instruction,
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrValue, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType,
        CallOperation, CaptureReference, ConditionOperation, DataType, EffectClasses, Effects, InputRegionProvenance,
        Instruction, NothingSavable, Placeholder, Program, ProgramBuilder, ProgramError,
        REFERENCE_FREEZE_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME,
        ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceAddUpdateOperation,
        ReferenceAtomicAddUpdateOperation, ReferenceEffect, ReferenceFreezeOperation, ReferenceNewOperation,
        ReferenceReadOperation, ReferenceSource, ReferenceSwapOperation, ReferenceType, ReferenceWriteOperation,
        RegionId, RegionInterface, RegionSlot, RematerializeOperation, ResidualPolicyReference, ScanOperation,
        TypeError, WhileOperation,
    };

    use crate::calls::{KernelCallOperation, KernelParameter};
    use crate::grids::Grid;
    use crate::indexing::TileStoreOperation;
    use crate::mappings::BoundaryPolicy;
    use crate::memory::{
        MASKED_SWAP_OPERATION_NAME, MaskedSwapOperation, ScratchOperation, WINDOW_MASK_OPERATION_NAME,
        WindowMaskOperation,
    };
    use crate::operations::NoKernelExtension;
    use crate::operations::tests::ForwardingExtension;

    use super::*;

    /// Concrete core values for portable kernel validation fixtures.
    type TestValue = ArrayIrValue<Array>;

    /// Builder for portable kernel bodies.
    type TestBuilder = ProgramBuilder<TestValue, KernelOperation>;

    /// A flat body with one value per input and output, including bodies with explicit reference captures.
    type TestProgram<V = TestValue, Extension = NoKernelExtension> =
        Program<V, KernelOperation<Extension>, Vec<V>, Vec<V>>;

    /// Seals a flat body with one placeholder for each input and each output.
    fn build<V: Value<Type = ArrayIrType>, Extension: KernelExtension>(
        builder: ProgramBuilder<V, KernelOperation<Extension>>,
        outputs: Vec<AtomId>,
    ) -> TestProgram<V, Extension> {
        let inputs = vec![Placeholder; builder.input_ids().len()];
        let results = vec![Placeholder; outputs.len()];
        builder.build(outputs, inputs, results).unwrap()
    }

    /// Identifies an instruction in a fixture's numbered region.
    fn instruction_id(region: usize, index: usize) -> InstructionId {
        InstructionId::new(RegionId::new(region), index)
    }

    /// Identifies an entering reference in a fixture's numbered region.
    fn input_root(region: usize, input_index: usize) -> ReferenceRoot {
        ReferenceRoot::RegionInput { region: RegionId::new(region), input_index }
    }

    /// Constructs an ordinary array type for a fixture.
    fn array_type(dimensions: impl Into<Vec<usize>>) -> ArrayIrType {
        ArrayIrType::Array(ArrayType::new_static(DataType::F32, dimensions))
    }

    /// Constructs a reference type for a fixture.
    fn reference_type(dimensions: impl Into<Vec<usize>>) -> ArrayIrType {
        ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, dimensions)))
    }

    /// Reads a slice of the first vector and writes the scalar input to one element of the second. The third vector
    /// receives a read, an accumulation, and a swap whose previous value is unused.
    fn accepted_body() -> (TestProgram, KernelBoundaryContract) {
        let mut builder = TestBuilder::new();
        let read_only = builder.add_input(reference_type([2]));
        let write_only = builder.add_input(reference_type([2]));
        let read_write = builder.add_input(reference_type([2]));
        let scalar = builder.add_input(array_type([]));

        let snapshot = builder
            .add_instruction(
                ReferenceReadOperation::new()
                    .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]),
                vec![],
                vec![read_only],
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
                vec![write_only, scalar],
                None,
            )
            .unwrap();

        let current =
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![read_write], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![read_write, current], None)
            .unwrap();
        builder
            .add_instruction(ReferenceSwapOperation::new(), vec![], vec![read_write, current], None)
            .unwrap();

        let program = build(builder, vec![snapshot]);
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadWrite),
            None,
        ]);
        (program, contract)
    }

    /// Validates the shared body for tests that inspect only its summary.
    fn accepted_summary() -> KernelReferenceSummary {
        let (program, contract) = accepted_body();
        program.entry_region_ref().validate_kernel_body(&contract).unwrap()
    }

    #[test]
    fn test_kernel_validation_error() {
        let analysis = KernelValidationError::from(ReferenceViewAnalysisError::InvalidAccess {
            instruction: instruction_id(0, 1),
            input_index: 0,
            message: "missing transform descriptor".to_owned(),
        });

        assert_eq!(analysis.to_string(), "invalid reference access at ^0[1] input 0: missing transform descriptor");
        assert_eq!(analysis.clone(), analysis);
        assert_eq!(
            format!("{:?}", KernelValidationError::ReferenceOutput { output_index: 0 }),
            "ReferenceOutput { output_index: 0 }",
        );

        // Contract mismatches identify the body input or output that violates the declaration.
        let mismatch = KernelValidationError::ParameterCountMismatch { expected: 3, actual: 2 };
        assert_eq!(
            mismatch.to_string(),
            "kernel boundary contract declares 2 parameters but the kernel body has 3 inputs",
        );
        assert_ne!(mismatch, analysis);

        let errors = HashMap::from([(mismatch.clone(), "mismatch")]);
        assert_eq!(errors.get(&mismatch), Some(&"mismatch"));
        assert_eq!(errors.get(&KernelValidationError::ReferenceOutput { output_index: 0 }), None);

        assert_eq!(
            KernelValidationError::UndeclaredReferenceParameter { input_index: 1 }.to_string(),
            "kernel body input 1 is a reference but the boundary contract declares no access for it",
        );
        assert_eq!(
            KernelValidationError::NonReferenceParameter { input_index: 1, access: KernelParameterAccess::ReadOnly }
                .to_string(),
            "kernel boundary contract declares read-only access for input 1, which is not a reference",
        );
        assert_eq!(
            KernelValidationError::ReferenceOutput { output_index: 0 }.to_string(),
            "kernel body output 0 cannot be a reference",
        );
        assert_eq!(
            KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: instruction_id(0, 2),
            }
            .to_string(),
            format!(
                "operation `{REFERENCE_SWAP_OPERATION_NAME}` at ^0[2] performs a `read/write` access on kernel input \
                 1, which the boundary contract declares read-only",
            ),
        );
    }

    #[test]
    fn test_kernel_parameter_access() {
        for (access, display, debug, serialized) in [
            (KernelParameterAccess::ReadOnly, "read-only", "ReadOnly", r#""ReadOnly""#),
            (KernelParameterAccess::WriteOnly, "write-only", "WriteOnly", r#""WriteOnly""#),
            (KernelParameterAccess::ReadWrite, "read-write", "ReadWrite", r#""ReadWrite""#),
        ] {
            assert_eq!(access.to_string(), display);
            assert_eq!(format!("{access:?}"), debug);
            assert_eq!(serde_json::to_string(&access).unwrap(), serialized);
            assert_eq!(serde_json::from_str::<KernelParameterAccess>(serialized).unwrap(), access);
        }

        // Serde appends the allowed variants and the position in the input.
        let error = serde_json::from_str::<KernelParameterAccess>(r#""Unknown""#).unwrap_err();
        assert!(error.to_string().starts_with("unknown variant `Unknown`"));

        // The declaration order also determines the order of sorted access sets.
        assert!(KernelParameterAccess::ReadOnly < KernelParameterAccess::WriteOnly);
        assert!(KernelParameterAccess::WriteOnly < KernelParameterAccess::ReadWrite);

        let accesses = HashMap::from([(KernelParameterAccess::ReadOnly, 0usize)]);
        assert_eq!(accesses.get(&KernelParameterAccess::ReadOnly), Some(&0));
        assert_eq!(accesses.get(&KernelParameterAccess::WriteOnly), None);
    }

    #[test]
    fn test_kernel_boundary_contract() {
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        let reversed = KernelBoundaryContract::new(vec![None, Some(KernelParameterAccess::ReadOnly)]);
        assert_eq!(contract, contract.clone());
        assert_ne!(contract, reversed);
        assert_eq!(format!("{contract:?}"), "KernelBoundaryContract { parameters: [Some(ReadOnly), None] }");

        let contracts = HashMap::from([(contract.clone(), "read-only input")]);
        assert_eq!(contracts.get(&contract), Some(&"read-only input"));
        assert_eq!(contracts.get(&reversed), None);
    }

    #[test]
    fn test_kernel_boundary_contract_new() {
        let parameters = vec![Some(KernelParameterAccess::ReadOnly), None];
        assert_eq!(KernelBoundaryContract::new(parameters.clone()), KernelBoundaryContract { parameters });
        assert_eq!(KernelBoundaryContract::new(vec![]), KernelBoundaryContract { parameters: vec![] });
    }

    #[test]
    fn test_kernel_boundary_contract_len() {
        assert_eq!(KernelBoundaryContract::new(vec![]).len(), 0);
        assert_eq!(KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]).len(), 2);
    }

    #[test]
    fn test_kernel_boundary_contract_is_empty() {
        assert!(KernelBoundaryContract::new(vec![]).is_empty());
        assert!(!KernelBoundaryContract::new(vec![None]).is_empty());
    }

    #[test]
    fn test_kernel_boundary_contract_parameter() {
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            None,
            Some(KernelParameterAccess::ReadWrite),
        ]);

        assert_eq!(contract.parameter(0), Some(Some(KernelParameterAccess::ReadOnly)));
        assert_eq!(contract.parameter(1), Some(None));
        assert_eq!(contract.parameter(2), Some(Some(KernelParameterAccess::ReadWrite)));
        assert_eq!(contract.parameter(3), None);
    }

    #[test]
    fn test_kernel_boundary_contract_parameters() {
        let parameters = vec![None, Some(KernelParameterAccess::WriteOnly), Some(KernelParameterAccess::ReadWrite)];
        assert_eq!(KernelBoundaryContract::new(parameters.clone()).parameters(), parameters.as_slice());
    }

    #[test]
    fn test_kernel_swap_lowering() {
        let store = KernelSwapLowering::Store;
        let exchange = KernelSwapLowering::Exchange;
        let copied = store;
        assert_eq!(copied, store);
        assert_ne!(store, exchange);
        assert_eq!(format!("{store:?}"), "Store");
        assert_eq!(format!("{exchange:?}"), "Exchange");

        let lowerings = HashMap::from([(store, "dead old value")]);
        assert_eq!(lowerings.get(&KernelSwapLowering::Store), Some(&"dead old value"));
        assert_eq!(lowerings.get(&KernelSwapLowering::Exchange), None);
    }

    #[test]
    fn test_kernel_parameter_summary_root() {
        let summary = accepted_summary();
        assert_eq!(summary.parameter(2).unwrap().root(), input_root(0, 2));
    }

    #[test]
    fn test_kernel_parameter_summary_access() {
        let summary = accepted_summary();
        assert_eq!(summary.parameter(2).unwrap().access(), KernelParameterAccess::ReadWrite);
    }

    #[test]
    fn test_kernel_parameter_summary_modes() {
        let summary = accepted_summary();
        assert_eq!(
            summary.parameter(2).unwrap().modes().iter().copied().collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::ReadWrite, ReferenceAccessMode::Accumulate],
        );
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
    }

    #[test]
    fn test_kernel_parameter_summary_is_mutated() {
        // Isolate each mode so that a second mutation cannot hide a missing case.
        for (mode, expected) in [
            (ReferenceAccessMode::Read, false),
            (ReferenceAccessMode::Write, true),
            (ReferenceAccessMode::ReadWrite, true),
            (ReferenceAccessMode::Accumulate, true),
            (ReferenceAccessMode::AtomicAccumulate, true),
            (ReferenceAccessMode::Consume, false),
        ] {
            let parameter = KernelParameterSummary {
                root: input_root(0, 0),
                access: KernelParameterAccess::ReadWrite,
                modes: BTreeSet::from([mode]),
            };
            assert_eq!(parameter.is_mutated(), expected);
        }
    }

    #[test]
    fn test_kernel_parameter_summary_is_atomic_only() {
        // Only the second parameter qualifies for overlapping parallel windows. A read or ordinary write to the same
        // root invalidates the guarantee, even when all its other accesses are atomic.
        let mut builder = TestBuilder::new();
        builder.add_input(reference_type([]));
        let atomic = builder.add_input(reference_type([]));
        let observed = builder.add_input(reference_type([]));
        let overwritten = builder.add_input(reference_type([]));
        let ordered = builder.add_input(reference_type([]));
        let read = builder.add_input(reference_type([]));
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));

        for reference in [atomic, observed, overwritten] {
            builder
                .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![reference, update], None)
                .unwrap();
        }

        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![observed], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![overwritten, value], None)
            .unwrap();
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), vec![], vec![ordered, update], None)
            .unwrap();
        builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![read], None).unwrap();
        let program = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite); 6]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        let unused = summary.parameter(0).unwrap();

        assert!(unused.modes().is_empty());
        assert!(!unused.is_mutated());
        assert!(!unused.is_atomic_only());

        let atomic = summary.parameter(1).unwrap();
        assert_eq!(atomic.modes(), &BTreeSet::from([ReferenceAccessMode::AtomicAccumulate]));
        assert!(atomic.is_mutated());
        assert!(atomic.is_atomic_only());
        assert!(!summary.parameter(2).unwrap().is_atomic_only());
        assert!(!summary.parameter(3).unwrap().is_atomic_only());

        // Neither an ordered accumulation nor a read alone provides the atomic guarantee.
        assert!(!summary.parameter(4).unwrap().is_atomic_only());
        assert!(!summary.parameter(5).unwrap().is_atomic_only());
    }

    #[test]
    fn test_kernel_reference_summary() {
        let (program, contract) = accepted_body();
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary, summary.clone());
        assert_eq!(summary, accepted_summary());

        // Two summaries that differ only in the lowering of one swap are distinct.
        let exchange = KernelReferenceSummary {
            swap_lowerings: BTreeMap::from([(instruction_id(0, 4), KernelSwapLowering::Exchange)]),
            ..summary.clone()
        };
        assert_ne!(summary, exchange);

        assert_eq!(
            format!("{summary:?}"),
            format!(
                "KernelReferenceSummary {{ analysis: {:?}, parameters: {:?}, swap_lowerings: {:?} }}",
                summary.analysis(),
                summary.parameters(),
                BTreeMap::from([(instruction_id(0, 4), KernelSwapLowering::Store)]),
            ),
        );
    }

    #[test]
    fn test_kernel_reference_summary_analysis() {
        let (program, contract) = accepted_body();
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();

        // The region owns the analysis. Changing the boundary contract must reuse the same cached facts.
        let mut parameters = contract.parameters().to_vec();
        parameters[0] = Some(KernelParameterAccess::ReadWrite);
        let widened = KernelBoundaryContract::new(parameters);
        let repeated = program.entry_region_ref().validate_kernel_body(&widened).unwrap();
        assert_ne!(summary, repeated);
        assert!(Arc::ptr_eq(&summary.analysis, &repeated.analysis));

        assert_eq!(
            summary.analysis().analysis().roots().collect::<Vec<_>>(),
            vec![input_root(0, 0), input_root(0, 1), input_root(0, 2)],
        );
        assert_eq!(
            summary.analysis().analysis().external_source(input_root(0, 1)),
            Some(ReferenceSource::Input { index: 1 }),
        );
    }

    #[test]
    fn test_kernel_reference_summary_parameter() {
        let summary = accepted_summary();
        assert_eq!(summary.parameter(0).map(KernelParameterSummary::access), Some(KernelParameterAccess::ReadOnly));
        assert_eq!(summary.parameter(1).map(KernelParameterSummary::access), Some(KernelParameterAccess::WriteOnly));
        assert_eq!(summary.parameter(2).map(KernelParameterSummary::access), Some(KernelParameterAccess::ReadWrite));
        assert_eq!(summary.parameter(3), None);
        assert_eq!(summary.parameter(4), None);
    }

    #[test]
    fn test_kernel_reference_summary_parameters() {
        let summary = accepted_summary();
        assert_eq!(
            summary.parameters(),
            &[
                Some(KernelParameterSummary {
                    root: input_root(0, 0),
                    access: KernelParameterAccess::ReadOnly,
                    modes: BTreeSet::from([ReferenceAccessMode::Read]),
                }),
                Some(KernelParameterSummary {
                    root: input_root(0, 1),
                    access: KernelParameterAccess::WriteOnly,
                    modes: BTreeSet::from([ReferenceAccessMode::Write]),
                }),
                Some(KernelParameterSummary {
                    root: input_root(0, 2),
                    access: KernelParameterAccess::ReadWrite,
                    modes: BTreeSet::from([
                        ReferenceAccessMode::Read,
                        ReferenceAccessMode::ReadWrite,
                        ReferenceAccessMode::Accumulate,
                    ]),
                }),
                None,
            ],
        );
    }

    #[test]
    fn test_kernel_reference_summary_path() {
        let summary = accepted_summary();
        let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] };
        let index = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };

        assert_eq!(
            summary.path(instruction_id(0, 0), 0),
            Some(&ArrayReferenceTransformPath::root().with_transform(slice)),
        );
        assert_eq!(
            summary.path(instruction_id(0, 1), 0),
            Some(&ArrayReferenceTransformPath::root().with_transform(index)),
        );
        assert_eq!(summary.path(instruction_id(0, 2), 0), Some(&ArrayReferenceTransformPath::root()));

        // The replacement value has no access path, and an instruction outside the body has no entry.
        assert_eq!(summary.path(instruction_id(0, 1), 1), None);
        assert_eq!(summary.path(instruction_id(0, 0), 1), None);
        assert_eq!(summary.path(instruction_id(1, 0), 0), None);
    }

    #[test]
    fn test_kernel_reference_summary_path_dynamic_bindings() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([2, 3]));
        let index = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        let dynamic = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![dynamic.clone()]),
                vec![],
                vec![reference, index],
                None,
            )
            .unwrap();

        let slice =
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(1, 2, 1)] };
        builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![slice.clone()]),
                vec![],
                vec![reference],
                None,
            )
            .unwrap();
        let program = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        let region = program.entry();

        assert_eq!(
            summary.path(InstructionId::new(region, 0), 0),
            Some(&ArrayReferenceTransformPath::root().with_bound_transform(dynamic, vec![ValueId::new(region, index)])),
        );
        assert_eq!(
            summary.path(InstructionId::new(region, 1), 0),
            Some(&ArrayReferenceTransformPath::root().with_transform(slice)),
        );
        assert_eq!(summary.path(InstructionId::new(region, 0), 1), None);
    }

    #[test]
    fn test_kernel_reference_summary_swap_lowering() {
        let summary = accepted_summary();
        assert_eq!(summary.swap_lowering(instruction_id(0, 4)), Some(KernelSwapLowering::Store));
        assert_eq!(summary.swap_lowering(instruction_id(0, 3)), None);
        assert_eq!(summary.swap_lowering(instruction_id(1, 0)), None);
    }

    #[test]
    fn test_region_ref_validate_kernel_body() {
        // All three access declarations are compatible with the body. Its only output is an ordinary array.
        let (program, contract) = accepted_body();
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.parameters().len(), 4);
        assert_eq!(summary.parameter(0).map(KernelParameterSummary::root), Some(input_root(0, 0)));
        assert_eq!(summary.parameter(1).map(KernelParameterSummary::root), Some(input_root(0, 1)));
        assert_eq!(summary.parameter(2).map(KernelParameterSummary::root), Some(input_root(0, 2)));
        assert_eq!(summary.parameter(3), None);
        assert_eq!(summary.analysis().analysis().output_roots(), &[None]);
        assert_eq!(summary.swap_lowering(instruction_id(0, 4)), Some(KernelSwapLowering::Store));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_lowers_swaps_by_result_liveness() {
        // On a write-only input the first swap initializes the scalar. The next two observe its previous value, once
        // through an instruction input and once through the region output.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        builder
            .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, scalar], None)
            .unwrap();
        let previous = builder
            .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, scalar], None)
            .unwrap()[0];
        let result = builder
            .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, previous], None)
            .unwrap()[0];
        let program = build(builder, vec![result]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();

        assert_eq!(summary.swap_lowering(instruction_id(0, 0)), Some(KernelSwapLowering::Store));
        assert_eq!(summary.swap_lowering(instruction_id(0, 1)), Some(KernelSwapLowering::Exchange));
        assert_eq!(summary.swap_lowering(instruction_id(0, 2)), Some(KernelSwapLowering::Exchange));
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::ReadWrite]));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_swap_through_dynamic_index() {
        // The old value is the selected scalar even though the reference holds a vector.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([2]));
        let scalar = builder.add_input(array_type([]));
        let index = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let swap = ReferenceSwapOperation::new().with_transforms(vec![transform]);
        let previous = builder.add_instruction(swap, vec![], vec![reference, scalar, index], None).unwrap()[0];

        let program = build(builder, vec![previous]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None, None]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.swap_lowering(instruction_id(0, 0)), Some(KernelSwapLowering::Exchange));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_missing_swap_output() {
        // Mapping a write to a swap preserves the write's empty output list, even after the new program seals.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let value = builder.add_input(array_type([]));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, value], None)
            .unwrap();
        let write = build(builder, vec![]);
        let swap: TestProgram = write.map_operations(|_| Ok(ReferenceSwapOperation::new().into())).unwrap();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);

        assert_eq!(
            swap.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: REFERENCE_SWAP_OPERATION_NAME,
                    instruction: instruction_id(0, 0),
                    message: "swap requires exactly one output but has 0".to_owned(),
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_extra_swap_output() {
        // Both outputs have the selected type, but only one atom can hold the previous value.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let value = builder.add_input(array_type([]));
        let first = builder.add_variable(array_type([]));
        let second = builder.add_variable(array_type([]));
        builder.add_instruction_unchecked(Instruction::new(
            ReferenceSwapOperation::new().into(),
            vec![reference, value],
            vec![first, second],
            vec![],
        ));
        let body = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        assert_eq!(
            body.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: REFERENCE_SWAP_OPERATION_NAME,
                    instruction: instruction_id(0, 0),
                    message: "swap requires exactly one output but has 2".to_owned(),
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_mismatched_masked_swap_output() {
        // The selected view is a scalar. Even an unused result cannot have the type of the full vector.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([2]));
        let value = builder.add_input(array_type([]));
        let mask = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let output = builder.add_variable(array_type([2]));
        let swap = MaskedSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(0),
        }]);
        builder.add_instruction_unchecked(Instruction::new(
            swap.into(),
            vec![reference, value, mask, value],
            vec![output],
            vec![],
        ));

        let body = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None, None]);
        assert_eq!(
            body.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: MASKED_SWAP_OPERATION_NAME,
                    instruction: instruction_id(0, 0),
                    message: "swap output has type `f32[2]` but the selected reference value has type `f32[]`"
                        .to_owned(),
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_preserves_extension_accesses() {
        // The same swap wrapped in an extension retains the read even when the previous value is unused.
        let mut builder = ProgramBuilder::<TestValue, KernelOperation<ForwardingExtension>>::new();
        let reference = builder.add_input(reference_type([]));
        let value = builder.add_input(array_type([]));
        let extension = ForwardingExtension::ArrayIr(ReferenceSwapOperation::new().into());
        builder
            .add_instruction(KernelOperation::Extension(extension), vec![], vec![reference, value], None)
            .unwrap();
        let body = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        let summary = body.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.swap_lowering(instruction_id(0, 0)), None);
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::ReadWrite]));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_parameter_count_mismatch() {
        let (program, _) = accepted_body();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly)]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::ParameterCountMismatch { expected: 4, actual: 1 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_undeclared_reference_parameters() {
        let (program, contract) = accepted_body();
        let mut parameters = contract.parameters().to_vec();
        parameters[1] = None;
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&KernelBoundaryContract::new(parameters)),
            Err(KernelValidationError::UndeclaredReferenceParameter { input_index: 1 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_non_reference_parameters() {
        let (program, contract) = accepted_body();
        let mut parameters = contract.parameters().to_vec();
        parameters[3] = Some(KernelParameterAccess::ReadOnly);

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&KernelBoundaryContract::new(parameters)),
            Err(KernelValidationError::NonReferenceParameter {
                input_index: 3,
                access: KernelParameterAccess::ReadOnly,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_reference_outputs() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);

        // An entering reference cannot be forwarded to the caller, even if the body only borrows it.
        let forwarded = build(builder.clone(), vec![reference]);
        assert_eq!(
            forwarded.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::ReferenceOutput { output_index: 0 }),
        );

        // A local allocation also cannot escape. Report the first reference among the outputs in order.
        let local = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![scalar], None).unwrap()[0];
        let allocated = build(builder, vec![scalar, local, reference]);
        assert_eq!(
            allocated.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::ReferenceOutput { output_index: 1 }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_unbound_reference_capture() {
        // A call can bind its own captures. The kernel boundary has no captures to supply this constant.
        let contract = KernelBoundaryContract::new(vec![]);
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, KernelOperation>::new();
        let captured = builder.add_constant(CaptureReference::new(0, reference_type([])));
        let snapshot = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![captured], None).unwrap()[0];
        let program = build(builder, vec![snapshot]);

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceCapture {
                    region: program.entry_region_ref().id(),
                    atom: captured,
                    capture_index: 0,
                    capture_count: 0,
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_consumed_parameters() {
        // A writable reference is still borrowed. Only the allocating region may freeze it.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let frozen =
            builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let program = build(builder, vec![frozen]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite)]);

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::ExternalReferenceConsumption {
                    operation: REFERENCE_FREEZE_OPERATION_NAME,
                    instruction: instruction_id(0, 0),
                    root: input_root(0, 0),
                    external_source: ReferenceSource::Input { index: 0 },
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_non_access_use_after_consume() {
        // `window_mask` inspects a reference without declaring a memory access. Its input must still be live.
        let mut builder = TestBuilder::new();
        let allocation = ScratchOperation::new(ArrayType::new_static(DataType::F32, [2]), 4).unwrap();
        let scratch = builder.add_instruction(allocation, vec![], vec![], None).unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![scratch], None).unwrap();
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![scratch], None).unwrap();
        let program = build(builder, vec![]);
        let contract = KernelBoundaryContract::new(vec![]);
        let entry = program.entry_region_ref().id();
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::UseAfterConsume {
                    operation: WINDOW_MASK_OPERATION_NAME,
                    instruction: InstructionId::new(entry, 2),
                    root: ReferenceRoot::Allocation { instruction: InstructionId::new(entry, 0), output_index: 0 },
                    consumer: InstructionId::new(entry, 1),
                    consumer_operation: REFERENCE_FREEZE_OPERATION_NAME,
                },
            ))),
        );

        // Both conditions have an invalid branch. The error must identify the first condition's branch.
        let empty_branch = build(TestBuilder::new(), vec![]);
        let mut outer = TestBuilder::new();
        let first = outer.import_region(program.entry_region_ref());
        let second = outer.import_region(program.entry_region_ref());
        assert_ne!(first, second);

        let empty = outer.import_region(empty_branch.entry_region_ref());
        let predicate = outer.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let condition = ConditionOperation::<ArrayIrType>::new();
        outer.add_instruction(condition, vec![first, empty], vec![predicate], None).unwrap();
        outer.add_instruction(condition, vec![second, empty], vec![predicate], None).unwrap();
        let program = build(outer, vec![]);

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::UseAfterConsume {
                    operation: WINDOW_MASK_OPERATION_NAME,
                    instruction: InstructionId::new(first, 2),
                    root: ReferenceRoot::Allocation { instruction: InstructionId::new(first, 0), output_index: 0 },
                    consumer: InstructionId::new(first, 1),
                    consumer_operation: REFERENCE_FREEZE_OPERATION_NAME,
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_forwarded_alias_after_consume() {
        let mut branch = TestBuilder::new();
        let input = branch.add_input(reference_type([2]));
        let identity = build(branch, vec![input]);

        // Both branches forward the original allocation. Freezing it invalidates the distinct result atom too.
        let mut builder = TestBuilder::new();
        let branch = builder.import_region(identity.entry_region_ref());
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let initial = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()));
        let reference = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![initial], None).unwrap()[0];
        let alias = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![branch, branch],
                vec![predicate, reference],
                None,
            )
            .unwrap()[0];

        assert_ne!(alias, reference);
        builder.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![reference], None).unwrap();
        builder.add_instruction(WindowMaskOperation::new(), vec![], vec![alias], None).unwrap();
        let program = build(builder, vec![]);
        let entry = program.entry_region_ref().id();

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&KernelBoundaryContract::new(vec![])),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::UseAfterConsume {
                    operation: WINDOW_MASK_OPERATION_NAME,
                    instruction: InstructionId::new(entry, 3),
                    root: ReferenceRoot::Allocation { instruction: InstructionId::new(entry, 0), output_index: 0 },
                    consumer: InstructionId::new(entry, 2),
                    consumer_operation: REFERENCE_FREEZE_OPERATION_NAME,
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_intra_instruction_consume_and_non_access_use() {
        /// Ends the lifetime of one reference and inspects the other without declaring an access to it.
        #[derive(Clone, Debug)]
        struct ConsumeAndInspect {
            /// Index of the input that the operation consumes.
            consuming_index: usize,
        }

        impl ConsumeAndInspect {
            /// Name of the instruction in lifetime diagnostics.
            const NAME: &str = "consume_and_inspect";
        }

        impl Operation for ConsumeAndInspect {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                Self::NAME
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
                let effect =
                    ReferenceEffect::Access { input_index: self.consuming_index, mode: ReferenceAccessMode::Consume };
                Cow::Owned(Effects::new(EffectClasses::NONE, vec![effect]).unwrap())
            }
        }

        impl ReferenceAccessOperation for ConsumeAndInspect {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                2
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                (input_index == self.consuming_index).then(|| ReferenceAccessDescriptor::new(&[], 2..2))
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = transforms;
                Err(ProgramError::MalformedProgram(format!("unsupported transform at {input_index}")))
            }
        }

        impl KernelExtension for ConsumeAndInspect {}

        let contract = KernelBoundaryContract::new(vec![]);
        let mut builder = ProgramBuilder::<TestValue, KernelOperation<ConsumeAndInspect>>::new();
        let allocate = ScratchOperation::new(ArrayType::scalar(DataType::F32), 4).unwrap();
        let first = builder.add_instruction(allocate.clone(), vec![], vec![], None).unwrap()[0];

        // Input order gives no guarantee that the inspection happens before the consume.
        for consuming_index in [0, 1] {
            let mut same_root = builder.clone();
            let operation = ConsumeAndInspect { consuming_index };
            same_root
                .add_instruction(KernelOperation::Extension(operation), vec![], vec![first, first], None)
                .unwrap();

            let program = build(same_root, vec![]);
            assert_eq!(
                program.entry_region_ref().validate_kernel_body(&contract),
                Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                    ReferenceAnalysisError::UseAfterConsume {
                        operation: ConsumeAndInspect::NAME,
                        instruction: instruction_id(0, 1),
                        root: ReferenceRoot::Allocation { instruction: instruction_id(0, 0), output_index: 0 },
                        consumer: instruction_id(0, 1),
                        consumer_operation: ConsumeAndInspect::NAME,
                    },
                ))),
            );
        }

        // Inspecting a different root in the same instruction is valid.
        let second = builder.add_instruction(allocate, vec![], vec![], None).unwrap()[0];
        let operation = ConsumeAndInspect { consuming_index: 0 };
        builder
            .add_instruction(KernelOperation::Extension(operation), vec![], vec![first, second], None)
            .unwrap();
        let program = build(builder, vec![]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();

        assert_eq!(summary.parameters(), &[]);
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_disallowed_accesses() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, scalar], None)
            .unwrap();
        let snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let program = build(builder, vec![snapshot]);

        // A write violates a read-only contract even when a permitted read follows it.
        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: instruction_id(0, 0),
            }),
        );

        // Both writable declarations allow the body to read back the value it wrote.
        for access in [KernelParameterAccess::WriteOnly, KernelParameterAccess::ReadWrite] {
            let contract = KernelBoundaryContract::new(vec![Some(access), None]);
            let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
            let parameter = summary.parameter(0).unwrap();
            assert_eq!(parameter.access(), access);
            assert_eq!(parameter.modes(), &BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]));
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_body_nested_condition() {
        let mut on_true = TestBuilder::new();
        let reference = on_true.add_input(reference_type([]));
        let scalar = on_true.add_input(array_type([]));
        on_true
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, scalar], None)
            .unwrap();
        let on_true = build(on_true, vec![scalar]);

        let mut on_false = TestBuilder::new();
        let reference = on_false.add_input(reference_type([]));
        let scalar = on_false.add_input(array_type([]));
        on_false
            .add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, scalar], None)
            .unwrap();
        let on_false = build(on_false, vec![scalar]);

        let mut builder = TestBuilder::new();
        let true_branch = builder.import_region(on_true.entry_region_ref());
        let false_branch = builder.import_region(on_false.entry_region_ref());
        let predicate = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let output = builder
            .add_instruction(
                ConditionOperation::new(),
                vec![true_branch, false_branch],
                vec![predicate, reference, scalar],
                None,
            )
            .unwrap()[0];
        let program = build(builder, vec![output]);

        // Both branches reach the second input. The false branch discards the previous value of the reference.
        let write_only = KernelBoundaryContract::new(vec![None, Some(KernelParameterAccess::WriteOnly), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&write_only).unwrap();
        assert_eq!(
            summary.parameter(1).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite]),
        );

        let write = InstructionId::new(true_branch, 0);
        let swap = InstructionId::new(false_branch, 0);
        assert_eq!(summary.swap_lowering(swap), Some(KernelSwapLowering::Store));
        assert_eq!(summary.path(write, 0), Some(&ArrayReferenceTransformPath::root()));
        assert_eq!(summary.path(swap, 0), Some(&ArrayReferenceTransformPath::root()));

        // Both branches would violate a read-only contract. Report the first access in attachment order.
        let read_only = KernelBoundaryContract::new(vec![None, Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: write,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_tile_reduction() {
        let mut branch = TestBuilder::new();
        let reference = branch.add_input(reference_type([]));
        let update = branch.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        let reduction = TileStoreOperation::new(vec![], BoundaryPolicy::Masked).unwrap().with_reduce_sum();
        branch.add_instruction(reduction, vec![], vec![reference, update], None).unwrap();
        let branch = build(branch, vec![]);

        // A nested launch owns its own destination. Its reduction cannot affect the enclosing reference contract.
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let mut builder = TestBuilder::new();
        let body = builder.import_region(branch.entry_region_ref());
        let input = builder.add_input(array_type([]));
        let output = builder.add_instruction(KernelOperation::Call(call), vec![body], vec![input], None).unwrap()[0];
        let nested = build(builder, vec![output]);
        let contract = KernelBoundaryContract::new(vec![None]);
        let summary = nested.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.parameters(), &[None]);

        // The same reduction reaches both parameters through shared regions. Each must be initialized on entry and
        // cannot be observed or updated by any other means, even by a stricter atomic operation.
        let mut builder = TestBuilder::new();
        let shared = builder.import_region(branch.entry_region_ref());
        let first = builder.add_input(reference_type([]));
        let second = builder.add_input(reference_type([]));
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        for input in [first, second] {
            builder
                .add_instruction(ConditionOperation::new(), vec![shared, shared], vec![predicate, input], None)
                .unwrap();
        }

        let read_write = Some(KernelParameterAccess::ReadWrite);
        let contract = KernelBoundaryContract::new(vec![read_write; 2]);
        let reductions = build(builder.clone(), vec![]);
        let summary = reductions.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert!(summary.parameters().iter().flatten().all(KernelParameterSummary::is_atomic_only));

        let invalid = Err(KernelValidationError::InvalidReduction { root: input_root(1, 1) });
        let write_only = KernelBoundaryContract::new(vec![read_write, Some(KernelParameterAccess::WriteOnly)]);
        assert_eq!(reductions.entry_region_ref().validate_kernel_body(&write_only), invalid);

        let mut observing = builder.clone();
        observing.add_instruction(ReferenceReadOperation::new(), vec![], vec![second], None).unwrap();
        assert_eq!(build(observing, vec![]).entry_region_ref().validate_kernel_body(&contract), invalid);

        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()));
        builder
            .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![second, update], None)
            .unwrap();
        assert_eq!(build(builder, vec![]).entry_region_ref().validate_kernel_body(&contract), invalid);
    }

    #[test]
    fn test_region_ref_validate_kernel_body_nested_while() {
        let mut condition = TestBuilder::new();
        let reference = condition.add_input(reference_type([]));
        condition.add_input(array_type([]));
        condition.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap();
        let keep_running = condition.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let condition = build(condition, vec![keep_running]);

        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type([]));
        let scalar = body.add_input(array_type([]));
        body.add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, scalar], None).unwrap();
        let body = build(body, vec![reference, scalar]);

        let mut builder = TestBuilder::new();
        let condition_region = builder.import_region(condition.entry_region_ref());
        let body_region = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let output = builder
            .add_instruction(
                WhileOperation::new().with_iteration_bound(2).unwrap(),
                vec![condition_region, body_region],
                vec![reference, scalar],
                None,
            )
            .unwrap()[1];
        let program = build(builder, vec![output]);

        // Validation includes the body even when the condition always returns false.
        let read_write = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&read_write).unwrap();
        assert_eq!(
            summary.parameter(0).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::ReadWrite]),
        );

        let swap = InstructionId::new(body_region, 0);
        assert_eq!(summary.swap_lowering(swap), Some(KernelSwapLowering::Store));

        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: swap,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_nested_scan() {
        let mut body = TestBuilder::new();
        let index = body.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::I64)));
        let reference = body.add_input(reference_type([2]));
        let slice = body.add_input(array_type([]));
        let dynamic = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        body.add_instruction(
            ReferenceSwapOperation::new().with_transforms(vec![dynamic.clone()]),
            vec![],
            vec![reference, slice, index],
            None,
        )
        .unwrap();
        let body = build(body, vec![]);

        let mut builder = TestBuilder::new();
        let scan_region = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type([2]));
        let stacked = builder.add_input(array_type([2]));
        builder
            .add_instruction(ScanOperation::new(0, 2usize), vec![scan_region], vec![reference, stacked], None)
            .unwrap();
        let program = build(builder, vec![]);

        // The access reaches the outer input, while its dynamic index belongs to the scan body.
        let write_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&write_only).unwrap();
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::ReadWrite]));

        let swap = InstructionId::new(scan_region, 0);
        assert_eq!(summary.swap_lowering(swap), Some(KernelSwapLowering::Store));
        let path =
            ArrayReferenceTransformPath::root().with_bound_transform(dynamic, vec![ValueId::new(scan_region, index)]);
        assert_eq!(summary.path(swap, 0), Some(&path));

        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: swap,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_nested_call() {
        // The call binds the captured reference to its first input and returns its second reference to the caller.
        let mut callee = ProgramBuilder::<CaptureReference<ArrayIrType>, KernelOperation>::new();
        callee.add_input(reference_type([]));
        let target = callee.add_input(reference_type([]));
        let captured = callee.add_constant(CaptureReference::new(0, reference_type([])));
        let loaded = callee.add_instruction(ReferenceReadOperation::new(), vec![], vec![captured], None).unwrap()[0];
        callee.add_instruction(ReferenceSwapOperation::new(), vec![], vec![target, loaded], None).unwrap();
        let callee = build(callee, vec![target, loaded]);

        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, KernelOperation>::new();
        let callee_region = builder.import_region(callee.entry_region_ref());
        let source = builder.add_input(reference_type([]));
        let destination = builder.add_input(reference_type([]));
        let outputs = builder
            .add_instruction(CallOperation::new(1), vec![callee_region], vec![source, destination], None)
            .unwrap()
            .to_vec();
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], outputs, None).unwrap();
        let program = build(builder, vec![]);

        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            Some(KernelParameterAccess::WriteOnly),
        ]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();

        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
        assert_eq!(
            summary.parameter(1).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite]),
        );

        let swap = InstructionId::new(callee_region, 1);
        assert_eq!(summary.swap_lowering(swap), Some(KernelSwapLowering::Store));

        // The swap inside the call precedes the caller's write to the forwarded reference.
        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly); 2]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: swap,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rematerialize() {
        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type([]));
        let scalar = body.add_input(array_type([]));
        let previous =
            body.add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, scalar], None).unwrap()[0];
        let body = build(body, vec![previous]);

        let mut builder = TestBuilder::new();
        let body_region = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        builder
            .add_instruction(
                RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable)),
                vec![body_region],
                vec![reference, scalar],
                None,
            )
            .unwrap();
        let program = build(builder, vec![]);

        // Returning the old value from the nested region keeps the exchange live even when the caller ignores it.
        let read_write = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        let summary = program.entry_region_ref().validate_kernel_body(&read_write).unwrap();
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::ReadWrite]));

        let swap = InstructionId::new(body_region, 0);
        assert_eq!(summary.swap_lowering(swap), Some(KernelSwapLowering::Exchange));

        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: swap,
            }),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_nested_kernel_call() {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut body = TestBuilder::new();
        let source = body.add_input(call.parameters()[0].body_type());
        let target = body.add_input(call.parameters()[1].body_type());
        let value = body.add_instruction(ReferenceReadOperation::new(), vec![], vec![source], None).unwrap()[0];
        body.add_instruction(ReferenceSwapOperation::new(), vec![], vec![target, value], None).unwrap();
        let body = build(body, vec![]);

        let mut builder = TestBuilder::new();
        let body_region = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type([]));
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let result =
            builder.add_instruction(KernelOperation::Call(call), vec![body_region], vec![value], None).unwrap()[0];
        let program = build(builder, vec![result]);

        // A nested kernel owns its block references. Its store cannot mutate the enclosing read-only input.
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly)]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
        assert_eq!(summary.swap_lowering(InstructionId::new(body_region, 1)), Some(KernelSwapLowering::Store));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_skips_dormant_rule_regions() {
        /// Forwards one reference to the primal computation. Both rules receive their inputs only when transformed.
        #[derive(Clone, Debug)]
        struct WithRule;

        impl Operation for WithRule {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "with_rule"
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                const {
                    &[
                        RegionSlot::computation("primal"),
                        RegionSlot::rule("rule"),
                        RegionSlot::deferred_rule("deferred_rule"),
                    ]
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = input_types;
                Ok(region_interfaces[0].output_types().to_vec())
            }

            fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
                match (region_index, input_index) {
                    (0, 0) => InputRegionProvenance::Input { index: 0 },
                    _ => InputRegionProvenance::None,
                }
            }
        }

        impl ReferenceAccessOperation for WithRule {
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
                let _ = transforms;
                Err(ProgramError::MalformedProgram(format!("unsupported transform at {input_index}")))
            }
        }

        impl KernelExtension for WithRule {}

        let mut primal = ProgramBuilder::<TestValue, KernelOperation<WithRule>>::new();
        let reference = primal.add_input(reference_type([2]));
        let value = primal.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let primal = build(primal, vec![value]);

        // Executing either rule would swap the reference and inspect local storage after consuming it.
        let mut rule = ProgramBuilder::<TestValue, KernelOperation<WithRule>>::new();
        let reference = rule.add_input(reference_type([2]));
        let zeros = rule.add_constant(ArrayIrValue::Array(Array::vector(vec![0.0f32, 0.0]).unwrap()));
        rule.add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, zeros], None).unwrap();
        let scratch = ScratchOperation::new(ArrayType::new_static(DataType::F32, [2]), 4).unwrap();
        let local = rule.add_instruction(scratch, vec![], vec![], None).unwrap()[0];
        rule.add_instruction(ReferenceFreezeOperation::new(), vec![], vec![local], None).unwrap();
        rule.add_instruction(WindowMaskOperation::new(), vec![], vec![local], None).unwrap();
        let rule = build(rule, vec![]);

        let mut builder = ProgramBuilder::<TestValue, KernelOperation<WithRule>>::new();
        let primal_region = builder.import_region(primal.entry_region_ref());
        let rule_region = builder.import_region(rule.entry_region_ref());
        let deferred_region = builder.import_region(rule.entry_region_ref());
        let reference = builder.add_input(reference_type([2]));
        let output = builder
            .add_instruction(
                KernelOperation::Extension(WithRule),
                vec![primal_region, rule_region, deferred_region],
                vec![reference],
                None,
            )
            .unwrap()[0];
        let program = build(builder, vec![output]);

        // The view overlay records structural paths for every region. Only computation regions contribute accesses and
        // swap lowerings to the executable body.
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly)]);
        let summary = program.entry_region_ref().validate_kernel_body(&contract).unwrap();
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));

        let rule_swap = InstructionId::new(rule_region, 0);
        let deferred_swap = InstructionId::new(deferred_region, 0);
        assert_eq!(summary.path(rule_swap, 0), Some(&ArrayReferenceTransformPath::root()));
        assert_eq!(summary.path(deferred_swap, 0), Some(&ArrayReferenceTransformPath::root()));
        assert_eq!(summary.swap_lowering(rule_swap), None);
        assert_eq!(summary.swap_lowering(deferred_swap), None);
    }

    #[test]
    fn test_region_ref_validate_kernel_body_shared_region_diamond() {
        let mut leaf = TestBuilder::new();
        let target = leaf.add_input(reference_type([]));
        leaf.add_input(reference_type([]));
        let scalar = leaf.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        leaf.add_instruction(ReferenceWriteOperation::new(), vec![], vec![target, scalar], None).unwrap();
        let mut program = build(leaf, vec![]);

        // Each level binds the same child twice with opposite input orders. The leaf writes only its first reference,
        // which reaches both entry inputs through exponentially many paths in a linear number of regions.
        for _ in 0..32 {
            let mut level = TestBuilder::new();
            let left = level.add_input(reference_type([]));
            let right = level.add_input(reference_type([]));
            let predicate = level.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let shared = level.import_region(program.entry_region_ref());
            let condition = ConditionOperation::new();
            level.add_instruction(condition, vec![shared, shared], vec![predicate, left, right], None).unwrap();
            level.add_instruction(condition, vec![shared, shared], vec![predicate, right, left], None).unwrap();
            program = build(level, vec![]);
        }

        let writable = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly); 2]);
        let summary = program.entry_region_ref().validate_kernel_body(&writable).unwrap();
        let writes = BTreeSet::from([ReferenceAccessMode::Write]);
        assert_eq!(summary.parameter(0).unwrap().modes(), &writes);
        assert_eq!(summary.parameter(1).unwrap().modes(), &writes);

        let leaf_write = program
            .entry_region_ref()
            .instructions_in_closure()
            .find_map(|(id, instruction)| {
                (instruction.operation().name() == REFERENCE_WRITE_OPERATION_NAME).then_some(id)
            })
            .unwrap();

        let mixed = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadOnly),
        ]);

        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&mixed),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: leaf_write,
            }),
        );

        // When one access violates both declarations, the lower input index wins the tie.
        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly); 2]);
        assert_eq!(
            program.entry_region_ref().validate_kernel_body(&read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: leaf_write,
            }),
        );
    }
}
