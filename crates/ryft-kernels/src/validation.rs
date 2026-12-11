//! Validation of the reference accesses of kernel bodies, independent of any backend.
//!
//! A kernel declares how its body may access each array parameter.
//! [`RegionRefKernelValidationExtension::validate_kernel_body`] checks those declarations before the body is
//! retained, interpreted, or lowered. It returns a [`KernelReferenceSummary`] so that initialization analysis,
//! the host interpreter, and lowering can share access facts and swap classifications. Ordinary programs outside
//! kernels do not need these checks.
//!
//! # Preserved Reference Boundaries
//!
//! Array parameters enter the body as references. The body reads and updates them through ordinary reference
//! operations and transforms, and the kernel publishes the updated arrays at its outer boundary. Validation reuses
//! the [`ArrayReferenceAnalysis`] from the region's transform cache through [`RegionRef::reference_view_analysis`].
//! A [`KernelBoundaryContract`] holds one entry per body input. Each reference input has a [`KernelParameterAccess`]
//! declaration. All other inputs (e.g., grid coordinates and scalar prefetch values) have a [`None`] entry.
//!
//!   - A read-only input contains its entering value and publishes nothing, so the body may only read it.
//!   - A write-only input starts uninitialized and publishes its final value. The body may read elements after it has
//!     written them. Initialization analysis verifies that each such read follows a definite write.
//!   - A read-write input contains its entering value and publishes its final value.
//!
//! A [`ReferenceSwapOperation`](ryft_core::ReferenceSwapOperation) replaces the selected value of a reference and
//! returns its previous value. If no instruction in the region uses that result and the region does not return it,
//! the swap can omit the read and lower to a [`store`](KernelSwapLowering::Store). Otherwise, it must read the previous
//! value and lower to an [`exchange`](KernelSwapLowering::Exchange). [`KernelReferenceSummary::swap_lowering`] records
//! this decision for each swap, including swaps of local references.
//!
//! A kernel body can neither capture references from outside its inputs nor return a reference. The generic reference
//! analysis also prevents consumption of entering references. A nested call can bind captures explicitly through its
//! own inputs. Validation attributes accesses in a shared computation to every kernel input that can supply the
//! accessed reference. It classifies each swap in the region that contains it.
//!
//! Dormant [`RegionRole::Rule`] and [`RegionRole::DeferredRule`] regions contribute no accesses or swap lowerings.
//! The array view analysis still checks the layout of each reference access in those regions and records its path.
//!
//! # Local Storage and Initialization
//!
//! References allocated inside the body belong to no kernel input. The generic analysis checks their lifetimes and
//! prevents allocations from escaping nested regions. At the kernel boundary this module rejects all reference outputs,
//! including local allocations.
//!
//! [`ScratchOperation`](crate::ScratchOperation) allocates logically uninitialized storage. A valid
//! access declaration alone cannot establish that a read sees initialized data. The separate initialization check,
//! [`RegionRefKernelValidationExtension::validate_kernel_initialization`], checks reads of scratch storage
//! and write-only outputs, complete initialization of outputs, and the coverage and overlap of grid windows.
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::new`](crate::KernelDefinition::new) validates every kernel body before retaining it.
//!     The call operation derives the contract from its parameters through
//!     [`KernelCallOperation::boundary_contract`] and validates
//!     the attached body through its internal `validate_body` function. The definition keeps the resulting
//!     [`KernelReferenceSummary`].
//!   - [`RegionRefKernelValidationExtension::validate_kernel_body`] validates a body region against an explicit
//!     [`KernelBoundaryContract`] and returns its [`KernelReferenceSummary`], whose [`KernelParameterSummary`]
//!     entries report the access modes observed on each reference input.
//!   - [`RegionRefKernelValidationExtension::validate_kernel_initialization`] also checks initialization, completion
//!     protocols, output coverage and races for a concrete [`KernelCallOperation`].
//!   - [`KernelReferenceOperation`] identifies the old value output of swaps in an operation family.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayReferenceAnalysis, ArrayReferenceTransformPath, AtomId, Effects,
    InstructionId, ReferenceAccessMode, ReferenceAnalysis, ReferenceAnalysisError, ReferenceMemberType, ReferenceRoot,
    ReferenceViewAnalysisError, RegionRef, RegionRole, Typed, Value, ValueId,
};

use crate::calls::KernelCallOperation;
use crate::initialization::{KernelInitializationError, validated_kernel_references};
use crate::operations::{KernelExtension, KernelOperation, KernelReferenceOperation};

/// Failure to validate a kernel body against its [`KernelBoundaryContract`]. [`Self::Analysis`] wraps errors from
/// reference analysis, view validation, and kernel checks on reference uses and swap declarations. Boxing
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

    /// The input starts uninitialized and publishes its final value, and the body may perform every non-consuming
    /// access on it. An access that reads it must follow a definite write of the elements that it reads, which
    /// [`RegionRefKernelValidationExtension::validate_kernel_initialization`] checks.
    WriteOnly,

    /// The input contains its entering value and publishes its final value, and the body may perform every
    /// non-consuming access on it.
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

    /// Returns the declared access of the body input at `index`, or [`None`] when `index` is out of range.
    /// A `Some(None)` entry for an index within bounds denotes an ordinary non-reference input.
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

/// Lowering of one [`ReferenceSwapOperation`](ryft_core::ReferenceSwapOperation) or other swap inside a kernel body,
/// chosen by the liveness of its old value result.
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

    /// Returns every declared [`ReferenceAccessMode`] observed on the input, directly or inside nested regions,
    /// in [`ReferenceAccessMode`] declaration order. Swaps record [`ReferenceAccessMode::ReadWrite`] even when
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
    /// [`ReferenceAccessMode::AtomicAccumulate`]. Qualification waives the disjointness of parallel windows for such
    /// an input, and in exchange the input admits no other access (e.g., a plain read).
    #[inline]
    pub fn is_atomic_only(&self) -> bool {
        self.modes.len() == 1 && self.modes.contains(&ReferenceAccessMode::AtomicAccumulate)
    }
}

/// Result of [`RegionRefKernelValidationExtension::validate_kernel_body`], which holds the array view overlay of the
/// body together with the summary of each input and the lowering of every swap in the body.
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
    /// paths select complete roots. [`ArrayReferenceAnalysis::path`] also records the paths of structurally
    /// attached rule regions, even when those regions contribute no accesses to the kernel.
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

/// Validates a [`RegionRef`] against a kernel boundary or, for a concrete kernel body, its entire launch.
/// Boundary validation accepts any [`KernelReferenceOperation`] family. Initialization also needs the memory
/// semantics of each [`KernelOperation`] and the concrete constants of the body.
pub trait RegionRefKernelValidationExtension: Sized {
    /// Validates this region as a kernel body against the given [`KernelBoundaryContract`] and returns its
    /// [`KernelReferenceSummary`].
    ///
    /// The region's cached [`ArrayReferenceAnalysis`] first checks roots, lifetimes, and access paths with no captures
    /// at the kernel boundary. Validation then checks swap declarations and uses of consumed references in the active
    /// computation regions, visiting shared regions once. It classifies swaps using the instructions and outputs of
    /// their own region. Dormant rule regions contribute no uses.
    ///
    /// Next, the contract must declare an access for every reference input and only those inputs. The body may return
    /// ordinary values but no references. Finally, reads are the only accesses permitted on read-only inputs. Both
    /// write-only and read-write inputs admit every non-consuming access. [`Self::validate_kernel_initialization`]
    /// separately checks that each read of a write-only input follows a definite write of the elements it reads.
    ///
    /// # Errors
    ///
    /// Returns the first [`KernelValidationError`] in the validation order above, reporting instruction diagnostics in
    /// program order within each region. When a shared access violates multiple declarations, the diagnostic names the
    /// lowest affected input index.
    fn validate_kernel_body(
        self,
        contract: &KernelBoundaryContract,
    ) -> Result<KernelReferenceSummary, KernelValidationError>;

    /// Validates this body and the launch described by `call` before allocation or execution.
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
    #[inline]
    fn validate_kernel_initialization<'r, Extension: KernelExtension>(
        self,
        call: &KernelCallOperation,
        maximum_programs: usize,
    ) -> Result<(), KernelInitializationError>
    where
        Self: Into<RegionRef<'r, ArrayIrValue<Array>, KernelOperation<Extension>>>,
    {
        validated_kernel_references(self.into(), call, maximum_programs).map(|_| ())
    }
}

impl<V: Value<Type = ArrayIrType>, O: KernelReferenceOperation> RegionRefKernelValidationExtension
    for RegionRef<'_, V, O>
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

        Ok(KernelReferenceSummary { analysis, parameters, swap_lowerings })
    }
}

/// Checks swap declarations and reference uses that have no access effect (e.g., a window mask). Returns the
/// [`KernelSwapLowering`] of every swap in the active computation regions. The generic analysis already checks
/// the lifetimes of declared accesses and resolves all reference atoms to roots.
fn validate_reference_uses<V: Value<Type = ArrayIrType>, O: KernelReferenceOperation>(
    region: RegionRef<'_, V, O>,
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
            let effects = operation.effects();
            if let Some(output_index) = operation.swap_output_index() {
                let output = validate_swap_output(current, id, &effects, output_index, analysis)?;

                // Compute use information once, and only for regions containing a swap. Every instruction input
                // counts as a use, even when the consuming instruction's own outputs are dead.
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

            for (input_index, mode) in effects.reference_accesses() {
                if !mode.is_consuming() {
                    continue;
                }

                // The consuming input must be the only use of its root in this instruction, including aliases
                // passed to inputs that do not declare an access. Input order does not establish a lifetime order.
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

/// Returns the old value atom after checking that the swap's access and output agree with the selected view.
fn validate_swap_output<V: Value<Type = ArrayIrType>, O: KernelReferenceOperation>(
    region: RegionRef<'_, V, O>,
    id: InstructionId,
    effects: &Effects,
    output_index: usize,
    analysis: &ArrayReferenceAnalysis,
) -> Result<AtomId, KernelValidationError> {
    let instruction = &region.instructions()[id.index()];
    let message = if !effects.reference_accesses().eq([(0, ReferenceAccessMode::ReadWrite)]) {
        format!(
            "swap output {} requires a single `{}` reference access at input 0",
            output_index,
            ReferenceAccessMode::ReadWrite,
        )
    } else if let Some(&output) = instruction.outputs().get(output_index) {
        // The view analysis has checked the reference input and its path. For a read-write access it also rejects
        // dynamic indices that would introduce additional manual variation, so the path determines the exact type.
        let input_type = region.atoms()[instruction.inputs()[0].index()].r#type();
        let path = analysis.path(id, 0).unwrap();
        let expected = path.output_type(input_type.referent().unwrap()).unwrap();
        let actual = region.atoms()[output.index()].r#type();
        if actual.as_referent() == Some(&expected) {
            return Ok(output);
        }
        format!("swap output {output_index} has type `{actual}` but the selected reference value has type `{expected}`")
    } else {
        format!(
            "swap output {} is out of range for an application with {} outputs",
            output_index,
            instruction.outputs().len(),
        )
    };
    Err(ReferenceViewAnalysisError::Analysis(ReferenceAnalysisError::InvalidReferenceDeclaration {
        operation: instruction.operation().name(),
        instruction: id,
        message,
    })
    .into())
}

/// Locates the first direct access that violates a read-only declaration. Only the error path needs the binding
/// graph because the cached analysis already summarizes transitive modes for each input.
fn disallowed_access<V: Value<Type = ArrayIrType>, O: KernelReferenceOperation>(
    region: RegionRef<'_, V, O>,
    analysis: &ReferenceAnalysis,
    parameters: &[Option<KernelParameterSummary>],
) -> KernelValidationError {
    let mut bindings = BTreeMap::<ReferenceRoot, Vec<ReferenceRoot>>::new();
    for binding in analysis.region_input_bindings() {
        let nested = analysis.root_of(binding.input()).unwrap();
        bindings.entry(binding.root()).or_default().push(nested);
    }

    // A shared region can receive several body inputs at the same position. Propagate in input order so that
    // the lowest read-only input index wins a tie, and expand each root only once even along a diamond.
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
        ArrayIrOperation, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType,
        CallOperation, CaptureReference, ConditionOperation, DataType, EffectClasses, InputRegionProvenance,
        NothingSavable, Operation, Placeholder, Program, ProgramBuilder, ProgramError, REFERENCE_FREEZE_OPERATION_NAME,
        REFERENCE_SWAP_OPERATION_NAME, REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessDescriptor,
        ReferenceAccessOperation, ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceEffect,
        ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation, ReferenceSource,
        ReferenceSwapOperation, ReferenceType, ReferenceWriteOperation, RegionId, RegionInterface, RegionSlot,
        RematerializeOperation, ResidualPolicyReference, ScanOperation, TypeError, WhileOperation,
    };

    use crate::authoring::whole_array_parameter;
    use crate::calls::KernelError;
    use crate::grids::Grid;
    use crate::memory::{ScratchOperation, WINDOW_MASK_OPERATION_NAME, WindowMaskOperation};

    use super::*;

    /// Concrete core values for portable kernel validation fixtures.
    type TestValue = ArrayIrValue<Array>;

    /// Existing array IR operation family, including references and attached regions.
    type TestOperation = ArrayIrOperation<Array>;

    /// Core builder used by portable kernel validation fixtures.
    type TestBuilder = ProgramBuilder<TestValue, TestOperation>;

    /// A flat body with one value per input and output, including bodies with explicit reference captures.
    type TestProgram<V = TestValue, O = TestOperation> = Program<V, O, Vec<V>, Vec<V>>;

    /// Returns a scalar and a vector. Only the vector can hold the previous value of the swapped reference.
    /// Two reference inputs let tests vary the declared accesses while keeping the access layout valid.
    #[derive(Clone, Debug)]
    struct TestSwap {
        /// Accesses that the generic reference analysis sees.
        effects: Effects,

        /// Index of the output that the operation identifies as the previous value.
        output_index: usize,
    }

    impl TestSwap {
        /// Name used to identify the operation in validation errors.
        const NAME: &str = "test_swap";
    }

    impl Operation for TestSwap {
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
            Ok(vec![array_type([]), array_type([2])])
        }

        fn effects(&self) -> Cow<'_, Effects> {
            Cow::Borrowed(&self.effects)
        }
    }

    impl ReferenceAccessOperation for TestSwap {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            2
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            self.effects
                .reference_accesses()
                .any(|(index, _)| index == input_index)
                .then(|| ReferenceAccessDescriptor::new(&[], 2..2))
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

    impl KernelReferenceOperation for TestSwap {
        fn swap_output_index(&self) -> Option<usize> {
            Some(self.output_index)
        }
    }

    /// Models a single instruction that ends the lifetime of one reference and inspects another without
    /// declaring a memory access for the inspection.
    #[derive(Clone, Debug)]
    enum ConsumeAndInspectOperation {
        /// Creates a fresh reference that the current region may consume.
        Allocate,

        /// Consumes the reference at `consuming_index` and inspects the other input.
        ConsumeAt {
            /// Position of the consuming input in a pair of references.
            consuming_index: usize,
        },
    }

    impl ConsumeAndInspectOperation {
        /// Name of the local allocation in lifetime diagnostics.
        const ALLOCATE_NAME: &str = "allocate_local";

        /// Name of the instruction that inspects and consumes references.
        const CONSUME_NAME: &str = "consume_and_inspect";
    }

    impl Operation for ConsumeAndInspectOperation {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Allocate => Self::ALLOCATE_NAME,
                Self::ConsumeAt { .. } => Self::CONSUME_NAME,
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            match self {
                Self::Allocate => Ok(vec![reference_type([])]),
                Self::ConsumeAt { .. } => Ok(vec![]),
            }
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let effect = match self {
                Self::Allocate => ReferenceEffect::Allocate { output_index: 0 },
                Self::ConsumeAt { consuming_index } => {
                    ReferenceEffect::Access { input_index: *consuming_index, mode: ReferenceAccessMode::Consume }
                }
            };
            Cow::Owned(Effects::new(EffectClasses::NONE, vec![effect]).unwrap())
        }
    }

    impl ReferenceAccessOperation for ConsumeAndInspectOperation {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::Allocate => 0,
                Self::ConsumeAt { .. } => 2,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            match self {
                Self::Allocate => None,
                Self::ConsumeAt { consuming_index } => {
                    (input_index == *consuming_index).then(|| ReferenceAccessDescriptor::new(&[], 2..2))
                }
            }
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

    impl KernelReferenceOperation for ConsumeAndInspectOperation {}

    /// Seals a flat body with one placeholder for each input and each output.
    fn build<V: Value<Type = ArrayIrType>, O: Operation<Type = ArrayIrType>>(
        builder: ProgramBuilder<V, O>,
        outputs: Vec<AtomId>,
    ) -> TestProgram<V, O> {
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

    /// Reads a slice of the first vector and writes the scalar input to one element of the second. The third
    /// vector receives a read, an accumulation, and a swap whose previous value is unused.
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

    /// Selects one of two outputs as the declared old value of a vector swap. Only the vector output is live.
    fn validate_swap(
        effects: Vec<ReferenceEffect>,
        output_index: usize,
    ) -> Result<KernelReferenceSummary, KernelValidationError> {
        let mut builder = ProgramBuilder::<TestValue, TestSwap>::new();
        let first = builder.add_input(reference_type([2]));
        let second = builder.add_input(reference_type([2]));
        let swap = TestSwap { effects: Effects::new(EffectClasses::NONE, effects).unwrap(), output_index };
        let vector = builder.add_instruction(swap, vec![], vec![first, second], None).unwrap()[1];
        let body = build(builder, vec![vector]);
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite); 2]);
        body.entry_region_ref().validate_kernel_body(&contract)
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
        // Only the second parameter qualifies for overlapping parallel windows. A read or ordinary write to
        // the same root invalidates the guarantee, even when all its other accesses are atomic.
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
        // On a write-only input the first swap initializes the scalar. The next two observe its previous value,
        // once through an instruction input and once through the region output.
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
    fn test_region_ref_validate_kernel_body_nonzero_swap_output() {
        let access = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite };
        let summary = validate_swap(vec![access], 1).unwrap();
        assert_eq!(summary.swap_lowering(instruction_id(0, 0)), Some(KernelSwapLowering::Exchange));
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_invalid_swap_accesses() {
        let swap = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite };
        let other = ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::ReadWrite };
        let write = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write };
        let read = ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Read };
        for effects in [vec![], vec![other], vec![write], vec![write, other], vec![swap, read]] {
            assert_eq!(
                validate_swap(effects, 1),
                Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                    ReferenceAnalysisError::InvalidReferenceDeclaration {
                        operation: TestSwap::NAME,
                        instruction: instruction_id(0, 0),
                        message: "swap output 1 requires a single `read/write` reference access at input 0".to_owned(),
                    },
                ))),
            );
        }
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_out_of_bounds_swap_output_index() {
        let access = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite };
        assert_eq!(
            validate_swap(vec![access], 2),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: TestSwap::NAME,
                    instruction: instruction_id(0, 0),
                    message: "swap output 2 is out of range for an application with 2 outputs".to_owned(),
                },
            ))),
        );
    }

    #[test]
    fn test_region_ref_validate_kernel_body_rejects_mismatched_swap_output_type() {
        // A dead scalar result cannot be the previous value of the vector. Treating it as a store would drop a read.
        let access = ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite };
        assert_eq!(
            validate_swap(vec![access], 0),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: TestSwap::NAME,
                    instruction: instruction_id(0, 0),
                    message: "swap output 0 has type `f32[]` but the selected reference value has type `f32[2]`"
                        .to_owned(),
                },
            ))),
        );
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
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestOperation>::new();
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
        let mut builder = ProgramBuilder::<TestValue, KernelOperation>::new();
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
        let empty_branch = build(ProgramBuilder::<TestValue, KernelOperation>::new(), vec![]);
        let mut outer = ProgramBuilder::<TestValue, KernelOperation>::new();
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
        let mut branch = ProgramBuilder::<TestValue, KernelOperation>::new();
        let input = branch.add_input(reference_type([2]));
        let identity = build(branch, vec![input]);

        // Both branches forward the original allocation. Freezing it invalidates the distinct result atom too.
        let mut builder = ProgramBuilder::<TestValue, KernelOperation>::new();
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
        let contract = KernelBoundaryContract::new(vec![]);
        let mut builder = ProgramBuilder::<TestValue, ConsumeAndInspectOperation>::new();
        let first = builder.add_instruction(ConsumeAndInspectOperation::Allocate, vec![], vec![], None).unwrap()[0];

        // Input order gives no guarantee that the inspection happens before the consume.
        for consuming_index in [0, 1] {
            let mut same_root = builder.clone();
            let operation = ConsumeAndInspectOperation::ConsumeAt { consuming_index };
            same_root.add_instruction(operation, vec![], vec![first, first], None).unwrap();
            let program = build(same_root, vec![]);
            assert_eq!(
                program.entry_region_ref().validate_kernel_body(&contract),
                Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                    ReferenceAnalysisError::UseAfterConsume {
                        operation: ConsumeAndInspectOperation::CONSUME_NAME,
                        instruction: instruction_id(0, 1),
                        root: ReferenceRoot::Allocation { instruction: instruction_id(0, 0), output_index: 0 },
                        consumer: instruction_id(0, 1),
                        consumer_operation: ConsumeAndInspectOperation::CONSUME_NAME,
                    },
                ))),
            );
        }

        // Inspecting a different root in the same instruction is valid.
        let second = builder.add_instruction(ConsumeAndInspectOperation::Allocate, vec![], vec![], None).unwrap()[0];
        let operation = ConsumeAndInspectOperation::ConsumeAt { consuming_index: 0 };
        builder.add_instruction(operation, vec![], vec![first, second], None).unwrap();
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
                TestOperation::Condition(ConditionOperation::new()),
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
                TestOperation::While(WhileOperation::new().with_iteration_bound(2).unwrap()),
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
            .add_instruction(
                TestOperation::Scan(ScanOperation::new(0, 2usize)),
                vec![scan_region],
                vec![reference, stacked],
                None,
            )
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
        let mut callee = ProgramBuilder::<CaptureReference<ArrayIrType>, TestOperation>::new();
        callee.add_input(reference_type([]));
        let target = callee.add_input(reference_type([]));
        let captured = callee.add_constant(CaptureReference::new(0, reference_type([])));
        let loaded = callee.add_instruction(ReferenceReadOperation::new(), vec![], vec![captured], None).unwrap()[0];
        callee.add_instruction(ReferenceSwapOperation::new(), vec![], vec![target, loaded], None).unwrap();
        let callee = build(callee, vec![target, loaded]);

        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestOperation>::new();
        let callee_region = builder.import_region(callee.entry_region_ref());
        let source = builder.add_input(reference_type([]));
        let destination = builder.add_input(reference_type([]));
        let outputs = builder
            .add_instruction(
                TestOperation::Call(CallOperation::new(1)),
                vec![callee_region],
                vec![source, destination],
                None,
            )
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
                TestOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))),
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
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut body = ProgramBuilder::<TestValue, KernelOperation>::new();
        let source = body.add_input(call.parameters()[0].body_type());
        let target = body.add_input(call.parameters()[1].body_type());
        let value = body.add_instruction(ReferenceReadOperation::new(), vec![], vec![source], None).unwrap()[0];
        body.add_instruction(ReferenceSwapOperation::new(), vec![], vec![target, value], None).unwrap();
        let body = build(body, vec![]);

        let mut builder = ProgramBuilder::<TestValue, KernelOperation>::new();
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

        // The view overlay records structural paths for every region. Only computation regions contribute
        // accesses and swap lowerings to the executable body.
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

        // Each level binds the same child twice with opposite input orders. The leaf writes only its first
        // reference, which reaches both entry inputs through exponentially many paths in a linear number of regions.
        for _ in 0..32 {
            let mut level = TestBuilder::new();
            let left = level.add_input(reference_type([]));
            let right = level.add_input(reference_type([]));
            let predicate = level.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let shared = level.import_region(program.entry_region_ref());
            let condition = TestOperation::Condition(ConditionOperation::new());
            level
                .add_instruction(condition.clone(), vec![shared, shared], vec![predicate, left, right], None)
                .unwrap();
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

    #[test]
    fn test_region_ref_validate_kernel_initialization() {
        let output = whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let mut builder = ProgramBuilder::<TestValue, KernelOperation>::new();
        let reference = builder.add_input(output.body_type());
        let zero = builder.add_constant(TestValue::Array(Array::scalar(0i32).unwrap()));
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, zero], None)
            .unwrap();
        let body = build(builder, vec![]);
        let region = body.entry_region_ref();
        let call = KernelCallOperation::new(Grid::empty(), vec![output.clone()]).unwrap();
        assert_eq!(region.validate_kernel_initialization(&call, 0), Ok(()));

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
}
