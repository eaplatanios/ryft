//! Validation of the reference accesses of kernel bodies, independent of any backend.
//!
//! A kernel declares how its body may access each of its array parameters, and this module checks a body against that
//! declaration before the body is retained, interpreted, or lowered. The result is one validated
//! [`KernelReferenceSummary`] per body, so the interpreter, the initialization analysis, and lowering rely on the same
//! access facts and swap classifications instead of deriving them again. These checks run explicitly for kernel
//! validation and are not a standing lint on ordinary programs.
//!
//! # Preserved Reference Boundaries
//!
//! A kernel's array inputs enter its body as reference-typed region inputs. The body reads and mutates them through
//! ordinary reference operations and transforms, and the kernel then publishes updated arrays at its outer boundary.
//! Validation uses the [`ArrayReferenceAnalysis`] retained on the body region through
//! [`RegionRef::reference_view_analysis`] and shared with its transform cache, so a body validated twice is analyzed
//! once. A [`KernelBoundaryContract`] holds exactly one entry per body input, which is the declared
//! [`KernelParameterAccess`] of every reference-typed input and [`None`] for every other input (e.g., grid coordinates
//! and scalar prefetch values). The declared access determines which accesses the body may perform on its input.
//!
//!   - A read-only input contains its entering value and publishes nothing, so the body may only read it.
//!   - A write-only input starts uninitialized and publishes its final value, so the body may perform every access
//!     that does not consume it. Each access that reads it must follow a definite write of the elements that it reads,
//!     which the initialization analysis checks rather than this module.
//!   - A read-write input contains its entering value and publishes an updated result, so the body may perform every
//!     access that does not consume it.
//!
//! A [`ReferenceSwapOperation`](ryft_core::ReferenceSwapOperation) replaces the value of its reference and returns the
//! previous value. When that old value result is provably dead (i.e., no instruction of its region uses it and the
//! region does not return it), the swap never needs to read the reference and lowers as a plain store,
//! [`KernelSwapLowering::Store`]. A live old value result makes the swap a [`KernelSwapLowering::Exchange`], which
//! reads the reference. Every swap in the body is classified by this rule regardless of the reference it targets, and
//! [`KernelReferenceSummary::swap_lowering`] records the classification so that the initialization analysis and
//! lowering do not derive it again.
//!
//! Kernel bodies publish no references, capture no references, and never consume their inputs. The generic reference
//! analysis rejects reference-typed constants and consumption of entering roots before any kernel rule applies. Its
//! region access policies and root-only boundaries also cover nested control flow. An access inside a nested region is
//! attributed to every kernel input that the reference inputs of that region are bound to, and a nested swap is
//! classified by the liveness of its result in its own region.
//!
//! # Local Storage and Initialization
//!
//! References allocated inside the body denote no kernel input, so the declared accesses do not constrain them, while
//! the generic analysis enforces their lifetimes and prevents them from escaping. This includes scratch storage, which
//! [`ScratchOperation`](crate::memory::ScratchOperation) allocates logically uninitialized. The access check of this
//! module therefore proves neither that every read of scratch storage or of a write-only output follows a definite
//! write nor that every element of a write-only output is initialized. Definite initialization of scratch storage and
//! outputs, together with complete and disjoint publication through the grid windows of the parameters, is checked
//! separately by [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization).
//!
//! # Entry Points
//!
//!   - [`KernelDefinition::new`](crate::calls::KernelDefinition::new) validates every kernel body before retaining
//!     it. The call operation derives the contract from its parameters through
//!     [`KernelCallOperation::boundary_contract`](crate::calls::KernelCallOperation::boundary_contract) and validates
//!     the attached body through its crate-internal `validate_body` function. The definition keeps the resulting
//!     [`KernelReferenceSummary`].
//!   - [`validate_kernel_body`] validates any body region against an explicit [`KernelBoundaryContract`] and returns
//!     its [`KernelReferenceSummary`], whose [`KernelParameterSummary`] entries report the access modes observed on
//!     each reference-typed input.
//!   - [`KernelReferenceOperation`] identifies the old value result of the swaps of an operation family. It is
//!     implemented by [`ArrayIrOperation`] and by [`KernelOperation`](crate::operations::KernelOperation), which also
//!     recognizes masked swaps.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::sync::Arc;

use ryft_core::{
    ArrayIrOperation, ArrayIrType, ArrayReferenceAnalysis, ArrayReferenceTransform, ArrayReferenceTransformPath,
    ArrayType, AtomId, InstructionId, Operation, ReferenceAccessMode, ReferenceAccessOperation, ReferenceAnalysisError,
    ReferenceRoot, ReferenceViewAnalysisError, RegionId, RegionRef, RegionRole, Type, Typed, Value, ValueId,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Error produced by [`validate_kernel_body`] when a kernel body or its [`KernelBoundaryContract`] violates the kernel
/// boundary that preserves references.
///
/// Failures from the array view overlay or the generic reference analysis convert into [`Self::Analysis`], with the
/// [`ReferenceViewAnalysisError`] boxed to keep this error, and the kernel errors that embed it, compact. That covers
/// reference-typed constants (i.e., kernel bodies capture no references) and consumption of an entering kernel input,
/// both of which the generic lifetime and capture rules reject before any kernel-specific rule runs.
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

    #[error("kernel body output {output_index} is a reference; kernel bodies publish arrays only")]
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

/// Access that a kernel declares for one reference-typed input of its body.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KernelParameterAccess {
    /// The input contains its entering value and publishes nothing, so the body may only read it.
    ReadOnly,

    /// The input starts uninitialized and publishes its final value, and the body may perform every non-consuming
    /// access on it. An access that reads it must follow a definite write of the elements that it reads, which
    /// [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization) checks.
    WriteOnly,

    /// The input contains its entering value and publishes its final value, and the body may perform every
    /// non-consuming access on it.
    ReadWrite,
}

impl Display for KernelParameterAccess {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReadOnly => write!(formatter, "read-only"),
            Self::WriteOnly => write!(formatter, "write-only"),
            Self::ReadWrite => write!(formatter, "read-write"),
        }
    }
}

/// Declared accesses of one kernel body, with exactly one entry per body input, which is [`Some`] for every
/// reference-typed input and [`None`] for every ordinary array or scalar input. [`validate_kernel_body`] checks the
/// declaration against the body.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelBoundaryContract {
    /// Declared access per body input.
    parameters: Vec<Option<KernelParameterAccess>>,
}

impl KernelBoundaryContract {
    /// Creates a new [`KernelBoundaryContract`] from the declared access of each body input, in input order. The
    /// declaration is checked against a body only by [`validate_kernel_body`].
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

    /// Returns the declared access of the body input at `index`, or [`None`] when `index` is out of range. An in-range
    /// `Some(None)` entry denotes an ordinary non-reference input.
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

/// Validated facts about one reference-typed kernel input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelParameterSummary {
    /// [`ReferenceRoot`] of the input in the body region.
    root: ReferenceRoot,

    /// Declared [`KernelParameterAccess`] of the input.
    access: KernelParameterAccess,

    /// Every [`ReferenceAccessMode`] observed on the input, directly or inside nested regions.
    modes: BTreeSet<ReferenceAccessMode>,

    /// Whether any observed access mutates the input.
    mutated: bool,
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

    /// Returns every [`ReferenceAccessMode`] observed on the input, directly or inside nested regions, in
    /// [`ReferenceAccessMode`] declaration order.
    #[inline]
    pub fn modes(&self) -> &BTreeSet<ReferenceAccessMode> {
        &self.modes
    }

    /// Returns whether any observed access writes, swaps, or accumulates into the input.
    #[inline]
    pub fn is_mutated(&self) -> bool {
        self.mutated
    }
}

/// Result of [`validate_kernel_body`], which holds the array view overlay of the body together with the summary of each
/// input and the lowering of every swap in the body.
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
    /// paths select complete roots. Refer to the documentation of [`ArrayReferenceAnalysis::path`] for more
    /// information.
    #[inline]
    pub fn path(&self, instruction: InstructionId, input_index: usize) -> Option<&ArrayReferenceTransformPath> {
        self.analysis.path(instruction, input_index)
    }

    /// Returns the [`KernelSwapLowering`] of the swap at `instruction`, or [`None`] when that instruction is not a
    /// swap of the body closure.
    #[inline]
    pub fn swap_lowering(&self, instruction: InstructionId) -> Option<KernelSwapLowering> {
        self.swap_lowerings.get(&instruction).copied()
    }
}

/// Reference semantics of an operation family that kernel boundary validation needs beyond its reference accesses.
/// Implementations identify an old value result only for a swap whose first reference input is read and replaced, and
/// the result index must exist and denote exactly that previous value. Ordinary read-write operations and
/// unrecognized extensions return [`None`].
pub trait KernelReferenceOperation:
    ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>
{
    /// Returns the index of the old value output of a swap, which allows dead results to be classified as stores.
    #[inline]
    fn swap_output_index(&self) -> Option<usize> {
        None
    }
}

impl<A: Value<Type = ArrayType>> KernelReferenceOperation for ArrayIrOperation<A> {
    #[inline]
    fn swap_output_index(&self) -> Option<usize> {
        matches!(self, Self::ReferenceSwap(_)).then_some(0)
    }
}

/// Validates the kernel body `region` against `contract` and returns its [`KernelReferenceSummary`].
///
/// The body's [`ArrayReferenceAnalysis`] is obtained through the cached [`RegionRef::reference_view_analysis`] accessor
/// under an empty capture scope, so every reference-typed constant is rejected and a body validated twice is analyzed
/// once. The contract must declare exactly one entry per body input, [`Some`] for every reference-typed input and
/// [`None`] for every other input. The body may publish no reference and may not consume an input. Every access
/// observed on a reference input, directly or inside nested regions, must be admitted by its declared access. A
/// read-only input admits reads only, and write-only and read-write inputs admit every non-consuming access. Whether a
/// read of a write-only input follows a definite write is checked by
/// [`validate_kernel_initialization`](crate::initialization::validate_kernel_initialization), not here. Every swap in
/// the body is classified as [`KernelSwapLowering::Store`] when its old value result is provably dead (i.e., not used
/// by any instruction of its region and not a region output) and as [`KernelSwapLowering::Exchange`] otherwise,
/// regardless of the reference it targets.
///
/// # Parameters
///
///   - `region`: Borrowed kernel body [`RegionRef`] whose computation closure is validated.
///   - `contract`: Declared [`KernelBoundaryContract`] for the inputs of `region`.
///
/// # Errors
///
/// Returns the first [`KernelValidationError`] in the order above, and reports access violations in program order
/// within each region.
pub fn validate_kernel_body<V: Value<Type = ArrayIrType>, O: KernelReferenceOperation>(
    region: RegionRef<'_, V, O>,
    contract: &KernelBoundaryContract,
) -> Result<KernelReferenceSummary, KernelValidationError> {
    // Kernel bodies capture no references, so no constant names a capture and every reference-typed constant is
    // rejected by the generic analysis. The overlay is the retained one on the region, keyed by the capture count.
    let analysis = region.reference_view_analysis(0)?;
    let generic = analysis.analysis();
    let entry = region.id();

    // Non-access reference inputs such as `window_mask` declare no `ReferenceEffect::Access`, so check every
    // reachable computation region in program order to ensure no reference atom is passed after its root was consumed.
    let mut visited_regions = BTreeSet::from([entry]);
    let mut pending_regions = vec![entry];
    while let Some(region_id) = pending_regions.pop() {
        let current = region.with_id(region_id).unwrap();
        let mut consumed = BTreeMap::<ReferenceRoot, (InstructionId, &'static str)>::new();
        for (index, instruction) in current.instructions().iter().enumerate() {
            let id = InstructionId::new(region_id, index);
            let operation = instruction.operation();
            for &atom in instruction.inputs() {
                if current.atoms()[atom.index()].r#type().is_reference()
                    && let Some(root) = generic.root_of(ValueId::new(region_id, atom))
                    && let Some(&(consumer, consumer_operation)) = consumed.get(&root)
                {
                    return Err(ReferenceViewAnalysisError::Analysis(ReferenceAnalysisError::UseAfterConsume {
                        operation: operation.name(),
                        instruction: id,
                        root,
                        consumer,
                        consumer_operation,
                    })
                    .into());
                }
            }
            for (input_index, mode) in operation.effects().reference_accesses() {
                if mode.is_consuming() {
                    let atom = instruction.inputs()[input_index];
                    if let Some(root) = generic.root_of(ValueId::new(region_id, atom)) {
                        consumed.insert(root, (id, operation.name()));
                    }
                }
            }
            let attached = instruction
                .regions()
                .iter()
                .copied()
                .enumerate()
                .filter(|&(region_index, _)| {
                    !matches!(operation.region_role(region_index), Some(RegionRole::Rule | RegionRole::DeferredRule))
                })
                .map(|(_, attached_id)| attached_id)
                .collect::<Vec<_>>();
            for attached_id in attached.into_iter().rev() {
                if visited_regions.insert(attached_id) {
                    pending_regions.push(attached_id);
                }
            }
        }
    }

    let inputs = region.input_ids();
    if contract.parameters.len() != inputs.len() {
        return Err(KernelValidationError::ParameterCountMismatch {
            expected: inputs.len(),
            actual: contract.parameters.len(),
        });
    }

    let mut parameters = Vec::with_capacity(inputs.len());
    let mut accesses_by_root = BTreeMap::new();
    for (input_index, (input, access)) in inputs.iter().zip(contract.parameters.iter()).enumerate() {
        let root = ReferenceRoot::RegionInput { region: entry, input_index };
        let is_reference = generic.root_of(ValueId::new(entry, *input)).is_some();
        match (is_reference, *access) {
            (true, Some(access)) => {
                accesses_by_root.insert(root, (input_index, access));
                parameters.push(Some(KernelParameterSummary {
                    root,
                    access,
                    modes: generic.access_modes_for(root).collect(),
                    mutated: generic.is_mutated(root),
                }));
            }
            (true, None) => return Err(KernelValidationError::UndeclaredReferenceParameter { input_index }),
            (false, Some(access)) => return Err(KernelValidationError::NonReferenceParameter { input_index, access }),
            (false, None) => parameters.push(None),
        }
    }
    if let Some(output_index) = generic.output_roots().iter().position(Option::is_some) {
        return Err(KernelValidationError::ReferenceOutput { output_index });
    }

    // Direct accesses inside nested regions are recorded against the nested region's own inputs, which the bindings map
    // back to the roots they denote in the attaching region. Following the bindings up to the body region yields the
    // kernel inputs an access reaches. A shared region attached with different reference inputs reaches all of them.
    let mut bindings = BTreeMap::<ReferenceRoot, BTreeSet<ReferenceRoot>>::new();
    for binding in generic.region_input_bindings() {
        // Bound inputs are reference-typed inputs of the attached region, which the analysis resolved before recording
        // the binding.
        let nested = generic.root_of(binding.input()).unwrap();
        bindings.entry(nested).or_default().insert(binding.root());
    }

    let mut swap_lowerings = BTreeMap::new();
    for access in generic.access_modes() {
        let instruction = access.instruction();
        // The generic analysis resolved every attached region of the closure, so the lookup cannot fail here.
        let containing = region.with_id(instruction.region()).unwrap();
        let operation = containing.instructions()[instruction.index()].operation();
        let mode = access.mode();
        if access.input_index() == 0
            && mode == ReferenceAccessMode::ReadWrite
            && let Some(output_index) = operation.swap_output_index()
            && let Some(&old_value) = containing.instructions()[instruction.index()].outputs().get(output_index)
        {
            let lowering =
                if is_dead(containing, old_value) { KernelSwapLowering::Store } else { KernelSwapLowering::Exchange };
            swap_lowerings.insert(instruction, lowering);
        }
        let mut kernel_roots = BTreeSet::new();
        let mut visited = BTreeSet::new();
        entry_roots(access.root(), entry, &bindings, &mut visited, &mut kernel_roots);
        for root in kernel_roots {
            // Every root of the body region is a reference-typed input and therefore has a declared access.
            let (input_index, declared) = accesses_by_root[&root];
            // A write-only input admits the same accesses as a read-write input, including reads of its own writes.
            // This is sound because the definite initialization analysis of `validate_kernel_initialization` starts
            // every write-only root empty and rejects each read, exchanging swap, and accumulation that is not preceded
            // by a definite write of the elements that it reads, so a body never observes the undefined entering
            // contents of a write-only input.
            let admitted = match declared {
                KernelParameterAccess::ReadOnly => mode == ReferenceAccessMode::Read,
                KernelParameterAccess::WriteOnly | KernelParameterAccess::ReadWrite => !mode.is_consuming(),
            };
            if !admitted {
                return Err(KernelValidationError::DisallowedAccess {
                    input_index,
                    access: declared,
                    mode,
                    operation: operation.name(),
                    instruction,
                });
            }
        }
    }

    Ok(KernelReferenceSummary { analysis, parameters, swap_lowerings })
}

/// Returns whether `atom` is provably dead in `region`, which means that no instruction of the region uses it and the
/// region does not return it.
fn is_dead<V: Value, O: Operation<Type = V::Type>>(region: RegionRef<'_, V, O>, atom: AtomId) -> bool {
    !region.output_ids().contains(&atom)
        && !region.instructions().iter().any(|instruction| instruction.inputs().contains(&atom))
}

/// Collects into `kernel_roots` the roots of the body region `entry` that `root` denotes, following nested region
/// input bindings upward while visiting each intermediate root at most once. Allocations local to the body or to a
/// nested region denote no kernel input.
fn entry_roots(
    root: ReferenceRoot,
    entry: RegionId,
    bindings: &BTreeMap<ReferenceRoot, BTreeSet<ReferenceRoot>>,
    visited: &mut BTreeSet<ReferenceRoot>,
    kernel_roots: &mut BTreeSet<ReferenceRoot>,
) {
    if !visited.insert(root) {
        return;
    }
    match root {
        ReferenceRoot::RegionInput { region, .. } if region == entry => {
            kernel_roots.insert(root);
        }
        ReferenceRoot::RegionInput { .. } => {
            for caller in bindings.get(&root).into_iter().flatten() {
                entry_roots(*caller, entry, bindings, visited, kernel_roots);
            }
        }
        ReferenceRoot::Allocation { .. } => {}
        ReferenceRoot::Constant { .. } => unreachable!("kernel reference analysis requires lifted captures"),
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrValue, ArrayReferenceTransformIndex, ArraySliceAxis, CaptureReference, ConditionOperation,
        DataType, EffectClasses, Effects, Placeholder, Program, ProgramBuilder, ProgramError,
        REFERENCE_FREEZE_OPERATION_NAME, REFERENCE_READ_OPERATION_NAME, REFERENCE_SWAP_OPERATION_NAME,
        REFERENCE_WRITE_OPERATION_NAME, ReferenceAccessDescriptor, ReferenceAddUpdateOperation, ReferenceEffect,
        ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation, ReferenceSource,
        ReferenceSwapOperation, ReferenceType, ReferenceWriteOperation, RegionInterface, TypeError,
    };

    use crate::memory::{ScratchOperation, WINDOW_MASK_OPERATION_NAME, WindowMaskOperation};
    use crate::operations::KernelOperation;

    use super::*;

    /// Concrete core values for portable kernel validation fixtures.
    type TestValue = ArrayIrValue<Array>;

    /// Existing array IR operation family, including references and attached regions.
    type TestOperation = ArrayIrOperation<Array>;

    /// Core builder used by portable kernel validation fixtures.
    type TestBuilder = ProgramBuilder<TestValue, TestOperation>;

    /// Flat portable kernel body containing concrete core constants.
    type TestProgram = Program<TestValue, TestOperation, Vec<TestValue>, Vec<TestValue>>;

    /// Identifies an instruction in a fixture's numbered region.
    fn id(region: usize, index: usize) -> InstructionId {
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

    /// Builds the representative accepted body shared by the summary accessor tests. It slices and reads a read-only
    /// vector, writes a write-only vector through an element view, and reads, accumulates into, and swaps a read-write
    /// vector with a dead old value, and it takes one ordinary scalar input after the three vectors.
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
                Vec::new(),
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
                Vec::new(),
                vec![write_only, scalar],
                None,
            )
            .unwrap();
        let current =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![read_write], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![read_write, current], None)
            .unwrap();
        builder
            .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![read_write, current], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![snapshot], vec![Placeholder; 4], vec![Placeholder])
            .unwrap();
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadWrite),
            None,
        ]);
        (program, contract)
    }

    /// Builds a body with one rank-0 reference input, one scalar input, and one swap of that reference. The old value
    /// result of the swap is unused when `use_old_value` is `None`, used by a later write when it is `Some(false)`, and
    /// returned as a region output when it is `Some(true)`.
    fn swapping_body(use_old_value: Option<bool>) -> TestProgram {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let old_value = builder
            .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![reference, scalar], None)
            .unwrap()[0];
        let outputs = match use_old_value {
            None => Vec::new(),
            Some(false) => {
                builder
                    .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, old_value], None)
                    .unwrap();
                Vec::new()
            }
            Some(true) => vec![old_value],
        };
        let output_structure = vec![Placeholder; outputs.len()];
        builder
            .build::<Vec<TestValue>, Vec<TestValue>>(outputs, vec![Placeholder; 2], output_structure)
            .unwrap()
    }

    #[test]
    fn test_kernel_validation_error() {
        assert_eq!(
            KernelValidationError::from(ReferenceViewAnalysisError::InvalidAccess {
                instruction: id(0, 1),
                input_index: 0,
                message: "missing transform descriptor".to_owned(),
            })
            .to_string(),
            "invalid reference access at ^0[1] input 0: missing transform descriptor",
        );
        assert_eq!(
            KernelValidationError::ParameterCountMismatch { expected: 3, actual: 2 }.to_string(),
            "kernel boundary contract declares 2 parameters but the kernel body has 3 inputs",
        );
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
            "kernel body output 0 is a reference; kernel bodies publish arrays only",
        );
        assert_eq!(
            KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::WriteOnly,
                mode: ReferenceAccessMode::ReadWrite,
                operation: REFERENCE_SWAP_OPERATION_NAME,
                instruction: id(0, 2),
            }
            .to_string(),
            format!(
                "operation `{REFERENCE_SWAP_OPERATION_NAME}` at ^0[2] performs a `read/write` access on kernel input \
                 1, which the boundary contract declares write-only",
            ),
        );
    }

    #[test]
    fn test_kernel_parameter_access() {
        for (access, display, debug, serialized) in [
            (KernelParameterAccess::ReadOnly, "read-only", "ReadOnly", "\"ReadOnly\""),
            (KernelParameterAccess::WriteOnly, "write-only", "WriteOnly", "\"WriteOnly\""),
            (KernelParameterAccess::ReadWrite, "read-write", "ReadWrite", "\"ReadWrite\""),
        ] {
            assert_eq!(access.to_string(), display);
            assert_eq!(format!("{access:?}"), debug);
            let encoded = serde_json::to_string(&access).unwrap();
            assert_eq!(encoded, serialized);
            assert_eq!(serde_json::from_str::<KernelParameterAccess>(&encoded).unwrap(), access);
        }
        assert!(serde_json::from_str::<KernelParameterAccess>("\"Unknown\"").is_err());
        assert!(KernelParameterAccess::ReadOnly < KernelParameterAccess::WriteOnly);
        assert!(KernelParameterAccess::WriteOnly < KernelParameterAccess::ReadWrite);
        let accesses = HashMap::from([(KernelParameterAccess::ReadOnly, 0usize)]);
        assert_eq!(accesses.get(&KernelParameterAccess::ReadOnly), Some(&0));
        assert_eq!(accesses.get(&KernelParameterAccess::WriteOnly), None);
    }

    #[test]
    fn test_kernel_boundary_contract_new() {
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(contract.parameters(), &[Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(KernelBoundaryContract::new(Vec::new()).parameters(), &[]);
        let contracts = HashMap::from([(contract.clone(), "read-only input")]);
        assert_eq!(
            contracts.get(&KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None])),
            Some(&"read-only input"),
        );
        assert_eq!(contracts.get(&KernelBoundaryContract::new(Vec::new())), None);
    }

    #[test]
    fn test_kernel_boundary_contract_len() {
        assert_eq!(KernelBoundaryContract::new(Vec::new()).len(), 0);
        assert_eq!(KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]).len(), 2);
    }

    #[test]
    fn test_kernel_boundary_contract_is_empty() {
        assert!(KernelBoundaryContract::new(Vec::new()).is_empty());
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
    fn test_kernel_parameter_summary_root() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.parameter(2).unwrap().root(), input_root(0, 2));
    }

    #[test]
    fn test_kernel_parameter_summary_access() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.parameter(2).unwrap().access(), KernelParameterAccess::ReadWrite);
    }

    #[test]
    fn test_kernel_parameter_summary_modes() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(
            summary.parameter(2).unwrap().modes(),
            &BTreeSet::from([
                ReferenceAccessMode::Read,
                ReferenceAccessMode::ReadWrite,
                ReferenceAccessMode::Accumulate,
            ]),
        );
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Read]));
    }

    #[test]
    fn test_kernel_parameter_summary_is_mutated() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert!(summary.parameter(2).unwrap().is_mutated());
        assert!(!summary.parameter(0).unwrap().is_mutated());
    }

    #[test]
    fn test_kernel_reference_summary() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary, summary.clone());

        let (other_program, other_contract) = accepted_body();
        let other_summary = validate_kernel_body(other_program.entry_region_ref(), &other_contract).unwrap();
        assert_eq!(summary, other_summary);

        let widened_contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadWrite),
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadWrite),
            None,
        ]);
        let widened_summary = validate_kernel_body(program.entry_region_ref(), &widened_contract).unwrap();
        assert_ne!(summary, widened_summary);

        let store_program = swapping_body(None);
        let exchange_program = swapping_body(Some(false));
        let swap_contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        assert_ne!(
            validate_kernel_body(store_program.entry_region_ref(), &swap_contract).unwrap(),
            validate_kernel_body(exchange_program.entry_region_ref(), &swap_contract).unwrap(),
        );

        assert_eq!(
            format!("{summary:?}"),
            format!(
                "KernelReferenceSummary {{ analysis: {:?}, parameters: {:?}, swap_lowerings: {:?} }}",
                summary.analysis(),
                summary.parameters(),
                BTreeMap::from([(id(0, 4), KernelSwapLowering::Store)]),
            ),
        );
    }

    #[test]
    fn test_kernel_reference_summary_analysis() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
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
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.parameter(0).map(KernelParameterSummary::access), Some(KernelParameterAccess::ReadOnly));
        assert_eq!(summary.parameter(1).map(KernelParameterSummary::access), Some(KernelParameterAccess::WriteOnly));
        assert_eq!(summary.parameter(2).map(KernelParameterSummary::access), Some(KernelParameterAccess::ReadWrite));
        assert_eq!(summary.parameter(3), None);
        assert_eq!(summary.parameter(4), None);
    }

    #[test]
    fn test_kernel_reference_summary_parameters() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(
            summary.parameters(),
            &[
                Some(KernelParameterSummary {
                    root: input_root(0, 0),
                    access: KernelParameterAccess::ReadOnly,
                    modes: BTreeSet::from([ReferenceAccessMode::Read]),
                    mutated: false,
                }),
                Some(KernelParameterSummary {
                    root: input_root(0, 1),
                    access: KernelParameterAccess::WriteOnly,
                    modes: BTreeSet::from([ReferenceAccessMode::Write]),
                    mutated: true,
                }),
                Some(KernelParameterSummary {
                    root: input_root(0, 2),
                    access: KernelParameterAccess::ReadWrite,
                    modes: BTreeSet::from([
                        ReferenceAccessMode::Read,
                        ReferenceAccessMode::ReadWrite,
                        ReferenceAccessMode::Accumulate,
                    ]),
                    mutated: true,
                }),
                None,
            ],
        );
    }

    #[test]
    fn test_kernel_reference_summary_path() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.path(id(0, 2), 0), Some(&ArrayReferenceTransformPath::root()));
        assert_eq!(
            summary.path(id(0, 0), 0).map(|path| path.transforms().cloned().collect::<Vec<_>>()),
            Some(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]),
        );
        assert_eq!(
            summary.path(id(0, 1), 0).map(|path| path.transforms().cloned().collect::<Vec<_>>()),
            Some(vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }]),
        );
        assert_eq!(summary.path(id(0, 1), 1), None);
        assert_eq!(summary.path(id(0, 0), 1), None);
    }

    #[test]
    fn test_kernel_reference_summary_path_folded_accesses() {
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
        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        let region = program.entry();
        let first = summary.path(InstructionId::new(region, 0), 0).unwrap();
        assert_eq!(first.transforms().cloned().collect::<Vec<_>>(), vec![dynamic]);
        assert_eq!(first.bound_transforms()[0].bindings(), &[ValueId::new(region, index)]);
        assert_eq!(
            summary.path(InstructionId::new(region, 1), 0).unwrap().transforms().cloned().collect::<Vec<_>>(),
            vec![slice],
        );
        assert_eq!(summary.path(InstructionId::new(region, 0), 1), None);
    }

    #[test]
    fn test_kernel_reference_summary_swap_lowering() {
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 4)), Some(KernelSwapLowering::Store));
        assert_eq!(summary.swap_lowering(id(0, 3)), None);
        assert_eq!(summary.swap_lowering(id(1, 0)), None);
    }

    #[test]
    fn test_array_ir_operation_swap_output_index() {
        let swap = ArrayIrOperation::<Array>::from(ReferenceSwapOperation::new());
        let read = ArrayIrOperation::<Array>::from(ReferenceReadOperation::new());
        assert_eq!(swap.name(), REFERENCE_SWAP_OPERATION_NAME);
        assert_eq!(swap.swap_output_index(), Some(0));
        assert_eq!(read.name(), REFERENCE_READ_OPERATION_NAME);
        assert_eq!(read.swap_output_index(), None);
    }

    #[test]
    fn test_validate_kernel_body() {
        // Read-only, write-only, and read-write inputs each admit exactly the accesses the accepted body performs
        // on them, the ordinary scalar input carries no summary, and no reference reaches the boundary.
        let (program, contract) = accepted_body();
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.parameters().len(), 4);
        assert_eq!(summary.parameter(0).map(KernelParameterSummary::root), Some(input_root(0, 0)));
        assert_eq!(summary.parameter(1).map(KernelParameterSummary::root), Some(input_root(0, 1)));
        assert_eq!(summary.parameter(2).map(KernelParameterSummary::root), Some(input_root(0, 2)));
        assert_eq!(summary.parameter(3), None);
        assert_eq!(summary.analysis().analysis().output_roots(), &[None]);
        assert_eq!(summary.swap_lowering(id(0, 4)), Some(KernelSwapLowering::Store));
    }

    #[test]
    fn test_validate_kernel_body_lowers_swaps_by_result_liveness() {
        // A swap whose old value is dead is a store and is admitted on a write-only input.
        let program = swapping_body(None);
        let write_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly), None]);
        let summary = validate_kernel_body(program.entry_region_ref(), &write_only).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), Some(KernelSwapLowering::Store));
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::ReadWrite]));

        // A swap whose old value feeds a later instruction is an exchange, which write-only and read-write inputs both
        // admit because the initialization analysis orders its read after a definite write.
        let program = swapping_body(Some(false));
        let summary = validate_kernel_body(program.entry_region_ref(), &write_only).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), Some(KernelSwapLowering::Exchange));
        let read_write = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        let summary = validate_kernel_body(program.entry_region_ref(), &read_write).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), Some(KernelSwapLowering::Exchange));

        // A swap whose old value is a region output is likewise an exchange.
        let program = swapping_body(Some(true));
        let summary = validate_kernel_body(program.entry_region_ref(), &write_only).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), Some(KernelSwapLowering::Exchange));
        let summary = validate_kernel_body(program.entry_region_ref(), &read_write).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), Some(KernelSwapLowering::Exchange));
    }

    #[test]
    fn test_validate_kernel_body_rejects_parameter_count_mismatch() {
        let (program, _) = accepted_body();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly)]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::ParameterCountMismatch { expected: 4, actual: 1 }),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_undeclared_reference_parameters() {
        let (program, _) = accepted_body();
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            None,
            Some(KernelParameterAccess::ReadWrite),
            None,
        ]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::UndeclaredReferenceParameter { input_index: 1 }),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_non_reference_parameters() {
        let (program, _) = accepted_body();
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::ReadOnly),
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadWrite),
            Some(KernelParameterAccess::ReadOnly),
        ]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::NonReferenceParameter {
                input_index: 3,
                access: KernelParameterAccess::ReadOnly,
            }),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_reference_outputs() {
        // Publishing either a reference input or a local allocation of the body is rejected. The local allocation stays
        // legal otherwise, because the kernel rule concerns the boundary and not local state.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let local = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![scalar, local, reference],
                vec![Placeholder; 2],
                vec![Placeholder; 3],
            )
            .unwrap();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::ReferenceOutput { output_index: 1 }),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_consumed_parameters() {
        // Consuming an input violates the generic lifetime rule for external roots before any kernel rule applies.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let frozen =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let contract = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite)]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::ExternalReferenceConsumption {
                    operation: REFERENCE_FREEZE_OPERATION_NAME,
                    instruction: id(0, 0),
                    root: input_root(0, 0),
                    external_source: ReferenceSource::Input { index: 0 },
                },
            ))),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_reference_constants() {
        // Kernel bodies capture no references, so a captured reference constant names no capture in the body's empty
        // capture scope.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestOperation>::new();
        let captured = builder.add_constant(CaptureReference::new(0, reference_type([])));
        let snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![captured], None).unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![snapshot],
                Vec::new(),
                vec![Placeholder],
            )
            .unwrap();
        let contract = KernelBoundaryContract::new(Vec::new());
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &contract),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::InvalidReferenceCapture {
                    region: RegionId::new(0),
                    atom: AtomId::new(0),
                    capture_index: 0,
                    capture_count: 0,
                },
            ))),
        );
    }

    #[test]
    fn test_validate_kernel_body_rejects_disallowed_accesses() {
        // Writing a read-only input is rejected, naming the instruction. Write-only and read-write inputs admit both
        // accesses, and the initialization analysis orders the read of a write-only input after its write.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, scalar], None)
            .unwrap();
        let snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: id(0, 0),
            }),
        );
        let write_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly), None]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &write_only).map(|summary| summary.parameters().to_vec()),
            Ok(vec![
                Some(KernelParameterSummary {
                    root: input_root(0, 0),
                    access: KernelParameterAccess::WriteOnly,
                    modes: BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]),
                    mutated: true,
                }),
                None,
            ]),
        );
        let read_write = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadWrite), None]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &read_write).map(|summary| summary.parameters().to_vec()),
            Ok(vec![
                Some(KernelParameterSummary {
                    root: input_root(0, 0),
                    access: KernelParameterAccess::ReadWrite,
                    modes: BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]),
                    mutated: true,
                }),
                None,
            ]),
        );
    }

    #[test]
    fn test_validate_kernel_body_validates_nested_conditions() {
        // Both branches write the write-only input through the condition's root-only boundary, and the swap inside
        // the false branch is classified by that branch's own liveness.
        let make_branch = |swap: bool| {
            let mut branch = TestBuilder::new();
            let reference = branch.add_input(reference_type([]));
            let scalar = branch.add_input(array_type([]));
            let operation = if swap {
                TestOperation::ReferenceSwap(ReferenceSwapOperation::new())
            } else {
                TestOperation::ReferenceWrite(ReferenceWriteOperation::new())
            };
            branch.add_instruction(operation, Vec::new(), vec![reference, scalar], None).unwrap();
            branch
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![scalar], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let mut builder = TestBuilder::new();
        let true_branch = builder.import_region(make_branch(false).entry_region_ref());
        let false_branch = builder.import_region(make_branch(true).entry_region_ref());
        let predicate = builder.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let reference = builder.add_input(reference_type([]));
        let scalar = builder.add_input(array_type([]));
        let forwarded = builder
            .add_instruction(
                TestOperation::Condition(ConditionOperation::new()),
                vec![true_branch, false_branch],
                vec![predicate, reference, scalar],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![forwarded], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();

        let write_only = KernelBoundaryContract::new(vec![None, Some(KernelParameterAccess::WriteOnly), None]);
        let summary = validate_kernel_body(program.entry_region_ref(), &write_only).unwrap();
        assert_eq!(
            summary.parameter(1).unwrap().modes(),
            &BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::ReadWrite]),
        );
        assert!(summary.parameter(1).unwrap().is_mutated());
        assert_eq!(summary.swap_lowering(id(1, 0)), Some(KernelSwapLowering::Store));
        assert_eq!(summary.path(id(0, 0), 0), Some(&ArrayReferenceTransformPath::root()));
        assert_eq!(summary.path(id(1, 0), 0), Some(&ArrayReferenceTransformPath::root()));

        // The nested writes are attributed to the input, so a read-only declaration is rejected at the branch
        // instruction that performs the first write.
        let read_only = KernelBoundaryContract::new(vec![None, Some(KernelParameterAccess::ReadOnly), None]);
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 1,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation: REFERENCE_WRITE_OPERATION_NAME,
                instruction: id(0, 0),
            }),
        );
    }

    #[test]
    fn test_validate_kernel_body_swap_lowering_requires_first_input() {
        // An operation whose `ReadWrite` access is on input 1 rather than input 0 must not be lowered as a swap store
        // even if `swap_output_index` returns `Some(0)`.
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        struct SecondInputReadWriteOperation;

        impl Display for SecondInputReadWriteOperation {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.name())
            }
        }

        impl Operation for SecondInputReadWriteOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "second_input_read_write"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::F32))])
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(
                    Effects::new(
                        EffectClasses::NONE,
                        vec![
                            ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Write },
                            ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::ReadWrite },
                        ],
                    )
                    .unwrap(),
                )
            }
        }

        impl ReferenceAccessOperation for SecondInputReadWriteOperation {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                2
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                (input_index < 2).then(|| ReferenceAccessDescriptor::new(&[], 2..2))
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

        impl KernelReferenceOperation for SecondInputReadWriteOperation {
            fn swap_output_index(&self) -> Option<usize> {
                Some(0)
            }
        }

        let mut builder = ProgramBuilder::<TestValue, SecondInputReadWriteOperation>::new();
        let first = builder.add_input(reference_type([]));
        let second = builder.add_input(reference_type([]));
        builder
            .add_instruction(SecondInputReadWriteOperation, Vec::new(), vec![first, second], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        let contract = KernelBoundaryContract::new(vec![
            Some(KernelParameterAccess::WriteOnly),
            Some(KernelParameterAccess::ReadWrite),
        ]);
        let summary = validate_kernel_body(program.entry_region_ref(), &contract).unwrap();
        assert_eq!(summary.swap_lowering(id(0, 0)), None);
    }

    #[test]
    fn test_validate_kernel_body_rejects_non_access_use_after_consume() {
        // `window_mask` declares no `ReferenceEffect::Access`, so passing a local allocation after `reference_freeze`
        // consumed it must still fail with `UseAfterConsume` both directly and inside a nested computation region.
        let mut builder = ProgramBuilder::<TestValue, KernelOperation>::new();
        let scratch = builder
            .add_instruction(
                ScratchOperation::new(ArrayType::new_static(DataType::F32, [2]), 4).unwrap(),
                Vec::new(),
                Vec::new(),
                None,
            )
            .unwrap()[0];
        builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![scratch], None).unwrap();
        builder.add_instruction(WindowMaskOperation::new(), Vec::new(), vec![scratch], None).unwrap();
        let program = builder.build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), Vec::new(), Vec::new()).unwrap();
        let entry = program.entry_region_ref().id();
        assert_eq!(
            validate_kernel_body(program.entry_region_ref(), &KernelBoundaryContract::new(Vec::new())),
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

        let empty_branch = ProgramBuilder::<TestValue, KernelOperation>::new()
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), Vec::new(), Vec::new())
            .unwrap();
        let mut outer = ProgramBuilder::<TestValue, KernelOperation>::new();
        let true_branch = outer.import_region(program.entry_region_ref());
        let false_branch = outer.import_region(empty_branch.entry_region_ref());
        let predicate = outer.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        outer
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![true_branch, false_branch],
                vec![predicate],
                None,
            )
            .unwrap();
        let outer_program = outer.build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), Vec::new(), Vec::new()).unwrap();
        assert_eq!(
            validate_kernel_body(outer_program.entry_region_ref(), &KernelBoundaryContract::new(Vec::new())),
            Err(KernelValidationError::from(ReferenceViewAnalysisError::Analysis(
                ReferenceAnalysisError::UseAfterConsume {
                    operation: WINDOW_MASK_OPERATION_NAME,
                    instruction: InstructionId::new(true_branch, 2),
                    root: ReferenceRoot::Allocation {
                        instruction: InstructionId::new(true_branch, 0),
                        output_index: 0,
                    },
                    consumer: InstructionId::new(true_branch, 1),
                    consumer_operation: REFERENCE_FREEZE_OPERATION_NAME,
                },
            ))),
        );
    }

    #[test]
    fn test_validate_kernel_body_shared_region_diamond() {
        // Thirty-two shared `condition` levels create `2^32` binding paths from the leaf write back to the entry
        // reference input, which `entry_roots` must traverse in linear time by visiting each intermediate root once.
        let mut current = {
            let mut leaf = TestBuilder::new();
            let reference = leaf.add_input(reference_type([]));
            let scalar = leaf.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
            leaf.add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, scalar], None)
                .unwrap();
            leaf.build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder], Vec::new()).unwrap()
        };
        for _ in 0..32 {
            let mut level = TestBuilder::new();
            let reference = level.add_input(reference_type([]));
            let predicate = level.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            let shared = level.import_region(current.entry_region_ref());
            level
                .add_instruction(
                    TestOperation::Condition(ConditionOperation::new()),
                    vec![shared, shared],
                    vec![predicate, reference],
                    None,
                )
                .unwrap();
            current = level.build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder], Vec::new()).unwrap();
        }

        let write_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::WriteOnly)]);
        let summary = validate_kernel_body(current.entry_region_ref(), &write_only).unwrap();
        assert_eq!(summary.parameter(0).unwrap().modes(), &BTreeSet::from([ReferenceAccessMode::Write]));
        assert!(summary.parameter(0).unwrap().is_mutated());

        let read_only = KernelBoundaryContract::new(vec![Some(KernelParameterAccess::ReadOnly)]);
        assert!(matches!(
            validate_kernel_body(current.entry_region_ref(), &read_only),
            Err(KernelValidationError::DisallowedAccess {
                input_index: 0,
                access: KernelParameterAccess::ReadOnly,
                mode: ReferenceAccessMode::Write,
                operation,
                ..
            }) if operation == REFERENCE_WRITE_OPERATION_NAME,
        ));
    }
}
