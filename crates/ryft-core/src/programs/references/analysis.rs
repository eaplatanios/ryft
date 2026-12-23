//! Contains machinery for generic [`Program`]-level reference analysis.
//!
//! [`ReferenceAnalysis`] resolves every reference-typed value in a [`Region`] closure to exactly one canonical
//! [`ReferenceRoot`], records the alias edges and accesses that connect values to roots, and validates the lifetime,
//! capture, and region-boundary rules of the reference model. It relies only on generic [`Operation`] hooks (i.e.,
//! [`Operation::effects`], [`Operation::input_region_provenance`], [`Operation::output_region_provenance`],
//! [`Operation::region_capture_input_count`], [`Operation::reference_output_identity_input`], and
//! [`Operation::allows_reference_access_through_region_input`]) and on [`Type::is_reference`],
//! so it knows nothing about arrays, reference transforms, or any particular [`Value`] family.
//!
//! Transform rules, kernel boundary validation, diagnostics, and lowering obtain structural facts through
//! [`RegionRef::reference_analysis`], which retains the analysis in the region's transform cache. Reference discharge
//! uses the same traversal with the identities bound at the rewritten boundary: two formal inputs can denote the same
//! caller allocation, and inherited captures belong to the current discharge environment. Those summaries are computed
//! per attachment and are not stored in the structural cache. They also track references needed by replay without
//! inventing an access effect for materialization, and ignore constants replay never materializes.
//! [`Instruction`](crate::Instruction) construction uses the incremental alias and lifetime tracking in
//! [`ProgramBuilder`](crate::ProgramBuilder); canonical builder identity queries consult the retained analysis when
//! a reference is forwarded through a nested region. The eager [`Reference`](crate::Reference) runtime enforces
//! concrete lifetimes independently.
//!
//! # Roots and Namespaces
//!
//! A root is a reference-typed input (i.e., [`ReferenceRoot::RegionInput`]), an [`Instruction`](crate::Instruction)'s
//! fresh allocation (i.e., [`ReferenceRoot::Allocation`]), or an external constant in an open region analysis (i.e.,
//! [`ReferenceRoot::Constant`]). Every region's values resolve to roots in that region's own _namespace_ (i.e., its own
//! inputs, its own allocations, and the capture roots it inherits from an enclosing scope). The analysis never rewrites
//! a nested region's records into its parent's namespace. Instead, each attachment of a nested region records one
//! [`ReferenceRegionInputBinding`] per forwarded reference input, mapping that formal input to its caller root. An
//! explicitly local input instead borrows a distinct root owned by the attaching operation and has no caller binding.
//! The attaching instruction's [`ReferenceTransitiveAccess`] summary substitutes forwarded bindings and drops both
//! operation-owned local inputs and the nested region's local allocations. Only [`RegionRole::Computation`] regions
//! are entered, because a dormant [`RegionRole::Rule`] region (e.g., a custom derivative rule) is an input to a later
//! transform rather than an executed child of the attaching instruction, its reference-typed inputs are bound by that
//! transform rather than by the instruction's inputs, and the transform validates it separately, so the analysis
//! neither enters it nor attributes its accesses to the instruction (i.e., the same rule by which
//! [`Effects`](crate::Effects) exclude [`RegionRole::Rule`] regions).
//!
//! # Capture Scopes
//!
//! A capture-lifted program names its captures through constants whose capture index refers to the _active capture
//! scope_. At the analyzed region, the scope is its first `capture_count` inputs. A nested region either inherits the
//! scope of the instruction attaching it or, when [`Operation::region_capture_input_count`] returns `Some(n)`,
//! establishes a fresh scope from its first `n` inputs. A reference-typed constant resolves to the root bound
//! at its capture position, so a capture root is the same root in every region that inherits the scope.
//!
//! [`RegionRef::reference_analysis_with_configuration`] analyzes an open region before its inherited captures
//! are lifted. It assigns external constant roots to unresolved inherited capture indices and concrete reference
//! allocations. Explicitly rebound capture scopes remain strict, including an empty prefix. The cache separates this
//! mode from strict capture-lifted analysis so a successful open region analysis cannot hide a missing capture in a
//! closed one.
//!
//! # Boundaries
//!
//! [`InputRegionProvenance::Local`] declares an input created by the attaching operation. When its type is a reference,
//! it remains borrowed and cannot leave the region as a reference. The operation owns local-reference initialization
//! and publication; locality grants no memory-access permission. Ordinary local values have no allocation ownership.
//!
//! Complete-value handles cross region boundaries. [`Operation::input_region_provenance`] maps a nested region input to
//! the caller root of the named operation input, and a forwarded region output denotes the root it carried in.
//! Reference transforms are metadata on access instructions, with dynamic indices supplied as ordinary inputs. Each
//! attachment records the caller root in a [`ReferenceRegionInputBinding`], so shared regions keep one structural
//! analysis without conflating caller allocations. Reference-typed outputs resolve through
//! [`Operation::reference_output_identity_input`] (every provenance origin must return the constrained root) or
//! [`Operation::output_region_provenance`] (all origins agree). An origin rooted in an allocation local to the attached
//! region is an escaping allocation and is rejected.
//!
//! # Lifetime Rules
//!
//! Consumption is a complete-value lifetime event that must go through a complete-value handle, is legal only in the
//! region that allocated the root, and no access may follow it in program order, including accesses through aliases or
//! through nested regions of later instructions. Entry region inputs and captures are borrowed from the caller by
//! default and cannot be consumed. Internal callers may explicitly transfer ownership of selected non-capture entry
//! inputs so they can be consumed in that region. Attached regions still cannot consume them. For example:
//!
//! ```text
//! lambda %0:ref<f32[]> .                   external root: region input 0 (source input 0)
//! let %1:f32[] = reference_read %0         read of region input 0
//!     %2:ref<f32[]> = reference_new %1     local root: allocation at instruction 1
//!     reference_write %2 %1                writes the allocation
//!     %3:f32[] = reference_freeze %2       consumes the complete allocation
//! in (%3)
//! ```

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;
use std::rc::Rc;
use std::sync::Arc;

use thiserror::Error;

use crate::parameters::Parameterized;
use crate::programs::ProgramError;
use crate::programs::atoms::AtomId;
use crate::programs::effects::{EffectClass, EffectClasses, ReferenceAccessMode};
use crate::programs::instructions::InstructionId;
use crate::programs::operations::Operation;
use crate::programs::programs::{Program, compact_regions};
use crate::programs::references::discharge::ReferenceSource;
use crate::programs::references::operations::{ReferenceAccessOperation, reference_access_layout};
use crate::programs::references::transforms::{
    ReferenceTransform, ReferenceTransformPath, ReferenceViewOverlap, infer_reference_view_type,
};
use crate::programs::references::types::ReferenceType;
use crate::programs::references::values::ReferenceId;
use crate::programs::regions::{InputRegionProvenance, Region, RegionDataFlow, RegionId, RegionRef, RegionRole};
use crate::programs::transforms::{Transform, TransformArtifact};
use crate::programs::types::{Type, TypeError, Typed};
use crate::programs::values::{Value, ValueId};

/// Error produced by [`ReferenceAnalysis`] when a [`Region`] closure violates the reference model. Each variant
/// identifies the region or [`Instruction`](crate::Instruction) at fault and includes the details needed to explain
/// the violated rule without repeating the analysis. Conversion to [`ProgramError`] preserves this error through
/// [`ReferenceError::Analysis`](crate::ReferenceError::Analysis).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum ReferenceAnalysisError {
    /// An operation's reference effects or region provenance declarations are missing or invalid. This includes
    /// undeclared reference inputs or outputs, positions outside the application's inputs, outputs, or regions,
    /// and reference classifications applied to non-reference values.
    #[error("operation `{operation}` at {instruction} has an invalid reference declaration: {message}")]
    InvalidReferenceDeclaration {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Description of the malformed declaration.
        message: String,
    },

    /// An operation uses an input as a reference, but that input resolves to no reference root.
    #[error(
        "operation `{operation}` at {instruction} uses input {input_index} as a reference but it resolves to no \
         reference root"
    )]
    UnresolvedReference {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Input position that failed to resolve.
        input_index: usize,
    },

    /// A region stores a reference-typed constant that names no capture, but the requested analysis requires
    /// references to enter through explicit inputs or captures rather than concrete constants.
    #[error(
        "region {region} stores reference-typed constant {atom} that names no capture; references enter a program \
         only through inputs and captures"
    )]
    InvalidReferenceConstant {
        /// Region storing the constant.
        region: RegionId,

        /// Atom of the constant.
        atom: AtomId,
    },

    /// A reference-typed capture constant names a capture position that the active capture scope does not bind to a
    /// reference. The position may be outside the scope or may bind a non-reference value.
    #[error(
        "reference-typed constant {atom} in region {region} names capture {capture_index}, which the active capture \
         scope of {capture_count} captures does not bind to a reference"
    )]
    InvalidReferenceCapture {
        /// Region storing the constant.
        region: RegionId,

        /// Atom of the constant.
        atom: AtomId,

        /// Capture position named by the constant.
        capture_index: usize,

        /// Number of capture positions in the active scope.
        capture_count: usize,
    },

    /// A capture scope claims more inputs than its region has, or a shared region is reached under two different
    /// capture scopes.
    #[error("region {region} has an invalid capture scope: {message}")]
    InvalidCaptureScope {
        /// Region whose scope is invalid.
        region: RegionId,

        /// Description of the invalid scope.
        message: String,
    },

    /// An attached region returns a reference root that disagrees with the root required for an operation output.
    /// The expected root comes from the operation's input-identity constraint, or from the first forwarded region
    /// output when several regions supply the same output.
    #[error(
        "operation `{operation}` at {instruction} requires output {output_index} to denote {expected}, but \
         region {region_index} returns {actual} at output {region_output_index}"
    )]
    ReferenceRootMismatch {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Operation output whose reference root must be consistent.
        output_index: usize,

        /// Position of the attached region returning the mismatched root.
        region_index: usize,

        /// Output of the attached region returning the mismatched root.
        region_output_index: usize,

        /// Root the output must preserve.
        expected: ReferenceRoot,

        /// Root the attached region returns.
        actual: ReferenceRoot,
    },

    /// An operation forwards a reference allocated inside one of its attached regions out of that region.
    #[error(
        "operation `{operation}` at {instruction} forwards output {output_index} from a reference allocated at \
         {allocation} inside its attached region {region_index}; a local allocation cannot escape its creation scope"
    )]
    EscapingLocalAllocation {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Forwarded output position.
        output_index: usize,

        /// Position of the attached region owning the allocation.
        region_index: usize,

        /// Instruction performing the escaping allocation.
        allocation: InstructionId,
    },

    /// An attached region performs an access on an entering root that its operation does not permit.
    #[error(
        "operation `{operation}` at {instruction} does not allow region {region_index} to access {root}, which \
         enters the region from its parent, with mode `{mode}`"
    )]
    DisallowedRegionAccess {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Position of the attached region.
        region_index: usize,

        /// Entering root, in the namespace of the region containing the instruction.
        root: ReferenceRoot,

        /// Disallowed access mode.
        mode: ReferenceAccessMode,
    },

    /// An external reference (i.e., an entry input or capture) is consumed.
    #[error(
        "operation `{operation}` at {instruction} consumes external reference {root} ({external_source}), which \
         its caller owns"
    )]
    ExternalReferenceConsumption {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Consumed external root.
        root: ReferenceRoot,

        /// Logical source of the external root. This field is not named `source` because `thiserror` would treat a
        /// field of that name as the error's cause.
        external_source: ReferenceSource,
    },

    /// A reference that entered a region from its parent is consumed inside that region.
    #[error(
        "operation `{operation}` at {instruction} consumes {root}, which entered region {region} from its parent; a \
         reference may only be consumed in the region that allocated it"
    )]
    ConsumptionOutsideCreationScope {
        /// Name of the operation.
        operation: &'static str,

        /// Instruction applying the operation.
        instruction: InstructionId,

        /// Region containing the consuming instruction.
        region: RegionId,

        /// Consumed root.
        root: ReferenceRoot,
    },

    /// A reference is accessed, directly or through a nested region, after being consumed.
    #[error(
        "operation `{operation}` at {instruction} accesses {root} after `{consumer_operation}` at {consumer} \
         consumed it"
    )]
    UseAfterConsume {
        /// Name of the accessing operation.
        operation: &'static str,

        /// Instruction performing the access.
        instruction: InstructionId,

        /// Consumed root.
        root: ReferenceRoot,

        /// Instruction that consumed the root.
        consumer: InstructionId,

        /// Name of the consuming operation.
        consumer_operation: &'static str,
    },
}

impl From<ReferenceAnalysisError> for ProgramError {
    #[inline]
    fn from(error: ReferenceAnalysisError) -> Self {
        ProgramError::Reference(error.into())
    }
}

/// Error produced by structural reference analysis or by an invalid per-access transform path. Conversion to
/// [`ProgramError`] preserves structural failures through their typed conversion and view-specific failures through
/// [`ReferenceError::ViewAnalysis`](crate::ReferenceError::ViewAnalysis), with the instruction and input that failed.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum ReferenceViewAnalysisError {
    /// The structural reference analysis rejected the region and its attached computation regions.
    #[error(transparent)]
    Analysis(#[from] ReferenceAnalysisError),

    /// An access descriptor, its dynamic bindings, or its view referent violates the operation's access contract.
    #[error("invalid reference access at {instruction} input {input_index}: {message}")]
    InvalidAccess {
        /// Instruction whose reference access could not be resolved.
        instruction: InstructionId,

        /// Reference input requested by the analysis consumer.
        input_index: usize,

        /// Description of the invalid layout, binding, or view referent.
        message: String,
    },
}

impl From<ReferenceViewAnalysisError> for ProgramError {
    #[inline]
    fn from(error: ReferenceViewAnalysisError) -> Self {
        match error {
            ReferenceViewAnalysisError::Analysis(error) => error.into(),
            error => ProgramError::Reference(error.into()),
        }
    }
}

/// Canonical reference root that a reference-typed value denotes that can be a [`Region`] input, an
/// [`Instruction`](crate::Instruction)'s fresh allocation, or an external constant when analyzing an open region
/// with [`RegionRef::reference_analysis_with_configuration`]. [`ReferenceRoot`]s are region-relative meaning that their
/// namespace is the region containing their defining input, instruction, or constant. The derived ordering (i.e.,
/// region inputs, allocations, then constants, each by region and position) is deterministic and independent of any
/// hash map iteration order.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReferenceRoot {
    /// Reference-typed input of a [`Region`].
    RegionInput {
        /// Region owning the input.
        region: RegionId,

        /// Position of the input in the region's input boundary.
        input_index: usize,
    },

    /// Fresh reference allocation performed by an [`Instruction`](crate::Instruction).
    Allocation {
        /// Allocating instruction.
        instruction: InstructionId,

        /// Output of the allocating instruction defining the root.
        output_index: usize,
    },

    /// External reference named by a constant while analyzing an open region before capture lifting. Constants
    /// naming the same inherited capture or concrete allocation share the first encountered representative.
    Constant {
        /// Representative constant in the analyzed computation closure.
        value: ValueId,
    },
}

impl ReferenceRoot {
    /// Returns the [`RegionId`] of the [`Region`] whose namespace owns this [`ReferenceRoot`].
    #[inline]
    pub fn region(self) -> RegionId {
        match self {
            Self::RegionInput { region, .. } => region,
            Self::Allocation { instruction, .. } => instruction.region(),
            Self::Constant { value } => value.region(),
        }
    }

    /// Translates this [`ReferenceRoot`] through an attached [`Region`]'s input bindings. The region's own inputs
    /// resolve to caller roots, while roots captured from enclosing scopes pass through unchanged. Allocations created
    /// inside the attached region are reported as local so callers can prevent them from escaping through region
    /// outputs. Accesses through views constructed inside the region are attributed to their complete root; consumers
    /// that need the selected part use the access's transform path instead.
    ///
    /// # Parameters
    ///
    ///   - `attached`: [`RegionId`] of the attached [`Region`] whose input bindings are being substituted.
    ///   - `entering`: Caller root or local owner for each reference input of the attached region, or [`None`] for
    ///     non-reference inputs. A [`Traversal`] must have validated these bindings before calling this function.
    fn substitute(self, attached: RegionId, entering: &[Option<ReferenceSubstitution>]) -> ReferenceSubstitution {
        match self {
            // Every reference-typed input of the attached region is bound before the region is analyzed, so the
            // binding exists by construction.
            Self::RegionInput { region, input_index } if region == attached => entering[input_index].unwrap(),
            Self::RegionInput { .. } | Self::Constant { .. } => ReferenceSubstitution::Caller(self),
            Self::Allocation { instruction, .. } if instruction.region() == attached => {
                ReferenceSubstitution::Local(instruction)
            }
            Self::Allocation { .. } => ReferenceSubstitution::Caller(self),
        }
    }
}

impl Display for ReferenceRoot {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RegionInput { region, input_index } => write!(formatter, "region {region} input {input_index}"),
            Self::Constant { value } => write!(formatter, "constant {} in region {}", value.atom(), value.region()),
            Self::Allocation { instruction, output_index } => {
                write!(formatter, "allocation at {instruction} output {output_index}")
            }
        }
    }
}

/// Result of substituting an attached [`Region`]'s input bindings into a [`ReferenceRoot`].
#[derive(Copy, Clone)]
enum ReferenceSubstitution {
    /// [`ReferenceRoot`] visible to the attaching [`Instruction`](crate::Instruction), either supplied through
    /// a [`Region`] input or captured from an enclosing scope.
    Caller(ReferenceRoot),

    /// Reference created by the given instruction, either inside the attached [`Region`] or for a local region input.
    /// This reference cannot escape through the attached region's output.
    Local(InstructionId),
}

/// A reference access performed directly by an [`Instruction`](crate::Instruction), resolved to the canonical
/// [`ReferenceRoot`] in the namespace of the [`Region`] containing that instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceAccess {
    /// [`InstructionId`] of the [`Instruction`](crate::Instruction) performing the access.
    instruction: InstructionId,

    /// Input index in the access [`Instruction`](crate::Instruction) that corresponds to the reference.
    input_index: usize,

    /// Canonical [`ReferenceRoot`] reached by this [`ReferenceAccess`].
    root: ReferenceRoot,

    /// [`ReferenceAccessMode`] of this [`ReferenceAccess`].
    mode: ReferenceAccessMode,
}

impl ReferenceAccess {
    /// Creates a new [`ReferenceAccess`].
    pub const fn new(
        instruction: InstructionId,
        input_index: usize,
        root: ReferenceRoot,
        mode: ReferenceAccessMode,
    ) -> Self {
        Self { instruction, input_index, root, mode }
    }

    /// Returns the [`InstructionId`] of the [`Instruction`](crate::Instruction) performing the access.
    pub const fn instruction(self) -> InstructionId {
        self.instruction
    }

    /// Returns the input index in the access [`Instruction`](crate::Instruction) that corresponds to the reference.
    pub const fn input_index(self) -> usize {
        self.input_index
    }

    /// Returns the canonical [`ReferenceRoot`] reached by this [`ReferenceAccess`].
    pub const fn root(self) -> ReferenceRoot {
        self.root
    }

    /// Returns the [`ReferenceAccessMode`] of this [`ReferenceAccess`].
    pub const fn mode(self) -> ReferenceAccessMode {
        self.mode
    }
}

/// Reference alias edge connecting two reference-typed values in the same [`Region`]. Edges are recorded for outputs
/// constrained by [`Operation::reference_output_identity_input`], which define identity edges from the constrained
/// input. Each edge preserves the complete root. Cross-region root bindings are recorded separately by
/// [`ReferenceAnalysis::region_input_bindings`], once per attachment of a shared region.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceAliasEdge {
    /// [`Instruction`](crate::Instruction) defining the aliasing value.
    instruction: InstructionId,

    /// Output index of the defining [`Instruction`](crate::Instruction) that holds the aliasing value.
    output_index: usize,

    /// [`ValueId`] of the reference-typed value the alias that this [`ReferenceAliasEdge`]
    /// corresponds to is derived from.
    source: ValueId,
}

impl ReferenceAliasEdge {
    /// Creates a new [`ReferenceAliasEdge`].
    pub const fn new(instruction: InstructionId, output_index: usize, source: ValueId) -> Self {
        Self { instruction, output_index, source }
    }

    /// Returns the [`Instruction`](crate::Instruction) defining the aliasing value.
    pub const fn instruction(self) -> InstructionId {
        self.instruction
    }

    /// Returns the output index of the defining [`Instruction`](crate::Instruction) that holds the aliasing value.
    pub const fn output_index(self) -> usize {
        self.output_index
    }

    /// Returns the [`ValueId`] of the reference-typed value the alias that this [`ReferenceAliasEdge`]
    /// corresponds to is derived from.
    pub const fn source(self) -> ValueId {
        self.source
    }
}

/// Binding of a reference-typed input of an attached [`Region`] to the caller root it denotes for a particular
/// attachment. A shared region attached by several [`Instruction`](crate::Instruction)s has one binding per attachment,
/// so nested records stay in the nested region's own namespace, and consumers substitute them through these bindings.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceRegionInputBinding {
    /// [`Instruction`](crate::Instruction) attaching the [`Region`].
    instruction: InstructionId,

    /// Position of the attached [`Region`] among the [`Instruction`](crate::Instruction)'s regions.
    region_index: usize,

    /// [`ValueId`] of the reference-typed input value of the attached [`Region`].
    input: ValueId,

    /// [`ReferenceRoot`] the input denotes, in the namespace of the [`Region`]
    /// containing the [`Instruction`](crate::Instruction).
    root: ReferenceRoot,
}

impl ReferenceRegionInputBinding {
    /// Creates a new [`ReferenceRegionInputBinding`].
    pub const fn new(instruction: InstructionId, region_index: usize, input: ValueId, root: ReferenceRoot) -> Self {
        Self { instruction, region_index, input, root }
    }

    /// Returns the [`Instruction`](crate::Instruction) attaching the [`Region`].
    pub const fn instruction(self) -> InstructionId {
        self.instruction
    }

    /// Returns the position of the attached [`Region`] among the [`Instruction`](crate::Instruction)'s regions.
    pub const fn region_index(self) -> usize {
        self.region_index
    }

    /// Returns the [`ValueId`] of the reference-typed input value of the attached [`Region`].
    pub const fn input(self) -> ValueId {
        self.input
    }

    /// Returns the [`ReferenceRoot`] the input denotes, in the namespace of the [`Region`]
    /// containing the [`Instruction`](crate::Instruction).
    pub const fn root(self) -> ReferenceRoot {
        self.root
    }
}

/// Transitive [`ReferenceAccessMode`]s of one [`Instruction`](crate::Instruction). This contains the access modes
/// involved for each [`ReferenceRoot`], directly or anywhere inside its attached [`Region`] closure, expressed in the
/// namespace of the region containing the instruction. Nested region inputs are substituted through their bindings,
/// and allocations local to nested regions are dropped, so a caller sees exactly which of its own roots the instruction
/// touches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceTransitiveAccess {
    /// [`ReferenceAccessMode`]s performed on each [`ReferenceRoot`], in canonical root order.
    access_modes: BTreeMap<ReferenceRoot, BTreeSet<ReferenceAccessMode>>,
}

impl ReferenceTransitiveAccess {
    /// Returns the [`ReferenceAccessMode`]s performed on each [`ReferenceRoot`], in canonical root order.
    #[inline]
    pub fn access_modes(&self) -> &BTreeMap<ReferenceRoot, BTreeSet<ReferenceAccessMode>> {
        &self.access_modes
    }

    /// Returns the [`ReferenceAccessMode`]s performed on `root`, in [`ReferenceAccessMode`] declaration order.
    #[inline]
    pub fn access_modes_for(&self, root: ReferenceRoot) -> impl '_ + Iterator<Item = ReferenceAccessMode> {
        self.access_modes.get(&root).into_iter().flatten().copied()
    }

    /// Returns the accessed [`ReferenceRoot`]s, in canonical root order.
    #[inline]
    pub fn roots(&self) -> impl '_ + Iterator<Item = ReferenceRoot> {
        self.access_modes.keys().copied()
    }

    /// Returns whether `root` is accessed with any of the [`ReferenceAccessMode::Write`],
    /// [`ReferenceAccessMode::ReadWrite`], [`ReferenceAccessMode::Accumulate`], or
    /// [`ReferenceAccessMode::AtomicAccumulate`] modes.
    #[inline]
    pub fn is_mutated(&self, root: ReferenceRoot) -> bool {
        self.access_modes_for(root).any(|mode| {
            matches!(
                mode,
                ReferenceAccessMode::Write
                    | ReferenceAccessMode::ReadWrite
                    | ReferenceAccessMode::Accumulate
                    | ReferenceAccessMode::AtomicAccumulate
            )
        })
    }

    /// Returns whether the corresponding [`Instruction`](crate::Instruction) accesses no [`ReferenceRoot`] at all.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.access_modes.is_empty()
    }
}

/// Reference topology, access, and lifetime analysis of one [`Computation`](RegionRole::Computation) [`Region`]
/// closure. Transform rules, boundary validation, diagnostics, and lowering share this analysis through
/// [`RegionRef::reference_analysis`]. It runs when requested and is retained in the region's transform cache.
/// Constructing a [`Program`] does not require this full traversal. Reference discharge shares the traversal,
/// but supplies caller identities and computes an uncached boundary summary instead of treating formal inputs
/// as independent roots.
///
/// The analysis resolves every reference-typed value of the closure to exactly one canonical [`ReferenceRoot`] in the
/// namespace of the region containing it, including the region's own reference-typed inputs, its own allocations, and
/// the capture roots it inherits from an enclosing capture scope (i.e., the first `capture_count` inputs of the
/// analyzed region, or the fresh prefix an operation declares through [`Operation::region_capture_input_count`]).
/// Nested regions are analyzed in their own namespace, shared regions exactly once; each attachment records one
/// [`ReferenceRegionInputBinding`] per forwarded reference input. Explicitly local inputs borrow roots owned by the
/// attaching operation. The attaching instruction's [`ReferenceTransitiveAccess`] summary is expressed in the caller's
/// namespace with local inputs and nested-local allocations dropped.
///
/// The analysis validates the following reference rules:
///
///   - Operation effect declarations and region hooks must describe valid inputs, outputs, and attached regions.
///   - References passed into or returned from attached regions must denote complete values. An attaching operation
///     may construct a local complete root for a region input, but local inputs cannot also forward a caller root
///     or escape through a region output. Views are constructed inside the region and cannot cross its boundary.
///   - A reference output that preserves a declared input identity must have that input's root. Any attached region
///     outputs forwarded to it must agree on that root; without a declared input identity, they establish the root
///     instead. An allocation created inside an attached region cannot escape through a region output.
///   - Attached regions may access incoming references only in the modes permitted by the attaching operation.
///   - Consumption must use a complete value reference in the region that allocated it, and no later instruction in
///     program order may access the consumed root.
///
/// External roots are borrowed by default and cannot be consumed. Internal callers may explicitly transfer ownership
/// of selected non-capture entry inputs, allowing their consumption in the entry region. This permission does not
/// extend to attached regions or allow consumption through a view; captures always remain borrowed.
///
/// Every accessor is deterministic. Roots, values, and summaries are stored in ordered maps, and accesses and bindings
/// in program order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceAnalysis {
    /// [`RegionId`] of the [`Region`] that was analyzed to produce this [`ReferenceAnalysis`].
    region: RegionId,

    /// Contains every [`ReferenceRoot`] of the [`Region`] closure that was analyzed, including roots of nested regions,
    /// in canonical root order.
    roots: BTreeMap<ReferenceRoot, ReferenceRootRecord>,

    /// Contains every reference-typed value of the [`Region`] closure that was analyzed, including values of nested
    /// regions, in canonical [`ValueId`] order.
    values: BTreeMap<ValueId, ValueRecord>,

    /// Contains every direct [`ReferenceAccess`] of the [`Region`] closure that was analyzed, in program order
    /// within each region.
    access_modes: Vec<ReferenceAccess>,

    /// Contains every attached region [`ReferenceRegionInputBinding`] of the [`Region`] closure that was analyzed,
    /// in program order of the attaching [`Instruction`](crate::Instruction)s.
    region_input_bindings: Vec<ReferenceRegionInputBinding>,

    /// [`ReferenceTransitiveAccess`] for each [`Instruction`](crate::Instruction) that contains reference accesses
    /// directly or through its attached regions, in the [`Region`] closure that was analyzed.
    transitive_accesses: BTreeMap<InstructionId, ReferenceTransitiveAccess>,

    /// [`ReferenceRoot`] denoted by each output of the analyzed [`Region`], with [`None`] representing value (i.e.,
    /// non-reference) outputs.
    output_roots: Vec<Option<ReferenceRoot>>,
}

impl ReferenceAnalysis {
    /// Analyzes the computation closure of `region` in program order and returns its
    /// [`ReferenceAnalysis`]. Reference-typed inputs become [`ReferenceRoot::RegionInput`] roots, classified by
    /// [`ReferenceSource::from_flat_input_index`] relative to the capture prefix in `capture_scope`. Reference-typed
    /// constants resolve to capture positions through [`Value::capture_index`]. `resolve_constants` additionally
    /// permits concrete constants and unbound inherited captures to become external roots. Explicit nested capture
    /// scopes remain checked against their declared input prefixes.
    ///
    /// Attached [`RegionRole::Computation`] regions are analyzed recursively and shared regions are analyzed exactly
    /// once. Dormant [`RegionRole::Rule`] regions are skipped.
    ///
    /// # Parameters
    ///
    ///   - `region`: [`Region`] whose computation closure is analyzed.
    ///   - `capture_scope`: Number of leading inputs binding lifted captures, or `None` when the region inherits
    ///     captures from an unknown outer scope. An explicit zero keeps capture lookup strict.
    ///   - `resolve_constants`: Whether concrete reference constants can become external roots. Unbound inherited
    ///     capture constants may also become external roots when `capture_scope` is `None`.
    ///   - `consumable_inputs`: Entry input indices whose reference ownership is transferred to the analyzed region.
    ///     Captures remain borrowed even if their indices occur in this list.
    ///
    /// # Errors
    ///
    /// Returns the [`ReferenceAnalysisError`] naming the first violated rule in program order.
    fn new<V: Value, O: Operation<Type = V::Type>>(
        region: RegionRef<'_, V, O>,
        capture_scope: Option<usize>,
        resolve_constants: bool,
        consumable_inputs: &[usize],
    ) -> Result<Self, ReferenceAnalysisError> {
        let capture_count = capture_scope.unwrap_or(0);
        let input_ids = region.input_ids();
        if capture_count > input_ids.len() {
            return Err(ReferenceAnalysisError::InvalidCaptureScope {
                region: region.id(),
                message: format!(
                    "the capture prefix of {} inputs exceeds the region's {} inputs",
                    capture_count,
                    input_ids.len(),
                ),
            });
        }
        let scope = input_ids[..capture_count]
            .iter()
            .enumerate()
            .map(|(input_index, input)| {
                region.atoms()[input.index()]
                    .r#type()
                    .is_reference()
                    .then_some(ReferenceRoot::RegionInput { region: region.id(), input_index })
            })
            .collect::<Rc<[Option<ReferenceRoot>]>>();
        let constant_scope = (resolve_constants && capture_scope.is_none()).then(|| Rc::clone(&scope));
        let traversal = Traversal::new(region, capture_count, constant_scope, resolve_constants, consumable_inputs);
        let (analysis, _) = traversal.analyze(scope, None)?;
        Ok(analysis)
    }

    /// Returns the [`RegionId`] of the [`Region`] that was analyzed to produce this [`ReferenceAnalysis`].
    #[inline]
    pub fn region(&self) -> RegionId {
        self.region
    }

    /// Returns every [`ReferenceRoot`] of the [`Region`] closure that was analyzed, including roots of nested regions,
    /// in canonical root order.
    #[inline]
    pub fn roots(&self) -> impl '_ + Iterator<Item = ReferenceRoot> {
        self.roots.keys().copied()
    }

    /// Returns the [`ReferenceRoot`] that the reference-typed `value` denotes, in the namespace of the [`Region`]
    /// containing it, or [`None`] when `value` is not a reference-typed value of the [`Region`] closure that was
    /// analyzed.
    #[inline]
    pub fn root_of(&self, value: ValueId) -> Option<ReferenceRoot> {
        self.values.get(&value).map(|record| record.root)
    }

    /// Returns every reference-typed value of the [`Region`] closure that was analyzed, including values of nested
    /// regions, in canonical [`ValueId`] order.
    #[inline]
    pub fn values(&self) -> impl '_ + Iterator<Item = ValueId> {
        self.values.keys().copied()
    }

    /// Returns the [`ReferenceAliasEdge`] defining `value` from another reference-typed value, or [`None`] when `value`
    /// is a root handle, a capture constant, a forwarded region output, or not a reference-typed value of the closure.
    #[inline]
    pub fn alias(&self, value: ValueId) -> Option<ReferenceAliasEdge> {
        self.values.get(&value).and_then(|record| record.alias)
    }

    /// Returns every direct [`ReferenceAccess`] of the [`Region`] closure that was analyzed, in program order
    /// within each region.
    #[inline]
    pub fn access_modes(&self) -> &[ReferenceAccess] {
        self.access_modes.as_slice()
    }

    /// Returns every [`ReferenceAccess`] performed on `root`, directly or transitively through nested [`Region`]s,
    /// in [`ReferenceAccessMode`] declaration order.
    #[inline]
    pub fn access_modes_for(&self, root: ReferenceRoot) -> impl '_ + Iterator<Item = ReferenceAccessMode> {
        self.roots.get(&root).into_iter().flat_map(|record| record.access_modes.iter().copied())
    }

    /// Returns every attached region [`ReferenceRegionInputBinding`] of the [`Region`] closure that was analyzed,
    /// in program order of the attaching [`Instruction`](crate::Instruction)s.
    #[inline]
    pub fn region_input_bindings(&self) -> &[ReferenceRegionInputBinding] {
        self.region_input_bindings.as_slice()
    }

    /// Returns the [`ReferenceTransitiveAccess`] of `instruction` if it contains reference accesses directly or through
    /// its attached regions, and [`None`] otherwise.
    #[inline]
    pub fn transitive_access(&self, instruction: InstructionId) -> Option<&ReferenceTransitiveAccess> {
        self.transitive_accesses.get(&instruction)
    }

    /// Returns the [`ReferenceRoot`] denoted by each output of the analyzed [`Region`], with [`None`] representing
    /// value (i.e., non-reference) outputs.
    #[inline]
    pub fn output_roots(&self) -> &[Option<ReferenceRoot>] {
        self.output_roots.as_slice()
    }

    /// Returns the logical external source of `root` when it is a reference-typed input of the analyzed [`Region`],
    /// and [`None`] for allocations, external constants, and inputs of nested regions.
    #[inline]
    pub fn external_source(&self, root: ReferenceRoot) -> Option<ReferenceSource> {
        self.roots.get(&root).and_then(|record| record.source)
    }

    /// Returns whether any statically reachable reference access writes, swaps, or accumulates into `root`. This is
    /// deliberately conservative across structured control flow. Specifically, a write operation in either branch of
    /// a condition or in a loop body, etc. counts even when execution may never take that path.
    #[inline]
    pub fn is_mutated(&self, root: ReferenceRoot) -> bool {
        self.access_modes_for(root).any(|mode| {
            matches!(
                mode,
                ReferenceAccessMode::Write
                    | ReferenceAccessMode::ReadWrite
                    | ReferenceAccessMode::Accumulate
                    | ReferenceAccessMode::AtomicAccumulate
            )
        })
    }

    /// Summarizes a [`Region`] under supplied reference identities instead of assuming distinct formal inputs.
    /// This internal path shares structural validation with cached analysis, but analyzes each attachment separately:
    /// aliases and capture bindings may differ between callers. Unused constants are ignored, as in region replay.
    ///
    /// # Parameters
    ///
    ///   - `region`: Region whose computation closure is summarized.
    ///   - `inputs`: Root bound to each reference input, or `None` for a non-reference input. The caller validates
    ///     their count and types. Equal roots denote aliases, and all supplied roots represent borrowed references.
    ///   - `captures`: Active capture scope, already rebound to an explicit input prefix when the owner declares one.
    ///   - `capture_count`: Number of leading inputs in that explicit prefix, or zero for inherited captures. The
    ///     caller validates the prefix length. This preserves capture/input positions in borrowing diagnostics.
    ///
    /// Supplied roots must be region inputs or constants, never local allocations. Allocation roots are created by
    /// the traversal so that consumption and escape checks retain their defining region. The result is not cached
    /// and does not expose the per-value records, which can differ between attachments of a shared region.
    pub(super) fn summarize_boundary<V: Value, O: Operation<Type = V::Type>>(
        region: RegionRef<'_, V, O>,
        inputs: &[Option<ReferenceRoot>],
        captures: &[Option<ReferenceRoot>],
        capture_count: usize,
    ) -> Result<RegionSummary, ReferenceAnalysisError> {
        let traversal = Traversal::new(region, capture_count, None, false, &[]);
        let (_, summary) = traversal.analyze(captures.into(), Some(inputs))?;
        Ok(summary)
    }
}

impl<'r, V: Value, O: Operation<Type = V::Type>> RegionRef<'r, V, O> {
    /// Returns the [`ReferenceAnalysis`] of this [`Region`]'s closure, retained in the region's transform cache so
    /// that kernel validation and transform rules consulting the same closure share one analysis. Discharge shares the
    /// traversal through a separate uncached entry point that supplies its boundary identities. The analysis is a pure
    /// structural function of the closure and `capture_count`, because reference-typed capture constants resolve
    /// through [`Value::capture_index`], and it is keyed by the closure's region identifiers as well, so a
    /// topology-preserving import that renumbers regions derives its own entry instead of being served identifiers
    /// from another arena. Refer to [`ReferenceAnalysis`] for the analysis semantics and validation rules.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading inputs of this region that originate in a lifted capture table.
    ///
    /// # Errors
    ///
    /// Returns the [`ReferenceAnalysisError`] naming the first violated rule in program order. A failed analysis is
    /// not retained.
    pub fn reference_analysis(self, capture_count: usize) -> Result<Arc<ReferenceAnalysis>, ReferenceAnalysisError> {
        self.reference_analysis_with_configuration(Some(capture_count), false, &[])
    }

    /// Returns the cached [`ReferenceAnalysis`] of this region's computation closure using the specified capture,
    /// constant, and ownership rules. All three settings participate in the cache key, so analyses with different
    /// boundary contracts cannot reuse one another's results. Refer to [`Self::reference_analysis`] for the remaining
    /// cache semantics and to [`ReferenceAnalysis`] for the validation rules.
    ///
    /// For example, `(None, true, &[])` analyzes an open region before inherited captures are lifted into inputs.
    /// Unbound inherited captures and concrete reference allocations become external constant roots, distinct from
    /// explicit inputs. `(Some(0), false, &[0])` instead analyzes a region without captures whose caller transfers
    /// ownership of input zero, allowing that reference to be consumed in this region.
    ///
    /// # Parameters
    ///
    ///   - `capture_scope`: Number of leading region inputs that bind lifted captures, or `None` for inherited
    ///     captures. `Some(0)` declares an explicitly empty scope; it does not permit unresolved capture indices.
    ///   - `resolve_constants`: Whether concrete reference constants may become external roots. When `capture_scope`
    ///     is `None`, unbound inherited capture constants may also become external roots. Concrete allocations and
    ///     capture indices are canonicalized independently. Explicit scopes declared by nested operations remain
    ///     strict, including an explicitly empty scope.
    ///   - `consumable_input_indices`: Positions in this region's full input list whose reference ownership the caller
    ///     transfers to the region. These references may be consumed directly here, but not through a view or inside
    ///     an attached region. Captures remain borrowed even when their indices are listed.
    ///
    /// # Errors
    ///
    /// Returns the first [`ReferenceAnalysisError`] in program order. Failed analyses are not retained.
    #[inline]
    pub fn reference_analysis_with_configuration(
        self,
        capture_scope: Option<usize>,
        resolve_constants: bool,
        consumable_input_indices: &[usize],
    ) -> Result<Arc<ReferenceAnalysis>, ReferenceAnalysisError> {
        self.reference_analysis_impl(&ReferenceAnalysisTransformArguments::new(
            self,
            consumable_input_indices.to_vec(),
            capture_scope,
            resolve_constants,
        ))
    }

    /// Returns the [`ReferenceAnalysis`] of this [`Region`]'s closure under the already-derived cache key `arguments`.
    /// Refer to the documentation of [`reference_analysis`](Self::reference_analysis) for the analysis and its cache
    /// identity. Analyses derived from these facts under the same key (e.g., the retained [`ReferenceViewAnalysis`])
    /// call this so that the closure is walked once per derivation rather than once more to rebuild the key.
    fn reference_analysis_impl(
        self,
        arguments: &ReferenceAnalysisTransformArguments,
    ) -> Result<Arc<ReferenceAnalysis>, ReferenceAnalysisError> {
        let artifact = self.transform::<ReferenceAnalysisTransform, _, ReferenceAnalysisError>(
            arguments.clone(),
            |region, arguments| {
                let analysis = ReferenceAnalysis::new(
                    region,
                    arguments.capture_scope,
                    arguments.resolve_constants,
                    &arguments.consumable_inputs,
                )?;
                Ok(TransformArtifact::new(Vec::new(), Arc::new(analysis)))
            },
        )?;
        let (programs, analysis) = artifact.into_parts();
        assert!(programs.is_empty(), "reference analysis transform retained a program");
        Ok(analysis)
    }
}

impl<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>>
    Program<V, O, Input, Output>
{
    /// Analyzes the references of this [`Program`]'s entry region closure through the retained analysis of its entry
    /// region. Refer to the documentation of [`RegionRef::reference_analysis`] for more information.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading inputs that originate in a lifted capture table.
    #[inline]
    pub fn reference_analysis(&self, capture_count: usize) -> Result<Arc<ReferenceAnalysis>, ReferenceAnalysisError> {
        self.entry_region_ref().reference_analysis(capture_count)
    }
}

/// Structural reference analysis and validated paths keyed by access instruction and input. The structural
/// [`ReferenceAnalysis`] owns allocation identity and lifetime rules. This analysis adds the validated path
/// and dynamic bindings of every reference access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceViewAnalysis<Transform: ReferenceTransform> {
    /// Shared [`ReferenceAnalysis`] that resolves each reference input to its root.
    analysis: Arc<ReferenceAnalysis>,

    /// [`ReferenceTransformPath`] of each declared reference access, in canonical instruction and input order.
    paths: BTreeMap<(InstructionId, usize), ReferenceTransformPath<Transform>>,
}

impl<Transform: ReferenceTransform> ReferenceViewAnalysis<Transform> {
    /// Creates a new [`ReferenceViewAnalysis`] by validating every reference access descriptor in the provided
    /// region's closure and recording its transform path.
    #[inline]
    pub fn new<V: Value, O: ReferenceAccessOperation<Type = V::Type, Transform = Transform>>(
        region: RegionRef<'_, V, O>,
        capture_count: usize,
    ) -> Result<Self, ReferenceViewAnalysisError>
    where
        Transform: ReferenceTransform<Type = V::Type>,
        for<'t> &'t ReferenceType<Transform::Referent>: TryFrom<&'t V::Type, Error = TypeError>,
    {
        Self::new_with_arguments(
            region,
            &ReferenceAnalysisTransformArguments::new(region, Vec::new(), Some(capture_count), false),
        )
    }

    /// Creates a new [`ReferenceViewAnalysis`] by deriving reference access paths with the provided retained
    /// structural analysis cache key.
    fn new_with_arguments<V: Value, O: ReferenceAccessOperation<Type = V::Type, Transform = Transform>>(
        region: RegionRef<'_, V, O>,
        arguments: &ReferenceAnalysisTransformArguments,
    ) -> Result<Self, ReferenceViewAnalysisError>
    where
        Transform: ReferenceTransform<Type = V::Type>,
        for<'t> &'t ReferenceType<Transform::Referent>: TryFrom<&'t V::Type, Error = TypeError>,
    {
        // The structural analysis comes from the region's transform cache under the same key as this analysis,
        // so that it is derived at most once per closure and shared with every other consumer of that key (see
        // `RegionRef::reference_view_analysis`). Its failures convert into `ReferenceViewAnalysisError::Analysis`.
        let analysis = region.reference_analysis_impl(arguments)?;

        // Every instruction in the closure, including those in attached regions, contributes one path per reference
        // access. The layout validation reports the failing input index so that `InvalidAccess` can name the exact
        // reference input, whereas `validated_reference_access_descriptors` only produces a `ProgramError`.
        let mut paths = BTreeMap::new();
        for (id, instruction) in region.instructions_in_closure() {
            // Validate even instructions without accesses, so extraneous descriptors cannot hide on pure operations.
            let descriptors = reference_access_layout(instruction.operation(), instruction.inputs().len()).map_err(
                |(input_index, message)| ReferenceViewAnalysisError::InvalidAccess {
                    instruction: id,
                    input_index,
                    message,
                },
            )?;

            // `instructions_in_closure` yields only instructions of regions in this arena, so the lookup cannot fail.
            let current = region.with_id(id.region()).unwrap();
            let atoms = current.atoms();
            for (input_index, descriptor) in descriptors.iter().enumerate() {
                let Some(descriptor) = descriptor else { continue };

                // Every failure below is attributed to this access, so they all share one error constructor.
                let invalid = |message: String| ReferenceViewAnalysisError::InvalidAccess {
                    instruction: id,
                    input_index,
                    message,
                };

                // Check that the accessed atom is a reference to this transform family's referents. The layout
                // validation produced one descriptor per input, so indexing the inputs cannot panic. Atom lookups are
                // reported rather than unwrapped so that a malformed downstream program surfaces as an error instead
                // of a panic. The structural analysis already rejects accesses to non-reference inputs, but the type
                // check can still fail when the reference type does not project onto this family's referent type.
                let atom = instruction.inputs()[input_index];
                let source =
                    atoms.get(atom.index()).ok_or_else(|| invalid("reference input has no atom".to_string()))?;
                let source_type = source.r#type();
                let reference = <&ReferenceType<Transform::Referent>>::try_from(source_type.as_ref())
                    .map_err(|error| invalid(error.to_string()))?;

                // Collect the types of the access's dynamic bindings. The layout validation guarantees that the
                // descriptor's binding range lies within the instruction inputs, so slicing cannot panic. Bindings
                // must be ordinary values: an access declares reference effects only on its reference inputs, so a
                // reference-typed binding would be an undeclared use of a reference. It is rejected here rather than
                // left to each family's `validate_bindings`.
                let binding_atoms = &instruction.inputs()[descriptor.bindings()];
                let binding_types = binding_atoms
                    .iter()
                    .map(|atom| {
                        atoms
                            .get(atom.index())
                            .map(Typed::r#type)
                            .ok_or_else(|| invalid("transform binding has no atom".to_string()))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if binding_types.iter().any(|r#type| r#type.is_reference()) {
                    return Err(invalid("transform binding is a reference rather than an ordinary value".to_string()));
                }
                let binding_types = binding_types.iter().map(AsRef::as_ref).collect::<Vec<_>>();

                // Type-check the path against the root's referent. The access mode matters because only mutating
                // accesses must also prove that updates can be written back through every transform (refer to
                // `infer_reference_view_type`). The layout validation paired every descriptor with a declared access,
                // so the mode lookup cannot fail. The derived referent itself is discarded, since only the validation
                // outcome is needed here.
                let mode = instruction
                    .operation()
                    .effects()
                    .reference_accesses()
                    .find_map(|(input, mode)| (input == input_index).then_some(mode))
                    .unwrap();
                infer_reference_view_type(reference.referent(), descriptor.transforms(), &binding_types, mode)
                    .map_err(|error| invalid(error.to_string()))?;

                // Record the path with each binding identified by its program value, qualified by the instruction's
                // region so that bindings from different regions of the closure stay distinct in overlap comparisons.
                let bindings = binding_atoms.iter().map(|atom| ValueId::new(id.region(), *atom)).collect::<Vec<_>>();
                let path = ReferenceTransformPath::from_transforms(descriptor.transforms(), &bindings)
                    .map_err(|error| invalid(error.to_string()))?;
                paths.insert((id, input_index), path);
            }
        }

        Ok(Self { analysis, paths })
    }

    /// Returns the shared underlying [`ReferenceAnalysis`] of this [`ReferenceViewAnalysis`].
    #[inline]
    pub fn analysis(&self) -> &ReferenceAnalysis {
        &self.analysis
    }

    /// Returns the validated [`ReferenceTransformPath`]s of this [`ReferenceViewAnalysis`] keyed by [`InstructionId`]
    /// and reference input index.
    #[inline]
    pub fn paths(&self) -> impl '_ + Iterator<Item = ((InstructionId, usize), &ReferenceTransformPath<Transform>)> {
        self.paths.iter().map(|(access, path)| (*access, path))
    }

    /// Returns the validated [`ReferenceTransformPath`] for one reference access identified by the provided
    /// [`InstructionId`] and reference input index.
    #[inline]
    pub fn path(&self, instruction: InstructionId, input_index: usize) -> Option<&ReferenceTransformPath<Transform>> {
        self.paths.get(&(instruction, input_index))
    }

    /// Compares two reference access paths after resolving their allocation roots. Accesses in different regions are
    /// not comparable until their caller resolves region input bindings and distinct roots in one region are disjoint.
    pub fn overlap<V: Value, O: ReferenceAccessOperation<Type = V::Type, Transform = Transform>>(
        &self,
        region: RegionRef<'_, V, O>,
        lhs: (InstructionId, usize),
        rhs: (InstructionId, usize),
    ) -> Option<ReferenceViewOverlap>
    where
        Transform: ReferenceTransform<Type = V::Type>,
    {
        // Reference roots are "region-relative" meaning that the same allocation reaches a nested region through
        // one of that region's inputs, which is a distinct root there. Accesses in different regions are therefore
        // incomparable here, and a caller must first map them into one namespace through the region input bindings.
        if lhs.0.region() != rhs.0.region() {
            return None;
        }

        // Resolve both accesses to the reference atoms they read and to their recorded paths. Any lookup failure
        // means that one of the accesses does not belong to this analysis, which also makes them incomparable.
        let current = region.with_id(lhs.0.region()).ok()?;
        let lhs_atom = *current.instructions().get(lhs.0.index())?.inputs().get(lhs.1)?;
        let rhs_atom = *current.instructions().get(rhs.0.index())?.inputs().get(rhs.1)?;
        let lhs_path = self.path(lhs.0, lhs.1)?;
        let rhs_path = self.path(rhs.0, rhs.1)?;

        // Different roots are different allocations within one region, so no pair of paths can overlap. Only accesses
        // to the same root need the transform family's structural comparison of their paths.
        let root = self.analysis.root_of(ValueId::new(current.id(), lhs_atom))?;
        if root != self.analysis.root_of(ValueId::new(current.id(), rhs_atom))? {
            return Some(ReferenceViewOverlap::Disjoint);
        }

        // Every alias of a root denotes the complete referent, so both paths are relative to the root and the reference
        // type of either accessed atom is the root type against which they are compared.
        let root_type = current.atoms().get(lhs_atom.index())?.r#type();
        Some(lhs_path.overlap(rhs_path, root_type.as_ref()))
    }
}

impl<'r, V: Value, O: ReferenceAccessOperation<Type = V::Type>> RegionRef<'r, V, O>
where
    for<'t> &'t ReferenceType<<O::Transform as ReferenceTransform>::Referent>: TryFrom<&'t V::Type, Error = TypeError>,
{
    /// Returns the [`ReferenceViewAnalysis`] of this [`Region`]'s closure, retained in the region's transform
    /// cache under exactly the cache identity of [`reference_analysis`](Self::reference_analysis) (i.e., the same
    /// `capture_count` and closure region identifiers key both, so that a topology-preserving import that renumbers
    /// regions derives its own view analysis instead of being served paths keyed by another arena's identifiers, and
    /// repeated analysis of an unmoved region hits). The view analysis shares the retained structural analysis rather
    /// than deriving a second one. Refer to the documentation of [`ReferenceViewAnalysis::new`] for the view analysis
    /// itself as that function remains the uncached path.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading inputs of this region that originate in a lifted capture table.
    ///
    /// # Errors
    ///
    /// Returns the [`ReferenceViewAnalysisError`] naming the first violated rule. A failed analysis is not retained.
    pub fn reference_view_analysis(
        self,
        capture_count: usize,
    ) -> Result<Arc<ReferenceViewAnalysis<O::Transform>>, ReferenceViewAnalysisError> {
        let arguments = ReferenceAnalysisTransformArguments::new(self, Vec::new(), Some(capture_count), false);
        let artifact = self.transform::<ReferenceViewAnalysisTransform, _, ReferenceViewAnalysisError>(
            arguments,
            |region, arguments| {
                Ok(TransformArtifact::new(
                    Vec::new(),
                    Arc::new(ReferenceViewAnalysis::new_with_arguments(region, arguments)?),
                ))
            },
        )?;
        let (programs, analysis) = artifact.into_parts();
        assert!(programs.is_empty(), "reference view analysis transform retained a program");
        Ok(analysis)
    }
}

/// Lifecycles of selected local [`ReferenceRoot`]s of one [`Region`], derived from its [`ReferenceAnalysis`].
///
/// A local root is a [`ReferenceRoot::Allocation`] performed by an instruction of the region itself. Its _lifecycle_
/// consists of its allocation and of every instruction that accesses it, directly or inside an attached computation
/// region (i.e., as reported by [`ReferenceAnalysis::transitive_access`]). A lifecycle's state is private to the
/// region: nothing outside the lifecycle observes it except through the values that its reads and freezes produce.
/// Replaying the instructions of a set of lifecycles in program order therefore reproduces exactly the values that
/// their accesses observed, provided that every replayed access is preceded by the earlier mutations of each root it
/// touches (i.e., its _state predecessors_) and that the replayed instructions have no other effects.
///
/// An instruction is _recomputable_ when copying it into a recomputation cannot duplicate or reorder an observable
/// effect. This holds for pure instructions and for instructions whose only effects are on tracked roots. Recomputing
/// an access of an untracked root (e.g., a reference-typed input) could observe changed state. Recomputing deferred
/// work would repeat its transformation obligation.
///
/// An operation with [atomic data flow](RegionDataFlow::Atomic) can also recreate the private state of its single
/// computation region when only values cross the operation boundary and the region returns no outputs (e.g., a
/// kernel call). Its only effects must be accesses to or allocations of references confined to that region. Both
/// kinds of stateful replay exclude nested transformation rules and atomic accumulations in computation regions.
/// Executing a rule can have additional effects, and the order of atomic updates can change the result.
///
/// Transposition uses these facts to replay the primal lifecycles that a transposed linear program recomputes, and
/// [`Program::without_unobserved_local_references`] uses them to remove lifecycles that nothing observes. They are
/// derived from a [`ReferenceAnalysis`] through [`ReferenceAnalysis::local_lifecycles`].
pub(crate) struct LocalReferenceLifecycles {
    /// Selected local roots that each instruction of the region allocates or accesses, in canonical root order,
    /// indexed by the instruction's position in the region's instruction list.
    roots: Vec<Vec<ReferenceRoot>>,

    /// Positions, in the region's instruction list, of the instructions that allocate or mutate each selected root,
    /// in program order.
    mutations: BTreeMap<ReferenceRoot, Vec<usize>>,

    /// Whether each instruction is recomputable (refer to the documentation of [`LocalReferenceLifecycles`]),
    /// indexed by the instruction's position in the region's instruction list.
    recomputable: Vec<bool>,
}

impl LocalReferenceLifecycles {
    /// Returns the selected local roots that the instruction at position `index` of the region's instruction list
    /// allocates or accesses, in canonical root order. The slice is empty for an instruction that belongs to no
    /// tracked lifecycle.
    #[inline]
    pub(crate) fn roots(&self, index: usize) -> &[ReferenceRoot] {
        &self.roots[index]
    }

    /// Returns whether the instruction at position `index` of the region's instruction list is recomputable.
    /// Refer to the documentation of [`LocalReferenceLifecycles`] for information on what that means.
    #[inline]
    pub(crate) fn is_recomputable(&self, index: usize) -> bool {
        self.recomputable[index]
    }

    /// Returns whether each instruction and all state predecessors needed to reproduce its observations are
    /// recomputable. Every dependency precedes its consumer, so a forward pass evaluates each instruction once.
    pub(crate) fn replayable_instructions(&self) -> Vec<bool> {
        let mut replayable = Vec::with_capacity(self.recomputable.len());
        for (index, recomputable) in self.recomputable.iter().enumerate() {
            let eligible = *recomputable && self.state_predecessors(index).all(|predecessor| replayable[predecessor]);
            replayable.push(eligible);
        }
        replayable
    }

    /// Returns the latest strictly earlier allocation or mutation for each selected root touched by instruction
    /// `index`. Replaying the transitive closure reproduces every earlier mutation, while each direct dependency
    /// list contains at most one instruction per root. Reads do not mutate the root and are never predecessors.
    pub(crate) fn state_predecessors(&self, index: usize) -> impl '_ + Iterator<Item = usize> {
        self.roots[index].iter().filter_map(move |root| {
            let mutations = &self.mutations[root];
            let earlier = mutations.partition_point(|predecessor| *predecessor < index);
            earlier.checked_sub(1).map(|position| mutations[position])
        })
    }

    /// Returns the positions, in the instruction list of `region`, of the instructions that recomputing the atoms in
    /// `seeds` requires, in program order: the closure of the seeds under data dependencies and, for every instruction
    /// that belongs to a tracked lifecycle, under its state predecessors. The traversal stops at atoms for which
    /// `is_boundary` holds, at region inputs, and at constants.
    ///
    /// # Parameters
    ///
    ///   - `region`: [`Region`] from which these lifecycles were derived.
    ///   - `instruction_by_output`: Position, in the instruction list of `region`, of the instruction producing each
    ///     atom of `region`, or [`None`] for inputs and constants.
    ///   - `seeds`: Atoms whose producers are needed.
    ///   - `is_boundary`: Predicate identifying atoms whose producers are not needed (e.g., values that are already
    ///     available).
    pub(crate) fn slice<
        V: Value,
        O: Operation<Type = V::Type>,
        S: IntoIterator<Item = AtomId>,
        F: Fn(AtomId) -> bool,
    >(
        &self,
        region: RegionRef<'_, V, O>,
        instruction_by_output: &[Option<usize>],
        seeds: S,
        is_boundary: F,
    ) -> BTreeSet<usize> {
        let mut needed = BTreeSet::new();
        let mut visited = vec![false; region.atoms().len()];
        let mut atoms = seeds.into_iter().collect::<Vec<_>>();
        let mut instructions = Vec::new();
        loop {
            while let Some(atom) = atoms.pop() {
                if is_boundary(atom) || std::mem::replace(&mut visited[atom.index()], true) {
                    continue;
                }
                if let Some(index) = instruction_by_output[atom.index()] {
                    instructions.push(index);
                }
            }
            let Some(index) = instructions.pop() else {
                return needed;
            };
            if needed.insert(index) {
                atoms.extend(region.instructions()[index].inputs().iter().copied());
                instructions.extend(self.state_predecessors(index));
            }
        }
    }
}

impl ReferenceAnalysis {
    /// Returns the [`LocalReferenceLifecycles`] of the local roots of `region` that `is_selected` selects, derived
    /// from this analysis. Roots that are not local allocations of `region` (e.g., reference-typed inputs) are never
    /// selected. Nothing is retained as the lifecycles depend on the selection, which differs between consumers.
    ///
    /// # Parameters
    ///
    ///   - `region`: [`Region`] that this [`ReferenceAnalysis`] analyzed, whose instructions own the lifecycles.
    ///   - `is_selected`: Predicate selecting the local roots whose lifecycles are tracked. An instruction that
    ///     allocates or accesses any other root is not recomputable.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `region` is not the region that this analysis analyzed,
    /// and propagates errors of computing instruction effects.
    pub(crate) fn local_lifecycles<V: Value, O: Operation<Type = V::Type>, F: Fn(ReferenceRoot) -> bool>(
        &self,
        region: RegionRef<'_, V, O>,
        is_selected: F,
    ) -> Result<LocalReferenceLifecycles, ProgramError> {
        if region.id() != self.region {
            return Err(ProgramError::MalformedProgram(format!(
                "cannot derive local reference lifecycles of region {} from the reference analysis of region {}",
                region.id(),
                self.region,
            )));
        }

        // Only allocations performed by instructions of `region` itself can have lifecycles that are private to it.
        // Reference-typed inputs, external constants, and allocations of nested regions are never tracked, whatever
        // `is_selected` says, and touching them makes an instruction non-recomputable below.
        let is_tracked = |root: ReferenceRoot| {
            matches!(root, ReferenceRoot::Allocation { instruction, .. } if instruction.region() == region.id())
                && is_selected(root)
        };

        let mut replayable_bodies = BTreeMap::new();
        let mut can_replay_regions = |index: usize, tracked: bool| -> Result<bool, ProgramError> {
            let instruction = &region.instructions()[index];
            let operation = instruction.operation();

            // Outside a tracked lifecycle, only a call that owns its private state can recreate it on replay.
            if !tracked {
                let [body] = instruction.regions() else { return Ok(false) };
                if operation.region_role(0) != Some(RegionRole::Computation)
                    || !matches!(operation.region_data_flow(), RegionDataFlow::Atomic)
                    || !operation.effects().summary().is_pure()
                    || !region.with_id(*body)?.output_ids().is_empty()
                    || instruction
                        .inputs()
                        .iter()
                        .chain(instruction.outputs())
                        .any(|atom| region.atoms()[atom.index()].r#type().is_reference())
                {
                    return Ok(false);
                }
            }

            // A tracked access can share a region with a call that touches only its own state. Check each body
            // once because the execution summary omits dormant rules and cannot distinguish atomic updates.
            for (&body, slot) in instruction.regions().iter().zip(operation.region_slots()) {
                if slot.role != RegionRole::Computation {
                    continue;
                }

                let body = region.with_id(body)?;
                let replayable = replayable_bodies.entry(body.id()).or_insert_with(|| {
                    body.instructions_in_closure().all(|(_, instruction)| {
                        let operation = instruction.operation();
                        operation.region_slots().iter().all(|slot| slot.role == RegionRole::Computation)
                            && operation
                                .effects()
                                .reference_accesses()
                                .all(|(_, mode)| mode != ReferenceAccessMode::AtomicAccumulate)
                    })
                });

                if !*replayable {
                    return Ok(false);
                }
            }

            Ok(true)
        };

        let instruction_count = region.instructions().len();
        let mut roots = vec![Vec::new(); instruction_count];
        let mut mutations = BTreeMap::<ReferenceRoot, Vec<usize>>::new();
        let mut recomputable = vec![false; instruction_count];
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            let mut touched = BTreeSet::new();
            let mut touches_other_roots = false;

            // An allocation defines the initial state of its root, so it heads the root's mutation list: every later
            // access of the root must be replayed after it. Allocating an untracked root is state that no tracked
            // lifecycle accounts for.
            for output_index in instruction.operation().effects().allocation_output_indices() {
                let root = ReferenceRoot::Allocation { instruction: id, output_index };
                if is_tracked(root) {
                    touched.insert(root);
                    mutations.entry(root).or_default().push(index);
                } else {
                    touches_other_roots = true;
                }
            }

            // Transitive accesses cover the accesses that the instruction performs directly and inside its attached
            // computation regions, expressed in the namespace of `region` (i.e., nested region inputs are substituted
            // by the caller roots bound to them). A nested region may therefore read or update a tracked root, and
            // that access counts as an access by this instruction.
            for (root, modes) in
                self.transitive_access(id).map(ReferenceTransitiveAccess::access_modes).into_iter().flatten()
            {
                if !is_tracked(*root) {
                    touches_other_roots = true;
                    continue;
                }

                // Any access other than a pure read (e.g., a write, an accumulation, or a freeze that consumes the
                // root) changes the state that later accesses observe, so it is a state predecessor of those accesses.
                // An instruction that both allocates and mutates the same root is recorded once.
                touched.insert(*root);
                let is_mutation = modes.iter().any(|mode| *mode != ReferenceAccessMode::Read);
                let root_mutations = mutations.entry(*root).or_default();
                if is_mutation && root_mutations.last() != Some(&index) {
                    root_mutations.push(index);
                }
            }

            // Only reference-derived state can be attributed to tracked roots or confined to the operation's body.
            let effects = region.instruction_effects(index)?;
            recomputable[index] = !touches_other_roots
                && (effects.is_pure()
                    || effects.classes() == EffectClasses::single(EffectClass::OrderedState)
                        && !effects.has_explicit_ordered_state()
                        && !effects.has_deferred_work()
                        && can_replay_regions(index, !touched.is_empty())?);
            roots[index] = touched.into_iter().collect();
        }

        Ok(LocalReferenceLifecycles { roots, mutations, recomputable })
    }
}

impl<
    V: Value,
    O: Operation<Type = V::Type>,
    Input: Parameterized<V, ParameterStructure: Clone>,
    Output: Parameterized<V, ParameterStructure: Clone>,
> Program<V, O, Input, Output>
{
    /// Returns this [`Program`] without the unobserved lifecycles of the local references that its entry region
    /// allocates at `allocations`, followed by dead code elimination (refer to [`Program::into_simplified`] for more
    /// information on that). The lifecycle of such a reference is its allocation together with every instruction that
    /// accesses it (refer to [`LocalReferenceLifecycles`] for more information on reference lifecycles). Its state is
    /// private to the program, so when no value that its instructions produce reaches a program output or an
    /// instruction outside the lifecycle, and when its instructions have no effects beyond that state, removing the
    /// whole lifecycle cannot change the program's behavior. Dead code elimination alone retains such lifecycles
    /// because reference accesses are ordered state effects. Lifecycles that share an instruction are removed together
    /// or not at all, and removing one lifecycle can leave another one unobserved.
    ///
    /// Transposition uses this after replaying the primal lifecycles that a transposed program recomputes (via
    /// [`RegionRef::transpose`]), because a replayed lifecycle may only have fed transpose rules that ignore their
    /// known inputs.
    ///
    /// # Parameters
    ///
    ///   - `allocations`: Output [`AtomId`]s of reference allocations in the entry region whose lifecycles
    ///     may be removed. Other lifecycles are always retained.
    pub(crate) fn without_unobserved_local_references(
        self,
        allocations: &HashSet<AtomId>,
    ) -> Result<Self, ProgramError> {
        if allocations.is_empty() {
            return Ok(self);
        }

        let region = self.entry_region_ref();
        let analysis = region.reference_analysis(0)?;
        let instructions = region.instructions();
        let is_candidate = |root: ReferenceRoot| match root {
            ReferenceRoot::Allocation { instruction, output_index } => instructions[instruction.index()]
                .outputs()
                .get(output_index)
                .is_some_and(|output| allocations.contains(output)),
            _ => false,
        };
        let lifecycles = analysis.local_lifecycles(region, is_candidate)?;

        // Group the candidate roots into the lifecycles that must be removed together. Roots touched by one instruction
        // share a group, and a group containing a non-recomputable instruction or an escaping root is always retained.
        let mut groups = BTreeMap::<ReferenceRoot, usize>::new();
        let mut group_members = Vec::<Vec<usize>>::new();
        let mut group_retained = Vec::<bool>::new();
        for (index, roots) in (0..instructions.len()).map(|index| (index, lifecycles.roots(index))) {
            let Some(first) = roots.first() else {
                continue;
            };

            let group = *groups.entry(*first).or_insert_with(|| {
                group_members.push(Vec::new());
                group_retained.push(false);
                group_members.len() - 1
            });

            for root in &roots[1..] {
                match groups.get(root).copied() {
                    Some(other) if other != group => {
                        let members = std::mem::take(&mut group_members[other]);
                        group_members[group].extend(members);
                        group_retained[group] |= group_retained[other];
                        groups.values_mut().filter(|value| **value == other).for_each(|value| *value = group);
                    }
                    Some(_) => {}
                    None => {
                        groups.insert(*root, group);
                    }
                }
            }

            group_members[group].push(index);
            group_retained[group] |= !lifecycles.is_recomputable(index);
        }

        for root in analysis.output_roots().iter().flatten() {
            if let Some(group) = groups.get(root) {
                group_retained[*group] = true;
            }
        }

        // Assume that every other group is unobserved, compute liveness by walking the region backward, and retain any
        // group that turns out to be observed. Retaining a group only makes more values live, so the iteration reaches
        // its fixed point after at most one additional pass per group. The liveness of the final pass also identifies
        // the pure instructions that only fed unobserved groups, which must be dropped together with those groups.
        let mut live_instructions = vec![false; instructions.len()];
        loop {
            let mut live = vec![false; region.atoms().len()];
            region.output_ids().iter().for_each(|output| live[output.index()] = true);
            for (index, instruction) in instructions.iter().enumerate().rev() {
                // All roots that an instruction touches belong to one group, so its first root identifies the group.
                live_instructions[index] = match lifecycles.roots(index).first() {
                    Some(root) => group_retained[groups[root]],
                    None => {
                        region.instruction_effects(index)?.is_retained_when_unused()
                            || instruction.outputs().iter().any(|output| live[output.index()])
                    }
                };
                if live_instructions[index] {
                    instruction.inputs().iter().for_each(|input| live[input.index()] = true);
                }
            }

            // Instructions of groups assumed unobserved mark none of their inputs live, so an output of such a group is
            // live exactly when a program output or an instruction outside the unobserved groups consumes it.
            let observed = (0..group_members.len())
                .filter(|group| !group_retained[*group])
                .filter(|group| {
                    group_members[*group]
                        .iter()
                        .any(|index| instructions[*index].outputs().iter().any(|output| live[output.index()]))
                })
                .collect::<Vec<_>>();
            if observed.is_empty() {
                break;
            }
            observed.into_iter().for_each(|group| group_retained[group] = true);
        }

        if group_retained.iter().all(|retained| *retained) {
            return Ok(self);
        }

        let entry = self.entry();
        let mut regions = self.regions().iter().cloned().collect::<Vec<_>>();
        let source = &regions[entry.index()];
        let instructions = source
            .instructions()
            .iter()
            .enumerate()
            .filter(|(index, _)| live_instructions[*index])
            .map(|(_, instruction)| instruction.clone())
            .collect();
        regions[entry.index()] = Region::new(
            source.atoms().to_vec(),
            source.input_ids().to_vec(),
            source.output_ids().to_vec(),
            instructions,
        );

        // Removing a region-carrying instruction can orphan its descendants. Compact the surviving closure before
        // constructing the program, whose validation requires every region to be reachable from its entry.
        let (regions, entry) = compact_regions(regions, entry);
        Program::new(self.input_structure().clone(), self.output_structure().clone(), regions, entry)?.into_simplified()
    }

    /// Returns this [`Program`] without the unused [`Instruction`](crate::Instruction)s whose only observable effects
    /// are accesses to references that their own attached [`Region`]s own, followed by dead code elimination (refer to
    /// [`Program::into_simplified`] for more information on that). Such a reference is either an input that the
    /// attaching operation creates for its region (i.e., [`InputRegionProvenance::Local`]) or an allocation performed
    /// inside the attached regions. Its state is private to one application of the operation and cannot leave it as a
    /// reference, so when nothing uses the outputs of the application, removing it cannot change the behavior of the
    /// program. Dead code elimination alone retains such an instruction because every reference access is an ordered
    /// state effect that is observable when unused (e.g., a kernel call whose body reads and writes its parameters
    /// and whose outputs nothing uses).
    ///
    /// An instruction is removed only when all of the following hold. Every other instruction is treated as in
    /// [`Program::into_simplified`].
    ///
    ///   - None of its outputs is used, after the other instructions that this function removes are gone.
    ///   - Its operation declares no effect of its own that is retained when unused, so that the effects of its
    ///     attached computation regions are the only reason to retain it.
    ///   - Its [`EffectsSummary`](crate::EffectsSummary) consists of [`EffectClass::OrderedState`] alone, with no
    ///     explicitly declared ordered state and no [deferred work](crate::Effects#deferred-work).
    ///   - The [`ReferenceAnalysis`] of the program reports no [`ReferenceTransitiveAccess`] for it, meaning that it
    ///     accesses no reference of the region that contains it, and no reference that its regions capture.
    ///
    /// Only the regions that execute as part of the program are considered (i.e., the entry region and the regions
    /// reachable from it through [`RegionRole::Computation`] slots), because the analysis covers no other region.
    /// The analysis treats inherited captures and concrete reference constants as external roots, so this function
    /// needs no capture count. A program whose analysis fails is returned unchanged, so that the consumer that owns
    /// its reference contract reports the failure.
    ///
    /// Lowering uses this before it selects kernels, so that an unused kernel call is neither compiled nor executed.
    pub fn without_unobserved_nested_references(self) -> Result<Self, ProgramError> {
        // Find the instructions that only the effects of their attached regions retain. Most programs have none, and
        // they are returned before any reference analysis.
        let entry = self.entry();
        let mut is_executed = vec![false; self.regions().len()];
        is_executed[entry.index()] = true;
        let mut pending = vec![entry];
        let mut candidates = HashSet::new();
        while let Some(region_id) = pending.pop() {
            let region = self.region_ref(region_id)?;
            for (index, instruction) in region.instructions().iter().enumerate() {
                let operation = instruction.operation();
                for (region_index, attached) in instruction.regions().iter().enumerate() {
                    if operation.region_role(region_index) == Some(RegionRole::Computation)
                        && !std::mem::replace(&mut is_executed[attached.index()], true)
                    {
                        pending.push(*attached);
                    }
                }

                let effects = region.instruction_effects(index)?;
                if effects.has_observable_effects_when_unused()
                    && !effects.has_deferred_work()
                    && !effects.has_explicit_ordered_state()
                    && effects.classes() == EffectClasses::single(EffectClass::OrderedState)
                    && !operation.effects().summary().is_retained_when_unused()
                {
                    candidates.insert(InstructionId::new(region_id, index));
                }
            }
        }

        if candidates.is_empty() {
            return Ok(self);
        }

        let Ok(analysis) = self.entry_region_ref().reference_analysis_with_configuration(None, true, &[]) else {
            return Ok(self);
        };
        candidates
            .retain(|instruction| analysis.transitive_access(*instruction).is_none_or(|access| access.is_empty()));
        if candidates.is_empty() {
            return Ok(self);
        }

        // Walk every executed region backward, treating the candidates as pure work. An instruction that this leaves
        // dead is removed together with the pure work that only fed it.
        let mut regions = self.regions().iter().cloned().collect::<Vec<_>>();
        let mut is_changed = false;
        for region_index in (0..regions.len()).filter(|index| is_executed[*index]) {
            let region_id = RegionId::new(region_index);
            let region = self.region_ref(region_id)?;
            let instructions = region.instructions();
            let mut is_used = vec![false; region.atoms().len()];
            region.output_ids().iter().for_each(|output| is_used[output.index()] = true);
            let mut is_live = vec![false; instructions.len()];
            for (index, instruction) in instructions.iter().enumerate().rev() {
                let is_retained = !candidates.contains(&InstructionId::new(region_id, index))
                    && region.instruction_effects(index)?.is_retained_when_unused();
                is_live[index] = is_retained || instruction.outputs().iter().any(|output| is_used[output.index()]);
                if is_live[index] {
                    instruction.inputs().iter().for_each(|input| is_used[input.index()] = true);
                }
            }

            let is_removed =
                |index: usize| !is_live[index] && candidates.contains(&InstructionId::new(region_id, index));
            if !(0..instructions.len()).any(is_removed) {
                continue;
            }

            is_changed = true;
            let source = &regions[region_index];
            let instructions = source
                .instructions()
                .iter()
                .enumerate()
                .filter(|(index, _)| is_live[*index])
                .map(|(_, instruction)| instruction.clone())
                .collect();
            regions[region_index] = Region::new(
                source.atoms().to_vec(),
                source.input_ids().to_vec(),
                source.output_ids().to_vec(),
                instructions,
            );
        }

        if !is_changed {
            return Ok(self);
        }

        // Removing a region-carrying instruction can orphan its descendants. Compact the surviving closure before
        // constructing the program, whose validation requires every region to be reachable from its entry.
        let (regions, entry) = compact_regions(regions, entry);
        Program::new(self.input_structure().clone(), self.output_structure().clone(), regions, entry)?.into_simplified()
    }
}

/// Per-[`ReferenceRoot`] record of a [`ReferenceAnalysis`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ReferenceRootRecord {
    /// Logical external source, present only for inputs of the analyzed region.
    source: Option<ReferenceSource>,

    /// Direct and transitive access modes performed on the root.
    access_modes: BTreeSet<ReferenceAccessMode>,
}

/// Resolution of one reference-typed value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ValueRecord {
    /// Root the value denotes.
    root: ReferenceRoot,

    /// Alias edge defining the value, if it is an alias.
    alias: Option<ReferenceAliasEdge>,
}

/// Result of analyzing one region, with nested accesses and materialization requirements included. Structural analysis
/// uses the region's own namespace and retains this result. Boundary analysis uses caller identities and derives a
/// fresh result for each attachment.
#[derive(Clone, Debug)]
pub(super) struct RegionSummary {
    /// Capture scope the region was analyzed under which is set to the root bound at each capture position,
    /// or [`None`] for a non-reference value.
    pub(super) scope: Rc<[Option<ReferenceRoot>]>,

    /// Direct and transitive access modes per root, including the region's local allocations.
    pub(super) accesses: BTreeMap<ReferenceRoot, BTreeSet<ReferenceAccessMode>>,

    /// Reference roots needed when replay materializes instruction inputs or region outputs, including inherited
    /// captures. Collected only for boundary summaries; cached structural analysis does not use this set.
    /// Materialization alone is not a semantic reference access.
    pub(super) reached: BTreeSet<ReferenceRoot>,

    /// Root of each region output, or [`None`] for value outputs.
    pub(super) outputs: Vec<Option<ReferenceRoot>>,
}

/// Mutable state backing a single [`ReferenceAnalysis::new`] traversal.
struct Traversal<'r, V: Value, O: Operation<Type = V::Type>> {
    /// Borrowed analyzed region, whose inputs are the external roots.
    entry: RegionRef<'r, V, O>,

    /// Number of leading analyzed region inputs that originate in a lifted capture table.
    capture_count: usize,

    /// Capture scope in which unbound capture constants may become external reference roots. Present only when
    /// analyzing an open region with constant resolution enabled and no explicit capture bindings. Nested regions that
    /// inherit this scope share its [`Rc`] identity and retain that permission. Regions declaring their own capture
    /// bindings receive a different scope and must resolve captures through those bindings, even when both scopes
    /// contain the same roots. [`None`] disables this exception for unbound captures.
    constant_scope: Option<Rc<[Option<ReferenceRoot>]>>,

    /// Whether concrete reference constants can be resolved regardless of the active capture scope.
    resolve_constants: bool,

    /// Entry input indices that may be consumed directly in the entry region, excluding lifted captures.
    consumable_inputs: Vec<usize>,

    /// [`ReferenceAnalysis`] that is being constructed/accumulated.
    analysis: ReferenceAnalysis,

    /// Maps external references encountered as constants to the first [`ReferenceRoot::Constant`] recorded for them.
    /// An unbound capture uses `(Some(capture_index), None)` within the inherited scope identified by `constant_scope`.
    /// A concrete reference without a capture index uses `(None, Some(reference_id))`. Constants resolved through
    /// active capture bindings already have roots and do not need entries here. Reusing the first root makes distinct
    /// constant atoms that name the same capture slot or concrete reference share a root, including across nested
    /// regions. For example, two constants naming inherited capture slot `2` must not be analyzed as independent
    /// references merely because they have different atom identifiers.
    constant_roots: HashMap<(Option<usize>, Option<ReferenceId>), ReferenceRoot>,

    /// Summaries of the regions analyzed so far, so shared regions are analyzed once.
    summaries: HashMap<RegionId, RegionSummary>,
}

impl<'r, V: Value, O: Operation<Type = V::Type>> Traversal<'r, V, O> {
    /// Creates a new empty [`Traversal`].
    ///
    /// # Parameters
    ///
    ///   - `region`: Entry region whose computation closure will be analyzed.
    ///   - `capture_count`: Number of leading entry inputs originating in a lifted capture table.
    ///   - `constant_scope`: Original inherited capture scope when resolving constants before capture lifting.
    ///     This must share its [`Rc`] identity with the scope supplied to the initial traversal, so nested scopes
    ///     with equal contents can still be distinguished from the inherited scope. Use [`None`] otherwise.
    ///   - `resolve_constants`: Whether concrete reference constants may resolve independently of capture bindings.
    ///   - `consumable_inputs`: Entry input indices whose reference ownership is transferred to the region.
    fn new(
        region: RegionRef<'r, V, O>,
        capture_count: usize,
        constant_scope: Option<Rc<[Option<ReferenceRoot>]>>,
        resolve_constants: bool,
        consumable_inputs: &[usize],
    ) -> Self {
        Self {
            entry: region,
            capture_count,
            constant_scope,
            resolve_constants,
            consumable_inputs: consumable_inputs.to_vec(),
            analysis: ReferenceAnalysis {
                region: region.id(),
                roots: BTreeMap::new(),
                values: BTreeMap::new(),
                access_modes: Vec::new(),
                region_input_bindings: Vec::new(),
                transitive_accesses: BTreeMap::new(),
                output_roots: Vec::new(),
            },
            constant_roots: HashMap::new(),
            summaries: HashMap::new(),
        }
    }

    /// Consumes this traversal, starting [`visit_region`](Self::visit_region) from the entry region supplied at
    /// construction. Returns the accumulated [`ReferenceAnalysis`] and the entry region's [`RegionSummary`].
    /// Structural analysis uses the former while reference discharge uses the latter.
    ///
    /// # Parameters
    ///
    ///   - `scope`: Active capture bindings for the entry region, passed unchanged to [`Self::visit_region`].
    ///   - `inputs`: Optional caller bindings for the entry inputs. Refer to [`Self::visit_region`]
    ///     for their validation requirements and how they select the analysis mode.
    fn analyze(
        mut self,
        scope: Rc<[Option<ReferenceRoot>]>,
        inputs: Option<&[Option<ReferenceRoot>]>,
    ) -> Result<(ReferenceAnalysis, RegionSummary), ReferenceAnalysisError> {
        let summary = self.visit_region(self.entry, scope, inputs)?;
        Ok((self.analysis, summary))
    }

    /// Analyzes references in `region` and its attached computation regions, updating this traversal's records and
    /// returning a [`RegionSummary`] of reference accesses and outputs. Dormant rule regions are skipped. The initial
    /// call visits the entry region; recursive calls visit attached regions.
    ///
    /// With `inputs` set to [`None`], each reference input defines a distinct root in its region. A shared region's
    /// summary is reused after checking that its capture bindings agree with the earlier visit. Incompatible bindings
    /// are rejected rather than analyzed as a second configuration.
    ///
    /// With `inputs` set to [`Some`], reference inputs use the supplied caller roots, which may alias one another.
    /// Each attachment is analyzed separately because those roots and capture bindings can differ between callers.
    /// This mode also records roots needed to materialize values and ignores unused constants for reference discharge.
    ///
    /// # Parameters
    ///
    ///   - `region`: Entry or attached region to visit within this traversal's computation closure.
    ///   - `scope`: Root bound at each active capture position, or [`None`] for a non-reference capture.
    ///     These bindings resolve capture constants in this region and in attached regions that inherit the scope.
    ///   - `inputs`: Caller root for each reference input, or [`None`] for a non-reference input, when analyzing
    ///     supplied boundary identities. The caller must validate the slice's length and types. Pass [`None`] instead
    ///     to analyze reference inputs as distinct roots and reuse shared-region summaries.
    fn visit_region(
        &mut self,
        region: RegionRef<'r, V, O>,
        scope: Rc<[Option<ReferenceRoot>]>,
        inputs: Option<&[Option<ReferenceRoot>]>,
    ) -> Result<RegionSummary, ReferenceAnalysisError> {
        let region_id = region.id();
        if inputs.is_none()
            && let Some(summary) = self.summaries.get(&region_id)
        {
            // An inherited open scope permits unresolved capture constants, whereas an explicitly rebound scope
            // does not, even when both contain the same roots (for example, two empty scopes). Reusing a summary
            // requires the same bindings and the same permission to resolve those constants as external roots.
            if summary.scope != scope
                || self
                    .constant_scope
                    .as_ref()
                    .is_some_and(|initial| Rc::ptr_eq(initial, &summary.scope) != Rc::ptr_eq(initial, &scope))
            {
                return Err(ReferenceAnalysisError::InvalidCaptureScope {
                    region: region_id,
                    message: "shared region is reached under two different capture scopes".to_string(),
                });
            }
            return Ok(summary.clone());
        }

        let is_entry = region_id == self.entry.id();
        let atoms = region.atoms();
        let is_reference = |atom: AtomId| atoms[atom.index()].r#type().is_reference();
        let value_id = |atom: AtomId| ValueId::new(region_id, atom);

        // Reference-typed inputs are complete roots. Only the entry region's inputs are external;
        // nested input roots are substituted through the attaching instruction when its summary is composed.
        region.input_ids().iter().copied().enumerate().filter(|(_, input)| is_reference(*input)).for_each(
            |(input_index, input)| {
                let root = inputs.map_or(ReferenceRoot::RegionInput { region: region_id, input_index }, |inputs| {
                    // Input bindings have been validated by the entry adapter or the attaching instruction.
                    inputs[input_index].unwrap()
                });
                let source = is_entry.then(|| ReferenceSource::from_flat_input_index(input_index, self.capture_count));
                self.analysis
                    .roots
                    .entry(root)
                    .or_insert_with(|| ReferenceRootRecord { source, ..ReferenceRootRecord::default() });
                self.analysis.values.insert(value_id(input), ValueRecord { root, alias: None });
            },
        );

        // Boundary summaries follow replay, which lifts constants only when an instruction input or a region output
        // uses them. Materialization is distinct from access effects: even an ignored argument has to be supplied.
        // Structural analysis validates all constants and needs no materialization scan.
        let materialized = if inputs.is_some() {
            region
                .instructions()
                .iter()
                .flat_map(|instruction| instruction.inputs().iter().copied())
                .chain(region.output_ids().iter().copied())
                .collect::<BTreeSet<_>>()
        } else {
            BTreeSet::new()
        };

        // Reference-typed constants resolve through the active capture scope. Materializing one is not an access.
        for (atom_id, constant) in atoms
            .iter()
            .enumerate()
            .filter_map(|(index, atom)| atom.as_constant().map(|constant| (AtomId::new(index), constant)))
            .filter(|(atom_id, constant)| {
                constant.r#type().is_reference() && (inputs.is_none() || materialized.contains(atom_id))
            })
        {
            let capture_index = constant.capture_index();
            let root = match capture_index.and_then(|index| scope.get(index).copied().flatten()) {
                Some(root) => root,
                None if self.resolve_constants
                    && (capture_index.is_none() && constant.reference_id().is_some()
                        || self.constant_scope.as_ref().is_some_and(|initial| Rc::ptr_eq(initial, &scope))
                            && capture_index.is_some()) =>
                {
                    let key = match capture_index {
                        Some(index) => (Some(index), None),
                        None => (None, constant.reference_id()),
                    };
                    let root =
                        *self.constant_roots.entry(key).or_insert(ReferenceRoot::Constant { value: value_id(atom_id) });
                    self.analysis.roots.entry(root).or_default();
                    root
                }
                None => {
                    let Some(capture_index) = capture_index else {
                        return Err(ReferenceAnalysisError::InvalidReferenceConstant {
                            region: region_id,
                            atom: atom_id,
                        });
                    };
                    return Err(ReferenceAnalysisError::InvalidReferenceCapture {
                        region: region_id,
                        atom: atom_id,
                        capture_index,
                        capture_count: scope.len(),
                    });
                }
            };
            self.analysis.values.insert(value_id(atom_id), ValueRecord { root, alias: None });
        }

        let mut summary = RegionSummary {
            scope: Rc::clone(&scope),
            accesses: BTreeMap::new(),
            reached: BTreeSet::new(),
            outputs: Vec::new(),
        };

        let mut consumed = BTreeMap::<ReferenceRoot, InstructionId>::new();
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region_id, index);
            let operation = instruction.operation();
            let name = operation.name();
            let malformed = |message: String| ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: name,
                instruction: id,
                message,
            };

            let input_atom = |input_index: usize, role: &str| {
                instruction.inputs().get(input_index).copied().ok_or_else(|| {
                    malformed(format!(
                        "{} input {} is out of range for an application with {} inputs",
                        role,
                        input_index,
                        instruction.inputs().len(),
                    ))
                })
            };

            let use_after_consume =
                |root: ReferenceRoot, consumer: InstructionId| ReferenceAnalysisError::UseAfterConsume {
                    operation: name,
                    instruction: id,
                    root,
                    consumer,
                    consumer_operation: region.instructions()[consumer.index()].operation().name(),
                };

            // Direct accesses declared by the operation, in declaration order.
            let effects = operation.effects();
            for (input_index, mode) in effects.reference_accesses() {
                let atom = input_atom(input_index, "accessed")?;
                let record = self.resolve(value_id(atom), name, id, input_index)?;
                let root = record.root;
                if let Some(consumer) = consumed.get(&root) {
                    return Err(use_after_consume(root, *consumer));
                }

                if mode.is_consuming() {
                    // Consumption is restricted to the region that owns the reference. Entry inputs are
                    // borrowed unless ownership was explicitly transferred; captures always remain borrowed.
                    match root {
                        ReferenceRoot::Allocation { instruction: allocation, .. }
                            if allocation.region() == region_id => {}
                        ReferenceRoot::RegionInput { region: root_region, input_index }
                            if root_region == self.entry.id()
                                && region_id == root_region
                                && input_index >= self.capture_count
                                && self.consumable_inputs.contains(&input_index) =>
                        {
                            // Ownership transferred at the entry boundary permits consumption only in the entry
                            // region itself, not in an attached region that receives the reference.
                        }
                        ReferenceRoot::RegionInput { region: root_region, input_index }
                            if root_region == self.entry.id() =>
                        {
                            return Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                                operation: name,
                                instruction: id,
                                root,
                                external_source: ReferenceSource::from_flat_input_index(
                                    input_index,
                                    self.capture_count,
                                ),
                            });
                        }
                        _ => {
                            // Other roots belong to another region or an external constant, so this region has
                            // no authority to consume them.
                            return Err(ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                                operation: name,
                                instruction: id,
                                region: region_id,
                                root,
                            });
                        }
                    }
                    consumed.insert(root, id);
                }

                self.analysis.access_modes.push(ReferenceAccess { instruction: id, input_index, root, mode });
                self.record_mode(id, root, mode, &mut summary);
            }

            // Allocations and aliases declared by the operation.
            let classified_output = |output_index: usize| -> Result<AtomId, ReferenceAnalysisError> {
                let atom = instruction.outputs().get(output_index).copied().ok_or_else(|| {
                    malformed(format!(
                        "classified output {} is out of range for an application with {} outputs",
                        output_index,
                        instruction.outputs().len(),
                    ))
                })?;
                if !is_reference(atom) {
                    return Err(malformed(format!(
                        "classified output {} has non-reference type `{}`",
                        output_index,
                        atoms[atom.index()].r#type(),
                    )));
                }
                Ok(atom)
            };

            for output_index in effects.allocation_output_indices() {
                let atom = classified_output(output_index)?;
                let root = ReferenceRoot::Allocation { instruction: id, output_index };
                self.analysis.roots.insert(root, ReferenceRootRecord::default());
                self.analysis.values.insert(value_id(atom), ValueRecord { root, alias: None });
            }

            // Attached regions are entered through their declared input provenance and analyzed in their own namespace.
            // Their transitive accesses are then substituted into this region's namespace, validated against the
            // operation's region access policy and against earlier consumption, and folded into this instruction's
            // summary.
            let mut attached = Vec::with_capacity(instruction.regions().len());
            for (region_index, attached_id) in instruction.regions().iter().copied().enumerate() {
                // Dormant rule regions are inputs to later transforms rather than executed children of this
                // instruction, exactly as for effects: their reference-typed inputs are bound by the transform that
                // instantiates them rather than by this instruction's inputs, so they are neither entered nor folded
                // into this instruction's summary. The placeholder keeps region indices aligned for output provenance,
                // which may only name computation regions.
                if matches!(operation.region_role(region_index), Some(RegionRole::Rule | RegionRole::DeferredRule)) {
                    attached.push(AttachedRegion { id: attached_id, entering: Vec::new(), outputs: Vec::new() });
                    continue;
                }

                let nested = region
                    .with_id(attached_id)
                    .map_err(|error| malformed(format!("attached region {attached_id} cannot be resolved: {error}")))?;
                let nested_inputs = nested.input_ids();
                let nested_is_reference = |input: AtomId| nested.atoms()[input.index()].r#type().is_reference();
                let mut entering = Vec::with_capacity(nested_inputs.len());
                for (input_index, input) in nested_inputs.iter().copied().enumerate() {
                    if !nested_is_reference(input) {
                        entering.push(None);
                        continue;
                    }
                    let supplying_index = match operation.input_region_provenance(region_index, input_index) {
                        InputRegionProvenance::Local => {
                            // The operation owns this root; the child only borrows it. No caller binding or self-edge
                            // enters the public region-input binding graph.
                            entering.push(Some(ReferenceSubstitution::Local(id)));
                            continue;
                        }
                        InputRegionProvenance::Input { index } => index,
                        InputRegionProvenance::None => {
                            return Err(malformed(format!(
                                "reference input {input_index} of region {region_index} has no declared supplying \
                                 input",
                            )));
                        }
                    };

                    // Forwarded references are complete roots. Accesses in the region carry their own transform paths.
                    let atom = input_atom(supplying_index, "region-supplying")?;
                    let record = self.resolve(value_id(atom), name, id, supplying_index)?;
                    self.analysis.region_input_bindings.push(ReferenceRegionInputBinding {
                        instruction: id,
                        region_index,
                        input: ValueId::new(attached_id, input),
                        root: record.root,
                    });

                    entering.push(Some(ReferenceSubstitution::Caller(record.root)));
                }

                // Boundary replay substitutes caller identities; local inputs retain their own distinct formal
                // roots in both traversal modes. Local ownership is retained separately for outward substitution.
                let bound_inputs = entering
                    .iter()
                    .enumerate()
                    .map(|(input_index, binding)| {
                        binding.map(|binding| match binding {
                            ReferenceSubstitution::Caller(root) => root,
                            ReferenceSubstitution::Local(_) => {
                                ReferenceRoot::RegionInput { region: attached_id, input_index }
                            }
                        })
                    })
                    .collect::<Vec<_>>();

                let nested_scope = match operation.region_capture_input_count(region_index) {
                    None => Rc::clone(&scope),
                    Some(count) => {
                        if count > nested_inputs.len() {
                            return Err(ReferenceAnalysisError::InvalidCaptureScope {
                                region: attached_id,
                                message: format!(
                                    "operation `{}` at {} declares a capture prefix of {} inputs but the \
                                     region has {} inputs",
                                    name,
                                    id,
                                    count,
                                    nested_inputs.len(),
                                ),
                            });
                        }

                        nested_inputs[..count]
                            .iter()
                            .enumerate()
                            .map(|(input_index, input)| {
                                nested_is_reference(*input).then(|| {
                                    if inputs.is_some() {
                                        bound_inputs[input_index].unwrap()
                                    } else {
                                        ReferenceRoot::RegionInput { region: attached_id, input_index }
                                    }
                                })
                            })
                            .collect()
                    }
                };

                let nested_summary =
                    self.visit_region(nested, nested_scope, inputs.is_some().then_some(bound_inputs.as_slice()))?;

                for (output_index, output) in nested_summary.outputs.iter().enumerate() {
                    if let Some(root @ ReferenceRoot::RegionInput { region, .. }) = output
                        && *region == attached_id
                        && let ReferenceSubstitution::Local(_) = root.substitute(attached_id, &entering)
                    {
                        return Err(malformed(format!(
                            "local reference input of region {region_index} escapes through output {output_index}",
                        )));
                    }
                }

                summary.reached.extend(nested_summary.reached.iter().filter_map(|root| {
                    match root.substitute(attached_id, &entering) {
                        ReferenceSubstitution::Caller(root) => Some(root),
                        ReferenceSubstitution::Local(_) => None,
                    }
                }));

                for (nested_root, modes) in &nested_summary.accesses {
                    let (root, propagates) = match nested_root.substitute(attached_id, &entering) {
                        ReferenceSubstitution::Caller(root) => (root, true),
                        ReferenceSubstitution::Local(_)
                            if matches!(
                            nested_root,
                            ReferenceRoot::RegionInput { region, .. } if *region == attached_id,
                            ) =>
                        {
                            // The region borrows this operation-owned input. Its access policy still applies,
                            // but its accesses name no caller reference and cannot widen a discharge boundary.
                            (*nested_root, false)
                        }
                        ReferenceSubstitution::Local(_) => continue,
                    };

                    for mode in modes.iter().copied() {
                        if !operation.allows_reference_access_through_region_input(region_index, mode) {
                            return Err(ReferenceAnalysisError::DisallowedRegionAccess {
                                operation: name,
                                instruction: id,
                                region_index,
                                root,
                                mode,
                            });
                        }

                        if propagates {
                            if let Some(consumer) = consumed.get(&root) {
                                return Err(use_after_consume(root, *consumer));
                            }
                            self.record_mode(id, root, mode, &mut summary);
                        }
                    }
                }

                attached.push(AttachedRegion { id: attached_id, entering, outputs: nested_summary.outputs });
            }

            // A reference-typed output that the operation did not classify preserves a root rather than defining one.
            // It resolves through the declared input identity when there is one, in which case every provenance origin
            // must return exactly that root, and otherwise through the region outputs it forwards, which must all
            // agree.
            for (output_index, output) in instruction.outputs().iter().copied().enumerate() {
                if !is_reference(output) || self.analysis.values.contains_key(&value_id(output)) {
                    continue;
                }

                let provenance = operation.output_region_provenance(output_index);
                let mut record = match operation.reference_output_identity_input(output_index) {
                    Some(input_index) => {
                        let atom = input_atom(input_index, "identity-preserved")?;
                        let source = self.resolve(value_id(atom), name, id, input_index)?;
                        let alias = ReferenceAliasEdge { instruction: id, output_index, source: value_id(atom) };
                        Some(ValueRecord { root: source.root, alias: Some(alias) })
                    }
                    None => None,
                };

                for origin in provenance {
                    // Validate the declared region and output indices before inspecting the forwarded reference.
                    let region = attached.get(origin.region_index).ok_or_else(|| {
                        malformed(format!(
                            "output {} forwards region {} output {}, but the application attaches {} regions",
                            output_index,
                            origin.region_index,
                            origin.output_index,
                            attached.len(),
                        ))
                    })?;
                    let forwarded = region.outputs.get(origin.output_index).ok_or_else(|| {
                        malformed(format!(
                            "output {} forwards region {} output {}, but that region has {} outputs",
                            output_index,
                            origin.region_index,
                            origin.output_index,
                            region.outputs.len(),
                        ))
                    })?;
                    let Some(root) = *forwarded else {
                        return Err(malformed(format!(
                            "output {} forwards region {} output {}, which is not a reference",
                            output_index, origin.region_index, origin.output_index,
                        )));
                    };

                    // Resolve region inputs to their caller roots. An allocation created inside the attached
                    // region cannot escape through an output, but an enclosing allocation can be forwarded.
                    let root = match root.substitute(region.id, &region.entering) {
                        ReferenceSubstitution::Caller(root) => root,
                        ReferenceSubstitution::Local(allocation) => {
                            return Err(ReferenceAnalysisError::EscapingLocalAllocation {
                                operation: name,
                                instruction: id,
                                output_index,
                                region_index: origin.region_index,
                                allocation,
                            });
                        }
                    };

                    match record {
                        None => record = Some(ValueRecord { root, alias: None }),
                        Some(source) if source.root != root => {
                            return Err(ReferenceAnalysisError::ReferenceRootMismatch {
                                operation: name,
                                instruction: id,
                                output_index,
                                region_index: origin.region_index,
                                region_output_index: origin.output_index,
                                expected: source.root,
                                actual: root,
                            });
                        }
                        Some(_) => {}
                    }
                }

                let Some(record) = record else {
                    return Err(malformed(format!(
                        "reference output {output_index} has no declared allocation, alias, input identity, \
                         or forwarded region output",
                    )));
                };

                self.analysis.values.insert(value_id(output), record);
            }
        }

        summary.reached.extend(
            materialized
                .into_iter()
                .filter_map(|atom| self.analysis.values.get(&value_id(atom)).map(|record| record.root)),
        );

        // Every reference-typed atom of a sealed region is an input, a constant, or an instruction output,
        // each of which the traversal above either bound or rejected, so the lookup cannot fail here.
        summary.outputs = region
            .output_ids()
            .iter()
            .copied()
            .map(|output| {
                is_reference(output).then(|| {
                    let record = self.analysis.values[&value_id(output)];
                    record.root
                })
            })
            .collect();

        if inputs.is_none() {
            // The complete analysis exposes only the entry region's outputs. Nested outputs remain in their
            // region summaries, and boundary summarization returns its summary directly instead.
            if is_entry {
                self.analysis.output_roots = summary.outputs.clone();
            }

            self.summaries.insert(region_id, summary.clone());
        }

        Ok(summary)
    }

    /// Looks up the reference root and alias information already recorded for `value` by this traversal. If no record
    /// exists, returns [`ReferenceAnalysisError::UnresolvedReference`] identifying the instruction input that requires
    /// the reference. This function does not analyze or create a record for the value.
    ///
    /// # Parameters
    ///
    ///   - `value`: Identifier of the value whose reference information is needed.
    ///   - `operation`: Name of the operation requiring the reference, used in the error diagnostic.
    ///   - `instruction`: Instruction containing the input that requires the reference.
    ///   - `input_index`: Position of that input in the instruction's input list.
    fn resolve(
        &self,
        value: ValueId,
        operation: &'static str,
        instruction: InstructionId,
        input_index: usize,
    ) -> Result<ValueRecord, ReferenceAnalysisError> {
        self.analysis.values.get(&value).copied().ok_or(ReferenceAnalysisError::UnresolvedReference {
            operation,
            instruction,
            input_index,
        })
    }

    /// Records that `instruction` performs accesses `root` in `mode` [`ReferenceAccessMode`], directly or transitively.
    fn record_mode(
        &mut self,
        instruction: InstructionId,
        root: ReferenceRoot,
        mode: ReferenceAccessMode,
        summary: &mut RegionSummary,
    ) {
        self.analysis.roots.entry(root).or_default().access_modes.insert(mode);
        self.analysis
            .transitive_accesses
            .entry(instruction)
            .or_default()
            .access_modes
            .entry(root)
            .or_default()
            .insert(mode);
        summary.accesses.entry(root).or_default().insert(mode);
    }
}

/// One attachment of a nested region, as seen from the attaching instruction.
struct AttachedRegion {
    /// Attached region.
    id: RegionId,

    /// Caller root or local owner for each region input, or [`None`] for value inputs.
    entering: Vec<Option<ReferenceSubstitution>>,

    /// Root of each region output, in the nested namespace.
    outputs: Vec<Option<ReferenceRoot>>,
}

/// [`Region`] [`Transform`] marker for retained [`ReferenceAnalysis`] artifacts.
struct ReferenceAnalysisTransform;

impl<V: Value, O: Operation<Type = V::Type>> Transform<Region<V, O>> for ReferenceAnalysisTransform {
    type Arguments = ReferenceAnalysisTransformArguments;
    type Artifact = TransformArtifact<V, O, Arc<ReferenceAnalysis>>;

    const DEFAULT_CACHE_CAPACITY: usize = 8;
}

/// Cache key for a [`ReferenceAnalysisTransform`] result. It includes the analyzed [`Region`]'s closure identifiers,
/// input ownership settings, and capture resolution settings, so requests with different analysis assumptions use
/// separate cache entries.
///
/// The region identifiers are necessary because a [`ReferenceAnalysis`] stores [`RegionId`], [`InstructionId`], and
/// [`ValueId`]s that refer to the analyzed program. Importing that program can preserve its computations and reuse its
/// transform cache while assigning different region identifiers. For example, if an attached region changes from `^0`
/// to `^3`, returning the original analysis would incorrectly report facts about `^0`. Including the identifiers
/// returned by [`RegionRef::region_ids_in_closure`] in their first-encounter order gives the imported program a
/// separate entry when those identifiers change.
///
/// This key is meaningful within its owning transform cache, not as a global identifier for a computation. Different
/// [`Program`]s can use the same region identifiers. Cache reuse is safe because imports share a cache only when they
/// preserve the complete computation closure, apart from renumbering; sealing a region with attached regions creates
/// a fresh cache. Together, these rules ensure that equal keys within one cache refer to the same computations and
/// recorded identifiers, allowing repeated requests to reuse the analysis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ReferenceAnalysisTransformArguments {
    /// Refer to the documentation of [`ReferenceAnalysisTransformArguments::new`] for information on this field.
    regions: Vec<RegionId>,

    /// Refer to the documentation of [`ReferenceAnalysisTransformArguments::new`] for information on this field.
    consumable_inputs: Vec<usize>,

    /// Refer to the documentation of [`ReferenceAnalysisTransformArguments::new`] for information on this field.
    capture_scope: Option<usize>,

    /// Refer to the documentation of [`ReferenceAnalysisTransformArguments::new`] for information on this field.
    resolve_constants: bool,
}

impl ReferenceAnalysisTransformArguments {
    /// Creates a [`ReferenceAnalysisTransformArguments`] key for the retained analysis of `region`'s closure under
    /// the supplied ownership and capture settings. The same key identifies analyses derived from these facts (e.g.,
    /// the retained [`ReferenceViewAnalysis`]), and so all of them share one cache identity and one revalidation rule.
    ///
    /// # Parameters
    ///
    ///   - `region`: Borrowed [`Region`] whose closure identifiers are included in the key.
    ///   - `consumable_inputs`: Entry input indices whose ownership is transferred to the region. Captures remain
    ///     borrowed even when their indices occur in this list.
    ///   - `capture_scope`: Number of leading inputs binding lifted captures, or `None` for inherited captures.
    ///     `Some(0)` declares an explicitly empty capture prefix.
    ///   - `resolve_constants`: Whether concrete reference constants may become external roots. Unbound inherited
    ///     capture constants may also become external roots when `capture_scope` is `None`.
    fn new<V: Value, O: Operation<Type = V::Type>>(
        region: RegionRef<'_, V, O>,
        consumable_inputs: Vec<usize>,
        capture_scope: Option<usize>,
        resolve_constants: bool,
    ) -> Self {
        Self { regions: region.region_ids_in_closure(), consumable_inputs, capture_scope, resolve_constants }
    }
}

/// [`Region`] [`Transform`] marker for retained [`ReferenceViewAnalysis`] artifacts.
struct ReferenceViewAnalysisTransform;

impl<V: Value, O: ReferenceAccessOperation<Type = V::Type>> Transform<Region<V, O>> for ReferenceViewAnalysisTransform {
    type Arguments = ReferenceAnalysisTransformArguments;
    type Artifact = TransformArtifact<V, O, Arc<ReferenceViewAnalysis<O::Transform>>>;

    const DEFAULT_CACHE_CAPACITY: usize = 8;
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
    use std::fmt::Display;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_macros::Parameter;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReference, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArraySliceAxis, ArrayType, DataType,
    };
    use crate::captures::CaptureReference;
    use crate::contexts::EagerContext;
    use crate::operations::{
        AddOperation, CompareOperation, ComparisonDirection, ConditionOperation, MulOperation,
        ReferenceAddUpdateOperation, ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation,
        ReferenceWriteOperation, WhileOperation,
    };
    use crate::parameters::{Parameter, Placeholder};
    use crate::programs::ProgramError;
    use crate::programs::atoms::AtomId;
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::effects::{EffectClasses, Effects, ReferenceAccessMode, ReferenceEffect};
    use crate::programs::identities::NoIdentity;
    use crate::programs::instructions::{Instruction, InstructionId};
    use crate::programs::operations::Operation;
    use crate::programs::programs::Program;
    use crate::programs::references::ReferenceError;
    use crate::programs::references::operations::tests::DescribedAccess;
    use crate::programs::references::types::ReferenceType;
    use crate::programs::regions::{OutputRegionProvenance, RegionId, RegionInterface, RegionSlot};
    use crate::programs::types::{Type, TypeError};
    use crate::programs::values::{ValueDirectDispatch, ValueId};

    use super::*;

    /// Minimal generic type universe: opaque indexed values plus references over them.
    #[derive(Clone, Debug, PartialEq)]
    enum TestType {
        Value(u8),
        Reference(Box<ReferenceType<TestType>>),
    }

    impl Display for TestType {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Value(index) => write!(formatter, "value<{index}>"),
                Self::Reference(reference) => Display::fmt(reference, formatter),
            }
        }
    }

    impl Parameter for TestType {}

    impl Type for TestType {
        type Identity = NoIdentity;
        type Refinements = ();

        fn is_convertible_to(&self, other: &Self) -> bool {
            self == other
        }

        fn is_refined_by(&self, other: &Self) -> bool {
            self == other
        }

        fn is_scalar(&self) -> bool {
            false
        }

        fn is_complex(&self) -> bool {
            false
        }

        fn is_reference(&self) -> bool {
            matches!(self, Self::Reference(_))
        }
    }

    /// Constant payload of the generic universe. The analysis never materializes values, so the capture reference
    /// stand-in is all it needs.
    type TestValue = CaptureReference<TestType>;

    type TestBuilder = ProgramBuilder<TestValue, TestOperation>;

    type TestProgram = Program<TestValue, TestOperation, Vec<TestValue>, Vec<TestValue>>;

    type TestArrayValue = ArrayIrValue<Array>;

    type TestArrayIrOperation = ArrayIrOperation<Array>;

    /// Creates a reference type over a static `f32` vector of `size` elements.
    fn array_reference_type(size: usize) -> ArrayIrType {
        ReferenceType::new(ArrayType::new_static(DataType::F32, vec![size])).into()
    }

    /// Builds a program whose only instruction reads `root[1:3][index]`, where `root` is an `f32[4]` reference input
    /// and `index` is a scalar input supplying the dynamic index. Returns the program together with the `root` and
    /// `index` input atoms and the read's transforms.
    fn dynamic_read_program() -> (
        Program<TestArrayValue, TestArrayIrOperation, Vec<TestArrayValue>, Vec<TestArrayValue>>,
        AtomId,
        AtomId,
        Vec<ArrayReferenceTransform>,
    ) {
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let root = builder.add_input(array_reference_type(4));
        let index = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let transforms = vec![
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
        ];
        let output = builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new()
                    .with_transforms(transforms.clone()),
                Vec::new(),
                vec![root, index],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        (program, root, index, transforms)
    }

    /// Minimal generic operation universe: the flat reference language, call-like operations with inherited or fresh
    /// capture scopes and optional dormant rules, while-, condition-, and scan-like operations (the scan views its
    /// stacked reference inputs per iteration at the body boundary), one region operation declaring no input
    /// provenance, and one operation with caller-supplied (possibly malformed) effect declarations.
    #[derive(Clone, Debug)]
    enum TestOperation {
        New,
        Read,
        Write,
        Swap,
        Accumulate,
        AtomicAccumulate,
        Consume,
        Identity,
        Call,
        CallWithCaptures(usize),
        CallWithRule,
        While,
        Condition,
        Scan { carry_count: usize },
        Opaque,
        LocalCall { read_only: bool },
        Malformed(Effects),
    }

    impl Display for TestOperation {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str(self.name())
        }
    }

    impl Operation for TestOperation {
        type Type = TestType;

        fn name(&self) -> &'static str {
            match self {
                Self::New => "test.new",
                Self::Read => "test.read",
                Self::Write => "test.write",
                Self::Swap => "test.swap",
                Self::Accumulate => "test.accumulate",
                Self::AtomicAccumulate => "test.atomic_accumulate",
                Self::Consume => "test.consume",
                Self::Identity => "test.identity",
                Self::Call => "test.call",
                Self::CallWithCaptures(_) => "test.call_with_captures",
                Self::CallWithRule => "test.call_with_rule",
                Self::While => "test.while",
                Self::Condition => "test.condition",
                Self::Scan { .. } => "test.scan",
                Self::Opaque => "test.opaque",
                Self::LocalCall { .. } => "test.local_call",
                Self::Malformed(_) => "test.malformed",
            }
        }

        fn region_slots(&self) -> &'static [RegionSlot] {
            match self {
                Self::Call | Self::CallWithCaptures(_) => const { &[RegionSlot::computation("callee")] },
                Self::CallWithRule => const { &[RegionSlot::rule("rule"), RegionSlot::computation("callee")] },
                Self::While => const { &[RegionSlot::computation("condition"), RegionSlot::computation("body")] },
                Self::Condition => const { &[RegionSlot::computation("true"), RegionSlot::computation("false")] },
                Self::Scan { .. } | Self::Opaque | Self::LocalCall { .. } => {
                    const { &[RegionSlot::computation("body")] }
                }
                _ => &[],
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[TestType],
            region_interfaces: &[RegionInterface<TestType>],
        ) -> Result<Vec<TestType>, TypeError> {
            let referent = |index: usize| match input_types.get(index) {
                Some(TestType::Reference(reference)) => Ok(reference.referent().clone()),
                _ => Err(TypeError::invalid(format!("`{}` expected a reference at input {index}", self.name()))),
            };
            match self {
                Self::New => Ok(vec![TestType::Reference(Box::new(ReferenceType::new(input_types[0].clone())))]),
                Self::Read | Self::Consume | Self::Swap => Ok(vec![referent(0)?]),
                Self::Write | Self::Accumulate | Self::AtomicAccumulate => referent(0).map(|_| Vec::new()),
                Self::Identity => referent(0).map(|_| vec![input_types[0].clone()]),
                Self::While => Ok(input_types.to_vec()),
                Self::CallWithRule => Ok(region_interfaces[1].output_types().to_vec()),
                Self::Call
                | Self::CallWithCaptures(_)
                | Self::Condition
                | Self::Scan { .. }
                | Self::Opaque
                | Self::LocalCall { .. } => Ok(region_interfaces[0].output_types().to_vec()),
                Self::Malformed(_) => Ok(Vec::new()),
            }
        }

        fn input_region_provenance(&self, _region_index: usize, input_index: usize) -> InputRegionProvenance {
            match self {
                Self::Call | Self::CallWithCaptures(_) | Self::CallWithRule | Self::While => {
                    InputRegionProvenance::Input { index: input_index }
                }
                Self::Condition => InputRegionProvenance::Input { index: input_index + 1 },
                Self::Scan { .. } => InputRegionProvenance::Input { index: input_index },
                Self::LocalCall { .. } => InputRegionProvenance::Local,
                _ => InputRegionProvenance::None,
            }
        }

        fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
            match self {
                Self::Call | Self::CallWithCaptures(_) | Self::Scan { .. } | Self::LocalCall { .. } => {
                    vec![OutputRegionProvenance { region_index: 0, output_index }]
                }
                Self::While | Self::CallWithRule => vec![OutputRegionProvenance { region_index: 1, output_index }],
                Self::Condition => vec![
                    OutputRegionProvenance { region_index: 0, output_index },
                    OutputRegionProvenance { region_index: 1, output_index },
                ],
                _ => Vec::new(),
            }
        }

        fn region_data_flow(&self) -> RegionDataFlow<'_> {
            match self {
                Self::LocalCall { .. } => RegionDataFlow::Atomic,
                _ => RegionDataFlow::Opaque,
            }
        }

        fn region_capture_input_count(&self, _region_index: usize) -> Option<usize> {
            match self {
                Self::CallWithCaptures(count) => Some(*count),
                _ => None,
            }
        }

        fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
            match self {
                Self::While => Some(output_index),
                Self::Identity => (output_index == 0).then_some(0),
                Self::Scan { carry_count } => (output_index < *carry_count).then_some(output_index),
                _ => None,
            }
        }

        fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
            if matches!(self, Self::LocalCall { read_only: true, .. }) {
                return mode == ReferenceAccessMode::Read;
            }
            !matches!(self, Self::While) || region_index != 0 || mode == ReferenceAccessMode::Read
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let access = |mode| {
                Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Access { input_index: 0, mode }]).unwrap()
            };
            let effects = match self {
                Self::New => {
                    Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap()
                }
                Self::Read => access(ReferenceAccessMode::Read),
                Self::Write => access(ReferenceAccessMode::Write),
                Self::Swap => access(ReferenceAccessMode::ReadWrite),
                Self::Accumulate => access(ReferenceAccessMode::Accumulate),
                Self::AtomicAccumulate => access(ReferenceAccessMode::AtomicAccumulate),
                Self::Consume => access(ReferenceAccessMode::Consume),
                Self::Malformed(effects) => return Cow::Borrowed(effects),
                _ => return Cow::Borrowed(Effects::empty()),
            };
            Cow::Owned(effects)
        }
    }

    /// Returns a reference type over the opaque value type with the provided index.
    fn reference_type(index: u8) -> TestType {
        TestType::Reference(Box::new(ReferenceType::new(TestType::Value(index))))
    }

    /// Returns a reference-typed capture constant naming capture `index`.
    fn capture(index: usize, referent: u8) -> TestValue {
        CaptureReference::new(index, reference_type(referent))
    }

    /// Finalizes `builder` into a flat program returning `outputs`.
    fn build(builder: TestBuilder, outputs: Vec<AtomId>) -> TestProgram {
        let input_count = builder.input_ids().len();
        let output_count = outputs.len();
        builder
            .build::<Vec<TestValue>, Vec<TestValue>>(
                outputs,
                vec![Placeholder; input_count],
                vec![Placeholder; output_count],
            )
            .unwrap()
    }

    /// Returns the [`InstructionId`] of instruction `index` in region `region`.
    fn instruction_id(region: usize, index: usize) -> InstructionId {
        InstructionId::new(RegionId::new(region), index)
    }

    /// Returns the [`ValueId`] of atom `atom` in region `region`.
    fn value_id(region: usize, atom: usize) -> ValueId {
        ValueId::new(RegionId::new(region), AtomId::new(atom))
    }

    /// Returns the [`ReferenceRoot`] of input `input_index` of region `region`.
    fn input_root(region: usize, input_index: usize) -> ReferenceRoot {
        ReferenceRoot::RegionInput { region: RegionId::new(region), input_index }
    }

    /// Returns the [`ReferenceRoot`] allocated by output `output_index` of instruction `index` in region `region`.
    fn allocation_root(region: usize, index: usize, output_index: usize) -> ReferenceRoot {
        ReferenceRoot::Allocation { instruction: instruction_id(region, index), output_index }
    }

    /// Returns the analysis fixture shared by the accessor tests. Region `^0` is a callee that writes and reads its
    /// reference input and reads capture `0` through a capture constant; region `^1` is the entry, whose inputs are
    /// a captured reference `A`, a public reference `B`, and a value, and which allocates `C`, derives a view and an
    /// identity alias of that view, accesses every root, calls the callee on `B`, and finally consumes `C`:
    ///
    /// ```text
    /// ^0: lambda %0:ref<value<1>>, %1:value<2> .
    ///     let test.write %0 %1
    ///         %2:value<1> = test.read %0
    ///         %3:ref<value<0>> = capture 0
    ///         %4:value<0> = test.read %3
    ///     in (%2)
    ///
    /// ^1: lambda %0:ref<value<0>>, %1:ref<value<1>>, %2:value<2> .
    ///     let %3:ref<value<2>> = test.new %2
    ///         %4:ref<value<2>> = test.identity %3
    ///         %5:ref<value<2>> = test.identity %4
    ///         %6:value<0> = test.read %0
    ///         test.write %1 %2
    ///         test.accumulate %4 %2
    ///         %7:value<2> = test.swap %5 %2
    ///         %8:value<1> = test.call [^0] %1 %2
    ///         %9:value<2> = test.consume %3
    ///     in (%6, %1, %9)
    /// ```
    fn fixture() -> TestProgram {
        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(1));
        let payload = callee.add_input(TestType::Value(2));
        callee.add_instruction(TestOperation::Write, Vec::new(), vec![reference, payload], None).unwrap();
        let read = callee.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap()[0];
        let captured = callee.add_constant(capture(0, 0));
        callee.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap();
        let callee = build(callee, vec![read]);

        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let a = builder.add_input(reference_type(0));
        let b = builder.add_input(reference_type(1));
        let payload = builder.add_input(TestType::Value(2));
        let c = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        let view = builder.add_instruction(TestOperation::Identity, Vec::new(), vec![c], None).unwrap()[0];
        let identity = builder.add_instruction(TestOperation::Identity, Vec::new(), vec![view], None).unwrap()[0];
        let read = builder.add_instruction(TestOperation::Read, Vec::new(), vec![a], None).unwrap()[0];
        builder.add_instruction(TestOperation::Write, Vec::new(), vec![b, payload], None).unwrap();
        builder.add_instruction(TestOperation::Accumulate, Vec::new(), vec![view, payload], None).unwrap();
        builder.add_instruction(TestOperation::Swap, Vec::new(), vec![identity, payload], None).unwrap();
        builder.add_instruction(TestOperation::Call, vec![callee], vec![b, payload], None).unwrap();
        let consumed = builder.add_instruction(TestOperation::Consume, Vec::new(), vec![c], None).unwrap()[0];
        build(builder, vec![read, b, consumed])
    }

    /// Returns the analysis of the [`fixture`] with one lifted capture.
    fn fixture_analysis() -> Arc<ReferenceAnalysis> {
        fixture().reference_analysis(1).unwrap()
    }

    /// Builds a `while`-like program over one reference carry and one value carry. The condition reads the carried
    /// reference (or writes it when `mutating_condition` is set), and the body accumulates into it.
    fn while_program(mutating_condition: bool) -> TestProgram {
        let mut condition = TestBuilder::new();
        let reference = condition.add_input(reference_type(0));
        let counter = condition.add_input(TestType::Value(1));
        let operation = if mutating_condition { TestOperation::Write } else { TestOperation::Read };
        let inputs = if mutating_condition { vec![reference, counter] } else { vec![reference] };
        condition.add_instruction(operation, Vec::new(), inputs, None).unwrap();
        let condition = build(condition, vec![counter]);

        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type(0));
        let counter = body.add_input(TestType::Value(1));
        body.add_instruction(TestOperation::Accumulate, Vec::new(), vec![reference, counter], None).unwrap();
        let body = build(body, vec![reference, counter]);

        let mut builder = TestBuilder::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type(0));
        let counter = builder.add_input(TestType::Value(1));
        let outputs = builder
            .add_instruction(TestOperation::While, vec![condition, body], vec![reference, counter], None)
            .unwrap()
            .to_vec();
        build(builder, outputs)
    }

    /// Builds a `scan`-like program over one reference carry `%0:ref<value<0>>` and one stacked reference input
    /// `%1:ref<value<1>>`. The body receives both complete roots.
    fn stacked_scan_program(body: TestProgram) -> TestProgram {
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let carry = builder.add_input(reference_type(0));
        let stacked = builder.add_input(reference_type(1));
        let outputs = builder
            .add_instruction(TestOperation::Scan { carry_count: 1 }, vec![body], vec![carry, stacked], None)
            .unwrap()
            .to_vec();
        build(builder, outputs)
    }

    /// Builds a scan-like body that aliases and reads its second root, then returns its carry.
    fn reading_scan_body() -> TestProgram {
        let mut body = TestBuilder::new();
        let carry = body.add_input(reference_type(0));
        let root = body.add_input(reference_type(1));
        let element = body.add_instruction(TestOperation::Identity, Vec::new(), vec![root], None).unwrap()[0];
        body.add_instruction(TestOperation::Read, Vec::new(), vec![element], None).unwrap();
        build(body, vec![carry])
    }

    /// Returns a program over the array IR universe `(x, r) ↦ (read(a) · x, freeze(a), read(a))` whose local
    /// reference `a = new(x)` is read, updated with `x`, read again, updated with a read of the external reference
    /// `r`, and frozen, used by the [`LocalReferenceLifecycles`] tests, which refer to its instructions by their
    /// positions in this rendering (e.g., the `mul` is instruction `6`):
    ///
    /// ```text
    /// lambda %0:f32[], %1:ref<f32[]> .
    /// let %2:ref<f32[]> = reference_new %0
    ///     %3:f32[] = reference_read %2
    ///     () = reference_add_update %2 %0
    ///     %4:f32[] = reference_read %2
    ///     %5:f32[] = reference_read %1
    ///     () = reference_add_update %2 %5
    ///     %6:f32[] = mul %4 %0
    ///     %7:f32[] = reference_freeze %2
    /// in (%6, %7, %3)
    /// ```
    fn local_reference_lifecycles_fixture()
    -> Program<TestArrayValue, TestArrayIrOperation, Vec<TestArrayValue>, Vec<TestArrayValue>> {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let external = builder.add_input(ReferenceType::new(scalar_type).into());
        let local = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let first = builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![local], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![local, input], None)
            .unwrap();
        let second = builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![local], None).unwrap()[0];
        let external_value =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![external], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![local, external_value], None)
            .unwrap();
        let product = builder
            .add_instruction(
                TestArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new())),
                Vec::new(),
                vec![second, input],
                None,
            )
            .unwrap()[0];
        let frozen =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![local], None).unwrap()[0];
        builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                vec![product, frozen, first],
                vec![Placeholder; 2],
                vec![Placeholder; 3],
            )
            .unwrap()
    }

    #[test]
    fn test_reference_analysis_error() {
        let cases = [
            (
                ReferenceAnalysisError::InvalidReferenceDeclaration {
                    operation: "test.malformed",
                    instruction: instruction_id(0, 1),
                    message: "accessed input 3 is out of range for an application with 1 inputs".to_string(),
                },
                "operation `test.malformed` at ^0[1] has an invalid reference declaration: accessed input 3 is out of \
                 range for an application with 1 inputs",
            ),
            (
                ReferenceAnalysisError::UnresolvedReference {
                    operation: "test.read",
                    instruction: instruction_id(0, 1),
                    input_index: 0,
                },
                "operation `test.read` at ^0[1] uses input 0 as a reference but it resolves to no reference root",
            ),
            (
                ReferenceAnalysisError::InvalidReferenceConstant { region: RegionId::new(2), atom: AtomId::new(3) },
                "region ^2 stores reference-typed constant %3 that names no capture; references enter a program only \
                 through inputs and captures",
            ),
            (
                ReferenceAnalysisError::InvalidReferenceCapture {
                    region: RegionId::new(2),
                    atom: AtomId::new(3),
                    capture_index: 4,
                    capture_count: 1,
                },
                "reference-typed constant %3 in region ^2 names capture 4, which the active capture scope of 1 \
                 captures does not bind to a reference",
            ),
            (
                ReferenceAnalysisError::InvalidCaptureScope {
                    region: RegionId::new(2),
                    message: "the capture prefix of 3 inputs exceeds the region's 1 inputs".to_string(),
                },
                "region ^2 has an invalid capture scope: the capture prefix of 3 inputs exceeds the region's 1 inputs",
            ),
            (
                ReferenceAnalysisError::ReferenceRootMismatch {
                    operation: "test.while",
                    instruction: instruction_id(2, 0),
                    output_index: 0,
                    region_index: 1,
                    region_output_index: 0,
                    expected: input_root(2, 0),
                    actual: input_root(2, 1),
                },
                "operation `test.while` at ^2[0] requires output 0 to denote region ^2 input 0, but region 1 \
                 returns region ^2 input 1 at output 0",
            ),
            (
                ReferenceAnalysisError::EscapingLocalAllocation {
                    operation: "test.call",
                    instruction: instruction_id(1, 0),
                    output_index: 0,
                    region_index: 0,
                    allocation: instruction_id(0, 0),
                },
                "operation `test.call` at ^1[0] forwards output 0 from a reference allocated at ^0[0] inside its \
                 attached region 0; a local allocation cannot escape its creation scope",
            ),
            (
                ReferenceAnalysisError::DisallowedRegionAccess {
                    operation: "test.while",
                    instruction: instruction_id(2, 0),
                    region_index: 0,
                    root: input_root(2, 0),
                    mode: ReferenceAccessMode::Write,
                },
                "operation `test.while` at ^2[0] does not allow region 0 to access region ^2 input 0, which enters \
                 the region from its parent, with mode `write`",
            ),
            (
                ReferenceAnalysisError::ExternalReferenceConsumption {
                    operation: "test.consume",
                    instruction: instruction_id(0, 0),
                    root: input_root(0, 0),
                    external_source: ReferenceSource::Capture { index: 0 },
                },
                "operation `test.consume` at ^0[0] consumes external reference region ^0 input 0 (capture 0), which \
                 its caller owns",
            ),
            (
                ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                    operation: "test.consume",
                    instruction: instruction_id(0, 0),
                    region: RegionId::new(0),
                    root: input_root(0, 0),
                },
                "operation `test.consume` at ^0[0] consumes region ^0 input 0, which entered region ^0 from its \
                 parent; a reference may only be consumed in the region that allocated it",
            ),
            (
                ReferenceAnalysisError::UseAfterConsume {
                    operation: "test.read",
                    instruction: instruction_id(0, 2),
                    root: allocation_root(0, 0, 0),
                    consumer: instruction_id(0, 1),
                    consumer_operation: "test.consume",
                },
                "operation `test.read` at ^0[2] accesses allocation at ^0[0] output 0 after `test.consume` at ^0[1] \
                 consumed it",
            ),
        ];
        let diagnostics = cases.iter().cloned().collect::<HashMap<_, _>>();
        assert_eq!(diagnostics.len(), cases.len());
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
            assert_eq!(diagnostics.get(&error), Some(&expected));
            assert_eq!(
                ProgramError::from(error.clone()),
                ProgramError::Reference(ReferenceError::Analysis(Box::new(error.clone()))),
            );
        }
    }

    #[test]
    fn test_reference_view_analysis_error() {
        let access = ReferenceViewAnalysisError::InvalidAccess {
            instruction: instruction_id(0, 1),
            input_index: 2,
            message: "transform binding has no atom".to_string(),
        };
        assert_eq!(access.to_string(), "invalid reference access at ^0[1] input 2: transform binding has no atom");
        assert_eq!(
            ProgramError::from(access.clone()),
            ProgramError::Reference(ReferenceError::ViewAnalysis(Box::new(access))),
        );

        // Structural failures render and convert exactly as the structural analysis error they wrap.
        let structural = ReferenceAnalysisError::InvalidReferenceDeclaration {
            operation: "test.malformed",
            instruction: instruction_id(0, 1),
            message: "accessed input 3 is out of range for an application with 1 inputs".to_string(),
        };
        let wrapped = ReferenceViewAnalysisError::from(structural.clone());
        assert_eq!(wrapped.to_string(), structural.to_string());
        assert_eq!(ProgramError::from(wrapped), ProgramError::from(structural));
    }

    #[test]
    fn test_reference_root() {
        let input = input_root(1, 2);
        let allocation = allocation_root(0, 3, 1);
        assert_eq!(input.to_string(), "region ^1 input 2");
        assert_eq!(allocation.to_string(), "allocation at ^0[3] output 1");
        assert_eq!(format!("{input:?}"), "RegionInput { region: RegionId { index: 1 }, input_index: 2 }");

        // Region inputs order before allocations, and both order by region and then by position, so a sorted
        // collection of roots is deterministic regardless of insertion order.
        let roots = BTreeSet::from([allocation, input, input_root(1, 0), input_root(0, 5), allocation_root(0, 1, 0)]);
        assert_eq!(
            roots.into_iter().collect::<Vec<_>>(),
            vec![input_root(0, 5), input_root(1, 0), input, allocation_root(0, 1, 0), allocation],
        );
        let constant = ReferenceRoot::Constant { value: value_id(0, 3) };
        assert_eq!(constant.to_string(), "constant %3 in region ^0");
        assert_eq!(
            BTreeSet::from([constant, input, allocation]).into_iter().collect::<Vec<_>>(),
            vec![input, allocation, constant],
        );
        let names = HashMap::from([(input, "input"), (allocation, "allocation"), (constant, "constant")]);
        assert_eq!(names.get(&input_root(1, 2)), Some(&"input"));
        assert_eq!(names.get(&allocation_root(0, 3, 1)), Some(&"allocation"));
        assert_eq!(names.get(&ReferenceRoot::Constant { value: value_id(0, 3) }), Some(&"constant"));
        assert_ne!(input, allocation);
        assert_eq!(input, input_root(1, 2));
    }

    #[test]
    fn test_reference_root_region() {
        assert_eq!(input_root(1, 2).region(), RegionId::new(1));
        assert_eq!(allocation_root(2, 3, 0).region(), RegionId::new(2));
        assert_eq!(ReferenceRoot::Constant { value: value_id(3, 1) }.region(), RegionId::new(3));
    }

    #[test]
    fn test_reference_access_new() {
        let access = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate);
        assert_eq!(
            access,
            ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate)
        );
        let read = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Read);
        assert_ne!(access, read);
        let accesses = HashMap::from([(access, "accumulate"), (read, "read")]);
        assert_eq!(
            accesses.get(&ReferenceAccess::new(
                instruction_id(1, 3),
                2,
                input_root(1, 0),
                ReferenceAccessMode::Accumulate
            )),
            Some(&"accumulate")
        );
    }

    #[test]
    fn test_reference_access_instruction() {
        let access = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate);
        assert_eq!(access.instruction(), instruction_id(1, 3));
    }

    #[test]
    fn test_reference_access_input_index() {
        let access = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate);
        assert_eq!(access.input_index(), 2);
    }

    #[test]
    fn test_reference_access_root() {
        let access = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate);
        assert_eq!(access.root(), input_root(1, 0));
    }

    #[test]
    fn test_reference_access_mode() {
        let access = ReferenceAccess::new(instruction_id(1, 3), 2, input_root(1, 0), ReferenceAccessMode::Accumulate);
        assert_eq!(access.mode(), ReferenceAccessMode::Accumulate);
    }

    #[test]
    fn test_reference_alias_edge_new() {
        let output = 2;
        let edge = ReferenceAliasEdge::new(instruction_id(1, 1), output, value_id(1, 3));
        assert_eq!(edge, ReferenceAliasEdge::new(instruction_id(1, 1), output, value_id(1, 3)));
        let other = 0;
        assert_ne!(edge, ReferenceAliasEdge::new(instruction_id(1, 1), other, value_id(1, 3)));
        assert_ne!(edge, ReferenceAliasEdge::new(instruction_id(1, 2), output, value_id(1, 3)));
    }

    #[test]
    fn test_reference_alias_edge_instruction() {
        let edge = ReferenceAliasEdge::new(instruction_id(1, 1), 2, value_id(1, 3));
        assert_eq!(edge.instruction(), instruction_id(1, 1));
    }

    #[test]
    fn test_reference_alias_edge_output_index() {
        let edge = ReferenceAliasEdge::new(instruction_id(1, 1), 2, value_id(1, 3));
        assert_eq!(edge.output_index(), 2);
    }

    #[test]
    fn test_reference_alias_edge_source() {
        let edge = ReferenceAliasEdge::new(instruction_id(1, 1), 2, value_id(1, 3));
        assert_eq!(edge.source(), value_id(1, 3));
    }

    #[test]
    fn test_reference_region_input_binding_new() {
        let binding = ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1));
        assert_eq!(
            binding,
            ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1))
        );
        assert_ne!(
            binding,
            ReferenceRegionInputBinding::new(instruction_id(1, 7), 1, value_id(0, 0), input_root(1, 1))
        );
    }

    #[test]
    fn test_reference_region_input_binding_instruction() {
        let binding = ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1));
        assert_eq!(binding.instruction(), instruction_id(1, 7));
    }

    #[test]
    fn test_reference_region_input_binding_region_index() {
        let binding = ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1));
        assert_eq!(binding.region_index(), 0);
    }

    #[test]
    fn test_reference_region_input_binding_input() {
        let binding = ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1));
        assert_eq!(binding.input(), value_id(0, 0));
    }

    #[test]
    fn test_reference_region_input_binding_root() {
        let binding = ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1));
        assert_eq!(binding.root(), input_root(1, 1));
    }

    #[test]
    fn test_reference_transitive_access_access_modes() {
        let analysis = fixture_analysis();
        let summary = analysis.transitive_access(instruction_id(1, 7)).unwrap();
        // The call reads its capture and both reads and writes the reference supplied as an input.
        assert_eq!(
            summary.access_modes(),
            &BTreeMap::from([
                (input_root(1, 0), BTreeSet::from([ReferenceAccessMode::Read])),
                (input_root(1, 1), BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write])),
            ])
        );
    }

    #[test]
    fn test_reference_transitive_access_access_modes_for() {
        let analysis = fixture_analysis();
        let summary = analysis.transitive_access(instruction_id(1, 7)).unwrap();
        assert_eq!(summary.access_modes_for(input_root(1, 0)).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert_eq!(
            summary.access_modes_for(input_root(1, 1)).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::Write]
        );
        assert_eq!(summary.access_modes_for(allocation_root(1, 0, 0)).collect::<Vec<_>>(), Vec::new());
    }

    #[test]
    fn test_reference_transitive_access_roots() {
        let analysis = fixture_analysis();
        let summary = analysis.transitive_access(instruction_id(1, 7)).unwrap();
        assert_eq!(summary.roots().collect::<Vec<_>>(), vec![input_root(1, 0), input_root(1, 1)]);
        assert_eq!(ReferenceTransitiveAccess::default().roots().collect::<Vec<_>>(), Vec::new());
    }

    #[test]
    fn test_reference_transitive_access_is_mutated() {
        let analysis = fixture_analysis();
        let summary = analysis.transitive_access(instruction_id(1, 7)).unwrap();
        assert!(!summary.is_mutated(input_root(1, 0)));
        assert!(summary.is_mutated(input_root(1, 1)));
        assert!(!summary.is_mutated(allocation_root(1, 0, 0)));
        // Consuming an allocation invalidates it but does not count as a write to its contents.
        assert!(!analysis.transitive_access(instruction_id(1, 8)).unwrap().is_mutated(allocation_root(1, 0, 0)));
    }

    #[test]
    fn test_reference_transitive_access_is_empty() {
        let analysis = fixture_analysis();
        let summary = analysis.transitive_access(instruction_id(1, 7)).unwrap();
        assert!(!summary.is_empty());
        assert!(ReferenceTransitiveAccess::default().is_empty());
    }

    #[test]
    fn test_reference_analysis_new() {
        let program = fixture();
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]).unwrap();
        let (captured_root, input_reference_root, local_root, callee_root) =
            (input_root(1, 0), input_root(1, 1), allocation_root(1, 0, 0), input_root(0, 0));
        assert_eq!(analysis.region(), RegionId::new(1));
        assert_eq!(
            analysis.roots().collect::<Vec<_>>(),
            vec![callee_root, captured_root, input_reference_root, local_root]
        );
        assert_eq!(
            analysis.access_modes(),
            &[
                ReferenceAccess::new(instruction_id(1, 3), 0, captured_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(1, 4), 0, input_reference_root, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(1, 5), 0, local_root, ReferenceAccessMode::Accumulate),
                ReferenceAccess::new(instruction_id(1, 6), 0, local_root, ReferenceAccessMode::ReadWrite),
                ReferenceAccess::new(instruction_id(0, 0), 0, callee_root, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(0, 1), 0, callee_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(0, 2), 0, captured_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(1, 8), 0, local_root, ReferenceAccessMode::Consume),
            ],
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_reference_root)]
        );
        assert_eq!(analysis.output_roots(), &[None, Some(input_reference_root), None]);
    }

    #[test]
    fn test_reference_analysis_new_without_references() {
        // A region without references analyzes to an empty artifact.
        let mut builder = TestBuilder::new();
        let input = builder.add_input(TestType::Value(0));
        let program = build(builder, vec![input]);
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        assert_eq!(analysis.roots().count(), 0);
        assert_eq!(analysis.access_modes(), &[]);
        assert_eq!(analysis.output_roots(), &[None]);
    }

    #[test]
    fn test_reference_analysis_new_skips_dormant_rule_regions() {
        let mut rule = TestBuilder::new();
        let reference = rule.add_input(reference_type(0));
        rule.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap();
        let unbound_capture = rule.add_constant(capture(9, 0));
        let rule = build(rule, vec![unbound_capture]);
        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(0));
        callee.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap();
        let callee = build(callee, vec![reference]);
        let mut builder = TestBuilder::new();
        let rule = builder.import_region(rule.entry_region_ref());
        let callee = builder.import_region(callee.entry_region_ref());
        let reference = builder.add_input(reference_type(0));
        let output = builder
            .add_instruction(TestOperation::CallWithRule, vec![rule, callee], vec![reference], None)
            .unwrap()[0];
        let program = build(builder, vec![output]);
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();

        // Slot zero is dormant, including its invalid capture. Slot one still supplies the computation output.
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![input_root(1, 0), input_root(2, 0)]);
        assert_eq!(analysis.values().collect::<Vec<_>>(), vec![value_id(1, 0), value_id(2, 0), value_id(2, 1)]);
        assert_eq!(
            analysis.access_modes(),
            &[ReferenceAccess::new(instruction_id(1, 0), 0, input_root(1, 0), ReferenceAccessMode::Read)]
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[ReferenceRegionInputBinding::new(instruction_id(2, 0), 1, value_id(1, 0), input_root(2, 0))]
        );
        assert_eq!(analysis.output_roots(), &[Some(input_root(2, 0))]);
    }

    #[test]
    fn test_reference_analysis_new_resolves_capture_constants_through_inherited_scopes() {
        // Both condition branches inherit the entry scope, so a capture constant in either branch denotes the entry's
        // captured reference directly, without any region input binding.
        let make_branch = |operation: TestOperation| {
            let mut branch = TestBuilder::new();
            let payload = branch.add_input(TestType::Value(1));
            let captured = branch.add_constant(capture(0, 0));
            let inputs =
                if matches!(operation, TestOperation::Write) { vec![captured, payload] } else { vec![captured] };
            branch.add_instruction(operation, Vec::new(), inputs, None).unwrap();
            build(branch, vec![payload])
        };
        let mut builder = TestBuilder::new();
        let true_branch = builder.import_region(make_branch(TestOperation::Read).entry_region_ref());
        let false_branch = builder.import_region(make_branch(TestOperation::Write).entry_region_ref());
        builder.add_input(reference_type(0));
        let predicate = builder.add_input(TestType::Value(9));
        let payload = builder.add_input(TestType::Value(1));
        let outputs = builder
            .add_instruction(TestOperation::Condition, vec![true_branch, false_branch], vec![predicate, payload], None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]).unwrap();
        let a = input_root(2, 0);
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![a]);
        assert_eq!(analysis.root_of(value_id(0, 1)), Some(a));
        assert_eq!(analysis.root_of(value_id(1, 1)), Some(a));
        assert_eq!(analysis.external_source(a), Some(ReferenceSource::Capture { index: 0 }));
        assert_eq!(analysis.region_input_bindings(), &[]);
        assert_eq!(
            analysis.transitive_access(instruction_id(2, 0)).unwrap().access_modes(),
            &BTreeMap::from([(a, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]))]),
        );
        assert!(analysis.is_mutated(a));
        assert_eq!(analysis.root_of(value_id(2, 0)), Some(a));
        assert_eq!(analysis.root_of(value_id(2, 1)), None);
    }

    #[test]
    fn test_reference_analysis_new_establishes_fresh_capture_scopes_in_callees() {
        // The callee's first input is its own capture prefix, so its capture constant denotes the callee's region input
        // rather than anything in the entry scope, and only the region input binding connects it to the caller.
        let mut callee = TestBuilder::new();
        let captured_input = callee.add_input(reference_type(0));
        let payload = callee.add_input(TestType::Value(1));
        let captured = callee.add_constant(capture(0, 0));
        callee.add_instruction(TestOperation::Write, Vec::new(), vec![captured, payload], None).unwrap();
        callee.add_instruction(TestOperation::Read, Vec::new(), vec![captured_input], None).unwrap();
        let callee = build(callee, vec![payload]);

        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let a = builder.add_input(reference_type(0));
        let payload = builder.add_input(TestType::Value(1));
        let outputs = builder
            .add_instruction(TestOperation::CallWithCaptures(1), vec![callee], vec![a, payload], None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let (a, k) = (input_root(1, 0), input_root(0, 0));
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![k, a]);
        assert_eq!(analysis.root_of(value_id(0, 2)), Some(k));
        assert_eq!(analysis.external_source(a), Some(ReferenceSource::Input { index: 0 }));
        assert_eq!(analysis.external_source(k), None);
        assert_eq!(
            analysis.region_input_bindings(),
            &[ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 0), a)]
        );
        assert_eq!(
            analysis.access_modes(),
            &[
                ReferenceAccess::new(instruction_id(0, 0), 0, k, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(0, 1), 0, k, ReferenceAccessMode::Read),
            ],
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 0)).unwrap().access_modes(),
            &BTreeMap::from([(a, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]))]),
        );
        assert_eq!(
            analysis.access_modes_for(a).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::Write]
        );
    }

    #[test]
    fn test_reference_analysis_new_substitutes_roots_through_while() {
        // A while carry keeps its entering root through the identity constraint, is recorded as an identity alias of
        // the entering value, and its condition and body accesses fold into the loop's summary.
        let analysis = ReferenceAnalysis::new(while_program(false).entry_region_ref(), Some(0), false, &[]).unwrap();
        let a = input_root(2, 0);
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![input_root(0, 0), input_root(1, 0), a]);
        assert_eq!(analysis.root_of(value_id(2, 2)), Some(a));
        assert_eq!(
            analysis.alias(value_id(2, 2)),
            Some(ReferenceAliasEdge::new(instruction_id(2, 0), 0, value_id(2, 0)))
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(2, 0), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(2, 0), 1, value_id(1, 0), a),
            ],
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(2, 0)).unwrap().access_modes(),
            &BTreeMap::from([(a, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Accumulate]))]),
        );
        assert_eq!(analysis.output_roots(), &[Some(a), None]);
    }

    #[test]
    fn test_reference_analysis_new_substitutes_roots_through_scan() {
        // Only the scan's carry prefix forwards and preserves roots; the trailing body input is a sliced element.
        let mut body = TestBuilder::new();
        let carry = body.add_input(reference_type(0));
        let element = body.add_input(TestType::Value(1));
        body.add_instruction(TestOperation::Write, Vec::new(), vec![carry, element], None).unwrap();
        let body = build(body, vec![carry, element]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type(0));
        let sequence = builder.add_input(TestType::Value(1));
        let outputs = builder
            .add_instruction(TestOperation::Scan { carry_count: 1 }, vec![body], vec![reference, sequence], None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let a = input_root(1, 0);
        assert_eq!(analysis.root_of(value_id(1, 2)), Some(a));
        assert_eq!(
            analysis.alias(value_id(1, 2)),
            Some(ReferenceAliasEdge::new(instruction_id(1, 0), 0, value_id(1, 0)))
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 0), a)]
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 0)).unwrap().access_modes(),
            &BTreeMap::from([(a, BTreeSet::from([ReferenceAccessMode::Write]))]),
        );
        assert_eq!(analysis.output_roots(), &[Some(a), None]);
    }

    #[test]
    fn test_reference_analysis_new_substitutes_roots_through_conditions() {
        // Both branches return their entering reference, so the condition output denotes the caller root through
        // provenance alone: it is a complete-value handle with no alias edge.
        let make_branch = |operation: TestOperation| {
            let mut branch = TestBuilder::new();
            let reference = branch.add_input(reference_type(0));
            let payload = branch.add_input(TestType::Value(1));
            let inputs =
                if matches!(operation, TestOperation::Write) { vec![reference, payload] } else { vec![reference] };
            branch.add_instruction(operation, Vec::new(), inputs, None).unwrap();
            build(branch, vec![reference])
        };
        let mut builder = TestBuilder::new();
        let true_branch = builder.import_region(make_branch(TestOperation::Write).entry_region_ref());
        let false_branch = builder.import_region(make_branch(TestOperation::Read).entry_region_ref());
        let predicate = builder.add_input(TestType::Value(9));
        let a = builder.add_input(reference_type(0));
        let payload = builder.add_input(TestType::Value(1));
        let outputs = builder
            .add_instruction(
                TestOperation::Condition,
                vec![true_branch, false_branch],
                vec![predicate, a, payload],
                None,
            )
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let a = input_root(2, 1);
        assert_eq!(analysis.root_of(value_id(2, 3)), Some(a));
        assert_eq!(analysis.alias(value_id(2, 3)), None);
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(2, 0), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(2, 0), 1, value_id(1, 0), a),
            ],
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(2, 0)).unwrap().access_modes(),
            &BTreeMap::from([(a, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write]))]),
        );
        assert_eq!(analysis.output_roots(), &[Some(a)]);
    }

    #[test]
    fn test_reference_analysis_new_keeps_nested_allocations_local() {
        // A callee may allocate, mutate, and consume its own reference. The allocation is a root of the closure with a
        // consumer, but it never reaches the caller's namespace, so the call has no transitive accesses.
        let mut callee = TestBuilder::new();
        let payload = callee.add_input(TestType::Value(1));
        let local = callee.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        callee.add_instruction(TestOperation::Write, Vec::new(), vec![local, payload], None).unwrap();
        let frozen = callee.add_instruction(TestOperation::Consume, Vec::new(), vec![local], None).unwrap()[0];
        let callee = build(callee, vec![frozen]);

        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let payload = builder.add_input(TestType::Value(1));
        let outputs = builder.add_instruction(TestOperation::Call, vec![callee], vec![payload], None).unwrap().to_vec();
        let program = build(builder, outputs);

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let local = allocation_root(0, 0, 0);
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![local]);
        assert_eq!(
            analysis.access_modes_for(local).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Write, ReferenceAccessMode::Consume]
        );
        assert_eq!(analysis.transitive_access(instruction_id(1, 0)), None);
        assert_eq!(analysis.region_input_bindings(), &[]);
        assert_eq!(analysis.output_roots(), &[None]);
    }

    #[test]
    fn test_reference_analysis_new_analyzes_shared_regions_once() {
        // One region attached as both branches is analyzed once, so its accesses appear once, while each attachment
        // records its own binding.
        let mut branch = TestBuilder::new();
        let reference = branch.add_input(reference_type(0));
        branch.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap();
        let branch = build(branch, vec![reference]);

        let mut builder = TestBuilder::new();
        let branch = builder.import_region(branch.entry_region_ref());
        let predicate = builder.add_input(TestType::Value(9));
        let a = builder.add_input(reference_type(0));
        let outputs = builder
            .add_instruction(TestOperation::Condition, vec![branch, branch], vec![predicate, a], None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let a = input_root(1, 1);
        assert_eq!(
            analysis.access_modes(),
            &[ReferenceAccess::new(instruction_id(0, 0), 0, input_root(0, 0), ReferenceAccessMode::Read)]
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 1, value_id(0, 0), a),
            ],
        );
        assert_eq!(analysis.output_roots(), &[Some(a)]);
    }

    #[test]
    fn test_reference_analysis_new_binds_roots_for_identity_aliases() {
        // The body receives a complete root and derives an identity alias. Its read is attributed to the caller root
        // through the attachment binding, while the alias edge stays entirely inside the body.
        let analysis =
            ReferenceAnalysis::new(stacked_scan_program(reading_scan_body()).entry_region_ref(), Some(0), false, &[])
                .unwrap();
        let (a, b) = (input_root(1, 0), input_root(1, 1));
        assert_eq!(analysis.root_of(value_id(0, 1)), Some(input_root(0, 1)));
        assert_eq!(analysis.alias(value_id(0, 0)), None);
        assert_eq!(
            analysis.alias(value_id(0, 2)),
            Some(ReferenceAliasEdge::new(instruction_id(0, 0), 0, value_id(0, 1))),
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 1), b),
            ],
        );
        assert_eq!(
            analysis.access_modes(),
            &[ReferenceAccess::new(instruction_id(0, 1), 0, input_root(0, 1), ReferenceAccessMode::Read)],
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 0)).unwrap().access_modes(),
            &BTreeMap::from([(b, BTreeSet::from([ReferenceAccessMode::Read]))]),
        );
        assert_eq!(analysis.access_modes_for(b).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert!(analysis.access_modes_for(a).next().is_none());
        assert_eq!(analysis.output_roots(), &[Some(a)]);
    }

    #[test]
    fn test_reference_analysis_new_analyzes_shared_identity_aliases_once() {
        // Two scans attaching one body share its instruction-local root analysis. Each attachment records
        // a separate binding for the whole root passed to the body.
        let body = reading_scan_body();
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let carry = builder.add_input(reference_type(0));
        let stacked = builder.add_input(reference_type(1));
        let first = builder
            .add_instruction(TestOperation::Scan { carry_count: 1 }, vec![body], vec![carry, stacked], None)
            .unwrap()[0];
        let outputs = builder
            .add_instruction(TestOperation::Scan { carry_count: 1 }, vec![body], vec![first, stacked], None)
            .unwrap()
            .to_vec();
        let analysis = ReferenceAnalysis::new(build(builder, outputs).entry_region_ref(), Some(0), false, &[]).unwrap();
        let (a, b) = (input_root(1, 0), input_root(1, 1));
        assert_eq!(
            analysis.alias(value_id(0, 2)),
            Some(ReferenceAliasEdge::new(instruction_id(0, 0), 0, value_id(0, 1))),
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(1, 0), 0, value_id(0, 1), b),
                ReferenceRegionInputBinding::new(instruction_id(1, 1), 0, value_id(0, 0), a),
                ReferenceRegionInputBinding::new(instruction_id(1, 1), 0, value_id(0, 1), b),
            ],
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 1)).unwrap().access_modes(),
            &BTreeMap::from([(b, BTreeSet::from([ReferenceAccessMode::Read]))]),
        );
    }

    #[test]
    fn test_reference_analysis_new_rejects_malformed_effects() {
        // The checked builder path rejects out-of-range effect declarations itself, so the malformed applications are
        // assembled through the unchecked rebuild hatch.
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type(0));
        let effects = Effects::new(
            EffectClasses::NONE,
            vec![ReferenceEffect::Access { input_index: 3, mode: ReferenceAccessMode::Read }],
        )
        .unwrap();
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Malformed(effects),
            vec![reference],
            Vec::new(),
            Vec::new(),
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: "test.malformed",
                instruction,
                message,
            })
                if instruction == instruction_id(0, 0)
                    && message == "accessed input 3 is out of range for an application with 1 inputs",
        ));

        let mut builder = TestBuilder::new();
        let effects = Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 2 }]).unwrap();
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Malformed(effects),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: "test.malformed",
                instruction,
                message,
            })
                if instruction == instruction_id(0, 0)
                    && message == "classified output 2 is out of range for an application with 0 outputs",
        ));

        let mut builder = TestBuilder::new();
        let output = builder.add_variable(TestType::Value(1));
        let effects = Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap();
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Malformed(effects),
            Vec::new(),
            vec![output],
            Vec::new(),
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: "test.malformed",
                instruction,
                message,
            })
                if instruction == instruction_id(0, 0)
                    && message == "classified output 0 has non-reference type `value<1>`",
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_unresolved_references() {
        let mut builder = TestBuilder::new();
        let payload = builder.add_input(TestType::Value(0));
        let output = builder.add_variable(TestType::Value(0));
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Read,
            vec![payload],
            vec![output],
            Vec::new(),
        ));
        let program = build(builder, vec![output]);
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::UnresolvedReference { operation: "test.read", instruction, input_index: 0 })
                if instruction == instruction_id(0, 0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_capture_constants_outside_an_empty_scope() {
        // Every constant of this family names a capture position through `Value::capture_index`, so a reference-typed
        // constant in a program that declares no capture prefix is out of scope rather than unresolvable.
        let mut builder = TestBuilder::new();
        let captured = builder.add_constant(capture(0, 0));
        builder.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { region, atom, capture_index: 0, capture_count: 0 })
                if region == RegionId::new(0) && atom == AtomId::new(0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_invalid_reference_captures() {
        // A capture index past the scope is rejected, and so is one whose scope position binds a value.
        let mut builder = TestBuilder::new();
        builder.add_input(reference_type(0));
        let captured = builder.add_constant(capture(1, 0));
        builder.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { region, atom, capture_index: 1, capture_count: 1 })
                if region == RegionId::new(0) && atom == AtomId::new(1),
        ));

        let mut builder = TestBuilder::new();
        builder.add_input(TestType::Value(0));
        let captured = builder.add_constant(capture(0, 0));
        builder.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { region, atom, capture_index: 0, capture_count: 1 })
                if region == RegionId::new(0) && atom == AtomId::new(1),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_invalid_capture_scopes() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type(0));
        let program = build(builder, vec![reference]);
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(3), false, &[]),
            Err(ReferenceAnalysisError::InvalidCaptureScope { region, message })
                if region == RegionId::new(0)
                    && message == "the capture prefix of 3 inputs exceeds the region's 1 inputs",
        ));

        let mut callee = TestBuilder::new();
        let payload = callee.add_input(TestType::Value(1));
        let callee = build(callee, vec![payload]);
        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let payload = builder.add_input(TestType::Value(1));
        // The checked builder path rejects an oversized capture prefix itself, so the malformed application is
        // assembled through the unchecked rebuild hatch.
        let output = builder.add_variable(TestType::Value(1));
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::CallWithCaptures(2),
            vec![payload],
            vec![output],
            vec![callee],
        ));
        let program = build(builder, vec![output]);
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidCaptureScope { region, message })
                if region == RegionId::new(0)
                    && message == "operation `test.call_with_captures` at ^1[0] declares a capture prefix of 2 inputs \
                                   but the region has 1 inputs",
        ));
    }

    #[test]
    fn test_reference_analysis_new_local_region_inputs() {
        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(0));
        callee.add_instruction(TestOperation::Write, Vec::new(), vec![reference], None).unwrap();
        let snapshot = callee.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap()[0];
        let callee = build(callee, vec![snapshot]);
        let mut body = TestBuilder::new();
        let callee = body.import_region(callee.entry_region_ref());
        let reference = body.add_input(reference_type(0));
        let snapshot = body.add_instruction(TestOperation::Call, vec![callee], vec![reference], None).unwrap()[0];
        let body = build(body, vec![snapshot]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let input = builder.add_input(TestType::Value(0));
        let output = builder
            .add_instruction(TestOperation::LocalCall { read_only: false }, vec![body], vec![input], None)
            .unwrap()[0];
        let program = build(builder, vec![output]);
        let region = program.entry_region_ref();
        let analysis = ReferenceAnalysis::new(region, Some(0), false, &[]).unwrap();
        assert_eq!(analysis.root_of(value_id(1, 0)), Some(input_root(1, 0)));
        assert_eq!(analysis.region_input_bindings().len(), 1);
        assert_eq!(analysis.region_input_bindings()[0].root(), input_root(1, 0));
        assert_eq!(analysis.transitive_access(instruction_id(2, 0)), None);
        assert_eq!(analysis.output_roots(), &[None]);

        // The uncached traversal used by discharge must omit the same local roots from caller state.
        let summary = ReferenceAnalysis::summarize_boundary(region, &[None], &[], 0).unwrap();
        assert_eq!(summary.accesses, BTreeMap::new());
        assert_eq!(summary.reached, BTreeSet::new());
        assert_eq!(summary.outputs, vec![None]);
    }

    #[test]
    fn test_reference_analysis_new_rejects_local_reference_escape() {
        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type(0));
        let body = build(body, vec![reference]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::LocalCall { read_only: false },
            Vec::new(),
            Vec::new(),
            vec![body],
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration { message, .. })
                if message == "local reference input of region 0 escapes through output 0",
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_local_input_consumption() {
        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type(0));
        let value = body.add_instruction(TestOperation::Consume, Vec::new(), vec![reference], None).unwrap()[0];
        let body = build(body, vec![value]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(TestOperation::LocalCall { read_only: false }, vec![body], Vec::new(), None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);
        assert_eq!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).err(),
            Some(ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                operation: "test.consume",
                instruction: instruction_id(0, 0),
                region: RegionId::new(0),
                root: input_root(0, 0),
            }),
        );
    }

    #[test]
    fn test_reference_analysis_new_validates_local_input_policy() {
        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type(0));
        body.add_instruction(TestOperation::Write, Vec::new(), vec![reference], None).unwrap();
        let body = build(body, Vec::new());
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        builder
            .add_instruction(TestOperation::LocalCall { read_only: true }, vec![body], Vec::new(), None)
            .unwrap();
        let program = build(builder, Vec::new());
        assert_eq!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).err(),
            Some(ReferenceAnalysisError::DisallowedRegionAccess {
                operation: "test.local_call",
                instruction: instruction_id(1, 0),
                region_index: 0,
                root: input_root(0, 0),
                mode: ReferenceAccessMode::Write,
            }),
        );
        assert_eq!(
            ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[], &[], 0).err(),
            Some(ReferenceAnalysisError::DisallowedRegionAccess {
                operation: "test.local_call",
                instruction: instruction_id(1, 0),
                region_index: 0,
                root: input_root(0, 0),
                mode: ReferenceAccessMode::Write,
            }),
        );
    }

    #[test]
    fn test_reference_analysis_new_local_value_input() {
        let mut body = TestBuilder::new();
        let value = body.add_input(TestType::Value(0));
        let body = build(body, vec![value]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(TestOperation::LocalCall { read_only: false }, vec![body], Vec::new(), None)
            .unwrap()
            .to_vec();
        let program = build(builder, outputs);
        let region = program.entry_region_ref();
        let analysis = ReferenceAnalysis::new(region, Some(0), false, &[]).unwrap();
        assert_eq!(analysis.region_input_bindings().len(), 0);
        assert_eq!(analysis.output_roots(), &[None]);
        let summary = ReferenceAnalysis::summarize_boundary(region, &[], &[], 0).unwrap();
        assert_eq!(summary.accesses, BTreeMap::new());
        assert_eq!(summary.reached, BTreeSet::new());
        assert_eq!(summary.outputs, vec![None]);
    }

    #[test]
    fn test_reference_analysis_new_rejects_undeclared_region_input_provenance() {
        let mut body = TestBuilder::new();
        let reference = body.add_input(reference_type(0));
        body.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap();
        let body = build(body, Vec::new());
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let reference = builder.add_input(reference_type(0));
        // The checked builder path rejects the undeclared provenance itself, so the malformed application is assembled
        // through the unchecked rebuild hatch.
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Opaque,
            vec![reference],
            Vec::new(),
            vec![body],
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: "test.opaque",
                instruction,
                message,
            }) if instruction == instruction_id(1, 0)
                && message == "reference input 0 of region 0 has no declared supplying input",
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_undeclared_reference_outputs() {
        let mut body = TestBuilder::new();
        let payload = body.add_input(TestType::Value(1));
        let local = body.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        let body = build(body, vec![local]);
        let mut builder = TestBuilder::new();
        let body = builder.import_region(body.entry_region_ref());
        let payload = builder.add_input(TestType::Value(1));
        // The checked builder path rejects the undeclared reference output itself, so the malformed application is
        // assembled through the unchecked rebuild hatch.
        let output = builder.add_variable(reference_type(1));
        builder.add_instruction_unchecked(Instruction::new(
            TestOperation::Opaque,
            vec![payload],
            vec![output],
            vec![body],
        ));
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceDeclaration {
                operation: "test.opaque",
                instruction,
                message,
            }) if instruction == instruction_id(1, 0)
                && message == "reference output 0 has no declared allocation, alias, input identity, or forwarded \
                               region output",
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_inconsistent_forwarded_roots() {
        let make_branch = |returned: usize| {
            let mut branch = TestBuilder::new();
            let first = branch.add_input(reference_type(0));
            let second = branch.add_input(reference_type(0));
            build(branch, vec![[first, second][returned]])
        };
        let mut builder = TestBuilder::new();
        let true_branch = builder.import_region(make_branch(0).entry_region_ref());
        let false_branch = builder.import_region(make_branch(1).entry_region_ref());
        let predicate = builder.add_input(TestType::Value(9));
        let a = builder.add_input(reference_type(0));
        let b = builder.add_input(reference_type(0));
        builder
            .add_instruction(TestOperation::Condition, vec![true_branch, false_branch], vec![predicate, a, b], None)
            .unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::ReferenceRootMismatch {
                operation: "test.condition",
                instruction,
                output_index: 0,
                region_index: 1,
                region_output_index: 0,
                expected,
                actual,
            }) if instruction == instruction_id(2, 0) && expected == input_root(2, 1) && actual == input_root(2, 2),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_preserved_reference_root_mismatch() {
        let mut condition = TestBuilder::new();
        let first = condition.add_input(reference_type(0));
        condition.add_input(reference_type(0));
        let predicate = condition.add_instruction(TestOperation::Read, Vec::new(), vec![first], None).unwrap()[0];
        let condition = build(condition, vec![predicate]);
        let mut body = TestBuilder::new();
        let first = body.add_input(reference_type(0));
        let second = body.add_input(reference_type(0));
        let body = build(body, vec![second, first]);
        let mut builder = TestBuilder::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let a = builder.add_input(reference_type(0));
        let b = builder.add_input(reference_type(0));
        builder.add_instruction(TestOperation::While, vec![condition, body], vec![a, b], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::ReferenceRootMismatch {
                operation: "test.while",
                instruction,
                output_index: 0,
                region_index: 1,
                region_output_index: 0,
                expected,
                actual,
            }) if instruction == instruction_id(2, 0) && expected == input_root(2, 0) && actual == input_root(2, 1),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_escaping_local_allocations() {
        let mut callee = TestBuilder::new();
        let payload = callee.add_input(TestType::Value(1));
        let local = callee.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        let callee = build(callee, vec![local]);
        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let payload = builder.add_input(TestType::Value(1));
        builder.add_instruction(TestOperation::Call, vec![callee], vec![payload], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::EscapingLocalAllocation {
                operation: "test.call",
                instruction,
                output_index: 0,
                region_index: 0,
                allocation,
            }) if instruction == instruction_id(1, 0) && allocation == instruction_id(0, 0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_disallowed_region_accesses() {
        assert!(matches!(
            ReferenceAnalysis::new(while_program(true).entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::DisallowedRegionAccess {
                operation: "test.while",
                instruction,
                region_index: 0,
                root,
                mode: ReferenceAccessMode::Write,
            }) if instruction == instruction_id(2, 0) && root == input_root(2, 0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_external_consumption() {
        let mut builder = TestBuilder::new();
        let a = builder.add_input(reference_type(0));
        let output = builder.add_instruction(TestOperation::Consume, Vec::new(), vec![a], None).unwrap()[0];
        let program = build(builder, vec![output]);
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "test.consume",
                instruction,
                root,
                external_source: ReferenceSource::Capture { index: 0 },
            }) if instruction == instruction_id(0, 0) && root == input_root(0, 0),
        ));
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "test.consume",
                instruction,
                root,
                external_source: ReferenceSource::Input { index: 0 },
            }) if instruction == instruction_id(0, 0) && root == input_root(0, 0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_consumption_outside_creation_scope() {
        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(0));
        let frozen = callee.add_instruction(TestOperation::Consume, Vec::new(), vec![reference], None).unwrap()[0];
        let callee = build(callee, vec![frozen]);
        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let payload = builder.add_input(TestType::Value(0));
        let local = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        builder.add_instruction(TestOperation::Call, vec![callee], vec![local], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                operation: "test.consume",
                instruction,
                region,
                root,
            }) if instruction == instruction_id(0, 0) && region == RegionId::new(0) && root == input_root(0, 0),
        ));
    }

    #[test]
    fn test_reference_analysis_new_rejects_use_after_consume() {
        // A direct access after consumption is rejected, as is an access performed by a nested region of a later
        // instruction. The checked builder path rejects the direct case itself, so it uses the unchecked hatch.
        let mut builder = TestBuilder::new();
        let payload = builder.add_input(TestType::Value(1));
        let local = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        let view = builder.add_instruction(TestOperation::Identity, Vec::new(), vec![local], None).unwrap()[0];
        builder.add_instruction(TestOperation::Consume, Vec::new(), vec![local], None).unwrap();
        let output = builder.add_variable(TestType::Value(1));
        builder.add_instruction_unchecked(Instruction::new(TestOperation::Read, vec![view], vec![output], Vec::new()));
        let program = build(builder, vec![output]);
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::UseAfterConsume {
                operation: "test.read",
                instruction,
                root,
                consumer,
                consumer_operation: "test.consume",
            }) if instruction == instruction_id(0, 3)
                && root == allocation_root(0, 0, 0) && consumer == instruction_id(0, 2),
        ));

        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(1));
        callee.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap();
        let callee = build(callee, Vec::new());
        let mut builder = TestBuilder::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let payload = builder.add_input(TestType::Value(1));
        let local = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        builder.add_instruction(TestOperation::Consume, Vec::new(), vec![local], None).unwrap();
        builder.add_instruction(TestOperation::Call, vec![callee], vec![local], None).unwrap();
        let program = build(builder, Vec::new());
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::UseAfterConsume {
                operation: "test.call",
                instruction,
                root,
                consumer,
                consumer_operation: "test.consume",
            }) if instruction == instruction_id(1, 2)
                && root == allocation_root(1, 0, 0) && consumer == instruction_id(1, 1),
        ));
    }

    #[test]
    fn test_reference_analysis_new_classifies_external_sources_over_array_programs() {
        // Over the production array universe: a captured matrix reference is narrowed twice, a public scalar reference
        // is written and forwarded through a condition whose branches both return it, and the sources split at the
        // capture prefix.
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type: ArrayIrType = ReferenceType::new(scalar_type.clone()).into();
        let make_branch = || {
            let mut branch = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let reference = branch.add_input(reference_type.clone());
            branch.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap();
            branch
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                    vec![reference],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let true_branch = builder.import_region(make_branch().entry_region_ref());
        let false_branch = builder.import_region(make_branch().entry_region_ref());
        let captured = builder.add_input(ReferenceType::new(matrix_type).into());
        let external = builder.add_input(reference_type);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let replacement = builder.add_input(scalar_type.into());
        let snapshot = builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(vec![
                    ArrayReferenceTransform::Slice {
                        axes: vec![ArraySliceAxis::new(1, 1, 1), ArraySliceAxis::new(0, 3, 1)],
                    },
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ]),
                Vec::new(),
                vec![captured],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![external, replacement], None)
            .unwrap();
        let forwarded = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![true_branch, false_branch],
                vec![predicate, external],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                vec![snapshot, forwarded],
                vec![Placeholder; 4],
                vec![Placeholder; 2],
            )
            .unwrap();

        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]).unwrap();
        let (captured, external) = (input_root(2, 0), input_root(2, 1));
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![input_root(0, 0), input_root(1, 0), captured, external]);
        assert_eq!(analysis.external_source(captured), Some(ReferenceSource::Capture { index: 0 }));
        assert_eq!(analysis.external_source(external), Some(ReferenceSource::Input { index: 0 }));
        assert_eq!(analysis.external_source(input_root(0, 0)), None);
        assert_eq!(analysis.root_of(value_id(2, 0)), Some(captured));
        assert_eq!(analysis.root_of(value_id(2, 5)), Some(external));
        assert_eq!(analysis.alias(value_id(2, 5)), None);
        assert_eq!(
            analysis.access_modes(),
            &[
                ReferenceAccess::new(instruction_id(2, 0), 0, captured, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(2, 1), 0, external, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(0, 0), 0, input_root(0, 0), ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(1, 0), 0, input_root(1, 0), ReferenceAccessMode::Read),
            ],
        );
        assert_eq!(
            analysis.region_input_bindings(),
            &[
                ReferenceRegionInputBinding::new(instruction_id(2, 2), 0, value_id(0, 0), external),
                ReferenceRegionInputBinding::new(instruction_id(2, 2), 1, value_id(1, 0), external),
            ],
        );
        assert!(!analysis.is_mutated(captured));
        assert!(analysis.is_mutated(external));
        assert_eq!(analysis.output_roots(), &[None, Some(external)]);
    }

    #[test]
    fn test_reference_analysis_new_collects_array_while_accesses() {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type: ArrayIrType = ReferenceType::new(scalar_type.clone()).into();
        let make_condition = |mutating: bool| {
            let mut condition = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let counter = condition.add_input(scalar_type.clone().into());
            let reference = condition.add_input(reference_type.clone());
            let limit = if mutating {
                condition
                    .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, counter], None)
                    .unwrap();
                condition.add_constant(TestArrayValue::Array(Array::scalar(3.0f32).unwrap()))
            } else {
                condition.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0]
            };
            let predicate = condition
                .add_instruction(
                    ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                    Vec::new(),
                    vec![counter, limit],
                    None,
                )
                .unwrap()[0];
            condition
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                    vec![predicate],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let make_body = || {
            let mut body = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let counter = body.add_input(scalar_type.clone().into());
            let reference = body.add_input(reference_type.clone());
            let step = body.add_constant(TestArrayValue::Array(Array::scalar(1.0f32).unwrap()));
            let next = body
                .add_instruction(
                    ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                    Vec::new(),
                    vec![counter, step],
                    None,
                )
                .unwrap()[0];
            body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, step], None)
                .unwrap();
            body.build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                vec![next, reference],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap()
        };
        let make_loop = |condition: Program<
            TestArrayValue,
            TestArrayIrOperation,
            Vec<TestArrayValue>,
            Vec<TestArrayValue>,
        >| {
            let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let condition = builder.import_region(condition.entry_region_ref());
            let body = builder.import_region(make_body().entry_region_ref());
            let counter = builder.add_input(scalar_type.clone().into());
            let reference = builder.add_input(reference_type.clone());
            let outputs = builder
                .add_instruction(
                    WhileOperation::<ArrayIrType>::new(),
                    vec![condition, body],
                    vec![counter, reference],
                    None,
                )
                .unwrap()
                .to_vec();
            builder
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };

        // A read-only condition and an accumulating body are accepted, and the carried reference keeps its identity.
        let program = make_loop(make_condition(false));
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        let reference = input_root(2, 1);
        assert_eq!(analysis.root_of(value_id(2, 3)), Some(reference));
        assert_eq!(
            analysis.alias(value_id(2, 3)),
            Some(ReferenceAliasEdge::new(instruction_id(2, 0), 1, value_id(2, 1)))
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(2, 0)).unwrap().access_modes(),
            &BTreeMap::from([(
                reference,
                BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Accumulate])
            )]),
        );
        assert_eq!(analysis.output_roots(), &[None, Some(reference)]);

        // The production `while` lets its condition write an entering reference, because reference discharge rotates
        // such a loop into do-while form, so the analysis succeeds and reports the write on the carried root beside the
        // body's accumulation.
        let program = make_loop(make_condition(true));
        let analysis = ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]).unwrap();
        assert_eq!(analysis.root_of(value_id(2, 3)), Some(reference));
        assert_eq!(
            analysis.transitive_access(instruction_id(2, 0)).unwrap().access_modes(),
            &BTreeMap::from([(
                reference,
                BTreeSet::from([ReferenceAccessMode::Write, ReferenceAccessMode::Accumulate])
            )]),
        );
        assert_eq!(analysis.output_roots(), &[None, Some(reference)]);
    }

    #[test]
    fn test_reference_analysis_new_rejects_swapped_array_reference_carries() {
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::scalar(DataType::F32)).into();
        // A body that exchanges two carried references violates the positional identity constraint.
        let mut condition = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        condition.add_input(reference_type.clone());
        condition.add_input(reference_type.clone());
        let predicate = condition.add_constant(TestArrayValue::Array(Array::scalar(false).unwrap()));
        let condition = condition
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut body = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let first = body.add_input(reference_type.clone());
        let second = body.add_input(reference_type.clone());
        let body = body
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                vec![second, first],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let condition = builder.import_region(condition.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let first = builder.add_input(reference_type.clone());
        let second = builder.add_input(reference_type);
        builder
            .add_instruction(WhileOperation::<ArrayIrType>::new(), vec![condition, body], vec![first, second], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        assert!(matches!(
            ReferenceAnalysis::new(program.entry_region_ref(), Some(0), false, &[]),
            Err(ReferenceAnalysisError::ReferenceRootMismatch {
                operation: "while",
                instruction,
                output_index: 0,
                region_index: 1,
                region_output_index: 0,
                expected,
                actual,
            }) if instruction == instruction_id(2, 0) && expected == input_root(2, 0) && actual == input_root(2, 1),
        ));
    }

    #[test]
    fn test_reference_analysis_region() {
        assert_eq!(fixture_analysis().region(), RegionId::new(1));
    }

    #[test]
    fn test_reference_analysis_roots() {
        assert_eq!(
            fixture_analysis().roots().collect::<Vec<_>>(),
            vec![input_root(0, 0), input_root(1, 0), input_root(1, 1), allocation_root(1, 0, 0)],
        );
    }

    #[test]
    fn test_reference_analysis_root_of() {
        let analysis = fixture_analysis();
        let local_root = allocation_root(1, 0, 0);
        assert_eq!(analysis.root_of(value_id(1, 0)), Some(input_root(1, 0)));
        assert_eq!(analysis.root_of(value_id(1, 1)), Some(input_root(1, 1)));
        assert_eq!(analysis.root_of(value_id(1, 2)), None);
        assert_eq!(analysis.root_of(value_id(1, 3)), Some(local_root));
        assert_eq!(analysis.root_of(value_id(1, 4)), Some(local_root));
        assert_eq!(analysis.root_of(value_id(1, 5)), Some(local_root));
        assert_eq!(analysis.root_of(value_id(1, 6)), None);
        assert_eq!(analysis.root_of(value_id(0, 0)), Some(input_root(0, 0)));
        assert_eq!(analysis.root_of(value_id(0, 3)), Some(input_root(1, 0)));
        assert_eq!(analysis.root_of(value_id(3, 0)), None);
    }

    #[test]
    fn test_reference_analysis_values() {
        // Include aliases and inherited captures in nested regions, but exclude non-reference inputs and results.
        assert_eq!(
            fixture_analysis().values().collect::<Vec<_>>(),
            vec![
                value_id(0, 0),
                value_id(0, 3),
                value_id(1, 0),
                value_id(1, 1),
                value_id(1, 3),
                value_id(1, 4),
                value_id(1, 5)
            ],
        );
    }

    #[test]
    fn test_reference_analysis_alias() {
        let analysis = fixture_analysis();
        assert_eq!(analysis.alias(value_id(1, 3)), None);
        assert_eq!(
            analysis.alias(value_id(1, 4)),
            Some(ReferenceAliasEdge::new(instruction_id(1, 1), 0, value_id(1, 3)))
        );
        assert_eq!(
            analysis.alias(value_id(1, 5)),
            Some(ReferenceAliasEdge::new(instruction_id(1, 2), 0, value_id(1, 4)))
        );
        assert_eq!(analysis.alias(value_id(1, 0)), None);
        assert_eq!(analysis.alias(value_id(0, 3)), None);
        assert_eq!(analysis.alias(value_id(1, 2)), None);
    }

    #[test]
    fn test_reference_analysis_access_modes() {
        let (captured_root, input_reference_root, local_root, callee_root) =
            (input_root(1, 0), input_root(1, 1), allocation_root(1, 0, 0), input_root(0, 0));
        assert_eq!(
            fixture_analysis().access_modes(),
            &[
                ReferenceAccess::new(instruction_id(1, 3), 0, captured_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(1, 4), 0, input_reference_root, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(1, 5), 0, local_root, ReferenceAccessMode::Accumulate),
                ReferenceAccess::new(instruction_id(1, 6), 0, local_root, ReferenceAccessMode::ReadWrite),
                ReferenceAccess::new(instruction_id(0, 0), 0, callee_root, ReferenceAccessMode::Write),
                ReferenceAccess::new(instruction_id(0, 1), 0, callee_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(0, 2), 0, captured_root, ReferenceAccessMode::Read),
                ReferenceAccess::new(instruction_id(1, 8), 0, local_root, ReferenceAccessMode::Consume),
            ],
        );
    }

    #[test]
    fn test_reference_analysis_access_modes_for() {
        // Modes are transitive: `B` gains the callee's read through its binding, while the callee's own input root
        // records only what the callee does directly.
        let analysis = fixture_analysis();
        assert_eq!(analysis.access_modes_for(input_root(1, 0)).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert_eq!(
            analysis.access_modes_for(input_root(1, 1)).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::Write],
        );
        assert_eq!(
            analysis.access_modes_for(allocation_root(1, 0, 0)).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::ReadWrite, ReferenceAccessMode::Accumulate, ReferenceAccessMode::Consume],
        );
        assert_eq!(
            analysis.access_modes_for(input_root(0, 0)).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::Write],
        );
        assert_eq!(analysis.access_modes_for(input_root(1, 2)).collect::<Vec<_>>(), Vec::new());
    }

    #[test]
    fn test_reference_analysis_region_input_bindings() {
        assert_eq!(
            fixture_analysis().region_input_bindings(),
            &[ReferenceRegionInputBinding::new(instruction_id(1, 7), 0, value_id(0, 0), input_root(1, 1))],
        );
    }

    #[test]
    fn test_reference_analysis_transitive_access() {
        let analysis = fixture_analysis();
        let (captured_root, input_reference_root, local_root, callee_root) =
            (input_root(1, 0), input_root(1, 1), allocation_root(1, 0, 0), input_root(0, 0));
        assert_eq!(analysis.transitive_access(instruction_id(1, 0)), None);
        assert_eq!(analysis.transitive_access(instruction_id(1, 1)), None);
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 3)).unwrap().access_modes(),
            &BTreeMap::from([(captured_root, BTreeSet::from([ReferenceAccessMode::Read]))]),
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 6)).unwrap().access_modes(),
            &BTreeMap::from([(local_root, BTreeSet::from([ReferenceAccessMode::ReadWrite]))]),
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 7)).unwrap().access_modes(),
            &BTreeMap::from([
                (captured_root, BTreeSet::from([ReferenceAccessMode::Read])),
                (input_reference_root, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Write])),
            ]),
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(0, 0)).unwrap().access_modes(),
            &BTreeMap::from([(callee_root, BTreeSet::from([ReferenceAccessMode::Write]))]),
        );
        assert_eq!(
            analysis.transitive_access(instruction_id(1, 8)).unwrap().access_modes(),
            &BTreeMap::from([(local_root, BTreeSet::from([ReferenceAccessMode::Consume]))]),
        );
        assert_eq!(analysis.transitive_access(instruction_id(1, 9)), None);
    }

    #[test]
    fn test_reference_analysis_output_roots() {
        assert_eq!(fixture_analysis().output_roots(), &[None, Some(input_root(1, 1)), None]);
    }

    #[test]
    fn test_reference_analysis_external_source() {
        let analysis = fixture_analysis();
        assert_eq!(analysis.external_source(input_root(1, 0)), Some(ReferenceSource::Capture { index: 0 }));
        assert_eq!(analysis.external_source(input_root(1, 1)), Some(ReferenceSource::Input { index: 0 }));
        assert_eq!(analysis.external_source(input_root(0, 0)), None);
        assert_eq!(analysis.external_source(allocation_root(1, 0, 0)), None);
        assert_eq!(analysis.external_source(input_root(1, 2)), None);
    }

    #[test]
    fn test_reference_analysis_is_mutated() {
        let analysis = fixture_analysis();
        assert!(!analysis.is_mutated(input_root(1, 0)));
        assert!(analysis.is_mutated(input_root(1, 1)));
        assert!(analysis.is_mutated(allocation_root(1, 0, 0)));
        assert!(!analysis.is_mutated(input_root(1, 2)));
    }

    #[test]
    fn test_reference_analysis_summarize_boundary() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type(0));
        let payload = builder.add_input(TestType::Value(0));
        let captured = builder.add_constant(capture(0, 0));
        builder.add_instruction(TestOperation::Write, Vec::new(), vec![reference, payload], None).unwrap();
        let program = build(builder, vec![captured]);
        let root = input_root(0, 0);
        let summary =
            ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[Some(root), None], &[Some(root)], 0)
                .unwrap();

        // The returned capture and the written input denote one caller allocation. Returning the capture adds no
        // read effect, but its identity must be available to replay and to output-boundary reconstruction.
        assert_eq!(summary.reached, BTreeSet::from([root]));
        assert_eq!(summary.accesses, BTreeMap::from([(root, BTreeSet::from([ReferenceAccessMode::Write]))]));
        assert_eq!(summary.outputs, vec![Some(root)]);
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_validates_bound_output_identities() {
        let mut first_branch = TestBuilder::new();
        let first = first_branch.add_input(reference_type(0));
        first_branch.add_input(reference_type(0));
        let first_branch = build(first_branch, vec![first]);
        let mut second_branch = TestBuilder::new();
        second_branch.add_input(reference_type(0));
        let second = second_branch.add_input(reference_type(0));
        let second_branch = build(second_branch, vec![second]);
        let mut builder = TestBuilder::new();
        let condition = builder.add_input(TestType::Value(0));
        let first = builder.add_input(reference_type(0));
        let second = builder.add_input(reference_type(0));
        let first_branch = builder.import_region(first_branch.entry_region_ref());
        let second_branch = builder.import_region(second_branch.entry_region_ref());
        let output = builder
            .add_instruction(
                TestOperation::Condition,
                vec![first_branch, second_branch],
                vec![condition, first, second],
                None,
            )
            .unwrap()[0];
        let program = build(builder, vec![output]);
        let region = program.entry_region_ref();
        let first = ReferenceRoot::RegionInput { region: region.id(), input_index: 1 };
        let second = ReferenceRoot::RegionInput { region: region.id(), input_index: 2 };

        // The branches may forward different formal inputs only when the supplied identities agree. The cached
        // structural analysis still validates the program under independent formal inputs.
        let summary = ReferenceAnalysis::summarize_boundary(region, &[None, Some(first), Some(first)], &[], 0).unwrap();
        assert_eq!(summary.outputs, vec![Some(first)]);
        let mismatch = ReferenceAnalysisError::ReferenceRootMismatch {
            operation: "test.condition",
            instruction: InstructionId::new(region.id(), 0),
            output_index: 0,
            region_index: 1,
            region_output_index: 0,
            expected: first,
            actual: second,
        };
        assert_eq!(
            ReferenceAnalysis::summarize_boundary(region, &[None, Some(first), Some(second)], &[], 0).unwrap_err(),
            mismatch,
        );
        assert_eq!(region.reference_analysis(0), Err(mismatch));
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_rebinds_shared_regions() {
        let mut callee = TestBuilder::new();
        callee.add_input(reference_type(0));
        let captured = callee.add_constant(capture(0, 0));
        callee.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap();
        let callee = build(callee, Vec::new());
        let mut builder = TestBuilder::new();
        let first = builder.add_input(reference_type(0));
        let second = builder.add_input(reference_type(0));
        let callee = builder.import_region(callee.entry_region_ref());
        builder
            .add_instruction(TestOperation::CallWithCaptures(1), vec![callee], vec![first], None)
            .unwrap();
        builder
            .add_instruction(TestOperation::CallWithCaptures(1), vec![callee], vec![second], None)
            .unwrap();
        let program = build(builder, Vec::new());
        let region = program.entry_region_ref();
        let first = ReferenceRoot::RegionInput { region: region.id(), input_index: 0 };
        let second = ReferenceRoot::RegionInput { region: region.id(), input_index: 1 };
        let summary = ReferenceAnalysis::summarize_boundary(region, &[Some(first), Some(second)], &[], 0).unwrap();

        // Both attachments execute the same callee with a different capture binding. Neither may reuse facts
        // specialized for the other attachment, and the enclosing summary must include both reads.
        assert_eq!(summary.reached, BTreeSet::from([first, second]));
        assert_eq!(
            summary.accesses,
            BTreeMap::from([
                (first, BTreeSet::from([ReferenceAccessMode::Read])),
                (second, BTreeSet::from([ReferenceAccessMode::Read])),
            ])
        );
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_ignores_unused_constants() {
        let mut builder = TestBuilder::new();
        builder.add_constant(capture(3, 0));
        let program = build(builder, Vec::new());
        let summary = ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[], &[], 0).unwrap();
        assert_eq!(summary.reached, BTreeSet::new());
        assert_eq!(summary.accesses, BTreeMap::new());
        assert_eq!(summary.outputs, Vec::new());

        // Boundary analysis follows replay materialization; the existing structural entry point remains strict.
        assert!(matches!(
            program.reference_analysis(0),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { capture_index: 3, capture_count: 0, .. })
        ));
        let mut builder = TestBuilder::new();
        let captured = builder.add_constant(capture(3, 0));
        let program = build(builder, vec![captured]);
        assert!(matches!(
            ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[], &[], 0),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { capture_index: 3, capture_count: 0, .. }),
        ));
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_preserves_local_capture_ownership() {
        let mut callee = TestBuilder::new();
        let captured = callee.add_constant(capture(0, 0));
        let callee = build(callee, vec![captured]);
        let mut outer = TestBuilder::new();
        outer.add_input(reference_type(0));
        let callee = outer.import_region(callee.entry_region_ref());
        let output = outer.add_instruction(TestOperation::Call, vec![callee], Vec::new(), None).unwrap()[0];
        let outer = build(outer, vec![output]);
        let mut builder = TestBuilder::new();
        let payload = builder.add_input(TestType::Value(0));
        let local = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        let outer = builder.import_region(outer.entry_region_ref());
        let output =
            builder.add_instruction(TestOperation::CallWithCaptures(1), vec![outer], vec![local], None).unwrap()[0];
        let program = build(builder, vec![output]);
        let region = program.entry_region_ref();
        let root = ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 };

        // Both nested calls return the allocation created by their caller. Capturing it does not turn it into a
        // fresh allocation of either nested region, so the escape checks must allow both returns.
        let summary = ReferenceAnalysis::summarize_boundary(region, &[None], &[], 0).unwrap();
        assert_eq!(summary.outputs, vec![Some(root)]);
        assert_eq!(summary.accesses, BTreeMap::new());
        assert_eq!(region.reference_analysis(0).unwrap().output_roots(), &[Some(root)]);
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_rejects_use_after_consume() {
        let mut builder = TestBuilder::new();
        let payload = builder.add_input(TestType::Value(0));
        let local = builder.add_instruction(TestOperation::New, Vec::new(), vec![payload], None).unwrap()[0];
        builder.add_instruction(TestOperation::Consume, Vec::new(), vec![local], None).unwrap();
        let output = builder.add_variable(TestType::Value(0));
        // Construct an invalid instruction explicitly: the checked builder would already reject this access.
        builder.add_instruction_unchecked(Instruction::new(TestOperation::Read, vec![local], vec![output], Vec::new()));
        let program = build(builder, vec![output]);
        assert!(matches!(
            ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[None], &[], 0),
            Err(ReferenceAnalysisError::UseAfterConsume {
                operation: "test.read", instruction, root, consumer, consumer_operation: "test.consume",
            }) if instruction == instruction_id(0, 2)
                && root == allocation_root(0, 0, 0) && consumer == instruction_id(0, 1),
        ));
    }

    #[test]
    fn test_reference_analysis_summarize_boundary_preserves_capture_diagnostics() {
        let mut builder = TestBuilder::new();
        let captured = builder.add_input(reference_type(0));
        let output = builder.add_instruction(TestOperation::Consume, Vec::new(), vec![captured], None).unwrap()[0];
        let program = build(builder, vec![output]);
        let root = input_root(0, 0);
        assert!(matches!(
            ReferenceAnalysis::summarize_boundary(program.entry_region_ref(), &[Some(root)], &[Some(root)], 1),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "test.consume", instruction, root: actual,
                external_source: ReferenceSource::Capture { index: 0 },
            }) if instruction == instruction_id(0, 0) && actual == root,
        ));
    }

    #[test]
    fn test_region_ref_reference_analysis() {
        let program = fixture();
        let retained = program.entry_region_ref().reference_analysis(1).unwrap();
        assert_eq!(*retained, ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]).unwrap());

        // Repeated requests, including through the program-level accessor and through a clone that shares the region
        // arena, are served the retained artifact (under `debug_assertions` each hit also re-derives and compares the
        // analysis), while an independently built program derives its own.
        assert!(Arc::ptr_eq(&retained, &program.entry_region_ref().reference_analysis(1).unwrap()));
        assert!(Arc::ptr_eq(&retained, &program.reference_analysis(1).unwrap()));
        assert!(Arc::ptr_eq(&retained, &program.clone().reference_analysis(1).unwrap()));
        assert!(!Arc::ptr_eq(&retained, &fixture().reference_analysis(1).unwrap()));
    }

    #[test]
    fn test_region_ref_reference_analysis_separates_capture_scopes() {
        let program = fixture();
        let failure = program.entry_region_ref().reference_analysis(0).unwrap_err();
        assert!(matches!(failure, ReferenceAnalysisError::InvalidReferenceCapture { capture_count: 0, .. }));
        assert_eq!(program.entry_region_ref().reference_analysis(0).unwrap_err(), failure);
        assert_eq!(program.entry_region_ref().reference_analysis(1).unwrap().region(), program.entry_region_ref().id());
    }

    #[test]
    fn test_region_ref_reference_analysis_is_retained_for_a_value_family_without_captures() {
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let reference = builder.add_input(reference_type);
        let value =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![value],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let root = ReferenceRoot::RegionInput { region: RegionId::new(0), input_index: 0 };
        let retained = program.entry_region_ref().reference_analysis(0).unwrap();
        assert!(Arc::ptr_eq(&retained, &program.entry_region_ref().reference_analysis(0).unwrap()));
        assert_eq!(retained.roots().collect::<Vec<_>>(), vec![root]);
        assert_eq!(retained.access_modes_for(root).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
    }

    #[test]
    fn test_region_ref_reference_analysis_derives_a_fresh_entry_for_a_rebased_import() {
        // A closure-copying import keeps the source region's transform cache but renumbers the attached regions, so the
        // records of the retained analysis would name the wrong identifiers. The closure's region identifiers are part
        // of the cache key, which is what makes a renumbered copy derive its own analysis while a copy that keeps the
        // source identifiers is still served the retained one.
        let mut callee = TestBuilder::new();
        let reference = callee.add_input(reference_type(0));
        let read = callee.add_instruction(TestOperation::Read, Vec::new(), vec![reference], None).unwrap()[0];
        let callee = build(callee, vec![read]);
        let mut entry = TestBuilder::new();
        let callee = entry.import_region(callee.entry_region_ref());
        let reference = entry.add_input(reference_type(0));
        let read = entry.add_instruction(TestOperation::Call, vec![callee], vec![reference], None).unwrap()[0];
        let source = build(entry, vec![read]);
        let retained = source.entry_region_ref().reference_analysis(0).unwrap();

        let mut wrapper = TestBuilder::new();
        let same_identifiers = wrapper.import_region(source.entry_region_ref());
        let renumbered = wrapper.import_region(source.entry_region_ref());
        let reference = wrapper.add_input(reference_type(0));
        wrapper.add_instruction(TestOperation::Call, vec![same_identifiers], vec![reference], None).unwrap();
        wrapper.add_instruction(TestOperation::Call, vec![renumbered], vec![reference], None).unwrap();
        let wrapper = build(wrapper, Vec::new());
        assert_eq!(same_identifiers, source.entry_region_ref().id());
        assert_ne!(renumbered, source.entry_region_ref().id());

        let same = wrapper.region_ref(same_identifiers).unwrap().reference_analysis(0).unwrap();
        assert!(Arc::ptr_eq(&same, &retained));
        let derived = wrapper.region_ref(renumbered).unwrap().reference_analysis(0).unwrap();
        assert!(!Arc::ptr_eq(&derived, &retained));
        assert_eq!(derived.region(), renumbered);
        assert_eq!(
            *derived,
            ReferenceAnalysis::new(wrapper.region_ref(renumbered).unwrap(), Some(0), false, &[]).unwrap()
        );
        assert_ne!(derived.roots().collect::<Vec<_>>(), retained.roots().collect::<Vec<_>>());

        // The source program keeps its own retained artifact, because only the copies were imported.
        assert!(Arc::ptr_eq(&source.entry_region_ref().reference_analysis(0).unwrap(), &retained));
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration() {
        let mut builder = TestBuilder::new();
        let captured = builder.add_constant(capture(4, 0));
        let repeated = builder.add_constant(capture(4, 0));
        let view = builder.add_instruction(TestOperation::Identity, Vec::new(), vec![captured], None).unwrap()[0];
        let program = build(builder, vec![view]);
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(None, true, &[]).unwrap();
        let root = ReferenceRoot::Constant { value: ValueId::new(region.id(), captured) };
        assert_eq!(analysis.root_of(ValueId::new(region.id(), repeated)), Some(root));
        assert_eq!(analysis.output_roots(), &[Some(root)]);
        assert!(Arc::ptr_eq(&analysis, &region.reference_analysis_with_configuration(None, true, &[]).unwrap()));
        assert!(matches!(
            region.reference_analysis(0),
            Err(ReferenceAnalysisError::InvalidReferenceCapture { capture_index: 4, capture_count: 0, .. })
        ));
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_keeps_explicit_capture_scopes_strict() {
        let mut child_builder = TestBuilder::new();
        child_builder.add_input(TestType::Value(0));
        let captured = child_builder.add_constant(capture(0, 0));
        let read = child_builder.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap()[0];
        let child = build(child_builder, vec![read]);
        let mut builder = TestBuilder::new();
        builder.add_constant(capture(0, 0));
        let payload = builder.add_input(TestType::Value(0));
        let child = builder.import_region(child.entry_region_ref());
        let output = builder
            .add_instruction(TestOperation::CallWithCaptures(1), vec![child], vec![payload], None)
            .unwrap()[0];
        let program = build(builder, vec![output]);
        assert_eq!(
            program.entry_region_ref().reference_analysis_with_configuration(None, true, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceCapture {
                region: child,
                atom: AtomId::new(1),
                capture_index: 0,
                capture_count: 1
            })
        );
        let child_region = program.region_ref(child).unwrap();
        assert_eq!(
            child_region.reference_analysis_with_configuration(Some(1), true, &[]),
            Err(ReferenceAnalysisError::InvalidReferenceCapture {
                region: child,
                atom: AtomId::new(1),
                capture_index: 0,
                capture_count: 1
            })
        );
        let analysis = child_region.reference_analysis_with_configuration(None, true, &[]).unwrap();
        assert_eq!(
            analysis.root_of(ValueId::new(child, AtomId::new(1))),
            Some(ReferenceRoot::Constant { value: ValueId::new(child, AtomId::new(1)) })
        );
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_distinguishes_open_and_empty_capture_scopes() {
        let mut child = TestBuilder::new();
        let captured = child.add_constant(capture(0, 0));
        let output = child.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap()[0];
        let child = build(child, vec![output]);
        let mut builder = TestBuilder::new();
        let child = builder.import_region(child.entry_region_ref());
        builder.add_instruction(TestOperation::Call, vec![child], Vec::new(), None).unwrap();
        builder.add_instruction(TestOperation::CallWithCaptures(0), vec![child], Vec::new(), None).unwrap();
        let program = build(builder, Vec::new());

        // An inherited open scope accepts unresolved captures; an explicitly empty capture boundary forbids them.
        // Reusing the first attachment's analysis for the second would erase that distinction.
        assert_eq!(
            program.entry_region_ref().reference_analysis_with_configuration(None, true, &[]),
            Err(ReferenceAnalysisError::InvalidCaptureScope {
                region: child,
                message: "shared region is reached under two different capture scopes".to_string(),
            }),
        );
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_has_separate_cache_entries() {
        let mut builder = TestBuilder::new();
        let input = builder.add_input(reference_type(0));
        let program = build(builder, vec![input]);
        let region = program.entry_region_ref();
        let strict = region.reference_analysis(0).unwrap();
        let constants = region.reference_analysis_with_configuration(Some(0), true, &[]).unwrap();
        let inherited = region.reference_analysis_with_configuration(None, false, &[]).unwrap();
        let open = region.reference_analysis_with_configuration(None, true, &[]).unwrap();

        // Each setting participates independently, even when all configurations derive the same facts.
        assert_eq!(strict, constants);
        assert_eq!(strict, inherited);
        assert_eq!(strict, open);
        assert!(!Arc::ptr_eq(&strict, &constants));
        assert!(!Arc::ptr_eq(&strict, &inherited));
        assert!(!Arc::ptr_eq(&constants, &open));
        assert!(!Arc::ptr_eq(&inherited, &open));
        assert!(Arc::ptr_eq(&strict, &region.reference_analysis_with_configuration(Some(0), false, &[]).unwrap()));
        assert!(Arc::ptr_eq(&constants, &region.reference_analysis_with_configuration(Some(0), true, &[]).unwrap()));
        assert!(Arc::ptr_eq(&inherited, &region.reference_analysis_with_configuration(None, false, &[]).unwrap()));
        assert!(Arc::ptr_eq(&open, &region.reference_analysis_with_configuration(None, true, &[]).unwrap()));
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_unifies_concrete_allocations() {
        // Unlike the array IR, this third-party constant family admits concrete reference handles. The canonical
        // analysis must therefore unify its runtime allocations independently of inherited capture indices.
        /// Concrete reference constant family used to test runtime allocation canonicalization.
        #[derive(Clone, Debug, PartialEq, Parameter)]
        struct ReferenceConstant(ArrayIrValue<Array>);

        impl Display for ReferenceConstant {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "{}", self.0)
            }
        }

        impl Typed for ReferenceConstant {
            type Type = ArrayIrType;

            fn r#type(&self) -> Cow<'_, ArrayIrType> {
                self.0.r#type()
            }
        }

        impl Value for ReferenceConstant {
            type Dispatch = ValueDirectDispatch;
            type Domain = EagerContext<Self>;

            fn domain(&self) -> Self::Domain {
                EagerContext::new()
            }

            fn reference_id(&self) -> Option<ReferenceId> {
                self.0.reference_id()
            }
        }

        let reference = ArrayReference::new(Array::scalar(2.0_f32).unwrap());
        let mut builder = ProgramBuilder::<ReferenceConstant, TestArrayIrOperation>::new();
        let first = builder.add_constant(ReferenceConstant(ArrayIrValue::Reference(reference.clone())));
        let second = builder.add_constant(ReferenceConstant(ArrayIrValue::Reference(reference)));
        let program = builder
            .build::<Vec<ReferenceConstant>, Vec<ReferenceConstant>>(
                vec![first, second],
                Vec::new(),
                vec![Placeholder; 2],
            )
            .unwrap();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(None, true, &[]).unwrap();
        let root = ReferenceRoot::Constant { value: ValueId::new(region.id(), first) };
        assert_eq!(analysis.output_roots(), &[Some(root), Some(root)]);
        assert_eq!(analysis.roots().collect::<Vec<_>>(), vec![root]);
        assert_eq!(
            region.reference_analysis_with_configuration(Some(0), true, &[]).unwrap().output_roots(),
            &[Some(root), Some(root)],
        );
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_transfers_input_ownership() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type(0));
        let output = builder.add_instruction(TestOperation::Consume, Vec::new(), vec![reference], None).unwrap()[0];
        let program = build(builder, vec![output]);
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(Some(0), false, &[0]).unwrap();
        assert_eq!(analysis.root_of(ValueId::new(region.id(), reference)), Some(input_root(0, 0)));
        assert_eq!(analysis.external_source(input_root(0, 0)), Some(ReferenceSource::Input { index: 0 }));
        assert_eq!(analysis.access_modes_for(input_root(0, 0)).collect::<Vec<_>>(), vec![ReferenceAccessMode::Consume]);
        assert_eq!(analysis.output_roots(), &[None]);
        assert!(Arc::ptr_eq(&analysis, &region.reference_analysis_with_configuration(Some(0), false, &[0]).unwrap()));

        // An ownership-aware cache entry must not satisfy a borrowed-input or capture-boundary request.
        assert!(matches!(
            region.reference_analysis(0),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "test.consume",
                instruction,
                root,
                external_source: ReferenceSource::Input { index: 0 },
            }) if instruction == instruction_id(0, 0) && root == input_root(0, 0)
        ));
        assert!(matches!(
            region.reference_analysis_with_configuration(Some(1), false, &[0]),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "test.consume",
                instruction,
                root,
                external_source: ReferenceSource::Capture { index: 0 },
            }) if instruction == instruction_id(0, 0) && root == input_root(0, 0)
        ));

        // Ownership belongs to the analyzed entry region; passing its input to a child does not transfer it again.
        let mut builder = TestBuilder::new();
        let callee = builder.import_region(region);
        let reference = builder.add_input(reference_type(0));
        let output = builder.add_instruction(TestOperation::Call, vec![callee], vec![reference], None).unwrap()[0];
        let program = build(builder, vec![output]);
        assert!(matches!(
            program.entry_region_ref().reference_analysis_with_configuration(Some(0), false, &[0]),
            Err(ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                operation: "test.consume", instruction, region, root,
            }) if instruction == instruction_id(0, 0) && region == RegionId::new(0) && root == input_root(0, 0)
        ));
    }

    #[test]
    fn test_region_ref_reference_analysis_with_configuration_combines_constants_and_input_ownership() {
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type(0));
        let captured = builder.add_constant(capture(4, 0));
        let read = builder.add_instruction(TestOperation::Read, Vec::new(), vec![captured], None).unwrap()[0];
        let consumed = builder.add_instruction(TestOperation::Consume, Vec::new(), vec![reference], None).unwrap()[0];
        let program = build(builder, vec![read, consumed]);
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(None, true, &[0]).unwrap();
        let captured_root = ReferenceRoot::Constant { value: ValueId::new(region.id(), captured) };
        let owned_root = input_root(0, 0);
        assert_eq!(analysis.root_of(ValueId::new(region.id(), captured)), Some(captured_root));
        assert_eq!(analysis.access_modes_for(captured_root).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert_eq!(analysis.access_modes_for(owned_root).collect::<Vec<_>>(), vec![ReferenceAccessMode::Consume]);
        assert_eq!(analysis.output_roots(), &[None, None]);
    }

    #[test]
    fn test_program_reference_analysis() {
        let program = fixture();
        let analysis = program.reference_analysis(1).unwrap();
        let direct = ReferenceAnalysis::new(program.entry_region_ref(), Some(1), false, &[]).unwrap();
        assert_eq!(*analysis, direct);
        assert_eq!(analysis.external_source(input_root(1, 0)), Some(ReferenceSource::Capture { index: 0 }));
        assert!(matches!(
            program.reference_analysis(4),
            Err(ReferenceAnalysisError::InvalidCaptureScope { region, message })
                if region == RegionId::new(1)
                    && message == "the capture prefix of 4 inputs exceeds the region's 3 inputs",
        ));
    }

    #[test]
    fn test_reference_view_analysis_new() {
        let (program, _, binding, transforms) = dynamic_read_program();
        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();
        assert_eq!(
            analysis.path(InstructionId::new(region.id(), 0), 0),
            Some(&ReferenceTransformPath::from_transforms(&transforms, &[ValueId::new(region.id(), binding)]).unwrap()),
        );
    }

    #[test]
    fn test_reference_view_analysis_new_rejects_malformed_layouts() {
        // The builder accepts any operation family, so the analysis reports each malformed layout at its failing input.
        for (operation, message) in [
            (
                DescribedAccess {
                    access: Some((1, ReferenceAccessMode::Read)),
                    base_input_count: 2,
                    descriptors: Vec::new(),
                },
                "operation `described_access` does not describe reference access at input 1",
            ),
            (
                DescribedAccess {
                    access: Some((0, ReferenceAccessMode::Read)),
                    base_input_count: 2,
                    descriptors: vec![Some((Vec::new(), 2..2)), Some((Vec::new(), 2..2))],
                },
                "operation `described_access` describes reference transforms at non-access input 1",
            ),
        ] {
            let mut builder = ProgramBuilder::<TestArrayValue, DescribedAccess>::new();
            let first = builder.add_input(array_reference_type(2));
            let second = builder.add_input(array_reference_type(2));
            builder.add_instruction(operation, Vec::new(), vec![first, second], None).unwrap();
            let program = builder
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
                .unwrap();
            let region = program.entry_region_ref();
            assert_eq!(
                ReferenceViewAnalysis::new(region, 0),
                Err(ReferenceViewAnalysisError::InvalidAccess {
                    instruction: InstructionId::new(region.id(), 0),
                    input_index: 1,
                    message: message.to_string(),
                }),
            );
        }
    }

    #[test]
    fn test_reference_view_analysis_new_rejects_invalid_binding_type() {
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let root = builder.add_input(array_reference_type(4));
        let binding = builder.add_input(ArrayType::scalar(DataType::F32).into());
        builder.add_instruction_unchecked(Instruction::new(
            ReferenceReadOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new()
                .with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Dynamic,
                }])
                .into(),
            vec![root, binding],
            Vec::new(),
            Vec::new(),
        ));
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        assert!(matches!(
            ReferenceViewAnalysis::new(program.entry_region_ref(), 0),
            Err(ReferenceViewAnalysisError::InvalidAccess { message, .. })
                if message == "reference transform requires a scalar integer index but received `f32[]`",
        ));
    }

    #[test]
    fn test_reference_view_analysis_new_propagates_analysis_errors() {
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let root = builder.add_input(array_reference_type(4));
        let output = builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![root], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            ReferenceViewAnalysis::new(program.entry_region_ref(), 0),
            Err(ReferenceViewAnalysisError::Analysis(ReferenceAnalysisError::ExternalReferenceConsumption { .. }))
        ));
    }

    #[test]
    fn test_reference_view_analysis_analysis() {
        let (program, root, _, _) = dynamic_read_program();
        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();

        // The view analysis shares the structural analysis retained under the same capture count.
        assert_eq!(analysis.analysis(), &*region.reference_analysis(0).unwrap());
        assert_eq!(
            analysis.analysis().root_of(ValueId::new(region.id(), root)),
            Some(ReferenceRoot::RegionInput { region: region.id(), input_index: 0 }),
        );
    }

    #[test]
    fn test_reference_view_analysis_paths() {
        let (program, _, binding, transforms) = dynamic_read_program();
        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();
        let path = ReferenceTransformPath::from_transforms(&transforms, &[ValueId::new(region.id(), binding)]).unwrap();
        assert_eq!(analysis.paths().collect::<Vec<_>>(), vec![((InstructionId::new(region.id(), 0), 0), &path)]);
    }

    #[test]
    fn test_reference_view_analysis_path() {
        let (program, _, binding, transforms) = dynamic_read_program();
        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();
        let instruction = InstructionId::new(region.id(), 0);
        let path = ReferenceTransformPath::from_transforms(&transforms, &[ValueId::new(region.id(), binding)]).unwrap();
        assert_eq!(analysis.path(instruction, 0), Some(&path));

        // Binding inputs and instructions outside the region have no path.
        assert_eq!(analysis.path(instruction, 1), None);
        assert_eq!(analysis.path(InstructionId::new(region.id(), 1), 0), None);
    }

    #[test]
    fn test_reference_view_analysis_path_binds_attached_region_inputs() {
        // Each branch reads `root[index]` through a different explicit branch input, so the bindings of accesses inside
        // attached regions must name the branch-local index values rather than the values supplied by the entry region.
        let transforms = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let make_branch = |index_input: usize| {
            let mut branch = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let root = branch.add_input(array_reference_type(4));
            let indices = [
                branch.add_input(ArrayType::scalar(DataType::I32).into()),
                branch.add_input(ArrayType::scalar(DataType::I32).into()),
            ];
            let output = branch
                .add_instruction(
                    ReferenceReadOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new()
                        .with_transforms(transforms.clone()),
                    Vec::new(),
                    vec![root, indices[index_input]],
                    None,
                )
                .unwrap()[0];
            let branch = branch
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(
                    vec![output],
                    vec![Placeholder; 3],
                    vec![Placeholder],
                )
                .unwrap();
            (branch, indices[index_input])
        };
        let (true_branch, true_index) = make_branch(0);
        let (false_branch, false_index) = make_branch(1);
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let true_branch = builder.import_region(true_branch.entry_region_ref());
        let false_branch = builder.import_region(false_branch.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let root = builder.add_input(array_reference_type(4));
        let first_index = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let second_index = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let output = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![true_branch, false_branch],
                vec![predicate, root, first_index, second_index],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 4], vec![Placeholder])
            .unwrap();

        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();
        assert_eq!(
            analysis.path(InstructionId::new(true_branch, 0), 0),
            Some(
                &ReferenceTransformPath::from_transforms(&transforms, &[ValueId::new(true_branch, true_index)])
                    .unwrap()
            ),
        );
        assert_eq!(
            analysis.path(InstructionId::new(false_branch, 0), 0),
            Some(
                &ReferenceTransformPath::from_transforms(&transforms, &[ValueId::new(false_branch, false_index)])
                    .unwrap()
            ),
        );

        // The condition itself accesses no reference, so it has no path.
        assert_eq!(analysis.path(InstructionId::new(region.id(), 0), 1), None);
    }

    #[test]
    fn test_reference_view_analysis_overlap() {
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let first = builder.add_input(array_reference_type(2));
        let second = builder.add_input(array_reference_type(2));
        let mut outputs = Vec::new();
        for (root, transforms) in [
            (first, vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }]),
            (first, vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }]),
            (second, vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) }]),
            (first, Vec::new()),
        ] {
            outputs.push(
                builder
                    .add_instruction(
                        ReferenceReadOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new()
                            .with_transforms(transforms),
                        Vec::new(),
                        vec![root],
                        None,
                    )
                    .unwrap()[0],
            );
        }
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(outputs, vec![Placeholder; 2], vec![Placeholder; 4])
            .unwrap();
        let region = program.entry_region_ref();
        let analysis = ReferenceViewAnalysis::new(region, 0).unwrap();
        let access = |index| (InstructionId::new(region.id(), index), 0);
        assert_eq!(analysis.overlap(region, access(0), access(0)), Some(ReferenceViewOverlap::Same));
        assert_eq!(analysis.overlap(region, access(0), access(1)), Some(ReferenceViewOverlap::Disjoint));
        assert_eq!(analysis.overlap(region, access(0), access(2)), Some(ReferenceViewOverlap::Disjoint));
        assert_eq!(analysis.overlap(region, access(0), access(3)), Some(ReferenceViewOverlap::MayOverlap));
        assert_eq!(analysis.overlap(region, access(0), access(4)), None);
    }

    #[test]
    fn test_region_ref_reference_view_analysis() {
        let (program, _, _, _) = dynamic_read_program();
        let region = program.entry_region_ref();
        let retained = region.reference_view_analysis(0).unwrap();
        assert_eq!(*retained, ReferenceViewAnalysis::new(region, 0).unwrap());

        // Repeated requests under the same capture count reuse the retained analysis.
        assert!(Arc::ptr_eq(&retained, &region.reference_view_analysis(0).unwrap()));
    }

    #[test]
    fn test_local_reference_lifecycles_roots() {
        // The external reference input is never tracked, and the pure product belongs to no lifecycle.
        let program = local_reference_lifecycles_fixture();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        let local = ReferenceRoot::Allocation { instruction: InstructionId::new(region.id(), 0), output_index: 0 };
        assert_eq!(
            (0..region.instructions().len()).map(|index| lifecycles.roots(index).to_vec()).collect::<Vec<_>>(),
            vec![vec![local], vec![local], vec![local], vec![local], Vec::new(), vec![local], Vec::new(), vec![local],],
        );
    }

    #[test]
    fn test_local_reference_lifecycles_is_recomputable() {
        // Every instruction of the lifecycle has only ordered local state effects and the product is pure,
        // so all of them are recomputable, while the read of the external reference is not.
        let program = local_reference_lifecycles_fixture();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        assert_eq!(
            (0..region.instructions().len()).map(|index| lifecycles.is_recomputable(index)).collect::<Vec<_>>(),
            vec![true, true, true, true, false, true, true, true],
        );

        // An instruction that also touches an untracked root is not recomputable. A `condition` that writes a read of
        // the external reference `r` into the local reference `a` touches both roots.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type: ArrayIrType = ReferenceType::new(scalar_type.clone()).into();
        let branch = || {
            let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let local = builder.add_input(reference_type.clone());
            let external = builder.add_input(reference_type.clone());
            let value =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![external], None).unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![local, value], None)
                .unwrap();
            builder
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
                .unwrap()
        };
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let true_branch = builder.import_region(branch().entry_region_ref());
        let false_branch = builder.import_region(branch().entry_region_ref());
        let input = builder.add_input(scalar_type.into());
        let external = builder.add_input(reference_type);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let local = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder
            .add_instruction(
                ConditionOperation::new(),
                vec![true_branch, false_branch],
                vec![predicate, local, external],
                None,
            )
            .unwrap();
        let output =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![local], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        assert_eq!(
            (0..region.instructions().len()).map(|index| lifecycles.is_recomputable(index)).collect::<Vec<_>>(),
            vec![true, false, true],
        );
        assert_eq!(lifecycles.replayable_instructions(), vec![true, false, false]);
    }

    #[test]
    fn test_local_reference_lifecycles_is_recomputable_confined_state() {
        let body = |update| {
            let mut builder = TestBuilder::new();
            let input = builder.add_input(TestType::Value(0));
            let local = builder.add_instruction(TestOperation::New, vec![], vec![input], None).unwrap()[0];
            builder.add_instruction(update, vec![], vec![local, input], None).unwrap();
            build(builder, vec![])
        };
        let ordered = body(TestOperation::Accumulate);
        let atomic = body(TestOperation::AtomicAccumulate);

        // A dormant rule can access references even though it contributes nothing to the execution summary.
        let mut builder = TestBuilder::new();
        let input = builder.add_input(TestType::Value(0));
        let callee = builder.import_region(ordered.entry_region_ref());
        builder
            .add_instruction(TestOperation::CallWithRule, vec![callee, callee], vec![input], None)
            .unwrap();
        let with_rule = build(builder, vec![]);

        // Only the first operation both opts into whole-call replay and performs deterministic local updates.
        let mut builder = TestBuilder::new();
        let input = builder.add_input(TestType::Value(0));
        let call = TestOperation::LocalCall { read_only: false };
        for (operation, body) in
            [(call.clone(), &ordered), (TestOperation::Call, &ordered), (call.clone(), &atomic), (call, &with_rule)]
        {
            let body = builder.import_region(body.entry_region_ref());
            builder.add_instruction(operation, vec![body], vec![input], None).unwrap();
        }
        let program = build(builder, vec![]);
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        assert_eq!(lifecycles.replayable_instructions(), vec![true, false, false, false]);

        // Reading a tracked root in an enclosing call cannot make an unsafe nested call replayable.
        let mut builder = TestBuilder::new();
        let input = builder.add_input(TestType::Value(0));
        let local = builder.add_instruction(TestOperation::New, vec![], vec![input], None).unwrap()[0];
        for body in [ordered, atomic, with_rule] {
            let mut outer = TestBuilder::new();
            let root = outer.add_input(reference_type(0));
            let value = outer.add_instruction(TestOperation::Read, vec![], vec![root], None).unwrap()[0];
            let body = outer.import_region(body.entry_region_ref());
            outer
                .add_instruction(TestOperation::LocalCall { read_only: false }, vec![body], vec![value], None)
                .unwrap();
            let outer = build(outer, vec![value]);
            let outer = builder.import_region(outer.entry_region_ref());
            builder.add_instruction(TestOperation::Call, vec![outer], vec![local], None).unwrap();
        }
        let program = build(builder, vec![]);
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        assert_eq!(lifecycles.replayable_instructions(), vec![true, true, false, false]);
    }

    #[test]
    fn test_local_reference_lifecycles_replayable_instructions_large_lifecycle() {
        // Demand every intervening read to verify replay eligibility, sparse predecessor edges, and the complete
        // transitive slice of a long lifecycle.
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let mut outputs = Vec::new();
        for _ in 0..2000 {
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, input], None)
                .unwrap();
            outputs.push(
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0],
            );
        }
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(outputs, vec![Placeholder], vec![Placeholder; 2000])
            .unwrap();
        let region = program.entry_region_ref();
        let lifecycles = region.reference_analysis(0).unwrap().local_lifecycles(region, |_| true).unwrap();
        assert_eq!(lifecycles.replayable_instructions(), vec![true; 4001]);
        assert_eq!((0..4001).map(|index| lifecycles.state_predecessors(index).count()).sum::<usize>(), 4000);
        let needed = lifecycles.slice(
            region,
            &region.region().instruction_by_output(),
            region.output_ids().iter().copied(),
            |_| false,
        );
        assert_eq!(needed, (0..4001).collect());
    }

    #[test]
    fn test_local_reference_lifecycles_state_predecessors() {
        // Each access directly depends on only the latest earlier mutation of its root, never a read or itself.
        let program = local_reference_lifecycles_fixture();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        assert_eq!(lifecycles.state_predecessors(0).collect::<Vec<_>>(), Vec::<usize>::new());
        assert_eq!(lifecycles.state_predecessors(1).collect::<Vec<_>>(), vec![0]);
        assert_eq!(lifecycles.state_predecessors(3).collect::<Vec<_>>(), vec![2]);
        assert_eq!(lifecycles.state_predecessors(7).collect::<Vec<_>>(), vec![5]);
        assert_eq!(lifecycles.state_predecessors(6).collect::<Vec<_>>(), Vec::<usize>::new());
    }

    #[test]
    fn test_local_reference_lifecycles_slice() {
        // The product needs the second read and, through its state predecessors, the allocation and the first update,
        // but not the later update. The frozen value needs the whole lifecycle, including the external read feeding the
        // second update, unless that read's value is a boundary.
        let program = local_reference_lifecycles_fixture();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| true).unwrap();
        let instruction_by_output = region.region().instruction_by_output();
        let [product, frozen, _] = region.output_ids() else {
            panic!("the fixture has three outputs");
        };
        assert_eq!(
            lifecycles.slice(region, &instruction_by_output, [*product], |_| false),
            BTreeSet::from([0, 2, 3, 6]),
        );
        assert_eq!(
            lifecycles.slice(region, &instruction_by_output, [*frozen], |_| false),
            BTreeSet::from([0, 2, 4, 5, 7]),
        );
        let external_value = region.instructions()[4].outputs()[0];
        assert_eq!(
            lifecycles.slice(region, &instruction_by_output, [*frozen], |atom| atom == external_value),
            BTreeSet::from([0, 2, 5, 7]),
        );
    }

    #[test]
    fn test_reference_analysis_local_lifecycles() {
        // Selecting no root tracks no lifecycle, so only the pure product is recomputable.
        let program = local_reference_lifecycles_fixture();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let lifecycles = analysis.local_lifecycles(region, |_| false).unwrap();
        assert!((0..region.instructions().len()).all(|index| lifecycles.roots(index).is_empty()));
        assert_eq!(
            (0..region.instructions().len()).map(|index| lifecycles.is_recomputable(index)).collect::<Vec<_>>(),
            vec![false, false, false, false, false, false, true, false],
        );

        // The analysis of one region cannot derive the lifecycles of another region, such as the entry region of a
        // program whose entry region attaches two branch regions.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let branch = {
            let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
            let input = builder.add_input(scalar_type.clone());
            builder
                .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let true_branch = builder.import_region(branch.entry_region_ref());
        let false_branch = builder.import_region(branch.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(scalar_type);
        let output = builder
            .add_instruction(ConditionOperation::new(), vec![true_branch, false_branch], vec![predicate, input], None)
            .unwrap()[0];
        let other = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            analysis.local_lifecycles(other.entry_region_ref(), |_| true),
            Err(ProgramError::MalformedProgram(message))
                if message == "cannot derive local reference lifecycles of region ^2 from the reference analysis of \
                    region ^0",
        ));
    }

    #[test]
    fn test_program_without_unobserved_local_references() {
        // The program allocates five local references: `a` (`%1`) is only read by a dead read, `b` (`%3`) is observed
        // through the output, `d` (`%8`) is initialized from a read of `c` (`%6`) and never observed, and `e` (`%9`)
        // is unobserved but not a candidate. Removing `d` leaves `c` unobserved, so both are removed together with `a`,
        // while `b` and `e` are retained, and dead-code elimination renumbers the remaining atoms.
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = builder.add_input(scalar_type);
        let reference_new = |builder: &mut ProgramBuilder<TestArrayValue, TestArrayIrOperation>, value: AtomId| {
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![value], None).unwrap()[0]
        };
        let a = reference_new(&mut builder, input);
        builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![a], None).unwrap();
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![a, input], None)
            .unwrap();
        let b = reference_new(&mut builder, input);
        let frozen = builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![b], None).unwrap()[0];
        let output = builder
            .add_instruction(
                TestArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new())),
                Vec::new(),
                vec![frozen, input],
                None,
            )
            .unwrap()[0];
        let c = reference_new(&mut builder, input);
        let c_value = builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![c], None).unwrap()[0];
        let d = reference_new(&mut builder, c_value);
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![d, input], None)
            .unwrap();
        let e = reference_new(&mut builder, input);
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![e, input], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:ref<f32[]> = reference_new %0
                    %2:f32[] = reference_read %1
                    () = reference_add_update %1 %0
                    %3:ref<f32[]> = reference_new %0
                    %4:f32[] = reference_freeze %3
                    %5:f32[] = mul %4 %0
                    %6:ref<f32[]> = reference_new %0
                    %7:f32[] = reference_read %6
                    %8:ref<f32[]> = reference_new %7
                    () = reference_add_update %8 %0
                    %9:ref<f32[]> = reference_new %0
                    () = reference_add_update %9 %0
                in (%5)
            "}
            .trim_end(),
        );

        let simplified = program.clone().without_unobserved_local_references(&HashSet::from([a, b, c, d])).unwrap();
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:ref<f32[]> = reference_new %0
                    %2:f32[] = reference_freeze %1
                    %3:f32[] = mul %2 %0
                    %4:ref<f32[]> = reference_new %0
                    () = reference_add_update %4 %0
                in (%3)
            "}
            .trim_end(),
        );
        let input_value = TestArrayValue::Array(Array::scalar(3.0f32).unwrap());
        assert_eq!(simplified.interpret(vec![input_value.clone()]), program.interpret(vec![input_value]));

        // Without candidates, the program is returned unchanged.
        let unchanged = program.clone().without_unobserved_local_references(&HashSet::new()).unwrap();
        assert_eq!(unchanged.to_string(), program.to_string());
    }

    #[test]
    fn test_program_without_unobserved_nested_references() {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let predicate_type: ArrayIrType = ArrayType::scalar(DataType::Boolean).into();

        // A branch that allocates and reads its own reference makes the condition observable when unused, but nothing
        // outside the condition can see that reference.
        let mut private = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = private.add_input(scalar_type.clone().into());
        let reference =
            private.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let value =
            private.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let private = private
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let predicate = builder.add_input(predicate_type.clone());
        let input = builder.add_input(scalar_type.clone().into());
        let doubled = builder
            .add_instruction(
                TestArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                Vec::new(),
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let private = builder.import_program(private);
        builder
            .add_instruction(ConditionOperation::new(), vec![private, private], vec![predicate, doubled], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![input], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(program.clone().into_simplified().unwrap().to_string(), program.to_string());
        assert_eq!(
            program.without_unobserved_nested_references().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[] .
                in (%1)"},
        );

        // A branch that writes a reference of its caller is retained, and so is a used condition.
        let mut shared = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let reference = shared.add_input(ReferenceType::new(scalar_type.clone()).into());
        let input = shared.add_input(scalar_type.clone().into());
        shared
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, input], None)
            .unwrap();
        let shared = shared
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();

        let mut private = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = private.add_input(scalar_type.clone().into());
        let reference =
            private.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let value =
            private.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let private = private
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let predicate = builder.add_input(predicate_type);
        let reference = builder.add_input(ReferenceType::new(scalar_type.clone()).into());
        let input = builder.add_input(scalar_type.into());
        let shared = builder.import_program(shared);
        builder
            .add_instruction(ConditionOperation::new(), vec![shared, shared], vec![predicate, reference, input], None)
            .unwrap();
        let private = builder.import_program(private);
        let output = builder
            .add_instruction(ConditionOperation::new(), vec![private, private], vec![predicate, input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        assert_eq!(program.clone().without_unobserved_nested_references().unwrap().to_string(), program.to_string());
    }

    #[test]
    fn test_program_without_unobserved_local_references_compacts_nested_regions() {
        // The removed lifecycle's condition has a nested condition with a private leaf and a shared leaf. A retained
        // condition also uses the shared leaf, so cleanup must remove only the private closure and renumber the shared
        // leaf from ^1 to ^0 in both retained attachments.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let predicate_type: ArrayIrType = ArrayType::scalar(DataType::Boolean).into();
        let mut private = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = private.add_input(scalar_type.clone().into());
        let doubled = private
            .add_instruction(
                TestArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                Vec::new(),
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let private = private
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut shared = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let input = shared.add_input(scalar_type.clone().into());
        let squared = shared
            .add_instruction(
                TestArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new())),
                Vec::new(),
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let shared = shared
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![squared], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut branch = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let predicate = branch.add_input(predicate_type.clone());
        let reference = branch.add_input(ReferenceType::new(scalar_type.clone()).into());
        let input = branch.add_input(scalar_type.clone().into());
        let private = branch.import_program(private);
        let shared = branch.import_program(shared);
        let value = branch
            .add_instruction(ConditionOperation::new(), vec![private, shared], vec![predicate, input], None)
            .unwrap()[0];
        branch
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, value], None)
            .unwrap();
        let branch = branch
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(Vec::new(), vec![Placeholder; 3], Vec::new())
            .unwrap();

        let mut builder = ProgramBuilder::<TestArrayValue, TestArrayIrOperation>::new();
        let predicate = builder.add_input(predicate_type);
        let input = builder.add_input(scalar_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let branch = builder.import_program(branch);
        let shared = builder.region_ref(branch).unwrap().instructions()[0].regions()[1];
        assert_eq!(shared, RegionId::new(1));
        builder
            .add_instruction(
                ConditionOperation::new(),
                vec![branch, branch],
                vec![predicate, predicate, reference, input],
                None,
            )
            .unwrap();
        let output = builder
            .add_instruction(ConditionOperation::new(), vec![shared, shared], vec![predicate, input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestArrayValue>, Vec<TestArrayValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let simplified = program.clone().without_unobserved_local_references(&HashSet::from([reference])).unwrap();
        assert_eq!(simplified.regions().len(), 2);
        assert_eq!(simplified.entry(), RegionId::new(1));
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[] .
                let %2:f32[] = condition %0 %1 [
                    true=^0={
                        lambda %0:f32[] .
                        let %1:f32[] = mul %0 %0
                        in (%1)
                    },
                    false=^0,
                ]
                in (%2)"},
        );
        let input = TestArrayValue::Array(Array::scalar(3f32).unwrap());
        let expected = vec![TestArrayValue::Array(Array::scalar(9f32).unwrap())];
        let true_inputs = vec![TestArrayValue::Array(Array::scalar(true).unwrap()), input.clone()];
        let false_inputs = vec![TestArrayValue::Array(Array::scalar(false).unwrap()), input];
        assert_eq!(program.interpret(true_inputs.clone()), Ok(expected.clone()));
        assert_eq!(program.interpret(false_inputs.clone()), Ok(expected.clone()));
        assert_eq!(simplified.interpret(true_inputs), Ok(expected.clone()));
        assert_eq!(simplified.interpret(false_inputs), Ok(expected));
    }
}
