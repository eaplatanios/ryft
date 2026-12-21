//! Contains machinery related to _reference discharge_, which rewrites a [`Program`] so that the mutable state behind
//! its references becomes explicit immutable data flow.
//!
//! A program that uses references is not purely functional data flow. A read depends on the latest write to the same
//! allocation, but that dependency travels through a reference handle rather than through an instruction input that
//! carries the current value. Many transforms and backends need the dependency to be explicit. Discharge makes it
//! explicit by replaying the program while replacing each selected allocation with an immutable value that is threaded
//! from one access to the next.
//!
//! # Example
//!
//! Consider this schematic program with one local reference:
//!
//! ```text
//! %reference = reference_new(%initial)
//! %before = reference_swap(%reference, %replacement)
//! %after = reference_read(%reference)
//! %final = reference_freeze(%reference)
//! return %before, %after, %final
//! ```
//!
//! Discharge removes the allocation and expresses the same dependencies as immutable values:
//!
//! ```text
//! %state0 = %initial
//! %before = %state0
//! %state1 = %replacement
//! %after = %state1
//! %final = %state1
//! return %before, %after, %final
//! ```
//!
//! The rewritten program may simplify trivial aliases such as `%state0`, but the meaning is the same: the swap returns
//! the previous state and produces a successor state, and every later access uses that successor. The reference was an
//! implementation detail of the source program, and no reference survives in the result.
//!
//! A reference that enters the program from outside, through a public input or a lifted capture, follows the same
//! rewrite, but its state crosses the program boundary. Its reference-typed input becomes a value input carrying the
//! entering state. If the program mutates it, its final state is appended after the public outputs as a hidden output,
//! and an [`ExternalReferenceBinding`] records which input owns that state and which hidden output must replace the
//! caller's reference afterwards. A read-only external reference has no hidden output. Discharge only rewrites the
//! program. It does not lock eager reference state or execute anything, and the stateful compilation surface applies
//! the bindings at runtime after compilation.
//!
//! # Entry Points
//!
//!   - [`Program::discharge_references`](crate::Program::discharge_references) removes every reference and returns
//!     a [`ReferenceDischargeResult`], whose program is proven reference-free.
//!   - [`Program::partially_discharge_references`](crate::Program::partially_discharge_references) discharges only the
//!     allocations selected through [`ReferenceDischargeTarget`]s and leaves the others as references. It returns a
//!     [`PartialReferenceDischargeResult`], which describes only the discharged references and can be converted into a
//!     full result once no reference remains. Partial discharge is how a pipeline normalizes its internal state while
//!     keeping the references that a kernel will later lower to target memory operations.
//!   - [`ClosedProgram::discharge_references`] first lifts the captures of a closed program into leading inputs and
//!     then discharges the result, so that captured references are treated as external references.
//!   - [`ReferenceDischargeResult::into_program_without_external_references`] yields a bare program when the caller
//!     has proven that no external reference bindings exist.
//!
//! # Participating Types and Operations
//!
//! Discharge is generic over the reference type family and over the operations of a program:
//!
//!    - A reference type family implements [`ReferenceDischargePolicy`], which names its referent type, the alias
//!      metadata that a reference handle carries, and how to read and replace the part of a complete value that a
//!      reference denotes. [`ReferenceDischargeableType`] names a default policy, while the program discharge APIs
//!      accept an explicit policy for operation families with custom reference transforms. The policy may additionally
//!      implement [`ReferenceAccumulationPolicy`] when it supports ordered additive updates.
//!    - Every operation implements [`ReferenceDischargeableOperation`], the rule that rewrites one application of that
//!      operation. Reference primitives rewrite their own accesses, region-carrying operations decide how state is
//!      added to their region boundaries, and everything else replays unchanged. Three shared rule bodies cover the
//!      common cases:
//!      [`discharge_reference_free_operation`](ReferenceDischargeContext::discharge_reference_free_operation) for
//!      operations that touch no reference,
//!      [`discharge_local_reference_operation`](ReferenceDischargeContext::discharge_local_reference_operation) for
//!      operations whose reference state stays within individual regions, and
//!      [`discharge_positional_region_operation`](ReferenceDischargeContext::discharge_positional_region_operation) for
//!      region-carrying operations that forward their inputs to their regions positionally, such as a condition or a
//!      call. Loop-shaped operations such as `while` and `scan` write their own rules on top of the same machinery.
//!
//! # How the Transform Works
//!
//!    - [`ReferenceDischargeContext`] owns the allocation environment for one discharge. Every allocation is either
//!      discharged, in which case the environment holds its current immutable state and whether it has been mutated, or
//!      preserved, in which case it holds the reference value that survives in the destination program. Rules read and
//!      update allocations through the context and emit the rewritten work through its parent [`Context`].
//!    - [`ReferenceDischargeValue`] is the value type that flows between rules. It is either a destination value
//!      or a [`ReferenceDischargeReference`], a handle that names an allocation together with the alias it denotes.
//!    - [`ReferenceDischargeDriver`] gives a rule access to the source instruction being rewritten and to its attached
//!      regions. A rule can replay a region directly through the live environment with
//!      [`inline_region`](ReferenceDischargeDriver::inline_region), or rebuild it in an isolated environment
//!      with [`rebuild_region`](ReferenceDischargeDriver::rebuild_region) and attach the resulting
//!      [`ReferenceDischargeRegionResult`] to the rewritten operation.
//!    - A region-carrying rule first computes a [`ReferenceDischargeRegionSummary`] through
//!      [`region_summary`](ReferenceDischargeContext::region_summary), which reports every allocation the region's
//!      closure can reach, how it accesses them, and which allocations its outputs denote. From that summary,
//!      [`boundary_widening`](ReferenceDischargeContext::boundary_widening) decides which allocations cross the
//!      boundary as state, which need added inputs, and which need added outputs for their final states. The rule
//!      describes the resulting boundary with a [`ReferenceDischargeRegionBoundary`], rebuilds the region, checks
//!      the result against the prediction, and merges the returned final states back into its own environment.
//!    - Accesses to preserved references never reach a rule. The replay path replays a region-free operation that
//!      only accesses preserved references verbatim, so rules only ever see discharged allocations.
//!
//! Allocations are identified in two different ways. A [`ReferenceDischargeTarget`] names a location in the source
//! program, an external input through [`ReferenceSource`] or an internal allocation site, and is what callers use to
//! select allocations before discharge begins. A [`ReferenceDischargeAllocationId`] is a temporary identity created
//! inside one running discharge. It exists only for that run, and an identity created while rebuilding a region in an
//! isolated environment cannot address the enclosing environment's allocations, which is what keeps a rebuilt region
//! from capturing state it was not given.
//!
//! Every reference-typed entry position is bound as its own allocation. Discharge rewrites a program and never sees
//! the live references that will be supplied when the program is invoked, so it cannot detect two positions that the
//! caller later binds to the same reference. Execution rejects that aliasing when it binds the live references, and
//! the transform entry points that accept live references check it before tracing.
//!
//! # Relation to Transforms
//!
//! Discharge is the lowering and normalization route. Backend lowering may require it, because a stateless backend
//! cannot represent a reference, and callers invoke it when they want the explicit state-passing form of a program;
//! the transforms themselves do not. Forward mode differentiation, linearization, reverse mode differentiation (with
//! per-input [`CotangentDestination`](crate::CotangentDestination)s), batching, partial evaluation (with global
//! ordered effect ordering), rematerialization, the composite operations, and Just-In-Time (JIT) compilation operate on
//! references directly, reading structural facts from the [`ReferenceAnalysis`] cached on the region and validating
//! runtime aliasing at their public boundaries with
//! [`validate_reference_boundary`](super::validate_reference_boundary). The discharged program is the oracle those
//! transforms are tested against: transforming it must agree with transforming the reference program directly.
//! Reference-typed carries and outputs of structured operations are supported when the operation states their identity,
//! partial discharge may preserve internal allocations, and a `while` operation whose condition mutates references is
//! rotated into "do-while form" (i.e., the condition runs once before the loop and again at the tail of the body)
//! unless the loop declares an iteration bound. Static array indices, unit-stride slices, and scalar dynamic indices
//! are carried directly by accesses and reconstructed during discharge. Gather transforms and uninitialized references
//! remain unsupported.
//!
//! # End-to-End Flow
//!
//!   1. The entry point validates the selected targets and binds each external reference in a new
//!      [`ReferenceDischargeContext`], either as discharged state or as a preserved reference.
//!   2. The context replays each instruction. A region-free access to preserved references is replayed unchanged,
//!      and every other application dispatches to its [`ReferenceDischargeableOperation`] rule.
//!   3. A rule reads or updates the environment. A region-carrying rule summarizes its regions, widens their
//!      boundaries, rebuilds them in isolation, and merges the returned state into its caller.
//!   4. The transform reconstructs the public outputs, appends one hidden final-state output per mutated external
//!      allocation, validates the complete boundary, and returns the result.

use std::borrow::Cow;
use std::cell::{Ref, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::{Debug, Display};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::captures::{CaptureConstant, ClosedProgram};
use crate::contexts::{Context, Domain, StagingContext};
use crate::macros::check_count;
use crate::parameters::{Parameterized, Placeholder};
use crate::programs::ProgramError;
use crate::programs::atoms::{Atom, AtomId};
use crate::programs::effects::ReferenceAccessMode;
use crate::programs::instructions::InstructionId;
use crate::programs::operations::Operation;
use crate::programs::programs::Program;
use crate::programs::references::analysis::{ReferenceAnalysis, ReferenceRoot};
use crate::programs::references::transforms::ReferenceTransform;
use crate::programs::references::types::ReferenceType;
use crate::programs::regions::{
    AttachedRegions, EmptyRegionDriver, InputRegionProvenance, RegionDriver, RegionId, RegionRef, RegionReplayMappings,
    ReplayRegionDriver,
};
use crate::programs::types::{Type, Typed, TypedProgram};
use crate::programs::values::{Value, ValueId};
use crate::tracing::TracingContext;

/// A caller-selectable [`Reference`](crate::Reference) target for partial reference discharge. A target
/// needs an identity that exists in the _source_ [`Program`], before any replay begins, so it cannot reuse the
/// environment's [`ReferenceDischargeAllocationId`]s. In particular, a nested region's formal reference input is
/// invocation-parameterized (the region may be invoked from several call sites) and so it names no single caller-owned
/// reference and is deliberately not selectable. Targets resolve internally to allocations once discharge starts.
///
/// Targets are arena-relative in exactly the sense that every other reference artifact is: their instruction and
/// boundary identifiers are meaningful only in the program arena from which they were enumerated. Target validation
/// rejects every kind mismatch, and the arena-relativity contract carries the rest because a target from a different
/// arena that happens to name a valid allocation here is indistinguishable in principle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReferenceDischargeTarget {
    /// Entry-boundary allocation supplied by the caller as a lifted capture or a public reference argument.
    External(ReferenceSource),

    /// Interior allocation target, identified by the allocating [`Instruction`](crate::Instruction) and the output
    /// position that defines the fresh allocation.
    Internal {
        /// Allocating [`Instruction`](crate::Instruction).
        instruction: InstructionId,

        /// Output position defining the fresh allocation.
        output_index: usize,
    },
}

impl Display for ReferenceDischargeTarget {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::External(source) => write!(formatter, "external {source}"),
            Self::Internal { instruction, output_index } => {
                write!(formatter, "internal allocation at `{instruction}` output {output_index}")
            }
        }
    }
}

/// Selection of reference allocations to discharge (i.e., a collection of [`ReferenceDischargeTarget`]s). A partial
/// discharge stores the set of [`ReferenceDischargeTarget`]s selected by the caller and preserves every other
/// allocation. A full discharge instead uses a distinct "everything" state because it must also discharge allocations
/// that callers cannot name with a target, such as allocations bound directly during replay.
#[derive(Clone, Debug)]
pub struct ReferenceDischargeTargets {
    /// Selected targets, or [`None`] when every target is selected.
    targets: Option<Rc<BTreeSet<ReferenceDischargeTarget>>>,

    /// Regions whose bodies discharge copies verbatim without inspecting or rebuilding them (e.g., fallback bodies of
    /// named composites that a backend lowering rule replaces on every requested target platform).
    skipped_regions: Option<Rc<BTreeSet<RegionId>>>,
}

impl ReferenceDischargeTargets {
    /// Returns the [`ReferenceDischargeTargets`] that full discharge runs under, which select every reference.
    pub const fn everything() -> Self {
        Self { targets: None, skipped_regions: None }
    }

    /// Validates `targets` against `program` and returns a selection that discharges exactly those targets. Every
    /// target must name a reference-typed entry position or a reference allocation defined by an instruction in
    /// `program`, and each target may appear only once. Every reference not named by the resulting selection is
    /// preserved.
    ///
    /// # Parameters
    ///
    ///   - `program`: Program whose reference allocations the targets select.
    ///   - `capture_count`: Number of leading flat inputs that originated in the program's capture table.
    ///   - `targets`: Targets selected for discharge, in caller-chosen order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] naming the offending target when a target is duplicated, names an
    /// out-of-range or non-reference entry position, names an instruction that the program does not contain, names an
    /// operation that defines no reference allocation, or names an output position that is not an allocation. It also
    /// returns an error when `capture_count` exceeds the program's input count.
    pub fn from_targets<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>>(
        program: &Program<V, O, Input, Output>,
        capture_count: usize,
        targets: &[ReferenceDischargeTarget],
    ) -> Result<Self, ProgramError> {
        let entry = program.entry_region_ref();
        let input_ids = entry.input_ids();
        if capture_count > input_ids.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge target validation requests {} captures but the program has {} inputs",
                capture_count,
                input_ids.len(),
            )));
        }

        let mut selected = BTreeSet::new();
        for target in targets {
            if !selected.insert(*target) {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge targets contain {target} more than once",
                )));
            }
        }

        // Only the instructions reachable from the entry region are selectable, and only the named ones are resolved,
        // so validating a small target set does not pay for the effect declarations of every instruction.
        let instructions = entry.instructions_in_closure().collect::<HashMap<_, _>>();
        for target in targets {
            let invalid_target = || {
                ProgramError::MalformedProgram(format!(
                    "reference discharge targets include {target} which is not selectable in this program",
                ))
            };
            match target {
                ReferenceDischargeTarget::External(source) => {
                    let input_index = source.flat_input_index(capture_count).map_err(|_| invalid_target())?;
                    let input = input_ids.get(input_index).ok_or_else(invalid_target)?;
                    if !entry.atoms()[input.index()].r#type().is_reference() {
                        return Err(invalid_target());
                    }
                }
                ReferenceDischargeTarget::Internal { instruction, output_index } => {
                    let instruction = instructions.get(instruction).ok_or_else(invalid_target)?;
                    let effects = instruction.operation().effects();
                    if !effects.allocation_output_indices().any(|index| index == *output_index) {
                        return Err(invalid_target());
                    }
                }
            }
        }

        Ok(Self { targets: Some(Rc::new(selected)), skipped_regions: None })
    }

    /// Marks `regions` as skipped during reference discharge so operations that rebuild local regions (e.g.,
    /// [`CompositeOperation`](crate::CompositeOperation)) copy those regions verbatim without inspecting or discharging
    /// their bodies, and zero-iteration [`ScanOperation`](crate::ScanOperation) elides its skipped body.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] if any region in `regions` is out of range for `program` or names
    /// its entry region, or if a selected internal discharge target has no path from the entry through unskipped
    /// regions.
    pub(crate) fn with_skipped_regions<
        V: Value,
        O: Operation<Type = V::Type>,
        Input: Parameterized<V>,
        Output: Parameterized<V>,
    >(
        mut self,
        program: &Program<V, O, Input, Output>,
        regions: &[RegionId],
    ) -> Result<Self, ProgramError> {
        let entry = program.entry_region_ref().id();
        let region_count = program.regions().len();
        let mut skipped = BTreeSet::new();
        for &region_id in regions {
            if region_id.index() >= region_count || region_id == entry {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge skipped regions include {region_id} which is not a nested region of this \
                     program",
                )));
            }
            skipped.insert(region_id);
        }

        if !skipped.is_empty()
            && let Some(selected) = &self.targets
        {
            // A skipped body hides its descendants along that path. A shared descendant can still be rewritten
            // when another path reaches it without entering a skipped body.
            let mut reachable = vec![false; region_count];
            let mut pending = vec![entry];
            while let Some(region) = pending.pop() {
                if skipped.contains(&region) || std::mem::replace(&mut reachable[region.index()], true) {
                    continue;
                }

                for instruction in program.regions().get(region).unwrap().instructions() {
                    pending.extend(instruction.regions().iter().copied());
                }
            }

            for target in selected.iter() {
                if let ReferenceDischargeTarget::Internal { instruction, .. } = target
                    && !reachable[instruction.region().index()]
                {
                    if !skipped.contains(&instruction.region()) {
                        return Err(ProgramError::MalformedProgram(format!(
                            "reference discharge target {target} is only reachable through skipped regions",
                        )));
                    }

                    return Err(ProgramError::MalformedProgram(format!(
                        "reference discharge target {} lies inside skipped region {}",
                        target,
                        instruction.region(),
                    )));
                }
            }
        }

        self.skipped_regions = (!skipped.is_empty()).then(|| Rc::new(skipped));

        Ok(self)
    }

    /// Returns `true` if `target` is selected for discharge by this [`ReferenceDischargeTargets`] set.
    #[inline]
    pub fn selects(&self, target: ReferenceDischargeTarget) -> bool {
        self.targets.as_ref().is_none_or(|targets| targets.contains(&target))
    }

    /// Returns `true` if `region_id` is marked as skipped by this [`ReferenceDischargeTargets`] set.
    #[inline]
    pub fn skips_region(&self, region_id: RegionId) -> bool {
        self.skipped_regions.as_ref().is_some_and(|regions| regions.contains(&region_id))
    }
}

impl<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>>
    Program<V, O, Input, Output>
{
    /// Returns every [`ReferenceDischargeTarget`] that this [`Program`] exposes to partial reference discharge, in a
    /// canonical ordering with the entry-boundary externals in boundary order, followed by the interior allocations
    /// ordered by instruction and output position. This is a deliberately lightweight query. It reads only the entry
    /// boundary types and the generic [`Operation::effects`] declarations over the attached [`Region`](crate::Region)
    /// closure, so it does not run the discharge rewrite or construct its environments, and callers can enumerate
    /// selectable targets without paying for either. Allocations inside nested regions are included because every
    /// allocating [`Instruction`](crate::Instruction) defines a concrete local reference wherever it occurs.
    ///
    /// One class of enumerated targets is inert: an allocation inside a closure that no operation ever replays, such as
    /// a dormant derivative rule region of a [`CompositeOperation`](crate::CompositeOperation). Discharge
    /// rejects such a program outright, whichever way the target is selected, because how a reference boundary widens
    /// there has no defined meaning. The enumeration reports the target anyway rather than second-guessing the region
    /// roles, so that it stays a structural query.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading flat inputs that originated in the program's capture table, used to
    ///     split the entry boundary into [`ReferenceSource::Capture`] and [`ReferenceSource::Input`] positions.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `capture_count` exceeds the program's input count.
    pub fn reference_discharge_targets(
        &self,
        capture_count: usize,
    ) -> Result<Vec<ReferenceDischargeTarget>, ProgramError> {
        let entry = self.entry_region_ref();
        let input_ids = entry.input_ids();
        if capture_count > input_ids.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge target enumeration requests {} captures but the program has {} inputs",
                capture_count,
                input_ids.len(),
            )));
        }

        let mut targets = input_ids
            .iter()
            .enumerate()
            .filter(|(_, input)| entry.atoms()[input.index()].r#type().is_reference())
            .map(|(input_index, _)| {
                ReferenceDischargeTarget::External(ReferenceSource::from_flat_input_index(input_index, capture_count))
            })
            .collect::<Vec<_>>();

        let mut allocations = Vec::new();
        for (instruction_id, instruction) in entry.instructions_in_closure() {
            allocations.extend(
                instruction.operation().effects().allocation_output_indices().map(|output_index| {
                    ReferenceDischargeTarget::Internal { instruction: instruction_id, output_index }
                }),
            );
        }

        // Closure traversal visits regions in an unspecified order, so internal targets are sorted by instruction and
        // output position to make the enumeration reproducible for callers that persist or compare target sets.
        allocations.sort_unstable();
        targets.append(&mut allocations);
        Ok(targets)
    }
}

/// [`Reference`](crate::Reference)-free [`Program`] and external-reference bindings produced by the reference
/// discharge transform. A full result is a [`PartialReferenceDischargeResult`] whose complete attached region
/// closure has been proven to contain neither reference-typed atoms nor operations with reference declarations.
/// The [`TryFrom`] implementation performs that proof and otherwise wraps the partial result unchanged.
/// The proof examines every attached region, including dormant rule regions. It rejects the conversion with
/// [`ProgramError::MalformedProgram`] if any reference-typed atom or operation with reference declarations remains.
/// Unrelated ordered-state operations do not prevent conversion.
#[derive(Debug)]
pub struct ReferenceDischargeResult<V: Value, O: Operation<Type = V::Type>> {
    /// Underlying [`PartialReferenceDischargeResult`].
    partial: PartialReferenceDischargeResult<V, O>,
}

impl<V: Value, O: Operation<Type = V::Type>> ReferenceDischargeResult<V, O> {
    /// Returns the underlying [`Reference`](crate::Reference)-free [`Program`].
    pub const fn program(&self) -> &Program<V, O, Vec<V>, Vec<V>> {
        self.partial.program()
    }

    /// Returns the number of leading [`Program`] inputs lifted from the source program's capture table. The discharged
    /// program has one flat input boundary in `[captures..., inputs...]` order. This count is the split point between
    /// those two groups; it counts every lifted capture, not only captures that contain references or appear in
    /// [`Self::external_reference_bindings`]. [`ReferenceSource::Capture`] indices are relative to the first group,
    /// while [`ReferenceSource::Input`] indices are relative to the second.
    ///
    /// For example, a count of `2` gives the following boundary:
    ///
    /// ```text
    /// [capture 0, capture 1 | input 0, input 1, ...]
    ///                       ^ capture_count
    /// ```
    pub const fn capture_count(&self) -> usize {
        self.partial.capture_count()
    }

    /// Returns the number of public outputs at the front of the [`Program`]'s complete output boundary. Public outputs
    /// occupy output indices `[0, output_count)`. Any remaining outputs form a hidden suffix containing the final
    /// values of mutated external references, in [`Self::external_reference_bindings`] order after read-only bindings
    /// are omitted. A read-only binding has no hidden output.
    ///
    /// For example, an `output_count` of `2` with one mutated external reference gives:
    ///
    /// ```text
    /// [output 0, output 1 | final external state]
    ///                     ^ output_count
    /// ```
    pub const fn output_count(&self) -> usize {
        self.partial.output_count()
    }

    /// Returns the bindings between caller-owned references and the discharged [`Program`] boundary. Bindings appear
    /// in canonical entry-boundary order: captures first, then public inputs, with each group ordered by its logical
    /// index. Each binding's [`ExternalReferenceBinding::source`] identifies the program input that receives the
    /// reference's initial value. A mutated binding also identifies the hidden output containing its final value.
    /// A read-only binding has no output index. Local allocations never appear because no caller owns their state.
    ///
    /// For example, the following metadata describes a read-only captured reference and a mutated reference supplied
    /// as public input 1:
    ///
    /// ```text
    /// capture_count = 1
    /// inputs         = [capture 0 | input 0, input 1]
    /// output_count   = 2
    /// outputs        = [output 0, output 1 | final input 1]
    /// bindings       = [capture 0 -> None, input 1 -> Some(2)]
    /// ```
    ///
    /// An empty slice means that executing the program requires no caller-owned reference state.
    #[inline]
    pub fn external_reference_bindings(&self) -> &[ExternalReferenceBinding] {
        self.partial.external_reference_bindings()
    }

    /// Consumes this [`ReferenceDischargeResult`] and returns its [`Program`] when execution requires no caller-owned
    /// reference state. A full discharge is reference-free, but that alone does not make its metadata discardable. Even
    /// a read-only external reference needs a binding so the caller can provide its initial value. A mutated external
    /// reference additionally needs a binding for its hidden final-state output. This conversion therefore accepts only
    /// an empty [`Self::external_reference_bindings`] slice.
    ///
    /// An empty binding slice also guarantees that there are no hidden external final-state outputs, so
    /// [`Self::output_count`] equals the returned program's complete output count. [`Self::capture_count`] may still
    /// be non-zero because non-reference captures require no binding. The returned program is both reference-free and
    /// independent of caller-owned references.
    ///
    /// Conceptually, a program with only non-reference captures or local reference allocations can be returned
    /// directly, while either of the following external dependencies is rejected:
    ///
    /// ```text
    /// read-only external: input initial state
    /// mutated external:   input initial state -> hidden final state
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] identifying the first caller-owned reference when this result
    /// contains any external binding.
    pub fn into_program_without_external_references(self) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError> {
        if let Some(binding) = self.external_reference_bindings().first() {
            return Err(ProgramError::UnsupportedOperation {
                message: format!("reference discharge cannot discard the binding for external `{}`", binding.source()),
            });
        }
        let (program, _, _, _) = self.into_parts();
        Ok(program)
    }

    /// Consumes this [`ReferenceDischargeResult`] and returns its underlying [`Program`], capture count, public output
    /// count, and external reference bindings, in that order.
    #[inline]
    pub fn into_parts(self) -> (Program<V, O, Vec<V>, Vec<V>>, usize, usize, Vec<ExternalReferenceBinding>) {
        self.partial.into_parts()
    }
}

impl<V: Value, O: Operation<Type = V::Type>> TryFrom<PartialReferenceDischargeResult<V, O>>
    for ReferenceDischargeResult<V, O>
{
    type Error = ProgramError;

    fn try_from(partial: PartialReferenceDischargeResult<V, O>) -> Result<Self, Self::Error> {
        let entry = partial.program.entry_region_ref();
        if entry.contains_atom_type_in_closure(Type::is_reference) {
            return Err(ProgramError::MalformedProgram(
                "reference discharge program still contains a reference-typed value and cannot form a full discharge"
                    .to_string(),
            ));
        }

        // The closure traversal visits regions in an unspecified order, so the reported occurrence is the earliest
        // instruction position rather than the first one encountered, keeping the diagnostic reproducible.
        if let Some((instruction_id, instruction)) = entry
            .instructions_in_closure()
            .filter(|(_, instruction)| instruction.operation().effects().has_reference_effects())
            .min_by_key(|(instruction_id, _)| *instruction_id)
        {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge program retains reference operation `{}` at `{}` and cannot form a full discharge",
                instruction.operation().name(),
                instruction_id,
            )));
        }

        Ok(Self { partial })
    }
}

/// [`Program`] produced by _partial_ reference discharge, in which only the caller-selected reference targets became
/// explicit immutable state and every unselected allocation survives as a well-typed reference value. The discharged
/// part of the boundary obeys exactly the invariants of [`ReferenceDischargeResult`]: discharged external allocations
/// are reported as [`ExternalReferenceBinding`]s in canonical entry-boundary order, and the mutated subset of those
/// bindings tiles the hidden output suffix that follows the public outputs. Discharged local allocations leave no
/// binding, because no caller owns their state. Preserved references contribute neither bindings nor hidden outputs;
/// they simply remain reference-typed values inside the program, and their accesses replay verbatim.
#[derive(Debug)]
pub struct PartialReferenceDischargeResult<V: Value, O: Operation<Type = V::Type>> {
    /// Refer to the documentation of [`Self::program`].
    program: Program<V, O, Vec<V>, Vec<V>>,

    /// Refer to the documentation of [`Self::capture_count`].
    capture_count: usize,

    /// Refer to the documentation of [`Self::output_count`].
    output_count: usize,

    /// Refer to the documentation of [`Self::external_reference_bindings`].
    external_reference_bindings: Vec<ExternalReferenceBinding>,
}

impl<V: Value, O: Operation<Type = V::Type>> PartialReferenceDischargeResult<V, O> {
    /// Creates a new [`PartialReferenceDischargeResult`]. The provided external reference bindings
    /// describe the discharged allocations only and must satisfy the same canonical boundary invariants as
    /// [`ReferenceDischargeResult`] (i.e., they must name valid discharged inputs in canonical source order, and their
    /// final state output indices, omitting read-only bindings, must exactly cover the hidden output suffix in binding
    /// order).
    ///
    /// # Parameters
    ///
    ///   - `program`: Partially discharged [`Program`].
    ///   - `capture_count`: Number of leading inputs originating in the source program's capture table.
    ///   - `output_count`: Number of public outputs preceding hidden final-state outputs.
    ///   - `external_reference_bindings`: Logical bindings for the discharged external references, in canonical
    ///     entry-boundary order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the counts and bindings do not describe one canonical
    /// discharged boundary.
    pub fn new(
        program: Program<V, O, Vec<V>, Vec<V>>,
        capture_count: usize,
        output_count: usize,
        external_reference_bindings: Vec<ExternalReferenceBinding>,
    ) -> Result<Self, ProgramError> {
        let input_types = program.input_types();
        let output_types = program.output_types();
        let total_input_count = input_types.len();
        let total_output_count = output_types.len();
        if capture_count > total_input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge reports {capture_count} captures but discharged input count is \
                 {total_input_count}",
            )));
        }
        if output_count > total_output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge reports {output_count} public outputs but discharged output count is \
                 {total_output_count}",
            )));
        }
        for binding in &external_reference_bindings {
            let input_index = binding.source().flat_input_index(capture_count)?;
            let Some(input_type) = input_types.get(input_index) else {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge state for `{}` names input {} but discharged input count is {}",
                    binding.source(),
                    input_index,
                    total_input_count,
                )));
            };
            if input_type.is_reference() {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge state for `{}` names input {}, which still has the reference type `{}`",
                    binding.source(),
                    input_index,
                    input_type,
                )));
            }
        }
        for adjacent_bindings in external_reference_bindings.windows(2) {
            let previous_source = adjacent_bindings[0].source();
            let source = adjacent_bindings[1].source();
            if source <= previous_source {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge state source `{source}` does not follow source `{previous_source}` in \
                     canonical boundary order",
                )));
            }
        }
        let mut expected_output_index = output_count;
        for binding in external_reference_bindings.iter().filter(|binding| binding.is_mutated()) {
            let output_index = binding.output_index().unwrap();
            if output_index != expected_output_index {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge final-state output {} for `{}` does not match expected hidden output {}",
                    output_index,
                    binding.source(),
                    expected_output_index,
                )));
            }
            if output_types.get(output_index).is_some_and(Type::is_reference) {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge final-state output {} for `{}` has the reference type `{}`",
                    output_index,
                    binding.source(),
                    output_types[output_index],
                )));
            }
            expected_output_index += 1;
        }
        if expected_output_index != total_output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge final states end at output {expected_output_index} but discharged output count is \
                 {total_output_count}",
            )));
        }
        Ok(Self { program, capture_count, output_count, external_reference_bindings })
    }

    /// Returns the underlying partially discharged [`Program`]. Unlike [`ReferenceDischargeResult::program`], this
    /// program may still contain reference-typed values and operations for allocations that the caller did not select
    /// for discharge.
    pub const fn program(&self) -> &Program<V, O, Vec<V>, Vec<V>> {
        &self.program
    }

    /// Returns the number of leading [`Program`] inputs lifted from the source program's capture table. The boundary
    /// uses `[captures..., inputs...]` order, and this count is the split point between the two groups. It counts all
    /// lifted captures, including non-reference captures and preserved reference captures that do not appear in
    /// [`Self::external_reference_bindings`]. For example, a count of `1` gives `[capture 0 | input 0, input 1, ...]`.
    pub const fn capture_count(&self) -> usize {
        self.capture_count
    }

    /// Returns the number of public outputs at the front of the [`Program`]'s complete output boundary. Public outputs
    /// occupy `[0, output_count)`. Hidden final state outputs for mutated, discharged external references follow in
    /// [`Self::external_reference_bindings`] order after read-only bindings are omitted. Preserved references remain
    /// reference-typed values and add no hidden output. For example, an `output_count` of `1` gives
    /// `[output 0 | hidden final states...]`.
    pub const fn output_count(&self) -> usize {
        self.output_count
    }

    /// Returns the bindings for external references selected and successfully discharged by the partial reference
    /// discharge transform. Bindings use the same canonical source ordering and input/output interpretation as
    /// [`ReferenceDischargeResult::external_reference_bindings`]. The difference is completeness: an external reference
    /// omitted from this slice may still survive as a reference-typed value because it was not selected. Local
    /// allocations never appear, and preserved external references contribute neither a binding nor a hidden output.
    /// For example, with inputs `[capture 0 | input 0]`, selecting only `input 0` produces a binding for
    /// [`ReferenceSource::Input`] index `0`; an unselected reference in `capture 0` remains in the program
    /// and does not produce a binding.
    #[inline]
    pub fn external_reference_bindings(&self) -> &[ExternalReferenceBinding] {
        self.external_reference_bindings.as_slice()
    }

    /// Consumes this [`PartialReferenceDischargeResult`] and returns its underlying [`Program`], capture count,
    /// public output count, and external reference bindings, in that order.
    #[inline]
    pub fn into_parts(self) -> (Program<V, O, Vec<V>, Vec<V>>, usize, usize, Vec<ExternalReferenceBinding>) {
        let Self { program, capture_count, output_count, external_reference_bindings } = self;
        (program, capture_count, output_count, external_reference_bindings)
    }
}

/// Connects a caller-owned [`Reference`](crate::Reference) to the ordinary inputs and outputs of a discharged program.
/// Before execution, the invocation layer finds the reference at [`Self::source`] and passes its current value as an
/// input. If the program may update the reference, discharge appends a hidden output carrying its final value.
/// After execution, the invocation layer writes the value at [`Self::output_index`] back to the reference.
///
/// # Example
///
/// A training step accepts `parameters` by reference, updates them, and returns one public result.
/// The discharged program receives the parameters as an array and returns their updated value alongside the result.
///
/// ```text
/// Before discharge  train_step(parameters: Reference<Array>, batch: Array) -> Array
/// After discharge   train_step(parameters: Array, batch: Array) -> (result: Array, updated_parameters: Array)
/// ```
///
/// Here the source is [`ReferenceSource::Input`] with index `0`. The output index is `Some(1)` because
/// `updated_parameters` is the second element of `[result, updated_parameters]`. A read-only reference
/// has an output index of [`None`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExternalReferenceBinding {
    /// Where the caller supplies the reference.
    source: ReferenceSource,

    /// Zero-based index of the final value in the full output list, or [`None`] for a read-only reference.
    output_index: Option<usize>,
}

impl ExternalReferenceBinding {
    /// Creates a new [`ExternalReferenceBinding`].
    ///
    /// # Parameters
    ///
    ///   - `source`: Capture or public input through which the caller supplies the reference.
    ///   - `output_index`: Absolute complete-output index containing the final reference value,
    ///     or [`None`] when the program only reads the reference.
    pub const fn new(source: ReferenceSource, output_index: Option<usize>) -> Self {
        Self { source, output_index }
    }

    /// Returns the capture or public input through which the caller supplies the reference.
    pub const fn source(&self) -> ReferenceSource {
        self.source
    }

    /// Returns whether the corresponding [`Program`] may mutate this external reference.
    pub const fn is_mutated(&self) -> bool {
        self.output_index.is_some()
    }

    /// Returns the absolute complete-output index containing the final reference value, or [`None`] for a read-only
    /// reference that needs no writeback.
    pub const fn output_index(&self) -> Option<usize> {
        self.output_index
    }
}

/// Location of a caller-owned [`Reference`](crate::Reference) in a program's captures or public arguments.
/// The two lists have separate zero-based indices. [`Self::flat_input_index`] converts either form to a position in
/// the program's flat input list, which starts with the captures and ends with the public arguments.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceSource {
    /// Reference supplied through a captured value.
    Capture {
        /// Zero-based capture position in the lifted capture prefix.
        index: usize,
    },

    /// Reference supplied as a public argument.
    Input {
        /// Zero-based input position, excluding lifted captures.
        index: usize,
    },
}

impl ReferenceSource {
    /// Returns the logical source occupying one position in a [`Program`]'s flat entry input boundary. Capture lifting
    /// forms one flat input list in canonical `[captures..., inputs...]` order: the first `capture_count` positions
    /// correspond to the source program's capture table, and every remaining position corresponds to a public input.
    /// This function classifies `flat_input_index` relative to that split and expresses public input positions without
    /// the leading capture prefix.
    ///
    /// This function cannot validate that `flat_input_index` is within the complete input boundary because it receives
    /// only the capture-prefix length. Callers enumerating a program boundary must thus supply one of that program's
    /// valid input positions.
    ///
    /// # Parameters
    ///
    ///   - `flat_input_index`: Zero-based position in the complete flat `[captures..., inputs...]` entry boundary.
    ///   - `capture_count`: Number of leading boundary positions originating in the source program's capture table.
    pub const fn from_flat_input_index(flat_input_index: usize, capture_count: usize) -> Self {
        if flat_input_index < capture_count {
            Self::Capture { index: flat_input_index }
        } else {
            Self::Input { index: flat_input_index - capture_count }
        }
    }

    /// Returns this logical source's position in the [`Program`]'s flat entry input boundary. Capture lifting forms one
    /// flat input list in canonical `[captures..., inputs...]` order. A capture's logical index is therefore already
    /// its flat position, while a public input's logical index is offset by `capture_count`, the length of the leading
    /// capture prefix.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading boundary positions originating in the source program's capture table.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when a capture index lies outside the leading capture prefix or when
    /// offsetting a public input index by that prefix overflows `usize`.
    pub fn flat_input_index(self, capture_count: usize) -> Result<usize, ProgramError> {
        match self {
            Self::Capture { index } if index < capture_count => Ok(index),
            Self::Capture { index } => Err(ProgramError::MalformedProgram(format!(
                "reference source capture {index} lies outside the capture prefix of length {capture_count}",
            ))),
            Self::Input { index } => capture_count.checked_add(index).ok_or_else(|| {
                ProgramError::MalformedProgram(format!(
                    "reference source input {index} overflows the flat boundary after {capture_count} captures",
                ))
            }),
        }
    }
}

impl Display for ReferenceSource {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Capture { index } => write!(formatter, "capture {index}"),
            Self::Input { index } => write!(formatter, "input {index}"),
        }
    }
}

/// Value that flows between [`ReferenceDischargeableOperation`] rules during reference discharge and which is either a
/// destination value or a handle to a live reference allocation. Rules receive and return these values, while the
/// [`ReferenceDischargeContext`] that owns the allocation environment is passed to them separately rather than being
/// attached to every value.
pub enum ReferenceDischargeValue<C: Domain, P: ReferenceDischargePolicy<C>> {
    /// Destination value carrying no reference allocation handle and replayed as-is.
    Value(C::Value),

    /// Handle to a live reference allocation.
    Reference(ReferenceDischargeReference<C, P>),
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> ReferenceDischargeValue<C, P> {
    /// Tries to borrow the value that this [`ReferenceDischargeValue`] holds, returning an error naming `expectation`
    /// when it holds a reference instead of a value.
    ///
    /// # Parameters
    ///
    ///   - `expectation`: Description of the input the caller expected, used in the diagnostic.
    #[inline]
    pub fn try_as_value(&self, expectation: &str) -> Result<&C::Value, ProgramError> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Reference(reference) => Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected {expectation} but received {reference}",
            ))),
        }
    }

    /// Tries to borrow the reference that this [`ReferenceDischargeValue`] holds, returning an error naming
    /// `expectation` when it holds a value instead of a reference.
    ///
    /// # Parameters
    ///
    ///   - `expectation`: Description of the input the caller expected, used in the diagnostic.
    #[inline]
    pub fn try_as_reference(&self, expectation: &str) -> Result<&ReferenceDischargeReference<C, P>, ProgramError> {
        match self {
            Self::Reference(reference) => Ok(reference),
            Self::Value(_) => Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected {expectation} but received a value",
            ))),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Clone for ReferenceDischargeValue<C, P> {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Value(value) => Self::Value(value.clone()),
            Self::Reference(reference) => Self::Reference(reference.clone()),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Debug for ReferenceDischargeValue<C, P> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(value) => formatter.debug_tuple("Value").field(value).finish(),
            Self::Reference(reference) => formatter.debug_tuple("Reference").field(reference).finish(),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Display for ReferenceDischargeValue<C, P> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(value) => Display::fmt(value, formatter),
            Self::Reference(reference) => Display::fmt(reference, formatter),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> PartialEq for ReferenceDischargeValue<C, P>
where
    C::Value: PartialEq,
    P::Alias: PartialEq,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Value(value), Self::Value(other)) => value == other,
            (Self::Reference(reference), Self::Reference(other)) => reference == other,
            _ => false,
        }
    }
}

impl<C: Domain<Type: From<ReferenceType<P::Referent>>>, P: ReferenceDischargePolicy<C>> Typed
    for ReferenceDischargeValue<C, P>
{
    type Type = C::Type;

    #[inline]
    fn r#type(&self) -> Cow<'_, C::Type> {
        match self {
            Self::Value(value) => value.r#type(),
            Self::Reference(reference) => Cow::Owned(reference.r#type().clone().into()),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> From<ReferenceDischargeReference<C, P>>
    for ReferenceDischargeValue<C, P>
{
    #[inline]
    fn from(reference: ReferenceDischargeReference<C, P>) -> Self {
        Self::Reference(reference)
    }
}

/// Reference value tracked while reference discharge rewrites a [`Program`]. Each [`ReferenceDischargeReference`]
/// identifies one complete allocation. Access paths belong to the access operation, whose rule applies them to this
/// reference's storage alias through [`ReferenceDischargePolicy::apply_transforms`]. When partial discharge preserves
/// the allocation, this value retains its exact destination reference.
///
/// Only [`ReferenceDischargeContext`] constructs these values and validates their types and allocation identities.
pub struct ReferenceDischargeReference<C: Domain, P: ReferenceDischargePolicy<C>> {
    /// Refer to the documentation of [`Self::allocation_id`].
    allocation_id: ReferenceDischargeAllocationId,

    /// Refer to the documentation of the `r#type` function on [`Typed`].
    r#type: ReferenceType<P::Referent>,

    /// Refer to the documentation of [`Self::alias`].
    alias: P::Alias,

    /// Refer to the documentation of [`Self::binding`].
    binding: ReferenceDischargeBinding<C::Value>,
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> ReferenceDischargeReference<C, P> {
    /// Returns the [`ReferenceDischargeAllocationId`] of the allocation that this [`ReferenceDischargeReference`]
    /// denotes.
    pub const fn allocation_id(&self) -> ReferenceDischargeAllocationId {
        self.allocation_id
    }

    /// Returns the [`ReferenceType`] of the allocation's complete stored value.
    pub const fn r#type(&self) -> &ReferenceType<P::Referent> {
        &self.r#type
    }

    /// Returns the storage alias for the complete allocation. An access rule combines its path with this alias through
    /// [`ReferenceDischargePolicy::apply_transforms`] before reading or updating the allocation's state.
    pub const fn alias(&self) -> &P::Alias {
        &self.alias
    }

    /// Returns the exact destination reference value that this [`ReferenceDischargeReference`] denotes when its
    /// allocation is preserved, or [`None`] when the allocation is discharged.
    pub const fn preserved(&self) -> Option<&C::Value> {
        match &self.binding {
            ReferenceDischargeBinding::Discharged => None,
            ReferenceDischargeBinding::Preserved { reference } => Some(reference),
        }
    }

    /// Returns the [`ReferenceDischargeBinding`] that specifies whether the allocation of this
    /// [`ReferenceDischargeReference`] was discharged into explicit state or preserved as a reference in the
    /// destination [`Program`], including the exact destination reference that this value denoted when it was
    /// preserved.
    const fn binding(&self) -> &ReferenceDischargeBinding<C::Value> {
        &self.binding
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Clone for ReferenceDischargeReference<C, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            allocation_id: self.allocation_id,
            r#type: self.r#type.clone(),
            alias: self.alias.clone(),
            binding: self.binding.clone(),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Debug for ReferenceDischargeReference<C, P> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReferenceDischargeReference")
            .field("allocation_id", &self.allocation_id)
            .field("type", &self.r#type)
            .field("alias", &self.alias)
            .field("binding", &self.binding)
            .finish()
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Display for ReferenceDischargeReference<C, P> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} {}", self.allocation_id, self.r#type)
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> PartialEq for ReferenceDischargeReference<C, P>
where
    C::Value: PartialEq,
    P::Alias: PartialEq,
{
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.allocation_id == other.allocation_id
            && self.r#type == other.r#type
            && self.alias == other.alias
            && self.binding == other.binding
    }
}

/// Identity of a reference allocation inside an ongoing reference discharge transform. A [`ReferenceDischargeContext`]
/// creates one for every allocation that enters its environment, so these are temporary identities rather than source
/// [`Program`] locations. They exist only for the duration of one discharge transform and are meaningful only against
/// the environment that created them. Pre-transform identity for caller-facing targets is represented by
/// [`ReferenceDischargeTarget`] instead.
///
/// Each identity records the environment that created it, so that an identity from an unrelated discharge is reported
/// rather than silently addressing whichever allocation happens to occupy the same position. That is also what
/// isolates a structured rule's rebuilt [`Region`](crate::Region): rebuilding creates a temporary environment, so a
/// caller identity cannot address a temporary allocation and a temporary identity cannot address a caller allocation.
/// The one table relating the two environments lives inside [`ReferenceDischargeDriver::rebuild_region`], which
/// reports its results in caller terms.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReferenceDischargeAllocationId {
    /// Identity of the environment that created this allocation.
    environment: ReferenceDischargeEnvironmentId,

    /// Position of the allocation in that environment.
    index: usize,
}

impl Display for ReferenceDischargeAllocationId {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "reference allocation {}:{}", self.environment.0, self.index)
    }
}

/// Representation of a [`ReferenceDischargeReference`] in the destination program. An allocation is represented either
/// as explicit immutable state or as a preserved reference, and that choice does not change after the allocation is
/// bound. The context records the same choice in the handle and its environment entry, so the two cannot disagree and
/// accesses do not need to check them against one another.
#[derive(Clone, Debug, PartialEq)]
enum ReferenceDischargeBinding<V> {
    /// The allocation is represented as explicit immutable state, so accesses through this handle rewrite into read
    /// and write operations against the environment.
    Discharged,

    /// The allocation remains a reference in the destination program. Replayed accesses use this value as their root
    /// and retain their original transform metadata and dynamic binding inputs.
    Preserved {
        /// Exact destination reference value this handle denotes.
        reference: V,
    },
}

/// Represents what a declared input of a rebuilt [`Region`](crate::Region) carries across a
/// [`ReferenceDischargeRegionBoundary`] (i.e., a value, the complete handle of a caller allocation, or an independently
/// processed part of its state). This describes the discharge rewrite, rather than the original operation's input
/// contract. For example, `scan` discharge declares a reference stack as the complete handle of its allocation, whose
/// whole state the rebuilt body then threads as a carry and indexes with its own index input, while `shard_map`
/// discharge gives its body the local shard of a reference input as an independently processed part of the caller's
/// global allocation and commits each device's final shard back into it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReferenceDischargeRegionInput {
    /// The input carries a value and no reference.
    Value,

    /// The input is the complete handle/reference of the caller allocation, typed exactly as the allocation is.
    /// It replays against the caller allocation's state (or preserved reference), and the region publishes that
    /// allocation's successor state through the outputs that the boundary declares or adds for it.
    Allocation(ReferenceDischargeAllocationId),

    /// The rebuilt region processes a selected part of this caller allocation, typed by the region input rather than
    /// by the complete allocation. The owning rule proves that this state can be processed independently, requests its
    /// final value through [`ReferenceDischargeRegionOutput::View`] when mutated, and integrates that value into the
    /// caller allocation. This permits discharging a region whose input is typed by a part of the allocation (e.g., the
    /// local shard that a `shard_map` body receives for a global reference input) without exposing an implicit view in
    /// the source operation's region contract. Other handles must not observe overlapping state independently. A
    /// preserved allocation retains its reference input and cannot publish an explicit state value.
    View(ReferenceDischargeAllocationId),
}

impl From<Option<ReferenceDischargeAllocationId>> for ReferenceDischargeRegionInput {
    #[inline]
    fn from(allocation: Option<ReferenceDischargeAllocationId>) -> Self {
        match allocation {
            None => Self::Value,
            Some(allocation) => Self::Allocation(allocation),
        }
    }
}

/// Source of one added output of a rebuilt region that appears in a [`ReferenceDischargeRegionBoundary`]. When a
/// [`ReferenceDischargeRegionBoundaryInsertion`] containing allocation IDs is converted to describe region outputs,
/// each ID becomes an [`Allocation`](Self::Allocation) output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReferenceDischargeRegionOutput {
    /// Final state of a threaded caller allocation, or its destination reference when preserved.
    Allocation(ReferenceDischargeAllocationId),

    /// Final state of a discharged boundary view, identified by its declared region input position. The owning
    /// operation integrates this state into the caller allocation; preserved views cannot publish explicit state.
    View(usize),
}

/// Boundary that a structured reference discharge rule requests for one rebuilt [`Region`](crate::Region) through
/// [`ReferenceDischargeDriver::rebuild_region`]. The rule owns the mapping from its instruction inputs onto the
/// region's declared inputs, because that mapping is part of what the operation is. The boundary therefore states what
/// enters at each declared input position, in region order, and separately names the reference-related positions the
/// rebuilt region gains (i.e., the allocations that enter as added inputs and the allocation or view states published
/// by output groups). Each group specifies its insertion position in the source boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceDischargeRegionBoundary {
    /// Refer to the documentation of [`Self::declared_inputs`].
    declared_inputs: Vec<ReferenceDischargeRegionInput>,

    /// Refer to the documentation of [`Self::capture_input_count`].
    capture_input_count: Option<usize>,

    /// Refer to the documentation of [`Self::added_inputs`].
    added_inputs: ReferenceDischargeRegionBoundaryInsertion,

    /// Refer to the documentation of [`Self::added_outputs`].
    added_outputs: Vec<ReferenceDischargeRegionBoundaryInsertion<ReferenceDischargeRegionOutput>>,
}

impl ReferenceDischargeRegionBoundary {
    /// Creates a [`ReferenceDischargeRegionBoundary`] for one rebuilt region. Added positions are described separately
    /// from the declared positions because only the declared positions are replayed. An added region input occupies a
    /// position in the rebuilt region's boundary and in the caller's instruction input list, but the source region's
    /// body never named it and so cannot consume it. The region's capture prefix is read from `operation` rather than
    /// supplied by the rule, so that the prefix used here always agrees with the one that
    /// [`ReferenceDischargeContext::region_summary`] computes from the same operation.
    /// A rule therefore never reasons about captures.
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] the region is attached to, whose [`Operation::region_capture_input_count`]
    ///     declares the [`Region`](crate::Region)'s own leading capture prefix.
    ///   - `region_index`: Position of the [`Region`](crate::Region) among that [`Operation`]'s attached regions.
    ///   - `declared_inputs`: Specifies what enters at each declared input position. Allocations must come from
    ///     [`ReferenceDischargeContext::boundary_allocation`], which validates that each input carries the complete
    ///     stored value rather than a view. A [`View`](ReferenceDischargeRegionInput::View) position names the
    ///     allocation the operation itself views at the boundary. The length must equal the source region's input
    ///     count, because every declared position is rebuilt.
    ///   - `added_inputs`: Allocations the rebuilt region receives as added inputs, together with the source input
    ///     position at which they are inserted.
    ///   - `added_outputs`: Output groups in non-decreasing source output position order. Each group names caller
    ///     allocations or declared view inputs whose states are published before that source output. Groups at the
    ///     same position retain their supplied order and a position equal to the source output count appends the group.
    #[inline]
    pub fn new<
        O: Operation,
        I: Into<ReferenceDischargeRegionInput>,
        DeclaredInputs: IntoIterator<Item = I>,
        AddedOutputs: IntoIterator<Item = ReferenceDischargeRegionBoundaryInsertion<ReferenceDischargeRegionOutput>>,
    >(
        operation: &O,
        region_index: usize,
        declared_inputs: DeclaredInputs,
        added_inputs: ReferenceDischargeRegionBoundaryInsertion,
        added_outputs: AddedOutputs,
    ) -> Self {
        Self {
            declared_inputs: declared_inputs.into_iter().map(Into::into).collect(),
            capture_input_count: operation.region_capture_input_count(region_index),
            added_inputs,
            added_outputs: added_outputs.into_iter().collect(),
        }
    }

    /// Creates a [`ReferenceDischargeRegionBoundary`] whose added inputs and added outputs are the same allocations
    /// inserted at the same position. This is the loop-carry shape used when input and output carry positions agree;
    /// a `scan` operation's body has an extra index input and therefore specifies its input and output insertion
    /// positions independently.
    #[inline]
    pub fn symmetric<O: Operation, I: Into<ReferenceDischargeRegionInput>, DeclaredInputs: IntoIterator<Item = I>>(
        operation: &O,
        region_index: usize,
        declared_inputs: DeclaredInputs,
        state: ReferenceDischargeRegionBoundaryInsertion,
    ) -> Self {
        Self::new(operation, region_index, declared_inputs, state.clone(), [state.into()])
    }

    /// Returns what enters at each declared input position of the source region, in [`Region`](crate::Region) input
    /// order.
    pub const fn declared_inputs(&self) -> &[ReferenceDischargeRegionInput] {
        self.declared_inputs.as_slice()
    }

    /// Returns the length of the [`Region`](crate::Region)'s own leading capture prefix, from
    /// [`Operation::region_capture_input_count`], or [`None`] when the region inherits the capture scope of the region
    /// in which its operation is applied.
    pub const fn capture_input_count(&self) -> Option<usize> {
        self.capture_input_count
    }

    /// Returns the single group of inputs added to the rebuilt [`Region`](crate::Region). Its
    /// [`sources`](ReferenceDischargeRegionBoundaryInsertion::sources) are allocation IDs identifying the values to
    /// pass in, in order (a discharged allocation contributes its current immutable state, and a preserved allocation
    /// contributes its destination reference). The group is inserted before its
    /// [`position`](ReferenceDischargeRegionBoundaryInsertion::position) in the original input list.
    pub const fn added_inputs(&self) -> &ReferenceDischargeRegionBoundaryInsertion {
        &self.added_inputs
    }

    /// Returns the groups of outputs added to the rebuilt [`Region`](crate::Region), in insertion order.
    /// Each group specifies one position in the original output list and an ordered list of
    /// [`sources`](ReferenceDischargeRegionBoundaryInsertion::sources) to insert there. These sources identify the
    /// final allocation or view states to return; they do not contain the values themselves. A preserved allocation
    /// returns its destination reference instead of explicit state.
    ///
    /// Multiple groups allow outputs to be added at different positions. For example, given original outputs
    /// `[carry, result]`, two groups could describe:
    ///
    /// ```text
    /// position 1: [Allocation(A), Allocation(B)]
    /// position 2: [View(3)]
    /// ```
    ///
    /// The rebuilt outputs are `[carry, final_state_A, final_state_B, result, final_state_of_view_3]`. Here
    /// `View(3)` identifies the view supplied at original input position 3. Both insertion positions refer to the
    /// original output list (i.e., earlier insertions do not shift later positions). A position equal to the original
    /// output count appends the group, and groups at the same position retain their supplied order.
    pub const fn added_outputs(&self) -> &[ReferenceDischargeRegionBoundaryInsertion<ReferenceDischargeRegionOutput>] {
        self.added_outputs.as_slice()
    }
}

/// One consecutive group of inputs or outputs to add to a rebuilt region. The group identifies which values to insert
/// and where to insert them in the original input or output list. Input groups contain caller allocation IDs. Output
/// groups contain [`ReferenceDischargeRegionOutput`] sources identifying allocation or view states to return.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceDischargeRegionBoundaryInsertion<T = ReferenceDischargeAllocationId> {
    /// Refer to the documentation of [`Self::sources`].
    sources: Vec<T>,

    /// Refer to the documentation of [`Self::position`].
    position: usize,
}

impl<T> ReferenceDischargeRegionBoundaryInsertion<T> {
    /// Creates a new [`ReferenceDischargeRegionBoundaryInsertion`]. Each entry in `sources` identifies a value to
    /// insert, in the supplied order, before `position` in the original input or output list. The sources are
    /// identifiers, not the values themselves.
    #[inline]
    pub fn new(sources: Vec<T>, position: usize) -> Self {
        Self { sources, position }
    }

    /// Returns the identifiers of the values to insert, in insertion order. For added inputs, each entry is a caller
    /// allocation ID. For added outputs, each entry is a [`ReferenceDischargeRegionOutput`] identifying an allocation
    /// or a declared view input whose final state is returned. The identifiers are resolved to values when the region
    /// is rebuilt.
    pub const fn sources(&self) -> &[T] {
        self.sources.as_slice()
    }

    /// Returns the position in the original input or output list before which this group is inserted. Positions are
    /// zero-based and are not shifted by other insertion groups. A position equal to the original list's length
    /// appends the group.
    pub const fn position(&self) -> usize {
        self.position
    }
}

impl From<ReferenceDischargeRegionBoundaryInsertion>
    for ReferenceDischargeRegionBoundaryInsertion<ReferenceDischargeRegionOutput>
{
    #[inline]
    fn from(insertion: ReferenceDischargeRegionBoundaryInsertion) -> Self {
        Self::new(
            insertion.sources.into_iter().map(ReferenceDischargeRegionOutput::Allocation).collect(),
            insertion.position,
        )
    }
}

/// Result of rebuilding one attached [`Region`](crate::Region) against an isolated reference environment through
/// [`ReferenceDischargeDriver::rebuild_region`]. This result carries the rebuilt [`Program`] and allocation facts
/// stated in the caller's terms, but no values of any kind. A reference produced during the isolated rebuild would keep
/// addressing the abandoned temporary environment, and a destination value produced under a staging destination is a
/// tracer that refers to the temporary builder. Excluding both makes the isolation a type-level fact rather than a
/// convention: the owning rule binds the rebuilt operation in its own context and merges final states from the outputs
/// that binding produces.
#[derive(Debug)]
pub struct ReferenceDischargeRegionResult<V: Value, O: Operation<Type = V::Type>> {
    /// Refer to the documentation of [`Self::program`].
    program: Program<V, O, Vec<V>, Vec<V>>,

    /// Refer to the documentation of [`Self::output_allocations`].
    output_allocations: Vec<Option<ReferenceDischargeAllocationId>>,

    /// Refer to the documentation of [`Self::mutated_allocations`].
    mutated_allocations: Vec<ReferenceDischargeAllocationId>,
}

impl<V: Value, O: Operation<Type = V::Type>> ReferenceDischargeRegionResult<V, O> {
    /// Returns the rebuilt [`Region`](crate::Region) [`Program`] with its reference effects discharged. Its input
    /// boundary is the source region's declared inputs with the boundary's added inputs inserted, and its output
    /// boundary is the source region's declared outputs with the boundary's output groups inserted at their requested
    /// positions. Allocation and view state outputs follow the order specified by those groups.
    pub const fn program(&self) -> &Program<V, O, Vec<V>, Vec<V>> {
        &self.program
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of the caller allocation each declared [`Region`](crate::Region)
    /// output denotes, or [`None`] for a value output, in region output order.
    #[inline]
    pub fn output_allocations(&self) -> &[Option<ReferenceDischargeAllocationId>] {
        self.output_allocations.as_slice()
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of the caller allocations threaded as state that the
    /// [`Region`](crate::Region) mutated, in canonical allocation order. A preserved reference never appears here,
    /// because its writes replay into the rebuilt region as the operations the source performed and leave no successor
    /// state for the caller to merge.
    #[inline]
    pub fn mutated_allocations(&self) -> &[ReferenceDischargeAllocationId] {
        self.mutated_allocations.as_slice()
    }

    /// Consumes this [`ReferenceDischargeRegionResult`] and returns the rebuilt [`Region`](crate::Region) [`Program`].
    #[inline]
    pub fn into_program(self) -> Program<V, O, Vec<V>, Vec<V>> {
        self.program
    }

    /// Validates that the declared outputs of this [`Region`](crate::Region) denote exactly the allocations that
    /// `expected` predicted. A structured rule sizes its boundary from a [`ReferenceDischargeRegionSummary`] computed
    /// before the region is rebuilt, and that boundary depends on the declared output allocations: an allocation the
    /// region already returns publishes its final state at that output position and must not be published a second
    /// time. This function holds that prediction to what the rebuild actually produced, so an operation whose rule
    /// disagrees with its own summary is reported instead of silently losing an update. Checking every region of one
    /// operation against the same summary also keeps those regions in agreement with each other.
    ///
    /// # Parameters
    ///
    ///   - `expected`: Allocation each declared output was predicted to denote, in region output order.
    ///   - `operation`: Name of the operation being rewritten, used in the diagnostic.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the declared outputs of this region denote different
    /// allocations.
    #[inline]
    pub fn validate_predicted_output_allocations(
        &self,
        expected: &[Option<ReferenceDischargeAllocationId>],
        operation: &str,
    ) -> Result<(), ProgramError> {
        if self.output_allocations != expected {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{operation}` attaches a region whose outputs do not denote the references its state \
                 widening expected",
            )));
        }
        Ok(())
    }

    /// Validates that this [`Region`](crate::Region) mutated only allocations contained in `published`. A structured
    /// rule decides which final states its rebuilt regions publish from a summary computed before the region is
    /// rebuilt. This function holds that decision to the mutations the rebuild actually performed, so a summary that
    /// under-reports what its operation does is reported here instead of surfacing later as a lost update.
    ///
    /// # Parameters
    ///
    ///   - `published`: Allocations whose final state the rule publishes from this region.
    ///   - `operation`: Name of the operation being rewritten, used in the diagnostic.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] naming the first allocation this region mutated that `published`
    /// does not contain.
    #[inline]
    pub fn validate_predicted_mutations(
        &self,
        published: &[ReferenceDischargeAllocationId],
        operation: &str,
    ) -> Result<(), ProgramError> {
        for allocation in &self.mutated_allocations {
            if !published.contains(allocation) {
                return Err(ProgramError::MalformedProgram(format!(
                    "operation `{operation}` mutated {allocation} in an attached region that its state widening \
                     did not predict",
                )));
            }
        }
        Ok(())
    }
}

/// Transitive reference-access summary of a [`Region`](crate::Region) closure, expressed in the caller allocations
/// its boundary names. This is the analysis a structured rule needs before it can size its state boundary, and it is
/// derived by the shared [`ReferenceAnalysis`] traversal from generic operation effects and region provenance. Unlike
/// cached structural analysis, it substitutes this caller's allocation bindings before validating reference identities
/// and analyzes each attachment under its own capture scope. Allocations created inside the closure are deliberately
/// absent as they belong to no caller and cross no boundary.
///
/// The summary separates reachability from semantic access. The reached set holds every caller allocation the closure's
/// replay must be able to resolve, including a capture constant that is only rematerialized and passed along, and is
/// what sizes the state boundary through [`boundary_widening`](ReferenceDischargeContext::boundary_widening).
/// [`accessed_allocations`](Self::accessed_allocations) and [`access_modes`](Self::access_modes) hold only the
/// allocations the closure semantically accesses, which is what region access policies validate. Sizing a boundary
/// from the accessed allocations would under-thread merely forwarded captures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReferenceDischargeRegionSummary {
    /// Refer to the documentation of [`Self::reached_allocations`].
    reached_allocations: BTreeSet<ReferenceDischargeAllocationId>,

    /// Every caller allocation the closure accesses, mapped to its exact non-consuming access modes. Refer to the
    /// documentation of [`Self::accessed_allocations`] and [`Self::access_modes`] for more information.
    accessed_allocations: BTreeMap<ReferenceDischargeAllocationId, BTreeSet<ReferenceAccessMode>>,

    /// Refer to the documentation of [`Self::output_allocations`].
    output_allocations: Vec<Option<ReferenceDischargeAllocationId>>,
}

impl ReferenceDischargeRegionSummary {
    /// Creates a new [`ReferenceDischargeRegionSummary`] summarizing the caller allocations that `region` reaches,
    /// accesses, and returns, including its nested computation [`Region`](crate::Region)s. The region is attached
    /// to `operation` at `region_index`.
    ///
    /// Structured discharge rules use this summary to decide which references or immutable allocation states must cross
    /// the rewritten boundary and which final states must be returned. A captured reference that is merely passed to
    /// another operation is reachable without being read or written. Such a reference still needs a boundary binding,
    /// but contributes no semantic access mode.
    ///
    /// The shared [`ReferenceAnalysis`] traversal uses [`Operation::effects`], [`Operation::input_region_provenance`],
    /// and [`Operation::output_region_provenance`] to follow allocations and aliases. An output constrained by
    /// [`Operation::reference_output_identity_input`] must agree with every region output it forwards. Allocations
    /// created within the closure retain their identities while nested boundaries are checked, then are omitted from
    /// this caller-facing summary. In particular, allocating a reference in an outer region does not exempt its
    /// accesses in a nested region from [`Operation::allows_reference_access_through_region_input`]. A region may
    /// consume its own allocation, but cannot consume a reference supplied by its parent or return a nested region's
    /// fresh allocation through that region's boundary.
    ///
    /// Only [`RegionRole::Computation`](crate::RegionRole::Computation) regions contribute to the summary. Dormant
    /// [`RegionRole::Rule`](crate::RegionRole::Rule) regions are inputs to later transforms. Those transforms bind and
    /// validate their reference inputs separately. [`Operation::region_capture_input_count`] determines whether the
    /// region inherits `captures` or binds a fresh scope from its leading inputs. Reference constants used by an
    /// instruction or region output resolve through that scope. Unused constants contribute no reachability,
    /// matching [`RegionRef::interpret_with`].
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] the region is attached to, supplying its capture and access contracts.
    ///   - `region_index`: Position of the region among that operation's attached regions.
    ///   - `region`: [`Region`](crate::Region) whose computation closure is summarized.
    ///   - `inputs`: Caller allocation for every reference-typed region input, in input order. Non-reference inputs
    ///     must have [`None`]. Reference inputs must have [`Some`] allocation identity.
    ///   - `captures`: Capture scope of the region in which `operation` is applied.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` has the wrong length, or
    /// [`ProgramError::MalformedProgram`] for inconsistent input bindings, the attaching operation's
    /// capture prefix, or its access policy. Shared reference validation errors are preserved through
    /// [`ReferenceError::Analysis`](crate::ReferenceError::Analysis), including invalid nested scopes,
    /// output identities, views, escaping allocations, and consumption across region boundaries.
    pub fn new<V: Value, O: Operation<Type = V::Type>, Owner: Operation>(
        operation: &Owner,
        region_index: usize,
        region: RegionRef<'_, V, O>,
        inputs: &[Option<ReferenceDischargeAllocationId>],
        captures: &ReferenceDischargeCaptureScope,
    ) -> Result<Self, ProgramError> {
        check_count!("input", inputs, region.input_ids().len(), ProgramError);

        if let Some(input_index) = region.input_ids().iter().enumerate().find_map(|(index, input)| {
            (region.atoms()[input.index()].r#type().is_reference()
                && operation.input_region_provenance(region_index, index) == InputRegionProvenance::Local)
                .then_some(index)
        }) {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "`{}` constructs local reference input {} of region {}; preserving or rewriting this boundary \
                     requires its owning reference discharge rule",
                    operation.name(),
                    input_index,
                    region_index,
                ),
            });
        }

        // Public boundaries supply caller identities; source-local identities exist only during traversal.
        // Reject a missing reference binding rather than treating it as a locally allocated reference.
        if let Some((index, _)) = region.input_ids().iter().zip(inputs).enumerate().find(|(_, (input, allocation))| {
            region.atoms()[input.index()].r#type().is_reference() != allocation.is_some()
        }) {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge allocation binding for region `{}` input {} does not match its reference type",
                region.id(),
                index,
            )));
        }

        // Give each caller allocation one source-program representative. Repeated inputs and input/capture aliases
        // must share that representative before the analysis checks output identities, not merely in the final map.
        let mut roots = BTreeMap::new();
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(input_index, allocation)| {
                allocation.map(|allocation| {
                    *roots.entry(allocation).or_insert(ReferenceRoot::RegionInput { region: region.id(), input_index })
                })
            })
            .collect::<Vec<_>>();
        let capture_count = operation.region_capture_input_count(region_index);
        let captures = match capture_count {
            Some(count) => inputs.get(..count).ok_or_else(|| ProgramError::MalformedProgram(format!(
                "reference discharge cannot establish a capture prefix of {} for region `{}`, which declares {} inputs",
                count, region.id(), inputs.len(),
            )))?.to_vec(),
            None => {
                // Captures already represented by inputs need no scan. Otherwise, choose source constants for the
                // remaining caller allocations; the shared traversal determines which captures replay actually uses.
                if captures.allocations().iter().flatten().any(|allocation| !roots.contains_key(allocation)) {
                    region.computation_regions()
                        .flat_map(|nested| nested.atoms().iter().enumerate().map(move |(index, atom)| {
                            (ValueId::new(nested.id(), AtomId::new(index)), atom)
                        }))
                        .filter_map(|(value, atom)| {
                            let constant = atom.as_constant().filter(|constant| constant.r#type().is_reference())?;
                            let allocation = constant.capture_index()
                                .and_then(|index| captures.allocations().get(index).copied().flatten())?;
                            Some((allocation, value))
                        })
                        .for_each(|(allocation, value)| {
                            roots.entry(allocation).or_insert(ReferenceRoot::Constant { value });
                        });
                }
                captures.allocations().iter()
                    .map(|allocation| allocation.and_then(|allocation| roots.get(&allocation).copied()))
                    .collect()
            }
        };
        let summary = ReferenceAnalysis::summarize_boundary(region, &inputs, &captures, capture_count.unwrap_or(0))?;
        let allocations = roots.into_iter().map(|(allocation, root)| (root, allocation)).collect::<BTreeMap<_, _>>();

        // The shared traversal checks nested access policies and local allocation ownership. The attaching operation
        // is outside that traversal, so check its policy here, only for roots supplied by this caller.
        let accessed_allocations = summary
            .accesses
            .into_iter()
            .filter_map(|(root, modes)| allocations.get(&root).map(|allocation| (*allocation, modes)))
            .collect::<BTreeMap<_, _>>();
        if let Some((allocation, mode)) = accessed_allocations
            .iter()
            .flat_map(|(allocation, modes)| modes.iter().copied().map(move |mode| (*allocation, mode)))
            .find(|(_, mode)| !operation.allows_reference_access_through_region_input(region_index, *mode))
        {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` does not allow region {} to access {} with mode `{}`",
                operation.name(),
                region_index,
                allocation,
                mode,
            )));
        }

        Ok(Self {
            reached_allocations: summary
                .reached
                .into_iter()
                .filter_map(|root| allocations.get(&root).copied())
                .collect(),
            accessed_allocations,
            output_allocations: summary
                .outputs
                .into_iter()
                .map(|output| output.and_then(|root| allocations.get(&root).copied()))
                .collect(),
        })
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of every caller allocation the closure must be able to resolve
    /// while replaying, whether or not it is semantically accessed, in canonical allocation order.
    #[inline]
    pub fn reached_allocations(&self) -> impl '_ + Iterator<Item = ReferenceDischargeAllocationId> {
        self.reached_allocations.iter().copied()
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of every caller allocation the closure accesses,
    /// in canonical allocation order.
    #[inline]
    pub fn accessed_allocations(&self) -> impl '_ + Iterator<Item = ReferenceDischargeAllocationId> {
        self.accessed_allocations.keys().copied()
    }

    /// Returns the exact [`ReferenceAccessMode`] recorded for `allocation`, in [`ReferenceAccessMode`] declaration
    /// order. Returns an empty iterator when the closure does not access that allocation.
    #[inline]
    pub fn access_modes(
        &self,
        allocation: ReferenceDischargeAllocationId,
    ) -> impl '_ + Iterator<Item = ReferenceAccessMode> {
        self.accessed_allocations.get(&allocation).into_iter().flatten().copied()
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of the caller allocation each declared region output denotes,
    /// in output order. [`None`] represents either a non-reference value or a reference allocated inside the summarized
    /// closure. Neither denotes caller state. A declared output returning a discharged caller allocation already
    /// publishes its final state, so the rule need not add another output for that allocation. A preserved reference
    /// remains a reference output.
    #[inline]
    pub fn output_allocations(&self) -> &[Option<ReferenceDischargeAllocationId>] {
        self.output_allocations.as_slice()
    }

    /// Returns whether any statically reachable path through the closure writes or accumulates into `allocation`.
    /// An allocation the closure only reads is not mutated, which is the fact read-only pruning consults. This
    /// classification is intentionally conservative across structured control flow: a write operation in either branch
    /// of a conditional or in a loop body marks the allocation as mutated even when one execution takes the other
    /// branch or performs zero iterations. When discharge represents such an allocation as immutable state, its final
    /// state must be published through a declared or added output. Preserved references need no added state output.
    /// The state is unchanged at runtime when the mutating path does not execute. An allocation absent from the access
    /// summary returns `false`.
    #[inline]
    pub fn is_mutated(&self, allocation: ReferenceDischargeAllocationId) -> bool {
        self.access_modes(allocation).any(|mode| {
            matches!(
                mode,
                ReferenceAccessMode::Write
                    | ReferenceAccessMode::ReadWrite
                    | ReferenceAccessMode::Accumulate
                    | ReferenceAccessMode::AtomicAccumulate,
            )
        })
    }

    /// Adds the reached allocations and [`ReferenceAccessMode`]s from `other` to this
    /// [`ReferenceDischargeRegionSummary`], without duplicating either. Structured rules use the union to construct a
    /// boundary that supports every attached computation region. Reachability alone does not imply an immutable state
    /// carry: preserved allocations cross as references.
    ///
    /// This summary's declared output allocations remain unchanged because they describe its own region's output
    /// positions. For example, merging two condition branches combines their accesses but retains the first branch's
    /// output list; the rule must separately validate that the other rebuilt branch has compatible output allocations.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.reached_allocations.extend(other.reached_allocations.iter().copied());
        for (allocation, modes) in &other.accessed_allocations {
            self.accessed_allocations.entry(*allocation).or_default().extend(modes.iter().copied());
        }
    }
}

/// Widening facts that a structured reference discharge rule computes from a [`ReferenceDischargeRegionSummary`]
/// through [`ReferenceDischargeContext::boundary_widening`], and that every symmetric structured rewrite shares. The
/// threaded allocations are the discharged references that cross the rebuilt boundary as immutable state, the entering
/// allocations gain added boundary positions because no declared position already carries them, and the published
/// allocations are the threaded allocations whose final states the rebuilt regions must return. An entering preserved
/// reference crosses at its added position as the destination reference it already denotes, so it belongs to neither
/// the threaded nor the published set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceDischargeBoundaryWidening {
    /// Refer to the documentation of [`Self::threaded`].
    threaded: BTreeSet<ReferenceDischargeAllocationId>,

    /// Refer to the documentation of [`Self::entering`].
    entering: Vec<ReferenceDischargeAllocationId>,

    /// Refer to the documentation of [`Self::published`].
    published: Vec<ReferenceDischargeAllocationId>,
}

impl ReferenceDischargeBoundaryWidening {
    /// Returns the discharged allocations that the region closures reach and that therefore cross the rebuilt boundary
    /// as immutable state, in canonical allocation order.
    #[inline]
    pub fn threaded(&self) -> &BTreeSet<ReferenceDischargeAllocationId> {
        &self.threaded
    }

    /// Returns the reached allocations that gain added boundary positions because no declared position already carries
    /// them, in canonical allocation order. A discharged allocation enters as immutable state and a preserved
    /// allocation enters as its destination reference.
    #[inline]
    pub fn entering(&self) -> &[ReferenceDischargeAllocationId] {
        self.entering.as_slice()
    }

    /// Returns the threaded allocations that some region closure mutates and whose final states the rebuilt regions
    /// must therefore publish, in canonical allocation order.
    #[inline]
    pub fn published(&self) -> &[ReferenceDischargeAllocationId] {
        self.published.as_slice()
    }
}

/// [`Type`] capability naming the canonical [`ReferenceDischargePolicy`] of a type family. Generic callers can use
/// this associated policy when they do not need an operation-family-specific policy. The explicitly parameterized
/// [`Program`] discharge functions also accept other policies over the same type family, so downstream operation
/// families can supply their own reference transforms without replacing that type family.
pub trait ReferenceDischargeableType: Type {
    /// Canonical [`ReferenceDischargePolicy`] of this type family.
    type Policy: Copy + Clone + Debug;
}

/// Trait that defines how a [`ReferenceType`] family reads and updates immutable state during reference discharge.
/// Reference discharge replaces mutable references with explicitly threaded immutable values. This policy supplies
/// the family-specific pieces of that rewrite like the referent type, the metadata describing which part of a complete
/// value a reference denotes, and the functions that apply that metadata. Discharge paths that cross a type boundary
/// require the destination type family to embed referent and reference types through [`From`] conversions and to
/// recognize reference types through borrowed [`TryFrom`] conversions. Those are the same canonical conversions that
/// reference operation type inference uses, so the policy defines no conversion path of its own.
///
/// `C` is the destination [`Domain`] into which discharge writes. Implementations should normally remain generic over
/// compatible destination domains so that the same policy can serve eager and tracing contexts. Ordered accumulation is
/// intentionally separate in [`ReferenceAccumulationPolicy`] because not every reference family supports it.
pub trait ReferenceDischargePolicy<C: Domain> {
    /// Referent [`Type`] family of this reference family.
    type Referent: Type;

    /// Reference transforms supported by this policy, including the types of their dynamic inputs.
    type Transform: ReferenceTransform<Type = C::Type, Referent = Self::Referent>;

    /// Metadata describing which part of a complete stored value a [`Reference`](crate::Reference) denotes.
    /// A reference family with no transforms can use a unit-like alias whose application is the identity function.
    type Alias: Clone + Debug;

    /// Returns the storage alias for a complete value with the provided referent [`Type`]. Allocation and
    /// entry-boundary binding assign this alias to each new complete-value handle. This is infallible by design.
    /// Validating a referent type is type inference's job, and constructing the identity alias of an already-valid
    /// referent is total.
    fn storage_alias(referent: &Self::Referent) -> Self::Alias;

    /// Applies an access's transforms to the portion of an allocation described by `alias`. The default implementation
    /// serves reference families without transforms and returns `alias` unchanged for an empty path while rejecting any
    /// transforms or dynamic inputs.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context containing the values that bind the transforms' dynamic inputs.
    ///   - `alias`: Existing portion of the allocation, before applying this access's transforms.
    ///   - `transforms`: Transforms applied in order, starting from `alias`.
    ///   - `bindings`: Dynamic inputs in transform order, with the count required by each transform.
    fn apply_transforms(
        _context: &C,
        alias: &Self::Alias,
        transforms: &[Self::Transform],
        bindings: &[C::Value],
    ) -> Result<Self::Alias, ProgramError> {
        if !transforms.is_empty() || !bindings.is_empty() {
            return Err(ProgramError::UnsupportedOperation {
                message: "reference discharge policy does not support reference transforms".to_owned(),
            });
        }
        Ok(alias.clone())
    }

    /// Returns the value that a [`Reference`](crate::Reference) with `alias` reads from `current`. If `alias` describes
    /// a view into the stored value (e.g., a slice of an array), this function returns only that view. Otherwise, it
    /// returns the complete stored value.
    ///
    /// # Parameters
    ///
    ///   - `context`: Destination context in which any values or operations needed for the read are created.
    ///   - `current`: Complete value currently stored for the reference.
    ///   - `alias`: Describes whether the reference reads all of `current` or a view into it.
    fn read(context: &C, current: &C::Value, alias: &Self::Alias) -> Result<C::Value, ProgramError>;

    /// Returns the complete value that should be stored after a reference with `alias` writes `replacement`. If `alias`
    /// describes a view into the stored value (e.g., a slice of an array), this function replaces only that view and
    /// preserves the rest of `current`.
    ///
    /// # Parameters
    ///
    ///   - `context`: Destination context in which any values or operations needed for the write are created.
    ///   - `current`: Complete value currently stored for the reference.
    ///   - `replacement`: New value to write through the reference.
    ///   - `alias`: Describes whether the reference writes all of `current` or a view into it.
    fn write(
        context: &C,
        current: &C::Value,
        replacement: C::Value,
        alias: &Self::Alias,
    ) -> Result<C::Value, ProgramError>;

    /// Replaces the value of a reference with `replacement` and returns `(previous, updated)`. `previous` is the value
    /// read through the reference before the swap. `updated` is the complete value that should be stored afterward. If
    /// `alias` describes a view into the stored value (e.g., a slice of an array), `updated` preserves the parts of
    /// `current` outside that view.
    ///
    /// The default implementation calls [`Self::read`] followed by [`Self::write`]. Policies may override it when they
    /// can compute both results more efficiently together.
    ///
    /// # Parameters
    ///
    ///   - `context`: Destination context in which any values or operations needed for the swap are created.
    ///   - `current`: Complete value currently stored for the reference.
    ///   - `replacement`: New value to swap into the reference.
    ///   - `alias`: Describes whether the reference swaps all of `current` or a view into it.
    fn swap(
        context: &C,
        current: &C::Value,
        replacement: C::Value,
        alias: &Self::Alias,
    ) -> Result<(C::Value, C::Value), ProgramError> {
        let previous = Self::read(context, current, alias)?;
        let successor = Self::write(context, current, replacement, alias)?;
        Ok((previous, successor))
    }
}

/// Trait that defines additive updates for [`ReferenceType`] families that support them. This contract is separate
/// because accumulation is optional and its destination requirements are family-specific. A family without this
/// implementation can still discharge read, write, and swap operations. However, attempting to discharge a
/// `reference_add_update` operation fails at compile time. An implementation may instead reject selected updates
/// with [`ProgramError::UnsupportedOperation`] when support depends on the particular reference.
pub trait ReferenceAccumulationPolicy<C: Domain>: ReferenceDischargePolicy<C> {
    /// Returns the complete value that should be stored after adding `update` to a reference with `alias`. If `alias`
    /// describes a view into the stored value (e.g., a slice of an array), this function updates only that view and
    /// preserves the rest of `current`.
    ///
    /// # Parameters
    ///
    ///   - `context`: Destination context in which any values or operations needed for the update are created.
    ///   - `current`: Complete value currently stored for the reference.
    ///   - `update`: Value to add through the reference.
    ///   - `alias`: Describes whether the reference updates all of `current` or a view into it.
    fn accumulate(
        context: &C,
        current: &C::Value,
        update: C::Value,
        alias: &Self::Alias,
    ) -> Result<C::Value, ProgramError>;
}

/// Provides one [`Operation`] application with its replay position and with recursive reference discharge for the
/// [`Region`](crate::Region)s attached to it. [`RegionDriver`] supplies the structural region access, and this trait
/// adds the three functions that discharge rules need on top of it. Region-free applications expose a region count of
/// zero through the same contract.
pub trait ReferenceDischargeDriver<C: Domain, P: ReferenceDischargePolicy<C>>:
    RegionDriver<C::Constant, C::Operation>
{
    /// Returns the source [`Program`] location of the [`Operation`] application that is being discharged, or [`None`]
    /// when the application did not come from a replayed [`Instruction`](crate::Instruction). An allocation rule needs
    /// its own target to decide whether the caller selected it for discharge, so replaying a region through
    /// [`inline_region`](Self::inline_region) must supply the source program location of every instruction it replays.
    /// Returning [`None`] declares the allocation unnameable by any [`ReferenceDischargeTarget`] and therefore _always
    /// discharged_, silently ignoring the caller's partial discharge targets.
    fn source_instruction_id(&self) -> Option<InstructionId>;

    /// Discharges the attached region at `index` directly through `context` and returns its outputs. The discharged
    /// instructions are added to the destination program that `context` already owns, and every reference allocation
    /// the region reads or modifies belongs to the same environment as the surrounding operation.
    ///
    /// Use this function when the surrounding operation executes the region during the current rewrite and does not
    /// need to keep that region attached to the rewritten operation. The region discharges under the surrounding
    /// operation's capture scope, so it is valid only for a region that inherits that scope. The driver has no access
    /// to the operation and cannot check this; a rule whose region declares its own capture prefix through
    /// [`Operation::region_capture_input_count`], or that must retain the region on the rewritten operation,
    /// must use [`rebuild_region`](Self::rebuild_region) instead.
    ///
    /// # Parameters
    ///
    ///   - `context`: Active [`ReferenceDischargeContext`] whose destination [`Program`] and reference allocations
    ///     receive the [`Region`](crate::Region)'s rewritten instructions and state changes.
    ///   - `index`: Position of the attached [`Region`](crate::Region) in [`Operation`]-defined order.
    ///   - `inputs`: Values supplied to the [`Region`](crate::Region)'s inputs, in region input order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when this application has no region at `index`, and
    /// [`ProgramError::InvalidInputCount`] when `inputs` does not match the region's input boundary.
    /// It also propagates errors raised while discharging the region's instructions.
    fn inline_region(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        index: usize,
        inputs: Vec<ReferenceDischargeValue<C, P>>,
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>;

    /// Discharges the attached region at `index` into a new destination program and returns that program together with
    /// the reference-allocation information in [`ReferenceDischargeRegionResult`]. The new program uses a separate
    /// reference environment containing only the allocations named by `boundary`, so rebuilding the region does not
    /// modify the allocations in `context`.
    ///
    /// Use this function when the rewritten operation must keep the region attached. The operation's discharge rule
    /// supplies a [`ReferenceDischargeRegionBoundary`] describing how the caller's values and reference allocations
    /// enter and leave the rebuilt region. Rebuilding rejects mutated boundary views whose final states are not
    /// published. The rule validates the returned allocation facts, attaches the program to the rewritten operation,
    /// and updates the caller's allocations from that operation's outputs.
    ///
    /// This function and [`inline_region`](Self::inline_region) apply the same reference discharge rules to the
    /// region's instructions. The difference is where those instructions are written and where their reference
    /// allocations live: `inline_region` writes into `context` and updates its allocations directly, whereas this
    /// function returns a separate program and leaves `context` unchanged.
    ///
    /// # Parameters
    ///
    ///   - `context`: Active [`ReferenceDischargeContext`] supplying the current value or preserved reference for every
    ///     allocation named by `boundary`.
    ///   - `region`: Source [`Region`](crate::Region) supplied by this driver, or an operation-normalized region
    ///     preserving its source allocation and capture identities.
    ///   - `boundary`: Mapping between the source region's declared inputs and the reference-related inputs and outputs
    ///     required by the rebuilt region.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] or [`ProgramError::InvalidOutputCount`] when `boundary` does not
    /// match the region's declared boundary, and [`ProgramError::MalformedProgram`] when this application has no region
    /// at `index`, when an added allocation is also declared or is added twice, when a declared position and its
    /// allocation disagree on being a reference or on the reference type, when a boundary view is declared at a value
    /// position, is published for a preserved allocation, is mutated without publishing its final state, or enters
    /// beside a complete handle of its allocation, when an added input would land inside the region's capture prefix,
    /// or when the region returns an allocation that `boundary` did not provide or returns one through a view. It also
    /// propagates errors raised while discharging the region's instructions.
    fn rebuild_region(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        region: RegionRef<'_, C::Constant, C::Operation>,
        boundary: &ReferenceDischargeRegionBoundary,
    ) -> Result<ReferenceDischargeRegionResult<C::Constant, C::Operation>, ProgramError>;
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> ReferenceDischargeDriver<C, P> for EmptyRegionDriver {
    #[inline]
    fn source_instruction_id(&self) -> Option<InstructionId> {
        // A region-free application replays no instruction, and so its allocations have no selectable
        // source program location.
        None
    }

    #[inline]
    fn inline_region(
        &self,
        _context: &ReferenceDischargeContext<C, P>,
        _index: usize,
        _inputs: Vec<ReferenceDischargeValue<C, P>>,
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        Err(ProgramError::MalformedProgram("empty region driver cannot discharge a region".to_string()))
    }

    #[inline]
    fn rebuild_region(
        &self,
        _context: &ReferenceDischargeContext<C, P>,
        _region: RegionRef<'_, C::Constant, C::Operation>,
        _boundary: &ReferenceDischargeRegionBoundary,
    ) -> Result<ReferenceDischargeRegionResult<C::Constant, C::Operation>, ProgramError> {
        Err(ProgramError::MalformedProgram("empty region driver cannot rebuild a region".to_string()))
    }
}

/// [`ReferenceDischargeDriver`] scoped to one [`Operation`] application. It borrows the application's
/// [`AttachedRegions`], which preserve the operation-defined region order without materializing a region collection.
pub struct RecursiveReferenceDischargeDriver<'r, V: Value, O: Operation<Type = V::Type>> {
    /// Application-scoped [`AttachedRegions`].
    regions: &'r AttachedRegions<'r, V, O>,

    /// Source [`Program`] location of the [`Operation`] application, or [`None`] for an application
    /// that replays no [`Instruction`](crate::Instruction).
    source_instruction_id: Option<InstructionId>,
}

impl<'r, V: Value, O: Operation<Type = V::Type>> RecursiveReferenceDischargeDriver<'r, V, O> {
    /// Creates a new [`RecursiveReferenceDischargeDriver`].
    pub const fn new(regions: &'r AttachedRegions<'r, V, O>, source_instruction_id: Option<InstructionId>) -> Self {
        Self { regions, source_instruction_id }
    }
}

impl<V: Value, O: Operation<Type = V::Type>> RegionDriver<V, O> for RecursiveReferenceDischargeDriver<'_, V, O> {
    #[inline]
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, V, O>>
    where
        V: 'r,
        O: 'r,
    {
        self.regions.regions()
    }

    #[inline]
    fn region_count(&self) -> usize {
        self.regions.region_count()
    }

    #[inline]
    fn region(&self, index: usize) -> Result<RegionRef<'_, V, O>, ProgramError> {
        self.regions.region(index)
    }
}

// Recursive discharge replays the attached region one instruction at a time against the live environment, so an
// allocation created outside the region stays the same allocation inside it and the region's own allocations remain
// distinct. Constants lift into the destination through the parent, exactly as they do at the top level. The nested
// obligation is the one this crate's other structural transforms already carry: rebuilding a region needs the
// operations of this type family to discharge into a fresh trace of the same family as well as into the live
// destination. The requested reference type of a threaded allocation crosses that boundary, so the two policy
// instantiations must agree on their referent type system. Both obligations are stated here rather than on the
// per-operation rules on purpose. A rule that stated them would make the enum dispatcher's obligation graph circular,
// because the dispatcher's own predicate for a structured payload would then demand that the whole enum discharge into
// the destination whose "dischargeability" is what the graph is trying to establish.
impl<
    C: Context<
            Type: From<<P as ReferenceDischargePolicy<C>>::Referent>
                      + From<ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>>,
            Operation: ReferenceDischargeableOperation<C, P>
                           + ReferenceDischargeableOperation<TracingContext<C::Constant, C::Operation>, P>,
        >,
    P: ReferenceDischargePolicy<C>
        + ReferenceDischargePolicy<
            TracingContext<C::Constant, C::Operation>,
            Referent = <P as ReferenceDischargePolicy<C>>::Referent,
        >,
> ReferenceDischargeDriver<C, P> for RecursiveReferenceDischargeDriver<'_, C::Constant, C::Operation>
where
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
    for<'t> &'t ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>: TryFrom<&'t C::Type>,
{
    #[inline]
    fn source_instruction_id(&self) -> Option<InstructionId> {
        self.source_instruction_id
    }

    #[inline]
    fn inline_region(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        index: usize,
        inputs: Vec<ReferenceDischargeValue<C, P>>,
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        context.inline_region(self.region(index)?, inputs)
    }

    fn rebuild_region(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        region: RegionRef<'_, C::Constant, C::Operation>,
        boundary: &ReferenceDischargeRegionBoundary,
    ) -> Result<ReferenceDischargeRegionResult<C::Constant, C::Operation>, ProgramError> {
        // Rebuild the source region in a fresh trace with a fresh allocation environment. The caller and rebuilt region
        // can communicate only through the boundary described below: neither side can accidentally retain a handle or
        // value belonging to the other environment.
        let added_inputs = boundary.added_inputs();
        let added_outputs = boundary.added_outputs();
        check_count!("input", boundary.declared_inputs(), region.input_ids().len(), ProgramError);

        let source_input_types = region.input_types();
        let source_input_count = source_input_types.len();
        let source_output_count = region.output_ids().len();
        if added_inputs.position() > source_input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge inserts region state inputs at {} but region `{}` declares {} inputs",
                added_inputs.position(),
                region.id(),
                source_input_count,
            )));
        }

        let mut published_views = BTreeSet::new();
        let mut previous_position = 0;
        for group in added_outputs {
            if group.position() > source_output_count {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge inserts region state outputs at {} but region `{}` declares {} outputs",
                    group.position(),
                    region.id(),
                    source_output_count,
                )));
            }
            if group.position() < previous_position {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge output insertion positions for region `{}` are not in non-decreasing order",
                    region.id(),
                )));
            }
            previous_position = group.position();
            for output in group.sources() {
                if let ReferenceDischargeRegionOutput::View(position) = output {
                    if !matches!(
                        boundary.declared_inputs().get(*position),
                        Some(ReferenceDischargeRegionInput::View(_))
                    ) {
                        return Err(ProgramError::MalformedProgram(format!(
                            "reference discharge publishes input {} of region `{}` as a boundary view, but it \
                             is not a declared view input",
                            position,
                            region.id(),
                        )));
                    }
                    if !published_views.insert(*position) {
                        return Err(ProgramError::MalformedProgram(format!(
                            "reference discharge publishes boundary view input {} of region `{}` more than once",
                            position,
                            region.id(),
                        )));
                    }
                }
            }
        }

        // Added state may not land inside the region's own capture prefix. The rebuilt region keeps the prefix length
        // its operation declares, so a state input placed before the end of it would silently renumber the captures the
        // rebound operation still names.
        let capture_input_count = boundary.capture_input_count().unwrap_or(0);
        if added_inputs.position() < capture_input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge inserts region state inputs at {} but region `{}` declares a capture prefix of {}",
                added_inputs.position(),
                region.id(),
                capture_input_count,
            )));
        }

        // Every value, the region context, and the destination itself stay inside this block, because recovering the
        // rebuilt program below requires unique ownership of the destination's builder.
        let destination = TracingContext::<C::Constant, C::Operation>::new();
        let builder = destination.builder().clone();
        let (output_ids, output_allocations, mutated_allocations) = {
            // The region context inherits the caller's targets because a target names the same source program location
            // wherever the replay reaches it: an unselected allocation inside a rebuilt region survives there exactly
            // as it would have in the caller's own body.
            let region_context =
                ReferenceDischargeContext::<TracingContext<C::Constant, C::Operation>, P>::new_with_targets(
                    destination.clone(),
                    context.targets().clone(),
                );

            // A boundary view is region-local state, so a complete handle of the same allocation entering beside it
            // would neither observe the view's writes nor be observed by its reads.
            let mut declared_allocations = BTreeSet::new();
            let mut view_allocations = BTreeSet::new();
            for input in boundary.declared_inputs() {
                match input {
                    ReferenceDischargeRegionInput::Value => {}
                    ReferenceDischargeRegionInput::Allocation(allocation) => {
                        declared_allocations.insert(*allocation);
                    }
                    ReferenceDischargeRegionInput::View(allocation) => {
                        view_allocations.insert(*allocation);
                    }
                }
            }
            if let Some(allocation) = view_allocations.intersection(&declared_allocations).next() {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge passes {} into region `{}` both as a complete handle and as a boundary view",
                    allocation,
                    region.id(),
                )));
            }
            declared_allocations.extend(view_allocations);
            let mut added_allocations = BTreeSet::new();
            for allocation in added_inputs.sources() {
                if declared_allocations.contains(allocation) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "reference discharge adds {} to region `{}`, which already carries it at a declared input",
                        allocation,
                        region.id(),
                    )));
                }
                if !added_allocations.insert(*allocation) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "reference discharge adds {} to region `{}` more than once",
                        allocation,
                        region.id(),
                    )));
                }
            }

            // Caller and rebuilt-region allocations live in different environments, so explicit directional maps are
            // the only correspondence between them. Repeated declared positions may intentionally alias one caller
            // allocation, while synthesized state positions were already proven unique (and disjoint from the declared
            // allocations) above. The caller-to-region map is ordered because the mutation-reconciliation loop below
            // iterates it fallibly, and diagnostics must not depend on hash order.
            let mut caller_to_region_allocations =
                BTreeMap::<ReferenceDischargeAllocationId, ReferenceDischargeAllocationId>::new();
            let mut region_to_caller_allocations =
                HashMap::<ReferenceDischargeAllocationId, ReferenceDischargeAllocationId>::new();
            let mut thread = |allocation: ReferenceDischargeAllocationId| -> Result<
                ReferenceDischargeValue<TracingContext<C::Constant, C::Operation>, P>,
                ProgramError,
            > {
                let r#type = context.allocation_entry(allocation)?.r#type.clone();
                let discharged = context.is_allocation_discharged(allocation)?;
                let input_type: C::Type =
                    if discharged { r#type.referent().clone().into() } else { r#type.clone().into() };
                let input = destination.input(input_type);
                if let Some(region_allocation) = caller_to_region_allocations.get(&allocation).copied() {
                    return region_context.allocation_reference(region_allocation).map(ReferenceDischargeValue::from);
                }
                let region_reference = if discharged {
                    region_context.bind_discharged(r#type, input)?
                } else {
                    region_context.bind_preserved(r#type, input)?
                };
                let region_allocation = region_reference.allocation_id();
                caller_to_region_allocations.insert(allocation, region_allocation);
                region_to_caller_allocations.insert(region_allocation, allocation);
                Ok(ReferenceDischargeValue::from(region_reference))
            };

            // Only the declared positions are replayed. An added region input occupies a destination boundary position
            // and a caller instruction input position, but the source region's body never named it and so cannot
            // consume it. A preserved allocation occupies an added position only when an inherited capture is
            // returned without a declared instruction input.
            let mut declared = Vec::with_capacity(source_input_count);
            let mut view_inputs = Vec::new();
            for position in 0..=source_input_count {
                if position == added_inputs.position() {
                    for allocation in added_inputs.sources() {
                        thread(*allocation)?;
                    }
                }
                let (Some(source_type), Some(input)) =
                    (source_input_types.get(position), boundary.declared_inputs().get(position))
                else {
                    continue;
                };
                declared.push(match input {
                    ReferenceDischargeRegionInput::Value => {
                        if <&ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>>::try_from(source_type).is_ok()
                        {
                            return Err(ProgramError::MalformedProgram(format!(
                                "reference discharge declares reference input {} of region `{}` without an allocation",
                                position,
                                region.id(),
                            )));
                        }
                        ReferenceDischargeValue::Value(destination.input(source_type.clone()))
                    }
                    ReferenceDischargeRegionInput::Allocation(allocation) => {
                        let Ok(source_reference_type) =
                            <&ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>>::try_from(source_type)
                        else {
                            return Err(ProgramError::MalformedProgram(format!(
                                "reference discharge assigns {} to value input {} of region `{}`",
                                allocation,
                                position,
                                region.id(),
                            )));
                        };
                        let allocation_type = context.allocation_entry(*allocation)?.r#type.clone();
                        if &allocation_type != source_reference_type {
                            return Err(ProgramError::MalformedProgram(format!(
                                "reference discharge assigns {} of type `{}` to input {} of region `{}` \
                                 with reference type `{}`",
                                allocation,
                                allocation_type,
                                position,
                                region.id(),
                                source_reference_type,
                            )));
                        }
                        thread(*allocation)?
                    }
                    ReferenceDischargeRegionInput::View(allocation) => {
                        let Ok(view_type) =
                            <&ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>>::try_from(source_type)
                        else {
                            return Err(ProgramError::MalformedProgram(format!(
                                "reference discharge assigns a boundary view of {} to value input {} of region `{}`",
                                allocation,
                                position,
                                region.id(),
                            )));
                        };

                        // The view is typed by the region input itself rather than by the caller allocation, and it
                        // corresponds to no caller allocation, so it is not threaded. A discharged view is fresh
                        // region-local state initialized from the region's input value, whose final state leaves only
                        // through requested view outputs, and a preserved view replays through the destination
                        // reference the region receives.
                        if context.is_allocation_discharged(*allocation)? {
                            let input = destination.input(view_type.referent().clone().into());
                            let reference = region_context.bind_discharged(view_type.clone(), input)?;
                            view_inputs.push((position, reference.allocation_id()));
                            ReferenceDischargeValue::from(reference)
                        } else {
                            if published_views.contains(&position) {
                                return Err(ProgramError::MalformedProgram(format!(
                                    "reference discharge publishes the boundary view of preserved {} at input {} of \
                                     region `{}`",
                                    allocation,
                                    position,
                                    region.id(),
                                )));
                            }
                            let input = destination.input(source_type.clone());
                            ReferenceDischargeValue::from(region_context.bind_preserved(view_type.clone(), input)?)
                        }
                    }
                });
            }

            // The rebuilt region discharges under a scope naming only its own allocations, so its isolated environment
            // also covers capture-scoped references. A region declaring its own capture prefix reads that prefix from
            // its threaded declared inputs, while every other region inherits the caller's scope mapped onto the region
            // allocations corresponding to its caller allocations. A caller allocation the boundary did not thread
            // binds nothing. Discharged capture accesses and outputs enter as state, while a preserved capture-scoped
            // output enters as its destination reference, so both representations bind region allocations before the
            // inherited scope is established.
            let declared_region_allocations = declared
                .iter()
                .map(|input| match input {
                    ReferenceDischargeValue::Value(_) => None,
                    ReferenceDischargeValue::Reference(reference) => Some(reference.allocation_id()),
                })
                .collect::<Vec<_>>();
            let region_captures = match boundary.capture_input_count() {
                Some(count) => {
                    context.captures().nested_scope(Some(count), declared_region_allocations.as_slice(), region.id())?
                }
                None => {
                    let inherited = context.captures().with_allocations(
                        context
                            .captures()
                            .allocations()
                            .iter()
                            .map(|allocation| {
                                allocation.and_then(|caller| caller_to_region_allocations.get(&caller).copied())
                            })
                            .collect(),
                    );
                    inherited.nested_scope(None, declared_region_allocations.as_slice(), region.id())?
                }
            };
            let region_context = region_context.with_captures(region_captures);

            let outputs = region_context.inline_region(region, declared)?;
            check_count!("output", outputs, source_output_count, ProgramError);
            let mut output_ids = Vec::with_capacity(
                source_output_count + added_outputs.iter().map(|group| group.sources().len()).sum::<usize>(),
            );
            let mut output_allocations = Vec::with_capacity(source_output_count);
            let mut groups = added_outputs.iter().peekable();
            for position in 0..=source_output_count {
                // Input declarations describe entering state; only these output groups decide what is published.
                // Multiple groups at one source position retain their requested order.
                while groups.peek().is_some_and(|group| group.position() == position) {
                    for output in groups.next().unwrap().sources() {
                        let region_allocation = match output {
                            ReferenceDischargeRegionOutput::Allocation(allocation) => {
                                caller_to_region_allocations.get(allocation).copied().ok_or_else(|| {
                                    ProgramError::MalformedProgram(format!(
                                        "reference discharge publishes {} from region `{}` without threading it in",
                                        allocation,
                                        region.id(),
                                    ))
                                })?
                            }
                            ReferenceDischargeRegionOutput::View(input) => {
                                // Requested positions were validated before replay, and preserved views rejected
                                // while binding inputs. Each requested view therefore has discharged local state.
                                let (_, allocation) =
                                    view_inputs.iter().find(|(position, _)| position == input).unwrap();
                                *allocation
                            }
                        };
                        output_ids.push(
                            region_context
                                .boundary_value(&ReferenceDischargeValue::Reference(
                                    region_context.allocation_reference(region_allocation)?,
                                ))?
                                .atom_id()?,
                        );
                    }
                }
                let Some(output) = outputs.get(position) else {
                    continue;
                };
                match output {
                    ReferenceDischargeValue::Value(value) => {
                        output_allocations.push(None);
                        output_ids.push(value.atom_id()?);
                    }
                    ReferenceDischargeValue::Reference(reference) => {
                        // A reference-typed region output publishes its allocation at that exact position (i.e., a
                        // discharged reference's current state and a preserved reference's own reference), and the
                        // owning rule maps it back onto the caller allocation through `output_allocations`. An
                        // allocation the caller did not thread has nowhere to be published, which is how a region-local
                        // allocation is stopped from escaping through the boundary.
                        let caller =
                            region_to_caller_allocations.get(&reference.allocation_id()).copied().ok_or_else(|| {
                            ProgramError::MalformedProgram(format!(
                                "reference discharge cannot publish {} from region `{}`, whose caller did not thread \
                                 that allocation",
                                reference.allocation_id(),
                                region.id(),
                            ))
                        })?;

                        output_allocations.push(Some(caller));
                        output_ids.push(match reference.preserved() {
                            Some(value) => value.atom_id()?,
                            None => region_context.discharged_state(reference.allocation_id())?.atom_id()?,
                        });
                    }
                }
            }

            // A boundary view owns region-local state. Every mutation must leave through an explicit view output,
            // because the caller cannot recover that state after the isolated environment is dropped.
            for (position, region_allocation) in &view_inputs {
                if region_context.is_mutated(*region_allocation)? && !published_views.contains(position) {
                    return Err(ProgramError::MalformedProgram(format!(
                        "reference discharge mutated the boundary view at input {position} of region `{}` without \
                         publishing its final state",
                        region.id(),
                    )));
                }
            }

            // Only threaded *state* can have been mutated. A preserved reference's writes replayed into the rebuilt
            // region as the operations the source performed, so there is no successor state for the caller to merge.
            let mut mutated_allocations = Vec::new();
            for (caller, region_allocation) in &caller_to_region_allocations {
                if region_context.is_allocation_discharged(*region_allocation)?
                    && region_context.is_mutated(*region_allocation)?
                {
                    mutated_allocations.push(*caller);
                }
            }
            (output_ids, output_allocations, mutated_allocations)
        };
        drop(destination);

        let input_count = source_input_count + added_inputs.sources().len();
        let output_count = output_ids.len();
        let builder = Rc::try_unwrap(builder).map_err(|_| ProgramError::EscapedProgramBuilder)?.into_inner();
        let program = builder.build(output_ids, vec![Placeholder; input_count], vec![Placeholder; output_count])?;
        Ok(ReferenceDischargeRegionResult { program, output_allocations, mutated_allocations })
    }
}

/// Represents [`Operation`]s that can be discharged (i.e., rewritten so that the references they touch become explicit
/// immutable state).
///
/// The trait is parameterized by the destination [`Domain`] `C` that owns the rewritten values and by the
/// [`ReferenceDischargePolicy`] `P` naming the reference type family being discharged. Every rule receives the active
/// [`ReferenceDischargeContext`], which owns the allocation environment, plus a [`ReferenceDischargeDriver`] exposing
/// the application's replay position and attached regions.
///
/// Reference primitives implement their own rewrites (e.g., an allocation binds a fresh allocation, a read/write access
/// acts on the allocation's current state through the policy's alias mechanics, and a freeze yields the current state
/// and unbinds the allocation). Structured operations implement their own boundary widening, because widening is a
/// property of what the operation does with its regions and therefore belongs to the operation. Everything else replays
/// as-is over rewritten inputs. The system is consequently open over primitives: a third-party operation family
/// participates by implementing this trait, with no companion declaration surface beyond the generic
/// [`Operation::effects`] and region-provenance hooks it already implements.
///
/// Access rules see only _discharged_ allocations. When partial discharge preserves an allocation, the dispatch path
/// replays every region-free, access-only application over it verbatim before rule dispatch, so an access rule never
/// needs a preserved branch of its own. Allocation rules handle preservation themselves by consulting the replay
/// position against the selected targets and binding either explicit state or the replayed destination reference.
///
/// `C` is bounded by [`Domain`] rather than [`Context`] for the same reason as with
/// [`InterpretableOperation`](crate::InterpretableOperation): the destination context's own binding contract is
/// established in terms of its operation family's rules, so reaching [`Context`] through this trait would make that
/// obligation recursive. Implementations bound `C` by the value and conversion capabilities their rewrite actually
/// uses, and higher-order rules request nested work through their driver rather than carrying a bound stating that
/// their own operation family is dischargeable, which is what keeps an operation enum's bound graph finite.
///
/// The super-trait is `Operation<Type = C::Type>`, so a payload whose [`Operation::Type`] disagrees with `C::Type`
/// cannot implement the rule for `C`, and every `O: ReferenceDischargeableOperation<C, P>` bound elaborates to that
/// equality without restating it. Bounds whose domain is itself built from `Self` state the domain's type as an
/// assumption rather than restating the operation's type. Refer to the documentation of
/// [`BatchableOperation`](crate::BatchableOperation) for the trait-solver limitations behind that rule.
pub trait ReferenceDischargeableOperation<C: Domain, P: ReferenceDischargePolicy<C>>:
    Operation<Type = C::Type>
{
    /// Rewrites this [`Operation`] application so that the references it touches become explicit immutable state,
    /// and returns the [`ReferenceDischargeValue`]s its outputs produce.
    ///
    /// # Parameters
    ///
    ///   - `context`: Active discharge context owning the allocation environment, through whose
    ///     [`ReferenceDischargeContext::parent`] the rewritten work is bound.
    ///   - `driver`: Application-scoped [`ReferenceDischargeDriver`] exposing the replay position and any attached
    ///     [`Region`](crate::Region)s.
    ///   - `inputs`: Carrier [`ReferenceDischargeValue`]s supplied as this application's inputs,
    ///     in [`Operation`]-defined order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError`] when this application cannot be rewritten because an input is of the wrong kind,
    /// because the references its regions touch cannot be threaded through its boundary, or because the destination
    /// rejected the rewritten work.
    fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>;
}

/// Active state of a reference discharge transform. Reference discharge interprets a source [`Program`] into a
/// destination [`Program`], one [`Region`](crate::Region) at a time through a [`ReferenceDischargeDriver`]. Each
/// replayed [`Instruction`](crate::Instruction) dispatches to its [`ReferenceDischargeableOperation`] implementation
/// with this context, and that implementation emits destination work through [`parent`](Self::parent).
///
/// Each source reference allocation is bound into this context exactly once. [`bind_discharged`](Self::bind_discharged)
/// records an allocation as explicit immutable state, while [`bind_preserved`](Self::bind_preserved) records the exact
/// destination reference value when partial discharge leaves the allocation intact. The allocation remains in that
/// representation for the rest of the transform. A [`ReferenceDischargeableOperation`] implementation rewrites
/// accesses through [`read_through`](Self::read_through), [`write_through`](Self::write_through),
/// [`swap_through`](Self::swap_through), and [`accumulate_through`](Self::accumulate_through), passing the operation's
/// transforms and bindings. Preserved accesses instead replay against their destination reference with those same
/// inputs and paths.
///
/// The allocation environment lives on the context rather than on flowing values because references carry identity:
/// several accesses can address different parts of the same allocation, and every one must observe the same current
/// state and liveness. Clones therefore share one environment. A structured rule that must rebuild an
/// attached region instead uses [`ReferenceDischargeDriver::rebuild_region`], which creates an isolated environment
/// and commits nothing here until the rule explicitly merges its outputs.
pub struct ReferenceDischargeContext<C: Domain, P: ReferenceDischargePolicy<C>> {
    /// Refer to the documentation of [`Self::parent`].
    parent: C,

    /// Allocation environment shared by every clone of this context.
    environment: Rc<RefCell<ReferenceDischargeEnvironment<P::Referent, C::Value>>>,

    /// Refer to the documentation of [`Self::captures`].
    captures: ReferenceDischargeCaptureScope,

    /// Refer to the documentation of [`Self::targets`].
    targets: ReferenceDischargeTargets,
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> ReferenceDischargeContext<C, P> {
    /// Creates a new [`ReferenceDischargeContext`] over `parent` that discharges every reference it reaches. The
    /// context starts with no live allocations or capture bindings. Capture bindings are populated while the program
    /// boundary is threaded because they refer to allocations created by this context. To request partial discharge,
    /// use [`Program::partially_discharge_references`](crate::Program::partially_discharge_references) instead of
    /// constructing a context directly; that function validates the targets against the program in which they were
    /// identified.
    #[inline]
    pub fn new(parent: C) -> Self {
        Self::new_with_targets(parent, ReferenceDischargeTargets::everything())
    }

    /// Creates a new [`ReferenceDischargeContext`] with an empty [`ReferenceDischargeEnvironment`] and an empty
    /// [`ReferenceDischargeCaptureScope`] over the provided destination context, discharging exactly the references
    /// named by `targets`.
    #[inline]
    pub(crate) fn new_with_targets(parent: C, targets: ReferenceDischargeTargets) -> Self {
        Self {
            parent,
            environment: Rc::new(RefCell::new(ReferenceDischargeEnvironment {
                id: ReferenceDischargeEnvironmentId::fresh(),
                allocations: Vec::new(),
            })),
            captures: ReferenceDischargeCaptureScope::default(),
            targets,
        }
    }

    /// Returns this [`ReferenceDischargeContext`] discharging under a different capture scope, sharing its allocation
    /// environment. An isolated region rebuild reaches its own scope this way because the temporary environment creates
    /// the allocations that scope binds only after its boundary is threaded.
    #[inline]
    pub fn with_captures(&self, captures: ReferenceDischargeCaptureScope) -> Self
    where
        C: Clone,
    {
        Self {
            parent: self.parent.clone(),
            environment: Rc::clone(&self.environment),
            captures,
            targets: self.targets.clone(),
        }
    }

    /// Returns the destination context that owns the discharged values and executes or stages the rewritten work.
    pub const fn parent(&self) -> &C {
        &self.parent
    }

    /// Returns the capture scope that this context discharges under, which binds the allocations named by the capture
    /// prefix of its scope. A region that inherits its parent's capture prefix discharges under the same scope, while a
    /// region rebuilt in isolation reconstructs the scope from its temporary environment.
    pub const fn captures(&self) -> &ReferenceDischargeCaptureScope {
        &self.captures
    }

    /// Returns the discharge targets that this transform rewrites into immutable state. Every allocation they omit is
    /// preserved. Every clone and every isolated region rebuild shares the targets unchanged, because a target names
    /// the same source program location wherever the replay reaches it.
    pub const fn targets(&self) -> &ReferenceDischargeTargets {
        &self.targets
    }

    /// Returns whether the allocation an [`Instruction`](crate::Instruction) performs was selected for discharge,
    /// which is what an allocation rule asks before deciding between a discharged reference and one that survives in
    /// the destination. An operation application that did not come from a replayed instruction (i.e., a region-free
    /// rule invocation through [`EmptyRegionDriver`]) has no source program location and is always discharged as no
    /// [`ReferenceDischargeTarget`] can name it, and so declining it would express nothing about the caller's choice.
    ///
    /// This is the only target query a rule ever makes. Whether an entry boundary allocation was selected is decided
    /// once, by the program-level entry point that threads the boundary, and no rule is in a position to ask it.
    ///
    /// # Parameters
    ///
    ///   - `source_instruction_id`: Source program location of the application, from
    ///     [`ReferenceDischargeDriver::source_instruction_id`].
    ///   - `output_index`: Output position at which the application defines the fresh allocation.
    #[inline]
    pub fn selects_internal(&self, source_instruction_id: Option<InstructionId>, output_index: usize) -> bool {
        source_instruction_id.is_none_or(|instruction| {
            self.targets.selects(ReferenceDischargeTarget::Internal { instruction, output_index })
        })
    }

    /// Returns whether one entry boundary allocation was selected for discharge.
    #[inline]
    pub(crate) fn selects_external(&self, source: ReferenceSource) -> bool {
        self.targets.selects(ReferenceDischargeTarget::External(source))
    }

    /// Returns whether `region_id` is marked as skipped so its body is copied verbatim without discharging it.
    #[inline]
    pub fn skips_region(&self, region_id: RegionId) -> bool {
        self.targets.skips_region(region_id)
    }

    /// Returns the complete current immutable state of one live discharged allocation. Operation rules normally use
    /// [`read`](Self::read) to observe the portion selected by a reference value. Structured operation implementations
    /// use this function when they must thread the allocation's complete state across a destination boundary.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` is unknown, belongs to another environment, has
    /// already been consumed, or was preserved rather than discharged.
    #[inline]
    pub fn discharged_state(&self, allocation: ReferenceDischargeAllocationId) -> Result<C::Value, ProgramError> {
        match &self.allocation_entry(allocation)?.state {
            ReferenceDischargeAllocationState::Discharged { current, .. } => Ok(current.clone()),
            ReferenceDischargeAllocationState::Preserved { .. } => Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {allocation}",
            ))),
        }
    }

    /// Sets the complete current state of one live discharged allocation. If `mutated` is `true`, this function also
    /// marks the allocation as mutated; passing `false` preserves its existing mutation status and never clears a prior
    /// mutation mark. Reference operation functions pass `true`. Structured boundary code passes its access summary
    /// because symmetric boundaries also return unchanged state for read-only allocations, which must not cause those
    /// allocations to publish hidden final-state outputs.
    ///
    /// # Parameters
    ///
    ///   - `allocation`: Live discharged allocation whose complete state is being set.
    ///   - `current`: New complete immutable state.
    ///   - `mutated`: Whether this transition should mark the allocation as mutated.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` is not a live discharged allocation or `current`
    /// does not carry its referent type.
    pub fn set_discharged_state(
        &self,
        allocation: ReferenceDischargeAllocationId,
        current: C::Value,
        mutated: bool,
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        // Validate before taking the mutable environment borrow so a type error leaves both the current state and its
        // mutation bit unchanged.
        let r#type = self.allocation_entry(allocation)?.r#type.clone();
        let expected: C::Type = r#type.referent().clone().into();
        let actual = current.r#type();
        if actual.as_ref() != &expected {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge state has type `{actual}` but allocation `{type}` requires `{expected}`",
            )));
        }
        match &mut self.environment.borrow_mut().entry_mut(allocation)?.state {
            ReferenceDischargeAllocationState::Discharged { current: state, mutated: previous_mutated } => {
                *state = current;
                *previous_mutated |= mutated;
                Ok(())
            }
            ReferenceDischargeAllocationState::Preserved { .. } => Err(ProgramError::MalformedProgram(format!(
                "reference discharge updated the state of preserved {allocation}",
            ))),
        }
    }

    /// Returns whether one live discharged allocation has been mutated during this transform. A direct write, swap, or
    /// accumulation marks the allocation as mutated. Structured operation implementations use this fact to publish only
    /// final states that the source program could have changed; read-only state need not become a hidden output.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` is unknown, belongs to another environment, has
    /// already been consumed, or was preserved rather than discharged.
    #[inline]
    pub fn is_mutated(&self, allocation: ReferenceDischargeAllocationId) -> Result<bool, ProgramError> {
        match &self.allocation_entry(allocation)?.state {
            ReferenceDischargeAllocationState::Discharged { mutated, .. } => Ok(*mutated),
            ReferenceDischargeAllocationState::Preserved { .. } => Err(ProgramError::MalformedProgram(format!(
                "reference discharge queried mutation of preserved {allocation}",
            ))),
        }
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of every allocation still live in this context, in binding order.
    /// Consumption retains the allocation's environment slot but removes its entry, so consumed allocations are omitted
    /// while the relative order of all remaining allocations stays stable.
    #[inline]
    pub fn live_allocation_ids(&self) -> Vec<ReferenceDischargeAllocationId> {
        let environment = self.environment.borrow();
        environment
            .allocations
            .iter()
            .enumerate()
            .filter(|(_, state)| state.is_some())
            .map(|(index, _)| ReferenceDischargeAllocationId { environment: environment.id, index })
            .collect()
    }

    /// Returns whether one live allocation is discharged rather than preserved. This function is useful when structured
    /// operation code has only an allocation ID and must choose whether to thread immutable state or a destination
    /// reference value.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` is unknown, belongs to another environment,
    /// or has already been consumed.
    #[inline]
    pub fn is_allocation_discharged(&self, allocation: ReferenceDischargeAllocationId) -> Result<bool, ProgramError> {
        Ok(matches!(&self.allocation_entry(allocation)?.state, ReferenceDischargeAllocationState::Discharged { .. }))
    }

    /// Returns an unviewed [`ReferenceDischargeReference`] denoting a live allocation already bound in this context.
    /// This function does not bind another allocation. Region threading and capture resolution use it to reconstruct
    /// the complete value reference associated with an allocation ID. A preserved allocation carries the exact
    /// destination reference originally supplied to [`bind_preserved`](Self::bind_preserved).
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` is unknown, belongs to another environment,
    /// or has already been consumed.
    pub fn allocation_reference(
        &self,
        allocation: ReferenceDischargeAllocationId,
    ) -> Result<ReferenceDischargeReference<C, P>, ProgramError> {
        let (r#type, binding) = {
            let entry = self.allocation_entry(allocation)?;
            let binding = match &entry.state {
                ReferenceDischargeAllocationState::Discharged { .. } => ReferenceDischargeBinding::Discharged,
                ReferenceDischargeAllocationState::Preserved { reference } => {
                    ReferenceDischargeBinding::Preserved { reference: reference.clone() }
                }
            };
            (entry.r#type.clone(), binding)
        };
        let alias = P::storage_alias(r#type.referent());
        Ok(ReferenceDischargeReference { allocation_id: allocation, r#type, alias, binding })
    }

    /// Returns an immutable borrow of one live [`ReferenceDischargeAllocationEntry`]. The returned guard keeps the
    /// allocation environment immutably borrowed. Callers should copy or clone the fields they need and let the guard
    /// drop before invoking any operation that may borrow the environment mutably.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` belongs to another environment, was never bound,
    /// or has already been consumed.
    fn allocation_entry(
        &self,
        allocation: ReferenceDischargeAllocationId,
    ) -> Result<Ref<'_, ReferenceDischargeAllocationEntry<P::Referent, C::Value>>, ProgramError> {
        let environment = self.environment.borrow();
        environment.entry(allocation)?;
        Ok(Ref::map(environment, |environment| {
            // The check above proved that this exact position exists and contains a live entry.
            environment.allocations[allocation.index].as_ref().unwrap()
        }))
    }

    /// Binds an allocation selected for discharge and returns its unviewed reference value. The allocation is fresh to
    /// this context even when it represents a reference that already existed at the source program's entry boundary.
    /// Its `initial` value becomes the immutable state exposed by [`discharged_state`](Self::discharged_state),
    /// observed through [`read`](Self::read), and transformed through [`write`](Self::write), [`swap`](Self::swap),
    /// and [`accumulate`](Self::accumulate).
    ///
    /// # Parameters
    ///
    ///   - `r#type`: [`ReferenceType`] of the allocation.
    ///   - `initial`: Destination value that becomes the allocation's initial immutable state.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `initial` does not carry the lifted referent type of `r#type`.
    pub fn bind_discharged(
        &self,
        r#type: ReferenceType<P::Referent>,
        initial: C::Value,
    ) -> Result<ReferenceDischargeReference<C, P>, ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        let expected: C::Type = r#type.referent().clone().into();
        let actual = initial.r#type();
        if actual.as_ref() != &expected {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge state has type `{actual}` but allocation `{type}` requires `{expected}`",
            )));
        }
        Ok(self.bind_allocation(
            r#type,
            ReferenceDischargeAllocationState::Discharged { current: initial, mutated: false },
            ReferenceDischargeBinding::Discharged,
        ))
    }

    /// Binds an allocation preserved by partial discharge and returns its reference value. The environment retains
    /// `reference` so structured boundaries can thread the allocation and accesses can replay over the same value.
    /// A preserved allocation never becomes discharged later in this transform.
    ///
    /// # Parameters
    ///
    ///   - `r#type`: [`ReferenceType`] of the allocation.
    ///   - `reference`: Destination reference-typed value denoting the allocation.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `reference` does not carry the reference type `r#type`.
    pub fn bind_preserved(
        &self,
        r#type: ReferenceType<P::Referent>,
        reference: C::Value,
    ) -> Result<ReferenceDischargeReference<C, P>, ProgramError>
    where
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t C::Type>,
    {
        let reference_type = reference.r#type();
        let actual = <&ReferenceType<P::Referent>>::try_from(reference_type.as_ref()).map_err(|_| {
            ProgramError::MalformedProgram(format!(
                "reference discharge preserved an allocation as `{reference_type}` which is not a reference type",
            ))
        })?;
        if actual != &r#type {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge preserved an allocation as `{actual}` but its handle exposes `{type}`",
            )));
        }
        Ok(self.bind_allocation(
            r#type,
            ReferenceDischargeAllocationState::Preserved { reference: reference.clone() },
            ReferenceDischargeBinding::Preserved { reference },
        ))
    }

    /// Inserts one validated allocation entry and returns its unviewed reference value. [`Self::bind_discharged`]
    /// validates the initial immutable state, while [`Self::bind_preserved`] validates the destination reference value,
    /// before calling this shared environment primitive.
    fn bind_allocation(
        &self,
        r#type: ReferenceType<P::Referent>,
        state: ReferenceDischargeAllocationState<C::Value>,
        binding: ReferenceDischargeBinding<C::Value>,
    ) -> ReferenceDischargeReference<C, P> {
        let alias = P::storage_alias(r#type.referent());
        let allocation = {
            // The environment owns the complete type and state even after every handle to this allocation disappears.
            // Keep the mutable borrow scoped to inserting that record; the returned handle carries only its identity.
            let mut environment = self.environment.borrow_mut();
            environment
                .allocations
                .push(Some(ReferenceDischargeAllocationEntry { r#type: r#type.clone(), state }));
            ReferenceDischargeAllocationId { environment: environment.id, index: environment.allocations.len() - 1 }
        };
        ReferenceDischargeReference { allocation_id: allocation, r#type, alias, binding }
    }

    /// Reads the complete current value of a discharged reference. Reference operation rules call this function only
    /// for discharged references. An access to a preserved reference must instead replay the source operation against
    /// [`ReferenceDischargeReference::preserved`].
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live, and propagates the policy's error
    /// when the alias cannot be applied. Reading a preserved reference through this function is rejected, because a
    /// preserved access must replay verbatim in the destination instead.
    #[inline]
    pub fn read(&self, reference: &ReferenceDischargeReference<C, P>) -> Result<C::Value, ProgramError> {
        self.read_through(reference, &[], &[])
    }

    /// Reads the part of a discharged reference addressed by `transforms`. The transforms are applied after the part
    /// that the reference itself denotes (i.e., its alias) through [`ReferenceDischargePolicy::apply_transforms`],
    /// so an access that carries a transform path reads only the elements it selects. [`read`](Self::read) is this
    /// function with an empty path. Like `read`, this function is only for discharged references. An access to a
    /// preserved reference must instead replay the source operation against [`ReferenceDischargeReference::preserved`].
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference that is read.
    ///   - `transforms`: Transforms applied in order after the reference's alias.
    ///   - `bindings`: Dynamic inputs of `transforms`, in transform order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the transforms or the resulting alias cannot be applied.
    pub fn read_through(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        transforms: &[P::Transform],
        bindings: &[C::Value],
    ) -> Result<C::Value, ProgramError> {
        let current = self.discharged_state(reference.allocation_id())?;
        let alias = P::apply_transforms(&self.parent, reference.alias(), transforms, bindings)?;
        P::read(&self.parent, &current, &alias)
    }

    /// Replaces the complete value of a discharged reference. The policy returns a complete successor state, which
    /// this function installs through [`set_discharged_state`](Self::set_discharged_state) and records as a mutation.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose value is replaced.
    ///   - `replacement`: New complete value of the reference.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the write cannot be applied.
    #[inline]
    pub fn write(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        replacement: C::Value,
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        self.write_through(reference, replacement, &[], &[])
    }

    /// Replaces the part of a discharged reference addressed by `transforms`. The transforms are applied after the
    /// reference's alias as in [`read_through`](Self::read_through), and the policy returns a complete successor state
    /// in which only that part is replaced. This function installs that state through
    /// [`set_discharged_state`](Self::set_discharged_state) and records it as a mutation.
    /// [`write`](Self::write) is this function with an empty path.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose addressed part is replaced.
    ///   - `replacement`: New value of the addressed part.
    ///   - `transforms`: Transforms applied in order after the reference's alias.
    ///   - `bindings`: Dynamic inputs of `transforms`, in transform order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the transforms cannot be applied or the write cannot be performed.
    pub fn write_through(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        replacement: C::Value,
        transforms: &[P::Transform],
        bindings: &[C::Value],
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        let allocation = reference.allocation_id();
        let current = self.discharged_state(allocation)?;
        let alias = P::apply_transforms(&self.parent, reference.alias(), transforms, bindings)?;
        let successor = P::write(&self.parent, &current, replacement, &alias)?;
        self.set_discharged_state(allocation, successor, true)
    }

    /// Replaces the complete value of a discharged reference and returns its previous contents. Like
    /// [`write`](Self::write), this function installs the policy's complete successor state and records a mutation.
    /// Unlike `write`, it also returns the value before replacement.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose value is replaced.
    ///   - `replacement`: New complete value of the reference.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the alias cannot be applied.
    #[inline]
    pub fn swap(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        replacement: C::Value,
    ) -> Result<C::Value, ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        self.swap_through(reference, replacement, &[], &[])
    }

    /// Replaces the part of a discharged reference addressed by `transforms` and returns its previous contents. Like
    /// [`write_through`](Self::write_through), this function installs the policy's complete successor state and
    /// records a mutation. Unlike `write_through`, it also returns the addressed part's value before replacement.
    /// [`swap`](Self::swap) is this function with an empty path.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose addressed part is replaced.
    ///   - `replacement`: New value of the addressed part.
    ///   - `transforms`: Transforms applied in order after the reference's alias.
    ///   - `bindings`: Dynamic inputs of `transforms`, in transform order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the transforms or the resulting alias cannot be applied.
    pub fn swap_through(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        replacement: C::Value,
        transforms: &[P::Transform],
        bindings: &[C::Value],
    ) -> Result<C::Value, ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        let allocation = reference.allocation_id();
        let current = self.discharged_state(allocation)?;
        let alias = P::apply_transforms(&self.parent, reference.alias(), transforms, bindings)?;
        let (previous, successor) = P::swap(&self.parent, &current, replacement, &alias)?;
        self.set_discharged_state(allocation, successor, true)?;
        Ok(previous)
    }

    /// Accumulates `update` into the complete value of a discharged reference. The policy returns a complete successor
    /// state, which this function installs and records as a mutation.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose value is updated.
    ///   - `update`: Value accumulated into the reference's complete value.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the alias cannot be applied. Whether the reference type family supports accumulation at all
    /// is a compile-time requirement expressed by the [`ReferenceAccumulationPolicy`] bound.
    #[inline]
    pub fn accumulate(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        update: C::Value,
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
        P: ReferenceAccumulationPolicy<C>,
    {
        self.accumulate_through(reference, update, &[], &[])
    }

    /// Accumulates `update` into the part of a discharged reference addressed by `transforms`. The transforms are
    /// applied after the reference's alias as in [`read_through`](Self::read_through), and the policy returns a
    /// complete successor state in which only that part is updated. This function installs that state and records
    /// it as a mutation. [`accumulate`](Self::accumulate) is this function with an empty path.
    ///
    /// # Parameters
    ///
    ///   - `reference`: Live discharged reference whose addressed part is updated.
    ///   - `update`: Value accumulated into the addressed part.
    ///   - `transforms`: Transforms applied in order after the reference's alias.
    ///   - `bindings`: Dynamic inputs of `transforms`, in transform order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved, and propagates the
    /// policy's error when the transforms or the resulting alias cannot be applied. Whether the reference type family
    /// supports accumulation at all is a compile-time requirement expressed by the [`ReferenceAccumulationPolicy`]
    /// bound.
    pub fn accumulate_through(
        &self,
        reference: &ReferenceDischargeReference<C, P>,
        update: C::Value,
        transforms: &[P::Transform],
        bindings: &[C::Value],
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
        P: ReferenceAccumulationPolicy<C>,
    {
        let allocation = reference.allocation_id();
        let current = self.discharged_state(allocation)?;
        let alias = P::apply_transforms(&self.parent, reference.alias(), transforms, bindings)?;
        let successor = P::accumulate(&self.parent, &current, update, &alias)?;
        self.set_discharged_state(allocation, successor, true)
    }

    /// Consumes a discharged allocation and returns its complete current immutable state. Consumption removes the
    /// allocation's live environment entry, so every later access reports a use-after-consume. It always yields the
    /// complete stored value; access transforms never produce reference values and cannot be consumed. For a preserved
    /// allocation, the replay path performs the destination operation first and then removes the corresponding live
    /// environment entry.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is not live or was preserved rather than
    /// discharged.
    pub fn consume(&self, reference: &ReferenceDischargeReference<C, P>) -> Result<C::Value, ProgramError> {
        let allocation = reference.allocation_id();
        self.allocation_entry(reference.allocation_id())?;
        if !self.is_allocation_discharged(allocation)? {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {allocation}",
            )));
        }
        match self.environment.borrow_mut().take(allocation)?.state {
            ReferenceDischargeAllocationState::Discharged { current, .. } => Ok(current),
            ReferenceDischargeAllocationState::Preserved { .. } => {
                // The preserved case was rejected before consuming the environment entry.
                unreachable!()
            }
        }
    }

    /// Summarizes the transitive reference accesses of a [`Region`](crate::Region) closure under this context's capture
    /// scope, in the terms of the caller allocations its boundary names. A structured rule calls this before it can
    /// size its state boundary. Refer to the documentation of [`ReferenceDischargeRegionSummary::new`] for the
    /// analysis, its parameters, and its errors.
    #[inline]
    pub fn region_summary<O: Operation>(
        &self,
        operation: &O,
        region_index: usize,
        region: RegionRef<'_, C::Constant, C::Operation>,
        inputs: &[Option<ReferenceDischargeAllocationId>],
    ) -> Result<ReferenceDischargeRegionSummary, ProgramError> {
        ReferenceDischargeRegionSummary::new(operation, region_index, region, inputs, self.captures())
    }

    /// Computes the symmetric [`ReferenceDischargeBoundaryWidening`] facts one structured rule needs from a
    /// [`ReferenceDischargeRegionSummary`] which consists of the discharged allocations threaded as state, every
    /// reached allocation gaining an added boundary position because no declared position already carries it, and the
    /// discharged subset whose successor states the rebuilt regions must publish.
    ///
    /// A closure needs an allocation threaded whenever its replay must be able to resolve that allocation, because
    /// it accesses it, returns it, or merely rematerializes a capture constant that denotes it. The threaded set is
    /// therefore the summary's reached allocations with the preserved allocations removed. A preserved reference
    /// survives in the destination as a reference value and crosses at its own declared input position, or at an
    /// added position as the destination reference it already denotes, exactly as the source passed it, so it needs
    /// no state carry, publishes no successor, and widens nothing.
    ///
    /// # Parameters
    ///
    ///   - `summary`: [`ReferenceDischargeRegionSummary`] of the closures the rewritten operation attaches,
    ///     in caller-allocation terms.
    ///   - `declared`: [`ReferenceDischargeAllocationId`]s of the allocations already crossing at declared boundary
    ///     positions, which therefore need no added position.
    ///
    /// # Errors
    ///
    /// Propagates the environment's error for the first reached allocation that is not live, which states whether the
    /// allocation was consumed, was never bound, or belongs to another environment.
    pub fn boundary_widening(
        &self,
        summary: &ReferenceDischargeRegionSummary,
        declared: &BTreeSet<ReferenceDischargeAllocationId>,
    ) -> Result<ReferenceDischargeBoundaryWidening, ProgramError> {
        let mut threaded = BTreeSet::new();
        for allocation in summary.reached_allocations() {
            if self.is_allocation_discharged(allocation)? {
                threaded.insert(allocation);
            }
        }
        let entering = summary.reached_allocations().filter(|allocation| !declared.contains(allocation)).collect();
        let published = threaded.iter().copied().filter(|allocation| summary.is_mutated(*allocation)).collect();
        Ok(ReferenceDischargeBoundaryWidening { threaded, entering, published })
    }

    /// Returns the [`ReferenceDischargeAllocationId`] denoted by `value`, or [`None`] when it is a non-reference value.
    /// Access transforms never produce reference values, so every reference value denotes a complete allocation and a
    /// state boundary carries that allocation's complete stored value. A preserved allocation is resolved like any
    /// other: it crosses the boundary as its existing reference at its declared position and needs no added state
    /// carry, so [`boundary_widening`](Self::boundary_widening) excludes it from the threaded allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the allocation is no longer live.
    pub fn boundary_allocation(
        &self,
        value: &ReferenceDischargeValue<C, P>,
    ) -> Result<Option<ReferenceDischargeAllocationId>, ProgramError> {
        let ReferenceDischargeValue::Reference(reference) = value else {
            return Ok(None);
        };
        let allocation = reference.allocation_id();
        self.allocation_entry(allocation)?;
        Ok(Some(allocation))
    }

    /// Returns the value used at a rewritten region boundary which is either the current immutable state of a
    /// discharged allocation, the destination reference of a preserved allocation, or the supplied non-reference value
    /// itself. This applies both to inputs passed into a rebuilt operation and to outputs publishing an allocation's
    /// final state.
    ///
    /// A discharged reference contributes its complete allocation state.
    /// Use [`boundary_allocation`](Self::boundary_allocation) to validate that a reference value's allocation
    /// is still live before constructing its boundary representation.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the value's allocation is not live.
    pub fn boundary_value(&self, value: &ReferenceDischargeValue<C, P>) -> Result<C::Value, ProgramError> {
        let reference = match value {
            ReferenceDischargeValue::Reference(reference) => reference,
            ReferenceDischargeValue::Value(value) => return Ok(value.clone()),
        };
        match reference.binding() {
            ReferenceDischargeBinding::Discharged => self.discharged_state(reference.allocation_id()),
            ReferenceDischargeBinding::Preserved { reference: value } => {
                // A preserved handle keeps its destination value after consumption, so resolve its allocation before
                // returning that value to the rebuilt boundary.
                self.allocation_entry(reference.allocation_id())?;
                Ok(value.clone())
            }
        }
    }

    /// Merges the boundary output that a rebuilt region returned for `allocation` back into that allocation. An
    /// allocation the widening threads as state receives `output` as its successor state, marked as mutated exactly
    /// when the summary reports a mutation. An allocation outside the threaded set survived as a reference and returned
    /// itself, so it has no successor state and `output` is ignored.
    ///
    /// # Parameters
    ///
    ///   - `summary`: [`ReferenceDischargeRegionSummary`] of the region closures, which states whether
    ///     `allocation` is mutated.
    ///   - `widening`: [`ReferenceDischargeBoundaryWidening`] computed from `summary`, which states whether
    ///     `allocation` is threaded as state.
    ///   - `allocation`: [`ReferenceDischargeAllocationId`] of the caller allocation that the boundary output denotes.
    ///   - `output`: Destination value the rebuilt operation returned at that boundary position.
    ///
    /// # Errors
    ///
    /// Propagates the liveness and type failures of [`set_discharged_state`](Self::set_discharged_state) that is
    /// invoked internally by this function.
    #[inline]
    pub fn merge_boundary_state(
        &self,
        summary: &ReferenceDischargeRegionSummary,
        widening: &ReferenceDischargeBoundaryWidening,
        allocation: ReferenceDischargeAllocationId,
        output: C::Value,
    ) -> Result<(), ProgramError>
    where
        C::Type: From<P::Referent>,
    {
        if widening.threaded().contains(&allocation) {
            self.set_discharged_state(allocation, output, summary.is_mutated(allocation))?;
        }
        Ok(())
    }

    /// Lifts a stored [`Program`] constant into a value that can flow through reference discharge. A non-reference
    /// constant is lifted by the destination [`Context`] and wrapped as a [`ReferenceDischargeValue::Value`]. A
    /// reference-typed constant instead names an existing capture binding. This function resolves that binding through
    /// the active capture scope and returns its [`ReferenceDischargeValue::Reference`]. It never creates another
    /// allocation for a captured reference. A reference-typed constant that the active capture scope does not resolve
    /// is rejected because no allocation in this context represents that reference. Allowing it to flow as an ordinary
    /// destination value would leave an untracked reference in the discharged program.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when a reference-typed constant does not resolve to an allocation or
    /// its declared reference type differs from the allocation's reference type. For a non-reference constant,
    /// propagates any error returned by the destination [`Context::lift`] function.
    pub fn lift(&self, constant: C::Constant) -> Result<ReferenceDischargeValue<C, P>, ProgramError>
    where
        C: Context,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t C::Type>,
    {
        let constant_type = constant.r#type();
        if let Ok(r#type) = <&ReferenceType<P::Referent>>::try_from(constant_type.as_ref()) {
            let Some(allocation) = self.captures.resolve(&constant) else {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge cannot lift a constant of reference type `{type}`; a reference enters a \
                     program through an input, a capture binding, or an allocation",
                )));
            };

            // A capture constant names the complete stored value its position binds, so a narrower declared type would
            // silently widen to the allocation's own value where the constant is used.
            let bound = self.allocation_entry(allocation)?.r#type.clone();
            if r#type != &bound {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge resolved a capture constant of reference type `{type}` to {allocation}, \
                     which carries the reference type `{bound}`",
                )));
            }
            return self.allocation_reference(allocation).map(ReferenceDischargeValue::from);
        }
        Ok(ReferenceDischargeValue::Value(self.parent.lift(constant)?))
    }

    /// Discharges a source [`Region`](crate::Region) directly through this context and returns its outputs. The
    /// rewritten [`Instruction`](crate::Instruction)s are added to the destination [`Program`] this context owns,
    /// and their reference accesses observe and update this context's allocation environment.
    ///
    /// This is the shared region replay functionality used both by [`ReferenceDischargeDriver::inline_region`] and
    /// while rebuilding a region in an isolated context. Those paths differ in the context they use, but apply the
    /// same discharge rules to the source instructions.
    ///
    /// # Parameters
    ///
    ///   - `region`: Source region to discharge.
    ///   - `inputs`: Values supplied to the region's inputs, in region input order.
    ///
    /// # Errors
    ///
    /// Propagates errors raised while lifting the region's constants, validating preserved reference accesses, or
    /// discharging its instructions.
    fn inline_region(
        &self,
        region: RegionRef<'_, C::Constant, C::Operation>,
        inputs: Vec<ReferenceDischargeValue<C, P>>,
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>
    where
        C: Context<
                Type: From<<P as ReferenceDischargePolicy<C>>::Referent>
                          + From<ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>>,
                Operation: ReferenceDischargeableOperation<C, P>
                               + ReferenceDischargeableOperation<TracingContext<C::Constant, C::Operation>, P>,
            >,
        P: ReferenceDischargePolicy<C>
            + ReferenceDischargePolicy<
                TracingContext<C::Constant, C::Operation>,
                Referent = <P as ReferenceDischargePolicy<C>>::Referent,
            >,
        TracingContext<C::Constant, C::Operation>:
            StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
        for<'t> &'t ReferenceType<<P as ReferenceDischargePolicy<C>>::Referent>: TryFrom<&'t C::Type>,
    {
        let mappings = RegionReplayMappings::new();
        let mut instruction_index = 0;
        region.interpret_with(
            inputs,
            |_, constant| self.lift(constant.clone()),
            |instruction, instruction_inputs| {
                let position = InstructionId::new(region.id(), instruction_index);
                instruction_index += 1;

                // Run the complete rewrite of one application (the preserved-access replay included) inside the source
                // instruction's recorded origin, so that every staged instruction records where it came from. Rules
                // stage their rewritten work through the destination parent, which is where the provenance state lives.
                self.parent().invoke_with_provenance_origin(instruction.provenance().clone(), || {
                    if instruction.regions().is_empty()
                        && let Some(outputs) =
                            self.replay_preserved_access(instruction.operation(), instruction_inputs)?
                    {
                        return Ok(outputs);
                    }

                    let regions =
                        AttachedRegions::from(ReplayRegionDriver::new(region, instruction.regions(), &mappings)?);
                    let driver = RecursiveReferenceDischargeDriver::new(&regions, Some(position));
                    instruction.operation().discharge_references(self, &driver, instruction_inputs)
                })
            },
        )
    }

    /// Replays one [`Region`](crate::Region)-free [`Operation`] application that only accesses preserved references
    /// verbatim into the destination and returns its outputs, or returns [`None`] when the application is not such an
    /// access and must go through its own [`ReferenceDischargeableOperation`] implementation.
    ///
    /// A preserved reference survives partial reference discharge as a reference value of the destination, so the
    /// rewrite of an access to it is no rewrite at all: the operation is bound again over the destination reference
    /// value each handle denotes, and its results are the destination's own. This fast path runs before rule dispatch,
    /// which is why access rules only ever see discharged allocations. It applies only when the operation declares
    /// reference inputs but no reference outputs and every declared access is a preserved reference. Mixed preserved
    /// and discharged accesses are left to the operation's rule, which can reject or rewrite them with full knowledge
    /// of the operation's semantics, and an operation that produces a reference owns the bookkeeping for the resulting
    /// handle.
    ///
    /// Consumed allocations are validated before the replay and invalidated only after it succeeds, so a failed
    /// destination binding leaves every allocation live and a successful one makes every later alias of a consumed
    /// allocation report a use-after-consume.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when a reference input's allocation is no longer live, when an input
    /// outside the declared accesses denotes a discharged reference, or when a replayed output is reference-typed. It
    /// also propagates type inference errors and the destination's error from the replay itself.
    fn replay_preserved_access(
        &self,
        operation: &C::Operation,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Option<Vec<ReferenceDischargeValue<C, P>>>, ProgramError>
    where
        C: Context<Type: From<ReferenceType<P::Referent>>>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t C::Type>,
    {
        let effects = operation.effects();
        if !effects.has_reference_accesses() || effects.allocation_output_indices().next().is_some() {
            return Ok(None);
        }
        let mut consumed = Vec::new();
        for (input_index, mode) in effects.reference_accesses() {
            let Some(ReferenceDischargeValue::Reference(reference)) = inputs.get(input_index) else {
                return Ok(None);
            };
            if reference.preserved().is_none() {
                return Ok(None);
            }
            if mode.is_consuming() {
                consumed.push(reference);
            }
        }

        // Re-run inference over the inputs' current types before binding the unchanged operation. This preserves
        // the operation's own input-relationship diagnostics instead of allowing a destination binding failure
        // to obscure them.
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let output_types = operation.infer_output_types(input_types.as_slice(), &[])?;

        // A reference-typed output is rejected before anything is bound. The environment would have no allocation for
        // it, so it could later cross a boundary or reach an access as an untracked value. An operation that produces
        // a reference owns that bookkeeping and must state it in its own rule.
        for (output_index, output_type) in output_types.iter().enumerate() {
            if let Ok(r#type) = <&ReferenceType<P::Referent>>::try_from(output_type) {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge cannot replay `{}` over a preserved reference because its output \
                     {} is the reference `{}`; an operation that produces a reference owns that allocation \
                     and needs a reference discharge rule of its own",
                    operation.name(),
                    output_index,
                    r#type,
                )));
            }
        }

        // Validate every consumption before the replay as well, so that a rejected application never leaves a
        // destination operation behind on an error path.
        for reference in &consumed {
            self.allocation_entry(reference.allocation_id())?;
        }

        // Each reference input contributes the destination value its handle denotes, and the replayed operation
        // applies its own transforms to it. Liveness is checked against the environment rather than assumed from
        // the handle, because a handle retains its destination value after its allocation is consumed.
        let values = inputs
            .iter()
            .map(|input| match input {
                ReferenceDischargeValue::Value(value) => Ok(value.clone()),
                ReferenceDischargeValue::Reference(reference) => match reference.preserved() {
                    Some(value) => {
                        self.allocation_entry(reference.allocation_id())?;
                        Ok(value.clone())
                    }
                    None => Err(ProgramError::MalformedProgram(format!(
                        "reference discharge cannot replay `{}` over discharged {}, which has no destination \
                         reference value",
                        operation.name(),
                        reference.allocation_id(),
                    ))),
                },
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = self.parent().bind(operation.clone(), Vec::new(), values.as_slice())?;

        // Invalidate only after the replay succeeds.
        for reference in consumed {
            self.environment.borrow_mut().take(reference.allocation_id())?;
        }

        Ok(Some(outputs.into_iter().map(ReferenceDischargeValue::Value).collect()))
    }

    /// Checks that the skipped `region`, which is attached to `operation` at `region_index`, keeps its meaning when a
    /// rule copies it verbatim. Discharge neither inspects nor rebuilds a skipped body, so the body must be isolated
    /// from every reference of its caller. This means that the application supplies no reference input, the region
    /// returns no reference, and no constant in its closure names a captured reference of this context. A region that
    /// binds a fresh capture scope from its leading inputs names no capture of this context, whether it is the skipped
    /// region or one nested in it. Every rule helper that copies a skipped region applies this one check.
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] the region is attached to.
    ///   - `region_index`: Position of the region among that operation's attached regions.
    ///   - `region`: Skipped [`Region`](crate::Region) that the rule is about to copy.
    ///   - `inputs`: Carriers that the application supplies to the region.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] when the skipped region is not isolated from its caller.
    fn validate_skipped_region<O: Operation>(
        &self,
        operation: &O,
        region_index: usize,
        region: RegionRef<'_, C::Constant, C::Operation>,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<(), ProgramError> {
        // Constants resolve in the capture scope of their own region, so the scan follows only the regions that inherit
        // the scope of this context.
        let mut names_capture = false;
        let mut visited = vec![false; region.arena().len()];
        let mut pending =
            Vec::from_iter(operation.region_capture_input_count(region_index).is_none().then(|| region.id()));
        while let Some(id) = pending.pop()
            && !names_capture
        {
            if std::mem::replace(&mut visited[id.index()], true) {
                continue;
            }

            let nested = region.with_id(id)?;
            names_capture = nested
                .atoms()
                .iter()
                .any(|atom| matches!(atom, Atom::Constant(constant) if self.captures().resolve(constant).is_some()));

            for instruction in nested.instructions() {
                let inherited = instruction.regions().iter().enumerate().filter_map(|(index, id)| {
                    instruction.operation().region_capture_input_count(index).is_none().then_some(*id)
                });
                pending.extend(inherited);
            }
        }

        if names_capture
            || inputs.iter().any(|input| matches!(input, ReferenceDischargeValue::Reference(_)))
            || region.output_types().iter().any(Type::is_reference)
        {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "cannot skip region {} of `{}` with reference inputs, outputs, or captured references",
                    region_index,
                    operation.name(),
                ),
            });
        }

        Ok(())
    }
}

impl<C: Clone + Domain, P: ReferenceDischargePolicy<C>> Clone for ReferenceDischargeContext<C, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            parent: self.parent.clone(),
            environment: Rc::clone(&self.environment),
            captures: self.captures.clone(),
            targets: self.targets.clone(),
        }
    }
}

impl<C: Domain, P: ReferenceDischargePolicy<C>> Debug for ReferenceDischargeContext<C, P> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let live_allocation_count =
            self.environment.borrow().allocations.iter().filter(|allocation| allocation.is_some()).count();
        formatter
            .debug_struct("ReferenceDischargeContext")
            .field("live_allocation_count", &live_allocation_count)
            .finish_non_exhaustive()
    }
}

/// Process-local identity of a [`ReferenceDischargeEnvironment`], shared by every clone of the
/// [`ReferenceDischargeContext`] that owns it and distinct for every temporary environment created while rebuilding a
/// region. No caller names this identity directly. It makes [`ReferenceDischargeAllocationId`] addressable only in the
/// environment that created it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ReferenceDischargeEnvironmentId(usize);

impl ReferenceDischargeEnvironmentId {
    /// Returns a fresh [`ReferenceDischargeEnvironmentId`], distinct from every [`ReferenceDischargeEnvironmentId`]
    /// handed out so far in this process.
    fn fresh() -> Self {
        static NEXT_ENVIRONMENT_ID: AtomicUsize = AtomicUsize::new(0);
        Self(NEXT_ENVIRONMENT_ID.fetch_add(1, Ordering::Relaxed))
    }
}

/// Live allocation environment of a reference discharge transform, shared by every clone of its
/// [`ReferenceDischargeContext`].
struct ReferenceDischargeEnvironment<T: Type, V> {
    /// Unique [`ReferenceDischargeEnvironmentId`] of this [`ReferenceDischargeEnvironment`] that every
    /// [`ReferenceDischargeAllocationId`] created from this environment records.
    id: ReferenceDischargeEnvironmentId,

    /// State of every allocation created so far, indexed by [`ReferenceDischargeAllocationId`]. A consumed allocation
    /// keeps its position and becomes [`None`], so that a use-after-consume is reported against the exact allocation
    /// rather than as an unknown ID.
    allocations: Vec<Option<ReferenceDischargeAllocationEntry<T, V>>>,
}

impl<T: Type, V> ReferenceDischargeEnvironment<T, V> {
    /// Returns the live [`ReferenceDischargeAllocationEntry`] that `allocation` names.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `allocation` belongs to another environment, names a position
    /// this environment never created, or has already been consumed.
    fn entry(
        &self,
        allocation: ReferenceDischargeAllocationId,
    ) -> Result<&ReferenceDischargeAllocationEntry<T, V>, ProgramError> {
        self.validate(allocation)?;
        self.allocations[allocation.index].as_ref().ok_or_else(|| Self::consumed_error(allocation))
    }

    /// Returns a mutable borrow of the live [`ReferenceDischargeAllocationEntry`] that `allocation` names.
    ///
    /// # Errors
    ///
    /// Same as [`entry`](Self::entry).
    fn entry_mut(
        &mut self,
        allocation: ReferenceDischargeAllocationId,
    ) -> Result<&mut ReferenceDischargeAllocationEntry<T, V>, ProgramError> {
        self.validate(allocation)?;
        self.allocations[allocation.index].as_mut().ok_or_else(|| Self::consumed_error(allocation))
    }

    /// Removes and returns the live [`ReferenceDischargeAllocationEntry`] that `allocation` names,
    /// leaving its position consumed.
    ///
    /// # Errors
    ///
    /// Same as [`entry`](Self::entry).
    fn take(
        &mut self,
        allocation: ReferenceDischargeAllocationId,
    ) -> Result<ReferenceDischargeAllocationEntry<T, V>, ProgramError> {
        self.validate(allocation)?;
        self.allocations[allocation.index].take().ok_or_else(|| Self::consumed_error(allocation))
    }

    /// Validates that `allocation` names a position of this environment, without checking whether it is still live.
    fn validate(&self, allocation: ReferenceDischargeAllocationId) -> Result<(), ProgramError> {
        if allocation.environment != self.id {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed {}, which belongs to an environment \
                 other than the active `{}` environment",
                allocation, self.id.0,
            )));
        }
        if allocation.index >= self.allocations.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed never-bound {allocation}",
            )));
        }
        Ok(())
    }

    /// Returns the error reported for an access to an allocation that has already been consumed.
    fn consumed_error(allocation: ReferenceDischargeAllocationId) -> ProgramError {
        ProgramError::MalformedProgram(format!("reference discharge accessed consumed {allocation}"))
    }
}

/// Complete record of a live reference allocation during a reference discharge transform, which contains the reference
/// type of its complete stored value and what discharge turned that allocation into. The reference type is recorded
/// because an allocation's identity outlives every handle that denotes it. A structured rule threading an inherited
/// allocation through a rebuilt region boundary holds only that allocation's handle, never a handle it could read a
/// type off, so the environment is where the complete-value type has to live.
struct ReferenceDischargeAllocationEntry<T: Type, V> {
    /// [`ReferenceType`] of the allocation's complete stored value. When the allocation is discharged, its referent
    /// type is the type of the immutable state threaded through the rewritten program.
    r#type: ReferenceType<T>,

    /// Current representation of the allocation in the rewritten program (either immutable state for a discharged
    /// allocation or a destination reference value for a preserved allocation).
    state: ReferenceDischargeAllocationState<V>,
}

/// [`ReferenceDischargeEnvironment`] entry describing what a reference allocation became during reference discharge.
#[derive(Debug)]
enum ReferenceDischargeAllocationState<V> {
    /// Allocation selected for discharge, which threads through the destination [`Program`] as an immutable state.
    Discharged {
        /// Current immutable state of the complete stored value.
        current: V,

        /// Whether any ordered write or accumulation operation has been applied to this reference allocation. Read-only
        /// allocations are pruned from hidden outputs and from structured operation widening, and this is the fact that
        /// pruning consults.
        mutated: bool,
    },

    /// Allocation not selected for discharge, which survives in the destination [`Program`] as a reference value. This
    /// is the allocation's own destination reference value and is what boundary threading uses; a view created from it
    /// carries its own exact destination value instead.
    Preserved {
        /// Destination reference-typed value denoting the allocation.
        reference: V,
    },
}

/// Reference allocations the capture prefix of a reference discharge scope binds. A capture-lifted [`Program`] names
/// its caller's references through constants rather than through its own boundary: the entry boundary carries the
/// lifted capture prefix, and an attached [`Region`](crate::Region) inside that program names the very same references
/// through capture constants. Resolving one is therefore a property of the scope a region discharges under, not of any
/// rule, and so the scope rides on [`ReferenceDischargeContext`] beside the allocation environment and is recomputed at
/// every region boundary (inherited by default, and replaced by a fresh prefix wherever an operation declares one
/// through [`Operation::region_capture_input_count`]).
///
/// Recognizing a capture is a _constant-family_ question answered by [`Value::capture_index`], so the scope itself only
/// records which allocation each capture position binds. The [`Default`] scope binds nothing, which is exactly the
/// behavior of a program that has no captures.
#[derive(Clone, Debug)]
pub struct ReferenceDischargeCaptureScope {
    /// Refer to the documentation of [`Self::allocations`].
    allocations: Rc<[Option<ReferenceDischargeAllocationId>]>,
}

impl ReferenceDischargeCaptureScope {
    /// Creates a new [`ReferenceDischargeCaptureScope`].
    #[inline]
    pub fn new(allocations: Vec<Option<ReferenceDischargeAllocationId>>) -> Self {
        Self { allocations: allocations.into() }
    }

    /// Returns a [`ReferenceDischargeCaptureScope`] over a different set of bound allocations. This is how a nested
    /// [`Region`](crate::Region)'s scope and an isolated rebuild's remapped [`ReferenceDischargeCaptureScope`] are
    /// built.
    #[inline]
    pub fn with_allocations(&self, allocations: Vec<Option<ReferenceDischargeAllocationId>>) -> Self {
        Self { allocations: allocations.into() }
    }

    /// Returns the [`ReferenceDischargeCaptureScope`] to use when discharging a nested [`Region`](crate::Region). When
    /// the [`Operation`] that owns the region declares a capture prefix, the corresponding leading region inputs become
    /// the nested scope's capture bindings. When it does not declare a capture prefix, the region inherits this scope
    /// unchanged.
    ///
    /// # Parameters
    ///
    ///   - `capture_input_count`: Number of leading region inputs that provide capture bindings, as reported by
    ///     [`Operation::region_capture_input_count`], or [`None`] if the region inherits this scope.
    ///   - `inputs`: Reference allocation bound by each region input, in region input order. A [`None`] entry
    ///     identifies an input that does not bind a reference allocation.
    ///   - `region`: Region identity to include in an error diagnostic.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the declared capture prefix is longer than the region's input
    /// boundary.
    pub fn nested_scope(
        &self,
        capture_input_count: Option<usize>,
        inputs: &[Option<ReferenceDischargeAllocationId>],
        region: RegionId,
    ) -> Result<Self, ProgramError> {
        let Some(count) = capture_input_count else {
            return Ok(self.clone());
        };
        if count > inputs.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge cannot establish a capture prefix of {} for region `{}`, which declares {} inputs",
                count,
                region,
                inputs.len(),
            )));
        }
        Ok(self.with_allocations(inputs[..count].to_vec()))
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of the allocation that each capture position binds, in capture
    /// order, or [`None`] where the position carries a value rather than a reference. A capture position past the end
    /// of the returned list binds nothing.
    #[inline]
    pub fn allocations(&self) -> &[Option<ReferenceDischargeAllocationId>] {
        self.allocations.as_ref()
    }

    /// Returns the [`ReferenceDischargeAllocationId`] of the allocation the provided constant names, or [`None`] when
    /// the constant names no capture position or that position binds no allocation. A constant this scope cannot
    /// resolve is a non-reference constant of its family, and a reference-typed one that no scope resolves is rejected
    /// where it is lifted.
    #[inline]
    pub fn resolve<Constant: Value>(&self, constant: &Constant) -> Option<ReferenceDischargeAllocationId> {
        constant.capture_index().and_then(|index| self.allocations.get(index).copied().flatten())
    }
}

impl Default for ReferenceDischargeCaptureScope {
    #[inline]
    fn default() -> Self {
        Self { allocations: Rc::from([]) }
    }
}

impl<V: Value, O: Operation<Type = V::Type>> Program<V, O, Vec<V>, Vec<V>>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    /// Rewrites every [`Reference`](crate::Reference) in this [`Program`] as explicit immutable state and returns
    /// the resulting reference-free program together with bindings for its external references.
    ///
    /// The type family's default [`ReferenceDischargeableType::Policy`] determines how views are reconstructed
    /// as immutable values (e.g., [`ArrayReferenceDischarge`](crate::ArrayReferenceDischarge) for array programs).
    /// A downstream family with its own reference transforms over the same types uses
    /// [`discharge_references_with_policy`](Self::discharge_references_with_policy) instead.
    ///
    /// A reference-typed input keeps its position but becomes a value input carrying the reference's initial state.
    /// Local reference allocations disappear. The source program's public outputs remain first and in the same order;
    /// the final state of each mutated external reference is appended as a hidden output in entry-boundary order.
    /// A read-only external reference adds no hidden output.
    ///
    /// Each operation defines how its reference effects are rewritten through [`ReferenceDischargeableOperation`].
    /// A structured operation must also thread through the reference state used by its attached
    /// [`Region`](crate::Region)s; a structured operation whose complete region closure is reference-free is replayed
    /// unchanged. The returned [`ReferenceDischargeResult`] proves that no reference type or reference operation
    /// remains anywhere in the rewritten region closure.
    ///
    /// Use [`discharge_references_in_capture_lifted_program`](Self::discharge_references_in_capture_lifted_program)
    /// instead when the program was produced by lifting a [`ClosedProgram`]'s captures and attached regions may refer
    /// to those captures through capture constants.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading flat inputs that originated in the source program's capture table, used
    ///     to split the entry boundary into [`ReferenceSource::Capture`] and [`ReferenceSource::Input`] positions.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `capture_count` exceeds the input count, when an external
    /// reference is consumed, when a public output is a discharged reference, when a reference reaches a region
    /// without a boundary or capture binding, or when the rewritten program is not fully reference-free, and
    /// [`ProgramError::UnsupportedOperation`] when a region-carrying operation without a rule of its own touches a
    /// reference. Errors reported by individual operation rules, including use after consumption and access to an
    /// unbound reference, propagate unchanged.
    #[inline]
    pub fn discharge_references<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>> + ReferenceDischargeableType<Policy = P>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        self.discharge_references_with_policy::<P>(capture_count)
    }

    /// Same as [`discharge_references`](Self::discharge_references), but with an explicit reference discharge policy
    /// `P` instead of the type family's default [`ReferenceDischargeableType::Policy`]. A downstream operation family
    /// that supplies its own reference transforms over an existing type universe discharges through its own policy with
    /// this function.
    #[inline]
    pub fn discharge_references_with_policy<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        ReferenceDischargeResult::try_from(
            self.discharge_references_helper::<P>(capture_count, ReferenceDischargeTargets::everything())?,
        )
    }

    /// Rewrites every [`Reference`](crate::Reference) in a capture-lifted [`Program`] as explicit immutable state and
    /// returns a proven reference-free result.
    ///
    /// A capture-lifted program has the captures of a [`ClosedProgram`] represented by a leading input prefix. Attached
    /// [`Region`](crate::Region)s may still name those captures through capture constants. This function resolves each
    /// reference-typed capture constant to the external reference bound at the corresponding prefix position.
    ///
    /// Apart from that capture resolution, this function has the same boundary rewrite, hidden final-state outputs,
    /// and reference-freedom guarantee as [`discharge_references`](Self::discharge_references). The two functions
    /// produce the same result when no attached region uses a reference-typed capture constant.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of inputs in the lifted capture prefix. It determines both the capture scope and the
    ///     split between [`ReferenceSource::Capture`] and [`ReferenceSource::Input`] positions.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`discharge_references`](Self::discharge_references). It also returns
    /// [`ProgramError::MalformedProgram`] when a capture constant's reference type disagrees with the external
    /// reference bound at its capture position.
    #[inline]
    pub fn discharge_references_in_capture_lifted_program<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        V: CaptureConstant,
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>> + ReferenceDischargeableType<Policy = P>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        self.discharge_references_in_capture_lifted_program_with_policy::<P>(capture_count)
    }

    /// Same as
    /// [`discharge_references_in_capture_lifted_program`](Self::discharge_references_in_capture_lifted_program),
    /// but with an explicit reference discharge policy `P` instead of the type family's default
    /// [`ReferenceDischargeableType::Policy`]. A downstream operation family that supplies its own reference
    /// transforms over an existing type universe discharges through its own policy with this function.
    #[inline]
    pub fn discharge_references_in_capture_lifted_program_with_policy<
        P: ReferenceDischargePolicy<TracingContext<V, O>>,
    >(
        self,
        capture_count: usize,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        V: CaptureConstant,
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        ReferenceDischargeResult::try_from(
            self.discharge_references_helper::<P>(capture_count, ReferenceDischargeTargets::everything())?,
        )
    }

    /// Rewrites the selected/targeted [`Reference`](crate::Reference)s as explicit immutable state while preserving
    /// every unselected reference.
    ///
    /// The selected references follow the same rewrite as [`discharge_references`](Self::discharge_references). An
    /// unselected reference keeps its reference-typed boundary position or allocation operation, and its accesses and
    /// their transforms are replayed unchanged. It contributes no [`ExternalReferenceBinding`] or hidden final-state
    /// output because it never becomes explicit state.
    ///
    /// Preserved references can cross structured-[`Region`](crate::Region) boundaries beside discharged state. A
    /// declared reference position remains a reference position; when an attached region reaches a preserved reference
    /// only through an inherited capture, the rewrite adds a reference-typed position to keep the rebuilt region
    /// self-contained.
    ///
    /// The returned [`PartialReferenceDischargeResult`] may therefore still contain reference types and operations.
    /// If the selected targets were expected to cover every reference, convert it through
    /// [`ReferenceDischargeResult::try_from`] to validate and obtain the full-discharge guarantee.
    ///
    /// A capture-lifted program instead uses [`Self::partially_discharge_references_in_capture_lifted_program`], which
    /// performs the same target selection under a populated capture scope.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading flat inputs that originated in the source program's capture table,
    ///     used to split the entry boundary into [`ReferenceSource::Capture`] and [`ReferenceSource::Input`] positions.
    ///   - `targets`: Reference targets to discharge, enumerated from this same program through
    ///     [`reference_discharge_targets`](Self::reference_discharge_targets). Every other allocation is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when `targets` does not belong to this program or otherwise violates
    /// the target-selection contract. It also returns the applicable errors documented by
    /// [`discharge_references`](Self::discharge_references), except that consuming a preserved external reference is
    /// allowed because its consuming operation remains in the rewritten program. Consuming a discharged external
    /// reference remains invalid because its state is still owned by the caller.
    #[inline]
    pub fn partially_discharge_references<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
        targets: &[ReferenceDischargeTarget],
    ) -> Result<PartialReferenceDischargeResult<V, O>, ProgramError>
    where
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>> + ReferenceDischargeableType<Policy = P>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        self.partially_discharge_references_with_policy::<P>(capture_count, targets)
    }

    /// Same as [`partially_discharge_references`](Self::partially_discharge_references), but with an explicit reference
    /// discharge policy `P` instead of the type family's default [`ReferenceDischargeableType::Policy`]. A downstream
    /// operation family that supplies its own reference transforms over an existing type universe discharges through
    /// its own policy with this function.
    #[inline]
    pub fn partially_discharge_references_with_policy<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
        targets: &[ReferenceDischargeTarget],
    ) -> Result<PartialReferenceDischargeResult<V, O>, ProgramError>
    where
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        let targets = ReferenceDischargeTargets::from_targets(&self, capture_count, targets)?;
        self.discharge_references_helper::<P>(capture_count, targets)
    }

    /// Rewrites the selected/targeted [`Reference`](crate::Reference)s of a capture-lifted [`Program`] as explicit
    /// immutable state and preserves every unselected reference.
    ///
    /// This function combines the capture-constant resolution of
    /// [`discharge_references_in_capture_lifted_program`](Self::discharge_references_in_capture_lifted_program)
    /// with the selection and partial-result behavior of
    /// [`partially_discharge_references`](Self::partially_discharge_references). The lifted capture prefix
    /// establishes the capture scope; only references named by `targets` become immutable state.
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of inputs in the lifted capture prefix.
    ///   - `targets`: Reference targets to discharge, enumerated from this same capture-lifted program through
    ///     [`reference_discharge_targets`](Self::reference_discharge_targets). Every other allocation is preserved.
    ///   - `skipped_regions`: Nested regions whose bodies discharge copies verbatim instead of rewriting them (e.g.,
    ///     fallback bodies of replaced named composites or zero-iteration scan bodies that backend lowering omits).
    ///     A selected internal target must remain reachable from the entry without passing through a skipped region,
    ///     and a skipped body must be isolated from the references of its caller, which means that it takes no
    ///     reference input, returns no reference, and names no captured reference. Only the rules that can copy a
    ///     region honor the request (i.e., the three rule helpers of [`ReferenceDischargeContext`] and the `scan`
    ///     rule for a scan with zero iterations), and every other rule rewrites its regions as usual.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`partially_discharge_references`](Self::partially_discharge_references). It also
    /// returns [`ProgramError::MalformedProgram`] when a capture constant's reference type disagrees with the external
    /// reference bound at its capture position, when `skipped_regions` names the entry region or a region outside
    /// this program, or when a selected internal target is only reachable through a skipped region. It returns
    /// [`ProgramError::UnsupportedOperation`] when a skipped body is not isolated from the references of its caller.
    #[inline]
    pub fn partially_discharge_references_in_capture_lifted_program<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
        targets: &[ReferenceDischargeTarget],
        skipped_regions: &[RegionId],
    ) -> Result<PartialReferenceDischargeResult<V, O>, ProgramError>
    where
        V: CaptureConstant,
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>> + ReferenceDischargeableType<Policy = P>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        self.partially_discharge_references_in_capture_lifted_program_with_policy::<P>(
            capture_count,
            targets,
            skipped_regions,
        )
    }

    /// Same as [`Self::partially_discharge_references_in_capture_lifted_program`], but with an explicit reference
    /// discharge policy `P` instead of the type family's default [`ReferenceDischargeableType::Policy`]. A downstream
    /// operation family that supplies its own reference transforms over an existing type universe discharges through
    /// its own policy with this function.
    #[inline]
    pub fn partially_discharge_references_in_capture_lifted_program_with_policy<
        P: ReferenceDischargePolicy<TracingContext<V, O>>,
    >(
        self,
        capture_count: usize,
        targets: &[ReferenceDischargeTarget],
        skipped_regions: &[RegionId],
    ) -> Result<PartialReferenceDischargeResult<V, O>, ProgramError>
    where
        V: CaptureConstant,
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        let targets = ReferenceDischargeTargets::from_targets(&self, capture_count, targets)?
            .with_skipped_regions(&self, skipped_regions)?;
        self.discharge_references_helper::<P>(capture_count, targets)
    }

    /// Performs the shared partial-discharge rewrite for one validated target selection. Reference-typed capture
    /// constants of a capture-lifted input are resolved through [`Value::capture_index`]. The function always returns
    /// a [`PartialReferenceDischargeResult`]. Full-discharge entry points select every reference and then validate the
    /// result through [`ReferenceDischargeResult::try_from`].
    ///
    /// # Parameters
    ///
    ///   - `capture_count`: Number of leading inputs that originated in the source program's capture table.
    ///   - `targets`: Reference targets to discharge; every allocation they omit is preserved.
    ///
    /// # Errors
    ///
    /// Returns any validation or operation-rule error produced while rewriting the program.
    fn discharge_references_helper<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        self,
        capture_count: usize,
        targets: ReferenceDischargeTargets,
    ) -> Result<PartialReferenceDischargeResult<V, O>, ProgramError>
    where
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        V::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        let input_count = self.input_count();
        if capture_count > input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "reference discharge requests {capture_count} captures but the program has {input_count} inputs",
            )));
        }
        let output_count = self.output_count();

        // A program that touches no reference anywhere is already its own discharge, so it is returned untouched rather
        // than replayed into a fresh trace. This is not only cheaper on the two transform adapters that discharge
        // unconditionally: re-tracing would also renumber its atoms, drop its dead constants, and abandon the region
        // transform cache its regions carry, all for a rewrite that has nothing to rewrite. An operation that defers
        // part of its discharge to programs that it traces later still needs its discharge rule to record that, so a
        // program that contains one is replayed regardless.
        let entry = self.entry_region_ref();
        if !entry.contains_references_in_closure() && !entry.defers_reference_discharge_in_closure() {
            return PartialReferenceDischargeResult::new(self, capture_count, output_count, Vec::new());
        }

        // The replay below consumes the input types by value and then moves `self` into its attached regions, so it
        // takes ownership of the types instead of borrowing them from `self`.
        let input_types = self.input_types().into_owned();

        // The block scopes the destination context, the discharge context, and every value, because recovering the
        // traced program below requires unique ownership of the shared builder and therefore that every other handle
        // to it has been released.
        let (builder, output_ids, external_reference_bindings) = {
            let destination = TracingContext::<V, O>::new();
            let builder = destination.builder().clone();
            let context = ReferenceDischargeContext::new_with_targets(destination.clone(), targets);
            let mut inputs = Vec::with_capacity(input_count);
            let mut discharged_allocations = Vec::new();
            let mut capture_allocations = vec![None; capture_count];
            for (input_index, input_type) in input_types.into_iter().enumerate() {
                let Ok(reference_type) = <&ReferenceType<P::Referent>>::try_from(&input_type) else {
                    inputs.push(ReferenceDischargeValue::Value(destination.input(input_type)));
                    continue;
                };
                let reference_type = reference_type.clone();
                let source = ReferenceSource::from_flat_input_index(input_index, capture_count);
                let selected = context.selects_external(source);
                let reference = if selected {
                    let state = destination.input(reference_type.referent().clone().into());
                    context.bind_discharged(reference_type, state)?
                } else {
                    // An unselected external allocation keeps its reference-typed boundary position exactly as the
                    // source declared it, so the caller still supplies the reference, and every access to it replays
                    // verbatim.
                    context.bind_preserved(reference_type, destination.input(input_type))?
                };
                let allocation = reference.allocation_id();
                if selected {
                    discharged_allocations.push((source, allocation));
                }
                if input_index < capture_count {
                    capture_allocations[input_index] = Some(allocation);
                }
                inputs.push(ReferenceDischargeValue::from(reference));
            }

            // The capture scope can only be established once the prefix has bound its allocations, and it is what lets
            // a nested region resolve the caller references it names through capture constants rather than through its
            // own boundary.
            let context = context.with_captures(ReferenceDischargeCaptureScope::new(capture_allocations));

            let regions = AttachedRegions::from([self]);
            let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
            let outputs = driver.inline_region(&context, 0, inputs)?;
            let (output_ids, external_reference_bindings) =
                Self::discharged_output_ids(&context, outputs, discharged_allocations)?;
            (builder, output_ids, external_reference_bindings)
        };

        let builder = Rc::try_unwrap(builder).map_err(|_| ProgramError::EscapedProgramBuilder)?.into_inner();
        let output_placeholders = vec![Placeholder; output_ids.len()];
        let program = builder.build(output_ids, vec![Placeholder; input_count], output_placeholders)?;
        PartialReferenceDischargeResult::new(program, capture_count, output_count, external_reference_bindings)
    }

    /// Returns the complete output boundary of a discharged program which consists of the atom of each public output
    /// followed by one hidden final-state output for every mutated discharged external allocation, together with the
    /// [`ExternalReferenceBinding`] describing each discharged external allocation.
    ///
    /// A preserved reference survives in the rewritten program, so returning one returns its destination reference
    /// value. A discharged reference has no such value, because it became state, and returning one is rejected. A
    /// mutated external allocation publishes its final state as a hidden output, while a read-only one publishes
    /// nothing, which keeps a read-only program's boundary identical to its source boundary. A preserved external
    /// allocation binds nothing at all, because it never became state.
    ///
    /// # Parameters
    ///
    ///   - `context`: Discharge context that replayed the program and owns the allocation environment.
    ///   - `outputs`: Values the replayed entry region returned, in public output order.
    ///   - `discharged_allocations`: Source and allocation of every discharged external reference, in entry-boundary
    ///     order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when a public output is a discharged reference or a consumed
    /// allocation, or when an external allocation was consumed during the replay, since its state must remain owned by
    /// the caller.
    fn discharged_output_ids<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        context: &ReferenceDischargeContext<TracingContext<V, O>, P>,
        outputs: Vec<ReferenceDischargeValue<TracingContext<V, O>, P>>,
        discharged_allocations: Vec<(ReferenceSource, ReferenceDischargeAllocationId)>,
    ) -> Result<(Vec<AtomId>, Vec<ExternalReferenceBinding>), ProgramError> {
        let mut output_ids = Vec::with_capacity(outputs.len() + discharged_allocations.len());
        for (output_index, output) in outputs.iter().enumerate() {
            output_ids.push(match output {
                ReferenceDischargeValue::Value(value) => value.atom_id()?,
                ReferenceDischargeValue::Reference(reference) => {
                    // Returning an allocation is a use of it like any other, so its liveness is resolved against the
                    // environment rather than taken from the handle, which reports an allocation the program already
                    // consumed.
                    context.allocation_entry(reference.allocation_id())?;
                    reference
                        .preserved()
                        .ok_or_else(|| {
                            ProgramError::MalformedProgram(format!(
                                "reference discharge expected a value for output {output_index} but received \
                                 {reference}",
                            ))
                        })?
                        .atom_id()?
                }
            });
        }
        let mut external_reference_bindings = Vec::with_capacity(discharged_allocations.len());
        for (source, allocation) in discharged_allocations {
            if context.allocation_entry(allocation).is_err() {
                return Err(ProgramError::MalformedProgram(format!(
                    "reference discharge consumed external {source}, whose state must remain owned by the caller",
                )));
            }
            let output_index = if context.is_mutated(allocation)? {
                output_ids.push(context.discharged_state(allocation)?.atom_id()?);
                Some(output_ids.len() - 1)
            } else {
                None
            };
            external_reference_bindings.push(ExternalReferenceBinding::new(source, output_index));
        }
        Ok((output_ids, external_reference_bindings))
    }
}

impl<
    Capture: Value,
    V: CaptureConstant<Type = Capture::Type>,
    O: Operation<Type = Capture::Type>,
    Input: Parameterized<V>,
    Output: Parameterized<V>,
> ClosedProgram<Capture, V, O, Input, Output>
where
    TracingContext<V, O>: StagingContext<Type = Capture::Type, Constant = V, Operation = O>,
{
    /// Lifts this [`ClosedProgram`]'s captures into leading inputs and rewrites every [`Reference`](crate::Reference)
    /// as explicit immutable state.
    ///
    /// The returned [`ReferenceDischargeResult`] remains reference-free and records which leading inputs originated
    /// as captures rather than value inputs. The concrete capture values remain owned by this closed program; their
    /// mutable contents are not embedded in the rewritten program.
    ///
    /// # Errors
    ///
    /// Returns errors produced while lifting the captures or performing capture-aware reference discharge.
    #[inline]
    pub fn discharge_references<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        &self,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        Capture::Type: From<P::Referent> + From<ReferenceType<P::Referent>> + ReferenceDischargeableType<Policy = P>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t Capture::Type>,
    {
        self.discharge_references_with_policy::<P>()
    }

    /// Same as [`discharge_references`](Self::discharge_references), but with an explicit reference discharge policy
    /// `P` instead of the type family's default [`ReferenceDischargeableType::Policy`]. A downstream operation family
    /// that supplies its own reference transforms over an existing type universe discharges through its own policy with
    /// this function.
    #[inline]
    pub fn discharge_references_with_policy<P: ReferenceDischargePolicy<TracingContext<V, O>>>(
        &self,
    ) -> Result<ReferenceDischargeResult<V, O>, ProgramError>
    where
        Capture::Type: From<P::Referent> + From<ReferenceType<P::Referent>>,
        O: ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t Capture::Type>,
    {
        let capture_count = self.captures().len();
        let program = self.to_program_with_lifted_captures()?;
        program.discharge_references_in_capture_lifted_program_with_policy::<P>(capture_count)
    }
}

// The following functions are the reference discharge rules that operations (and the operation family dispatchers
// generated by `#[derive(Operation)]`) apply to reference-free applications and to applications whose regions hold
// reference state.
impl<C: Domain, P: ReferenceDischargePolicy<C>> ReferenceDischargeContext<C, P> {
    /// Discharges one [`Operation`] application that touches no reference by replaying it verbatim over its rewritten
    /// inputs. This is the rule body that a [`ReferenceDischargeableOperation`] implementation delegates to for every
    /// operation whose inputs, outputs, and attached [`Region`](crate::Region)s are all reference-free, and it is the
    /// discharge counterpart of ordinary interpretation. The destination decides what replaying means (e.g., an eager
    /// destination executes the operation and a staging destination records it).
    ///
    /// Reference-free operations can still have [execution effects](crate::Effects::has_execution_effects). Replay
    /// reproduces those effects in the destination exactly as the source performed them. Attached regions are copied
    /// into the destination as they stand when they hold no state to thread, unless an operation in a region defers
    /// part of its discharge (refer to [`Operation::defers_reference_discharge`]). Those regions are rebuilt by
    /// [`discharge_local_reference_operation`](Self::discharge_local_reference_operation) instead, so that the
    /// deferring operation records its discharge. An application is rejected as soon as a reference appears among its
    /// inputs or anywhere inside an attached region's closure. If references are confined to individual regions,
    /// [`discharge_local_reference_operation`](Self::discharge_local_reference_operation) rebuilds those regions
    /// without adding state inputs or outputs. If references cross a region boundary, the operation's rule must specify
    /// how state is threaded through that boundary. For operations that forward their inputs to their regions
    /// positionally, use [`discharge_positional_region_operation`](Self::discharge_positional_region_operation).
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation application being replayed.
    ///   - `driver`: Application-scoped [`ReferenceDischargeDriver`] supplying any attached regions.
    ///   - `inputs`: Carriers supplied as this application's inputs, in operation-defined order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] when a region-carrying application touches a reference, returns
    /// [`ProgramError::MalformedProgram`] when a region-free application receives a reference input, and propagates the
    /// destination's error from the replay itself.
    pub fn discharge_reference_free_operation<O: Operation<Type = C::Type>, D: ReferenceDischargeDriver<C, P>>(
        &self,
        operation: &O,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>
    where
        C: Context<Operation: From<O>>,
    {
        if driver.region_count() != 0 {
            let touches_references = inputs.iter().any(|input| matches!(input, ReferenceDischargeValue::Reference(_)))
                || driver
                    .regions()
                    .filter(|region| !self.skips_region(region.id()))
                    .any(RegionRef::contains_references_in_closure);
            if touches_references {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{}` carries reference state but has no reference discharge rule",
                        operation.name()
                    ),
                });
            }

            for (index, region) in driver.regions().enumerate() {
                if self.skips_region(region.id()) {
                    self.validate_skipped_region(operation, index, region, inputs)?;
                }
            }

            if driver
                .regions()
                .filter(|region| !self.skips_region(region.id()))
                .any(RegionRef::defers_reference_discharge_in_closure)
            {
                return self.discharge_local_reference_operation(operation, driver, inputs);
            }
        }

        let regions = driver.region_programs();
        let values = inputs
            .iter()
            .enumerate()
            .map(|(input_index, input)| {
                input.try_as_value(&format!("a value input {} of `{}`", input_index, operation.name())).cloned()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = self.parent().bind(operation.clone(), regions, values.as_slice())?;
        Ok(outputs.into_iter().map(ReferenceDischargeValue::Value).collect())
    }

    /// Discharges one region-carrying [`Operation`] application whose reference state is confined to its attached
    /// regions. This is a shared rule body for [`ReferenceDischargeableOperation`] implementations that can rewrite
    /// each region independently without adding state inputs or outputs to the operation or its regions. The regions
    /// need not share an interface or receive the operation's inputs positionally, which allows the same rule to handle
    /// custom derivative operations whose primal and derivative regions have different signatures.
    ///
    /// Unlike [`discharge_reference_free_operation`](Self::discharge_reference_free_operation), which copies
    /// reference-free regions unchanged, this function rebuilds every attached region to discharge its local
    /// reference state, including derivative regions that are not executed by the primal operation. Unlike
    /// [`discharge_positional_region_operation`](Self::discharge_positional_region_operation), it does not widen
    /// boundaries to thread caller state through the regions. Reference inputs, reference region inputs, and region
    /// closures that reach caller allocations are therefore rejected. The operation is then rebound unchanged with
    /// the rebuilt regions, so its own interface validation checks their compatibility.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation application being rewritten without adding state inputs or outputs.
    ///   - `driver`: Application-scoped [`ReferenceDischargeDriver`] supplying all attached regions.
    ///   - `inputs`: Carrier [`ReferenceDischargeValue`]s supplied as this application's inputs, in operation-defined
    ///     order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] when an input or declared region input is a reference, or a
    /// region closure reaches a caller allocation. Propagates errors from region-count validation, reference analysis,
    /// region rebuilding, mutation validation, and binding the rewritten application in the destination.
    pub fn discharge_local_reference_operation<O: Operation<Type = C::Type>, D: ReferenceDischargeDriver<C, P>>(
        &self,
        operation: &O,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>
    where
        C: Context<Operation: From<O>>,
    {
        let name = operation.name();
        operation.validate_region_interfaces(&driver.region_interfaces())?;
        if let Some(position) = inputs.iter().position(|input| matches!(input, ReferenceDischargeValue::Reference(_))) {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "`{name}` does not thread external references through discharge, but input {position} is a \
                     reference; pass reference-free inputs or discharge external references first",
                ),
            });
        }

        // Reference-free inputs leave the primal and forward boundaries reference-free, but a hand-built call may still
        // declare reference inputs on its rule regions (through a reference-typed residual in the forward tail). Those
        // region inputs are bound by the transform that instantiates the rule rather than by any input of the call, so
        // no caller allocation can be threaded into them. So, they are rejected here, under the input diagnostic,
        // instead of failing the region rebuild with an internal boundary error.
        for index in 0..driver.region_count() {
            let region = driver.region(index)?;
            if self.skips_region(region.id()) {
                self.validate_skipped_region(operation, index, region, inputs)?;
                continue;
            }

            if let Some(position) = region.input_types().iter().position(Type::is_reference) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{name}` does not thread external references through discharge, but input {position} of \
                         region {index} is a reference; pass reference-free inputs or discharge external references \
                         first",
                    ),
                });
            }
        }

        let mut regions = Vec::with_capacity(driver.region_count());
        for index in 0..driver.region_count() {
            let region = driver.region(index)?;
            if self.skips_region(region.id()) {
                regions.push(region.to_program());
                continue;
            }

            let declared_input_allocations = vec![None; region.input_ids().len()];
            let summary = self.region_summary(operation, index, region, declared_input_allocations.as_slice())?;
            if let Some(allocation) = summary.reached_allocations().next() {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{name}` does not thread external references through discharge, but its region {index} \
                         reaches {allocation}; discharge external references first",
                    ),
                });
            }

            let boundary = ReferenceDischargeRegionBoundary::new(
                operation,
                index,
                declared_input_allocations,
                ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), region.input_ids().len()),
                [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), region.output_ids().len())],
            );

            let result = driver.rebuild_region(self, driver.region(index)?, &boundary)?;

            result.validate_predicted_mutations(&[], name)?;

            regions.push(result.into_program());
        }

        let boundary_values = inputs.iter().map(|input| self.boundary_value(input)).collect::<Result<Vec<_>, _>>()?;
        let outputs = self.parent().bind(operation.clone(), regions, boundary_values.as_slice())?;

        Ok(outputs.into_iter().map(ReferenceDischargeValue::Value).collect())
    }

    /// Discharges one region-carrying [`Operation`] application whose [`Region`](crate::Region)s positionally forward
    /// its inputs, so that the references its region closures touch become explicit immutable state. This is the rule
    /// body that a [`ReferenceDischargeableOperation`] implementation delegates to for structured operations whose
    /// attached regions all mirror the instruction input list after a constant number of leading instruction inputs and
    /// whose outputs are each region's own outputs, such as a condition, whose branches follow its predicate, and a
    /// call, whose callee follows nothing. Loop-shaped operations such as `while` and `scan` carry their state
    /// symmetrically through a fixed point and need a rule of their own built on
    /// [`ReferenceDischargeRegionBoundary::symmetric`]. When the application touches no references,
    /// [`discharge_reference_free_operation`](Self::discharge_reference_free_operation) can replay it unchanged. When
    /// reference state is confined to individual regions and their interfaces need no additional state inputs or
    /// outputs, [`discharge_local_reference_operation`](Self::discharge_local_reference_operation) can rebuild them
    /// independently without requiring positional forwarding. This function additionally supports references crossing
    /// the regions' boundaries by explicitly threading their state through a shared positional interface. Skipped
    /// regions are copied verbatim when that interface is value-only and the region cannot inherit caller references.
    ///
    /// All attached regions receive one shared boundary, which is widened as follows:
    ///
    ///   - every allocation that some region closure reaches enters as an input appended after the declared ones,
    ///     unless a declared reference input already carries it, in which case it enters at its own position;
    ///   - only the allocations that some closure mutates are published back, as outputs appended after the declared
    ///     ones, unless a declared reference output already publishes them. An allocation the closures merely read
    ///     needs no successor state, which keeps a read-only branch's boundary identical to its source boundary; and
    ///   - every region receives the identical state positions, so a rebuilt condition's branches keep agreeing with
    ///     each other. Only the capture prefix is read per region, because it is the operation's own per-region
    ///     declaration.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation application being rewritten, whose name the diagnostics use and whose per-region
    ///     capture declarations shape the rebuilt region boundaries.
    ///   - `driver`: Application-scoped [`ReferenceDischargeDriver`] supplying the attached regions.
    ///   - `inputs`: Carrier [`ReferenceDischargeValue`]s supplied as this application's inputs, in operation-defined
    ///     order.
    ///   - `leading_input_count`: Number of leading inputs that parameterize the operation itself rather than being
    ///     forwarded to its regions, which is one for a condition's predicate and zero for a call.
    ///   - `widened_operation_fn`: Function called once before binding the rebuilt operation, with the number of inputs
    ///     appended after the declared ones (not the total input count) and the rebuilt regions in operation-defined
    ///     order. It returns the operation to bind over that widened input list. Most operations simply return
    ///     `operation.clone()`, while operations with per-input configuration extend that configuration to cover the
    ///     appended inputs. For example, [`RematerializeOperation`](crate::RematerializeOperation) can carry an
    ///     explicit optimization barrier mask with one entry per input. Its callback appends `false` for each added
    ///     captured-reference-state input: appending one input changes `[true, false]` to `[true, false, false]`. This
    ///     keeps the mask aligned with the call's inputs without selecting the added bookkeeping state for the barrier.
    ///     Operations whose payload records region signatures (e.g., instantiated result types of a call) derive them
    ///     from the rebuilt regions, whose discharged references and appended state change those signatures. The
    ///     callback is also called when no inputs are appended, in which case the operation's existing input
    ///     configuration remains valid.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when the application has fewer inputs than `leading_input_count`,
    /// when a leading input is a reference, when an attached region's boundary does not forward the remaining inputs
    /// positionally, when a region closure reaches an allocation that never entered the boundary or consumes one, when
    /// a region returns an allocation its caller never threaded, when the attached regions disagree on which outputs
    /// denote references, or when a region mutates an allocation the widening did not predict. Returns
    /// [`ProgramError::UnsupportedOperation`] when a skipped region would require threading reference state.
    pub fn discharge_positional_region_operation<
        O: Operation<Type = C::Type>,
        D: ReferenceDischargeDriver<C, P>,
        F: FnOnce(
            usize,
            &[Program<C::Constant, C::Operation, Vec<C::Constant>, Vec<C::Constant>>],
        ) -> Result<O, ProgramError>,
    >(
        &self,
        operation: &O,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
        leading_input_count: usize,
        widened_operation_fn: F,
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError>
    where
        C: Context<Type: From<P::Referent>, Operation: From<O>>,
    {
        let name = operation.name();
        if inputs.len() < leading_input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` forwards its inputs after {} leading inputs but the application has {} inputs",
                name,
                leading_input_count,
                inputs.len(),
            )));
        }
        let (leading, forwarded) = inputs.split_at(leading_input_count);
        for (index, input) in leading.iter().enumerate() {
            input.try_as_value(&format!("a value leading input {index} of `{name}`"))?;
        }
        let forwarded_allocations =
            forwarded.iter().map(|input| self.boundary_allocation(input)).collect::<Result<Vec<_>, _>>()?;

        // Every region forwards the same inputs, so one summary of all of them decides one shared boundary. It is
        // seeded from the first region rather than from an empty summary, because merging keeps the receiver's declared
        // output allocations and an empty summary declares none.
        let region_count = driver.region_count();
        let mut summary: Option<ReferenceDischargeRegionSummary> = None;
        for index in 0..region_count {
            let region = driver.region(index)?;

            check_count!("input", region.input_ids(), forwarded.len(), ProgramError);

            let region_summary = if self.skips_region(region.id()) {
                // A skipped body is not summarized, so it cannot report the identity or final state of a caller
                // reference. It must be isolated from every caller reference instead.
                self.validate_skipped_region(operation, index, region, forwarded)?;
                ReferenceDischargeRegionSummary {
                    output_allocations: vec![None; region.output_ids().len()],
                    ..Default::default()
                }
            } else {
                self.region_summary(operation, index, region, forwarded_allocations.as_slice())?
            };

            match &mut summary {
                Some(summary) => summary.merge(&region_summary),
                None => summary = Some(region_summary),
            }
        }
        let summary = summary.ok_or_else(|| {
            ProgramError::MalformedProgram(format!("operation `{name}` forwards its inputs but attaches no regions"))
        })?;

        // Every reached allocation absent from the forwarded inputs enters through an added input: a discharged capture
        // crosses as state and a preserved capture crosses as its destination reference, so the rebuilt region can bind
        // its inherited capture scope. A region that returns a discharged reference already publishes its final state
        // at that output position, so only a mutated state allocation absent from the declared outputs leaves through
        // an added output. The complete published set is what the rebuilt regions are held to.
        let forwarded_allocation_set = forwarded_allocations.iter().copied().flatten().collect::<BTreeSet<_>>();
        let widening = self.boundary_widening(&summary, &forwarded_allocation_set)?;
        let entering = widening.entering();
        let represented = summary.output_allocations().iter().copied().flatten().collect::<BTreeSet<_>>();
        let leaving = widening
            .published()
            .iter()
            .copied()
            .filter(|allocation| !represented.contains(allocation))
            .collect::<Vec<_>>();

        let source_output_count = driver.region(0)?.output_ids().len();
        let mut regions = Vec::with_capacity(region_count);
        for index in 0..region_count {
            let region = driver.region(index)?;
            if self.skips_region(region.id()) {
                if !entering.is_empty() || !leaving.is_empty() {
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!("cannot widen skipped region {index} of `{name}` to thread reference state"),
                    });
                }
                regions.push(region.to_program());
                continue;
            }

            // Every region receives the same state positions, so a rebuilt condition's branches keep agreeing with
            // each other. Only the capture prefix is read per region, because it is the operation's own per-region
            // declaration.
            let boundary = ReferenceDischargeRegionBoundary::new(
                operation,
                index,
                forwarded_allocations.clone(),
                ReferenceDischargeRegionBoundaryInsertion::new(entering.to_vec(), forwarded.len()),
                [ReferenceDischargeRegionBoundaryInsertion::new(leaving.clone(), source_output_count).into()],
            );

            let result = driver.rebuild_region(self, region, &boundary)?;
            result.validate_predicted_mutations(widening.published(), name)?;
            result.validate_predicted_output_allocations(summary.output_allocations(), name)?;
            regions.push(result.into_program());
        }
        let output_allocations = summary.output_allocations();

        let mut boundary_values = Vec::with_capacity(inputs.len() + entering.len());
        for input in inputs {
            boundary_values.push(self.boundary_value(input)?);
        }
        for allocation in entering {
            boundary_values.push(
                self.boundary_value(&ReferenceDischargeValue::Reference(self.allocation_reference(*allocation)?))?,
            );
        }
        let widened_operation = widened_operation_fn(entering.len(), regions.as_slice())?;
        let outputs = self.parent().bind(widened_operation, regions, boundary_values.as_slice())?;
        check_count!("output", outputs, source_output_count + leaving.len(), ProgramError);

        // A declared output that denotes a reference is reported as the handle the caller already holds rather than as
        // a value. For a discharged reference that output carried its final state, which is merged back. For a
        // preserved reference it carried the reference itself, and there is nothing to merge. Appended outputs publish
        // the remaining final states.
        let mut results = Vec::with_capacity(source_output_count);
        for (position, output) in outputs.into_iter().enumerate() {
            if position >= source_output_count {
                self.set_discharged_state(leaving[position - source_output_count], output, true)?;
                continue;
            }
            match output_allocations[position] {
                Some(allocation) => {
                    self.merge_boundary_state(&summary, &widening, allocation, output)?;
                    let forwarded = forwarded_allocations
                        .iter()
                        .position(|candidate| *candidate == Some(allocation))
                        .and_then(|position| forwarded.get(position).cloned());
                    results.push(match forwarded {
                        Some(forwarded) => forwarded,
                        None => ReferenceDischargeValue::from(self.allocation_reference(allocation)?),
                    });
                }
                None => results.push(ReferenceDischargeValue::Value(output)),
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::cell::RefCell;
    use std::collections::{BTreeSet, HashMap, HashSet};
    use std::fmt::Display;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReference, ArrayReferenceDischarge,
        ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayReferenceTransformPath, ArrayType, DataType,
    };
    use crate::captures::CaptureReference;
    use crate::contexts::EagerContext;
    use crate::interpretation::{InterpretableOperation, InterpretationDriver};
    use crate::macros::impl_guardless_operation;
    use crate::operations::{
        Add, AddOperation, CallOperation, CompositeOperation, ConditionOperation, CustomRuleDefinition,
        CustomRuleRegistration, ReferenceAddUpdateOperation, ReferenceFreezeOperation, ReferenceNewOperation,
        ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation,
    };
    use crate::parameters::{Parameter, Placeholder};
    use crate::programs::ProgramError;
    use crate::programs::atoms::AtomId;
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::effects::{EffectClass, EffectClasses, Effects, ReferenceAccessMode, ReferenceEffect};
    use crate::programs::identities::NoIdentity;
    use crate::programs::instructions::{Instruction, InstructionId};
    use crate::programs::operations::{Operation, OperationFormatter, OperationProjection};
    use crate::programs::programs::ProgramRenderingMode;
    use crate::programs::provenance::{Provenance, ProvenanceScope};
    use crate::programs::references::analysis::ReferenceAnalysisError;
    use crate::programs::references::operations::{ReferenceAccessDescriptor, ReferenceAccessOperation};
    use crate::programs::references::transforms::{BoundReferenceTransform, ReferenceViewOverlap};
    use crate::programs::references::types::ReferenceType;
    use crate::programs::regions::{EmptyRegionDriver, OutputRegionProvenance, RegionId, RegionInterface, RegionSlot};
    use crate::programs::types::{Type, TypeError, Typed};
    use crate::programs::values::{Value, ValueDirectDispatch};

    use super::*;

    // The fixtures below are the non-array prototype universe shared by the interpreter tests: a deliberately small
    // reference universe whose referents are fixed-length integer lists and whose transforms select contiguous
    // sub-ranges. It is the standing proof that the discharge architecture has not silently become array-shaped,
    // because nothing in it mentions arrays and its alias mechanics are real rather than trivial.

    thread_local! {
        static OBSERVED_ALLOCATION_POSITIONS: RefCell<Vec<Option<InstructionId>>> =
            const { RefCell::new(Vec::new()) };
    }

    /// Destination universe of the prototype programs.
    type ListDestination = EagerContext<ListIrValue, ListOperation>;

    /// Discharge context over the prototype destination universe.
    type ListDischargeContext = ReferenceDischargeContext<ListDestination, ListReferenceDischarge>;

    /// Referent type of the prototype universe: a list of integers with a fixed length.
    #[derive(Clone, Debug, PartialEq)]
    struct ListType {
        length: usize,
    }

    impl Display for ListType {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "list<{}>", self.length)
        }
    }

    impl Parameter for ListType {}

    impl Type for ListType {
        type Identity = NoIdentity;
        type Refinements = ();

        fn is_convertible_to(&self, other: &Self) -> bool {
            self == other
        }

        fn is_refined_by(&self, other: &Self) -> bool {
            self == other
        }

        fn is_scalar(&self) -> bool {
            self.length == 1
        }

        fn is_complex(&self) -> bool {
            false
        }
    }

    /// Type universe of the prototype programs, pairing list values with references to them.
    #[derive(Clone, Debug, PartialEq)]
    enum ListIrType {
        List(ListType),
        Reference(ReferenceType<ListType>),
    }

    impl Display for ListIrType {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::List(r#type) => Display::fmt(r#type, formatter),
                Self::Reference(r#type) => Display::fmt(r#type, formatter),
            }
        }
    }

    impl Parameter for ListIrType {}

    impl From<ListType> for ListIrType {
        fn from(r#type: ListType) -> Self {
            Self::List(r#type)
        }
    }

    impl From<ReferenceType<ListType>> for ListIrType {
        fn from(r#type: ReferenceType<ListType>) -> Self {
            Self::Reference(r#type)
        }
    }

    impl<'t> TryFrom<&'t ListIrType> for &'t ReferenceType<ListType> {
        type Error = TypeError;

        fn try_from(r#type: &'t ListIrType) -> Result<Self, Self::Error> {
            match r#type {
                ListIrType::Reference(r#type) => Ok(r#type),
                ListIrType::List(_) => Err(TypeError::invalid("expected reference type but got list type")),
            }
        }
    }

    impl Type for ListIrType {
        type Identity = NoIdentity;
        type Refinements = ();

        fn is_convertible_to(&self, other: &Self) -> bool {
            self == other
        }

        fn is_refined_by(&self, other: &Self) -> bool {
            self == other
        }

        fn is_scalar(&self) -> bool {
            matches!(self, Self::List(r#type) if r#type.is_scalar())
        }

        fn is_complex(&self) -> bool {
            false
        }

        fn is_reference(&self) -> bool {
            matches!(self, Self::Reference(_))
        }
    }

    /// Value universe of the prototype programs.
    #[derive(Clone, Debug, PartialEq)]
    enum ListIrValue {
        /// Concrete list payload.
        List(Vec<i64>),

        /// Reference value surviving in a destination program. The prototype universe has no runtime allocation behind
        /// it, which is what makes it a good test of the machinery that must never look inside one.
        Reference(ReferenceType<ListType>),
    }

    impl ListIrValue {
        /// Returns the list payload of this value, or an error when it is a reference.
        fn list(&self) -> Result<&[i64], ProgramError> {
            match self {
                Self::List(elements) => Ok(elements.as_slice()),
                Self::Reference(r#type) => {
                    Err(ProgramError::MalformedProgram(format!("expected a list but got `{}`", r#type)))
                }
            }
        }
    }

    impl Display for ListIrValue {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::List(elements) => write!(formatter, "{elements:?}"),
                Self::Reference(r#type) => Display::fmt(r#type, formatter),
            }
        }
    }

    impl Parameter for ListIrValue {}

    impl Typed for ListIrValue {
        type Type = ListIrType;

        fn r#type(&self) -> Cow<'_, ListIrType> {
            match self {
                Self::List(elements) => Cow::Owned(ListIrType::List(ListType { length: elements.len() })),
                Self::Reference(r#type) => Cow::Owned(ListIrType::Reference(r#type.clone())),
            }
        }
    }

    impl Value for ListIrValue {
        type Dispatch = ValueDirectDispatch;
        type Domain = EagerContext<Self>;

        fn domain(&self) -> Self::Domain {
            EagerContext::new()
        }

        fn capture_index(&self) -> Option<usize> {
            // Capture seam for the prototype universe, which has no capture constants of its own: a reference-typed
            // constant names the capture position given by its referent length. The seam is the only universe-specific
            // part of capture resolution, so supplying one here exercises every branch of it without inventing a second
            // constant family.
            match self {
                Self::Reference(r#type) => Some(r#type.referent().length),
                Self::List(_) => None,
            }
        }
    }

    impl Add for ListIrValue {
        fn add(&self, rhs: &Self) -> Result<Self, ProgramError> {
            let (lhs, rhs) = (self.list()?, rhs.list()?);
            if lhs.len() != rhs.len() {
                return Err(ProgramError::MalformedProgram(format!(
                    "cannot add lists of lengths {} and {}",
                    lhs.len(),
                    rhs.len(),
                )));
            }
            Ok(Self::List(lhs.iter().zip(rhs).map(|(lhs, rhs)| lhs + rhs).collect()))
        }
    }

    /// Reference transform of the prototype universe, which also serves as its alias: one contiguous sub-range of the
    /// allocation list.
    #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
    struct ListAlias {
        offset: usize,
        length: usize,
    }

    impl Display for ListAlias {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "slice(offset={}, length={})", self.offset, self.length)
        }
    }

    impl ReferenceTransform for ListAlias {
        type Type = ListIrType;
        type Referent = ListType;

        fn binding_count(&self) -> usize {
            0
        }

        fn validate_bindings(&self, input: &ListType, bindings: &[&ListIrType]) -> Result<(), TypeError> {
            check_count!("binding", bindings, 0, TypeError);
            self.output_type(input).map(|_| ())
        }

        fn output_type(&self, input: &ListType) -> Result<ListType, TypeError> {
            if self.offset.checked_add(self.length).is_none_or(|end| end > input.length) {
                return Err(TypeError::invalid("list transform exceeds its input length"));
            }
            Ok(ListType { length: self.length })
        }

        fn access_type(
            &self,
            input: &ListType,
            _bindings: &[&ListIrType],
            _mode: ReferenceAccessMode,
        ) -> Result<ListType, TypeError> {
            self.output_type(input)
        }

        fn overlap(
            _type: &ListIrType,
            _lhs: &[BoundReferenceTransform<Self>],
            _rhs: &[BoundReferenceTransform<Self>],
        ) -> ReferenceViewOverlap {
            ReferenceViewOverlap::MayOverlap
        }
    }

    /// Binds one single-result prototype operation into a destination. Routing the alias mechanics through the
    /// operation family is what keeps this universe's policy independent of whether its destination executes the
    /// work or stages it, which one policy implementation must be for a rebuilt region to be traced at all.
    fn bind_list<C: Context<Type = ListIrType, Operation: From<ListOperation>>>(
        context: &C,
        operation: ListOperation,
        inputs: &[C::Value],
    ) -> Result<C::Value, ProgramError> {
        let mut outputs = context.bind(operation, Vec::new(), inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    /// Reference discharge policy of the prototype universe.
    #[derive(Copy, Clone, Debug)]
    struct ListReferenceDischarge;

    impl ReferenceDischargeableType for ListIrType {
        type Policy = ListReferenceDischarge;
    }

    // The policy leaves the destination value generic and reaches its alias mechanics through the operation family,
    // which is what one implementation must do to serve both the eager destination this universe's own tests use and
    // the fresh staging destination a rebuilt region is traced into.
    impl<C: Context<Type = ListIrType, Operation: From<ListOperation>>> ReferenceDischargePolicy<C>
        for ListReferenceDischarge
    {
        type Referent = ListType;
        type Transform = ListAlias;
        type Alias = ListAlias;

        fn storage_alias(referent: &ListType) -> ListAlias {
            ListAlias { offset: 0, length: referent.length }
        }

        fn apply_transforms(
            _context: &C,
            alias: &ListAlias,
            transforms: &[ListAlias],
            bindings: &[C::Value],
        ) -> Result<ListAlias, ProgramError> {
            if !bindings.is_empty() {
                return Err(TypeError::invalid("list transforms take no bindings").into());
            }
            transforms.iter().try_fold(*alias, |alias, transform| {
                transform.output_type(&ListType { length: alias.length })?;
                Ok(ListAlias { offset: alias.offset + transform.offset, length: transform.length })
            })
        }

        fn read(context: &C, current: &C::Value, alias: &ListAlias) -> Result<C::Value, ProgramError> {
            bind_list(
                context,
                ListOperation::Select { offset: alias.offset, length: alias.length },
                std::slice::from_ref(current),
            )
        }

        fn write(
            context: &C,
            current: &C::Value,
            replacement: C::Value,
            alias: &ListAlias,
        ) -> Result<C::Value, ProgramError> {
            bind_list(context, ListOperation::Splice { offset: alias.offset }, &[current.clone(), replacement])
        }
    }

    // The prototype universe accumulates by lifting its own addition into the destination, which is the shape a
    // universe whose values carry no arithmetic capability of their own uses.
    impl<C: Context<Type = ListIrType, Operation: From<ListOperation>>> ReferenceAccumulationPolicy<C>
        for ListReferenceDischarge
    {
        fn accumulate(
            context: &C,
            current: &C::Value,
            update: C::Value,
            alias: &ListAlias,
        ) -> Result<C::Value, ProgramError> {
            let selected = Self::read(context, current, alias)?;
            let accumulated = bind_list(context, ListOperation::Add, &[selected, update])?;
            bind_list(context, ListOperation::Splice { offset: alias.offset }, &[current.clone(), accumulated])
        }
    }

    /// Operation family of the prototype universe.
    #[derive(Copy, Clone, Debug)]
    enum ListOperation {
        Add,

        Select {
            offset: usize,
            length: usize,
        },

        Splice {
            offset: usize,
        },

        ReferenceNew,

        Read(Option<ListAlias>),

        Write(Option<ListAlias>),

        Swap(Option<ListAlias>),

        AddUpdate(Option<ListAlias>),

        AtomicAddUpdate(Option<ListAlias>),

        Freeze,

        UnreportedFreeze,

        Call,

        ScopedCall {
            /// Leading inputs that establish a new capture scope, or none to inherit the outer scope.
            capture_count: Option<usize>,

            /// Sole permitted access mode, or none to permit all modes.
            allowed: Option<ReferenceAccessMode>,

            /// Whether each reference output must preserve the corresponding input's identity.
            identity: bool,

            /// Whether the attached region is a rule for later transforms rather than an executed computation.
            dormant: bool,
        },

        /// Identity that defers part of its discharge, like a call whose rules are traced on demand, until its
        /// discharge rule records that it was discharged.
        Deferred {
            discharged: bool,
        },
    }

    impl Display for ListOperation {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.render(formatter, 0)
        }
    }

    impl Operation for ListOperation {
        type Type = ListIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Add => "list.add",
                Self::Select { .. } => "list.select",
                Self::Splice { .. } => "list.splice",
                Self::ReferenceNew => "list.reference_new",
                Self::Read(_) => "list.read",
                Self::Write(_) => "list.write",
                Self::Swap(_) => "list.swap",
                Self::AddUpdate(_) => "list.add_update",
                Self::AtomicAddUpdate(_) => "list.atomic_add_update",
                Self::Freeze => "list.freeze",
                Self::UnreportedFreeze => "test.unreported_freeze",
                Self::Call => "list.call",
                Self::ScopedCall { .. } => "test.scoped_call",
                Self::Deferred { .. } => "test.deferred",
            }
        }

        fn region_slots(&self) -> &'static [RegionSlot] {
            match self {
                Self::ScopedCall { dormant: true, .. } => const { &[RegionSlot::rule("rule")] },
                Self::Call | Self::ScopedCall { .. } => const { &[RegionSlot::computation("callee")] },
                _ => &[],
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ListIrType],
            region_interfaces: &[RegionInterface<ListIrType>],
        ) -> Result<Vec<ListIrType>, TypeError> {
            let referent = |index: usize| match input_types.get(index) {
                Some(ListIrType::Reference(reference)) => Ok(reference.referent().clone()),
                _ => Err(TypeError::invalid(format!("`{}` expects a reference input", self.name()))),
            };
            match self {
                Self::Add => {
                    check_count!("input", input_types, 2, TypeError);
                    Ok(vec![input_types[0].clone()])
                }
                Self::Select { offset, length } => {
                    check_count!("input", input_types, 1, TypeError);
                    let ListIrType::List(source) = &input_types[0] else {
                        return Err(TypeError::invalid("`list.select` expects a list input"));
                    };
                    if offset + length > source.length {
                        return Err(TypeError::invalid(format!(
                            "selection [{offset}, {}) does not fit `{source}`",
                            offset + length,
                        )));
                    }
                    Ok(vec![ListIrType::List(ListType { length: *length })])
                }
                Self::Splice { offset } => {
                    check_count!("input", input_types, 2, TypeError);
                    let (ListIrType::List(target), ListIrType::List(update)) = (&input_types[0], &input_types[1])
                    else {
                        return Err(TypeError::invalid("`list.splice` expects two list inputs"));
                    };
                    if offset + update.length > target.length {
                        return Err(TypeError::invalid(format!(
                            "splice [{offset}, {}) does not fit `{target}`",
                            offset + update.length,
                        )));
                    }
                    Ok(vec![input_types[0].clone()])
                }
                Self::ReferenceNew => {
                    check_count!("input", input_types, 1, TypeError);
                    let ListIrType::List(referent) = &input_types[0] else {
                        return Err(TypeError::invalid("`list.reference_new` expects a list input"));
                    };
                    Ok(vec![ListIrType::Reference(ReferenceType::new(referent.clone()))])
                }
                Self::Read(transform) => {
                    check_count!("input", input_types, 1, TypeError);
                    let input = referent(0)?;
                    Ok(vec![ListIrType::List(
                        transform.map_or(Ok(input.clone()), |transform| transform.output_type(&input))?,
                    )])
                }
                Self::Freeze | Self::UnreportedFreeze => {
                    check_count!("input", input_types, 1, TypeError);
                    Ok(vec![ListIrType::List(referent(0)?)])
                }
                Self::Write(transform) => {
                    check_count!("input", input_types, 2, TypeError);
                    let input = referent(0)?;
                    if let Some(transform) = transform {
                        transform.output_type(&input)?;
                    }
                    Ok(Vec::new())
                }
                Self::Swap(transform) => {
                    check_count!("input", input_types, 2, TypeError);
                    let input = referent(0)?;
                    Ok(vec![ListIrType::List(
                        transform.map_or(Ok(input.clone()), |transform| transform.output_type(&input))?,
                    )])
                }
                Self::AddUpdate(transform) | Self::AtomicAddUpdate(transform) => {
                    check_count!("input", input_types, 2, TypeError);
                    let input = referent(0)?;
                    if let Some(transform) = transform {
                        transform.output_type(&input)?;
                    }
                    Ok(Vec::new())
                }
                Self::Call | Self::ScopedCall { .. } => {
                    check_count!("region", region_interfaces, 1, TypeError);
                    check_count!("input", input_types, region_interfaces[0].input_types().len(), TypeError);
                    Ok(region_interfaces[0].output_types().to_vec())
                }
                Self::Deferred { .. } => {
                    check_count!("input", input_types, 1, TypeError);
                    Ok(input_types.to_vec())
                }
            }
        }

        fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
            if matches!(self, Self::Call | Self::ScopedCall { dormant: false, .. }) && region_index == 0 {
                InputRegionProvenance::Input { index: input_index }
            } else {
                InputRegionProvenance::None
            }
        }

        fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
            match self {
                Self::Call | Self::ScopedCall { .. } => vec![OutputRegionProvenance { region_index: 0, output_index }],
                _ => Vec::new(),
            }
        }

        fn region_capture_input_count(&self, _region_index: usize) -> Option<usize> {
            match self {
                Self::ScopedCall { capture_count, .. } => *capture_count,
                _ => None,
            }
        }

        fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
            matches!(self, Self::ScopedCall { identity: true, .. }).then_some(output_index)
        }

        fn allows_reference_access_through_region_input(
            &self,
            _region_index: usize,
            mode: ReferenceAccessMode,
        ) -> bool {
            match self {
                Self::ScopedCall { allowed: Some(allowed), .. } => mode == *allowed,
                _ => true,
            }
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let access = |mode| {
                Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Access { input_index: 0, mode }]).unwrap()
            };
            let effects = match self {
                Self::ReferenceNew => {
                    Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap()
                }
                Self::Read(_) => access(ReferenceAccessMode::Read),
                Self::Write(_) => access(ReferenceAccessMode::Write),
                Self::Swap(_) => access(ReferenceAccessMode::ReadWrite),
                Self::AddUpdate(_) => access(ReferenceAccessMode::Accumulate),
                Self::AtomicAddUpdate(_) => access(ReferenceAccessMode::AtomicAccumulate),
                Self::Freeze => access(ReferenceAccessMode::Consume),
                Self::UnreportedFreeze => Effects::explicit(EffectClasses::single(EffectClass::OrderedState)),
                Self::Add
                | Self::Select { .. }
                | Self::Splice { .. }
                | Self::Call
                | Self::ScopedCall { .. }
                | Self::Deferred { .. } => return Cow::Borrowed(Effects::empty()),
            };
            Cow::Owned(effects)
        }

        fn defers_reference_discharge(&self) -> bool {
            matches!(self, Self::Deferred { discharged: false })
        }

        fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
            // Accesses with a transform render their path like the array access operations, so program snapshots show
            // when a rewrite keeps or drops a transform.
            match self {
                Self::Read(Some(transform))
                | Self::Write(Some(transform))
                | Self::Swap(Some(transform))
                | Self::AddUpdate(Some(transform))
                | Self::AtomicAddUpdate(Some(transform)) => {
                    OperationFormatter::new(formatter, indentation, self.name())?
                        .bracketed(|formatter| formatter.list("transforms", &[transform]))
                }
                Self::Deferred { discharged: true } => OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|formatter| formatter.field("discharged", true)),
                _ => formatter.write_str(self.name()),
            }
        }
    }

    // One implementation covers every prototype operation, which is why the accumulating rule's
    // `ReferenceAccumulationPolicy` requirement appears as an implementation-level bound here: closed
    // operation-enum dispatch reintroduces the union that the policy split otherwise keeps separate.
    impl<C: Context<Type = ListIrType, Operation: From<ListOperation>>>
        ReferenceDischargeableOperation<C, ListReferenceDischarge> for ListOperation
    {
        fn discharge_references<D: ReferenceDischargeDriver<C, ListReferenceDischarge>>(
            &self,
            context: &ReferenceDischargeContext<C, ListReferenceDischarge>,
            driver: &D,
            inputs: &[ReferenceDischargeValue<C, ListReferenceDischarge>],
        ) -> Result<Vec<ReferenceDischargeValue<C, ListReferenceDischarge>>, ProgramError> {
            match self {
                Self::Add | Self::Select { .. } | Self::Splice { .. } => {
                    context.discharge_reference_free_operation(self, driver, inputs)
                }
                Self::Deferred { .. } => {
                    context.discharge_reference_free_operation(&Self::Deferred { discharged: true }, driver, inputs)
                }
                Self::ReferenceNew => {
                    check_count!("input", inputs, 1, ProgramError);
                    OBSERVED_ALLOCATION_POSITIONS
                        .with_borrow_mut(|positions| positions.push(driver.source_instruction_id()));
                    let initial = inputs[0].try_as_value("an initial state")?.clone();
                    let initial_type = initial.r#type().into_owned();
                    let output_type = self.infer_output_types(std::slice::from_ref(&initial_type), &[])?.remove(0);
                    let r#type = <&ReferenceType<ListType>>::try_from(&output_type)
                        .map_err(|_| {
                            ProgramError::MalformedProgram(
                                "`list.reference_new` produced a non-reference type".to_string(),
                            )
                        })?
                        .clone();
                    if context.selects_internal(driver.source_instruction_id(), 0) {
                        return Ok(vec![context.bind_discharged(r#type, initial)?.into()]);
                    }
                    let mut outputs = context.parent().bind(*self, Vec::new(), std::slice::from_ref(&initial))?;
                    check_count!("output", outputs, 1, ProgramError);
                    Ok(vec![context.bind_preserved(r#type, outputs.remove(0))?.into()])
                }
                Self::Read(transform) => {
                    check_count!("input", inputs, 1, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to read")?;
                    Ok(vec![ReferenceDischargeValue::Value(context.read_through(
                        reference,
                        transform.as_slice(),
                        &[],
                    )?)])
                }
                Self::Write(transform) => {
                    check_count!("input", inputs, 2, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to write")?;
                    let replacement = inputs[1].try_as_value("a replacement value")?.clone();
                    context.write_through(reference, replacement, transform.as_slice(), &[])?;
                    Ok(Vec::new())
                }
                Self::Swap(transform) => {
                    check_count!("input", inputs, 2, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to replace")?;
                    let replacement = inputs[1].try_as_value("a replacement value")?.clone();
                    Ok(vec![ReferenceDischargeValue::Value(context.swap_through(
                        reference,
                        replacement,
                        transform.as_slice(),
                        &[],
                    )?)])
                }
                Self::AddUpdate(transform) | Self::AtomicAddUpdate(transform) => {
                    check_count!("input", inputs, 2, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to accumulate into")?;
                    let update = inputs[1].try_as_value("an update value")?.clone();
                    context.accumulate_through(reference, update, transform.as_slice(), &[])?;
                    Ok(Vec::new())
                }
                Self::Freeze => {
                    check_count!("input", inputs, 1, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to freeze")?;
                    Ok(vec![ReferenceDischargeValue::Value(context.consume(reference)?)])
                }
                Self::UnreportedFreeze => {
                    check_count!("input", inputs, 1, ProgramError);
                    let reference = inputs[0].try_as_reference("a reference to freeze")?;
                    Ok(vec![ReferenceDischargeValue::Value(context.consume(reference)?)])
                }
                Self::Call | Self::ScopedCall { .. } => {
                    context.discharge_positional_region_operation(self, driver, inputs, 0, |_, _| Ok(*self))
                }
            }
        }
    }

    impl_guardless_operation!(ListOperation);

    /// Region-policy stand-in that permits exactly one non-consuming reference access mode.
    #[derive(Copy, Clone, Debug)]
    struct SingleModeRegionOperation(ReferenceAccessMode);

    impl Display for SingleModeRegionOperation {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str(self.name())
        }
    }

    impl Operation for SingleModeRegionOperation {
        type Type = ListIrType;

        fn name(&self) -> &'static str {
            "test.single_mode_region"
        }

        fn region_slots(&self) -> &'static [RegionSlot] {
            const { &[RegionSlot::computation("body")] }
        }

        fn infer_output_types(
            &self,
            _input_types: &[ListIrType],
            _region_interfaces: &[RegionInterface<ListIrType>],
        ) -> Result<Vec<ListIrType>, TypeError> {
            Ok(Vec::new())
        }

        fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
            region_index == 0 && mode == self.0
        }
    }

    impl<C: Domain<Type = ListIrType, Value = ListIrValue>> InterpretableOperation<C> for ListOperation {
        fn interpret<D: InterpretationDriver<C>>(
            &self,
            context: &C,
            driver: &D,
            inputs: &[ListIrValue],
        ) -> Result<Vec<ListIrValue>, ProgramError> {
            match self {
                Self::Call | Self::ScopedCall { .. } => driver.interpret_region(context, 0, inputs.to_vec()),
                Self::Add => {
                    check_count!("input", inputs, 2, ProgramError);
                    Ok(vec![inputs[0].add(&inputs[1])?])
                }
                Self::Select { offset, length } => {
                    check_count!("input", inputs, 1, ProgramError);
                    let elements = inputs[0].list()?;
                    let selected = elements.get(*offset..offset + length).ok_or_else(|| {
                        ProgramError::MalformedProgram(format!(
                            "selection [{}, {}) does not fit a list of length {}",
                            offset,
                            offset + length,
                            elements.len(),
                        ))
                    })?;
                    Ok(vec![ListIrValue::List(selected.to_vec())])
                }
                Self::Splice { offset } => {
                    check_count!("input", inputs, 2, ProgramError);
                    let mut spliced = inputs[0].list()?.to_vec();
                    let update = inputs[1].list()?;
                    let length = spliced.len();
                    let range = spliced.get_mut(*offset..offset + update.len()).ok_or_else(|| {
                        ProgramError::MalformedProgram(format!(
                            "splice [{}, {}) does not fit a list of length {}",
                            offset,
                            offset + update.len(),
                            length,
                        ))
                    })?;
                    range.clone_from_slice(update);
                    Ok(vec![ListIrValue::List(spliced)])
                }
                _ => Err(ProgramError::UnsupportedOperation {
                    message: format!("`{}` must be discharged before interpretation", self.name()),
                }),
            }
        }
    }

    /// Builds a caller-local allocation passed to one nested region, optionally named there through a capture.
    fn summary_region_with_local_reference(
        operation: ListOperation,
        access: ListOperation,
        captured: bool,
    ) -> Program<ListCapture, ListOperation, Vec<ListCapture>, Vec<ListCapture>> {
        let reference_type = ListIrType::Reference(ReferenceType::new(ListType { length: 2 }));
        let mut nested = ProgramBuilder::<ListCapture, ListOperation>::new();
        let input = nested.add_input(reference_type.clone());
        let reference = if captured { nested.add_constant(ListCapture::new(0, reference_type)) } else { input };
        let output = nested.add_instruction(access, Vec::new(), vec![reference], None).unwrap()[0];
        let nested = nested
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let local = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let nested = builder.import_program(nested);
        let output = builder.add_instruction(operation, vec![nested], vec![local], None).unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Builds a region that passes capture two to a callee which ignores it and forwards a non-reference value.
    fn region_forwarding_an_unread_capture() -> Program<ListIrValue, ListOperation, Vec<ListIrValue>, Vec<ListIrValue>>
    {
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let forwarded = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![forwarded], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee = builder.import_program(callee);
        let captured = builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let value = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let forwarded =
            builder.add_instruction(ListOperation::Call, vec![callee], vec![captured, value], None).unwrap()[0];
        builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![forwarded], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    /// Builds a reference-free test program with the requested flat boundary arities.
    fn boundary_program(
        input_count: usize,
        output_count: usize,
    ) -> Program<ListCapture, ListOperation, Vec<ListCapture>, Vec<ListCapture>> {
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        for index in 0..input_count {
            builder.add_input(ListIrType::List(ListType { length: index + 1 }));
        }
        let outputs = (0..output_count)
            .map(|index| {
                builder.add_constant(ListCapture::new(index, ListIrType::List(ListType { length: index + 1 })))
            })
            .collect::<Vec<_>>();
        builder.build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count]).unwrap()
    }

    /// Capture-constant family used by the capture-aware transform tests.
    type ListCapture = CaptureReference<ListIrType>;

    /// Closed list program used by the capture-aware transform tests.
    type ClosedListProgram = ClosedProgram<ListIrValue, ListCapture, ListOperation, Vec<ListCapture>, Vec<ListCapture>>;

    /// Builds a program exposing one external input and one internal allocation as selectable
    /// [`ReferenceDischargeTarget`]s.
    fn program_with_external_and_internal_reference_targets()
    -> Program<ListCapture, ListOperation, Vec<ListCapture>, Vec<ListCapture>> {
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let public = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation =
            builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let read = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![public], None).unwrap()[0];
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![read, frozen], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap()
    }

    /// Builds a closed program whose attached region reads a reference solely through a capture constant.
    fn closed_list_program_with_nested_reference_capture() -> ClosedListProgram {
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let mut callee_builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let captured_reference =
            callee_builder.add_constant(ListCapture::new(0, ListIrType::Reference(reference_type.clone())));
        let observed = callee_builder
            .add_instruction(ListOperation::Read(None), Vec::new(), vec![captured_reference], None)
            .unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![observed], Vec::<Placeholder>::new(), vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let callee = builder.import_program(callee);
        let observed = builder.add_instruction(ListOperation::Call, vec![callee], Vec::new(), None).unwrap()[0];
        let source = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![observed], Vec::<Placeholder>::new(), vec![Placeholder])
            .unwrap();
        ClosedProgram::new(source, vec![ListIrValue::Reference(reference_type)]).unwrap()
    }

    /// Builds a region that writes its first reference input, reads its second and third, and returns the third's
    /// snapshot as a value, so that its summary records one mutated and two read-only caller allocations.
    fn list_region_writing_one_and_reading_two_references()
    -> Program<ListIrValue, ListOperation, Vec<ListIrValue>, Vec<ListIrValue>> {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let written = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let observed = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let forwarded = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        builder
            .add_instruction(ListOperation::Write(None), Vec::new(), vec![written, update], None)
            .unwrap();
        builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![observed], None).unwrap();
        let snapshot =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![forwarded], None).unwrap()[0];
        builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder; 4], vec![Placeholder])
            .unwrap()
    }

    /// Summarizes a region that writes one caller allocation, reads a preserved one, and reads a third allocation
    /// whose snapshot it returns. Returns the context, allocations in binding order, and summary under `list.call`.
    fn summarized_region_with_three_allocations()
    -> (ListDischargeContext, [ReferenceDischargeAllocationId; 3], ReferenceDischargeRegionSummary) {
        let region = list_region_writing_one_and_reading_two_references();
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let written = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        let observed = context
            .bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type.clone()))
            .unwrap();
        let forwarded = context.bind_discharged(reference_type, ListIrValue::List(vec![5, 6])).unwrap();
        let allocations = [written.allocation_id(), observed.allocation_id(), forwarded.allocation_id()];
        let inputs = [Some(allocations[0]), Some(allocations[1]), Some(allocations[2]), None];
        let summary = context.region_summary(&ListOperation::Call, 0, region.entry_region_ref(), &inputs).unwrap();
        (context, allocations, summary)
    }

    /// Array IR values used to exercise immutable state reconstruction.
    type DischargeValue = ArrayIrValue<Array>;

    /// Array IR operations used by the discharge integration fixtures.
    type DischargeOperation = ArrayIrOperation<Array>;

    /// Captured array IR value in the reference discharge fixtures.
    type DischargeCapture = CaptureReference<ArrayIrType>;

    /// Captured array payload in the reference discharge fixtures.
    type DischargeArrayCapture = CaptureReference<ArrayType>;

    /// Operation family used by captured array discharge programs.
    type DischargeCaptureOperation = ArrayIrOperation<DischargeArrayCapture>;

    #[test]
    fn test_reference_discharge_target_ordering_hashing_and_rendering() {
        let program = boundary_program(0, 0);
        let entry = program.entry();
        let external_capture = ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 });
        let external_input = ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 });
        let first_internal =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 0), output_index: 0 };
        let second_output =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 0), output_index: 1 };
        let second_internal =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 1), output_index: 0 };

        assert_eq!(external_capture, external_capture);
        assert_ne!(external_capture, external_input);
        assert!(external_capture < external_input);
        assert!(external_input < first_internal);
        assert!(first_internal < second_output);
        assert!(second_output < second_internal);

        let targets = HashSet::from([external_capture, first_internal]);
        assert!(targets.contains(&external_capture));
        assert!(targets.contains(&first_internal));
        assert!(!targets.contains(&external_input));
        assert_eq!(external_capture.to_string(), "external capture 0");
        assert_eq!(first_internal.to_string(), "internal allocation at `^0[0]` output 0");
        assert_eq!(format!("{external_capture:?}"), "External(Capture { index: 0 })");
    }

    #[test]
    fn test_reference_discharge_targets_everything() {
        let program = program_with_external_and_internal_reference_targets();
        let external = ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 });
        let internal =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(program.entry(), 0), output_index: 0 };
        let everything = ReferenceDischargeTargets::everything();
        assert!(everything.selects(external));
        assert!(everything.selects(internal));
    }

    #[test]
    fn test_reference_discharge_targets_from_targets() {
        let program = program_with_external_and_internal_reference_targets();
        let external = ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 });
        let internal =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(program.entry(), 0), output_index: 0 };

        // A validated set selects exactly the targets it was given, in any order, and a clone selects the same set.
        let selected = ReferenceDischargeTargets::from_targets(&program, 0, &[external]).unwrap();
        assert!(selected.selects(external));
        assert!(!selected.selects(internal));
        let cloned = selected.clone();
        assert!(cloned.selects(external));
        assert!(!cloned.selects(internal));
        let reordered = ReferenceDischargeTargets::from_targets(&program, 0, &[internal, external]).unwrap();
        assert!(reordered.selects(external));
        assert!(reordered.selects(internal));

        // An empty set selects nothing, which is how a caller preserves every reference.
        let empty = ReferenceDischargeTargets::from_targets(&program, 0, &[]).unwrap();
        assert!(!empty.selects(external));
        assert!(!empty.selects(internal));
    }

    #[test]
    fn test_reference_discharge_targets_from_targets_rejects_invalid_set_shape() {
        let program = program_with_external_and_internal_reference_targets();
        let entry = program.entry();
        let allocation =
            ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 0), output_index: 0 };

        assert_eq!(
            ReferenceDischargeTargets::from_targets(&program, 3, &[]).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge target validation requests 3 captures but the program has 2 inputs".to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(&program, 0, &[allocation, allocation]).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets contain internal allocation at `^0[0]` output 0 more than once"
                    .to_string(),
            ),
        );

        // Duplicate detection runs before kind validation because repetition is ambiguous regardless of what is named.
        let invalid = ReferenceDischargeTarget::External(ReferenceSource::Input { index: 7 });
        assert_eq!(
            ReferenceDischargeTargets::from_targets(&program, 0, &[invalid, invalid]).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets contain external input 7 more than once".to_string(),
            ),
        );
    }

    #[test]
    fn test_reference_discharge_targets_from_targets_rejects_invalid_external_targets() {
        let program = program_with_external_and_internal_reference_targets();

        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 })],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include external capture 0 which is not selectable in this program"
                    .to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::External(ReferenceSource::Input { index: 2 })],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include external input 2 which is not selectable in this program"
                    .to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::External(ReferenceSource::Input { index: 1 })],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include external input 1 which is not selectable in this program"
                    .to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::External(ReferenceSource::Input { index: usize::MAX })],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge targets include external input {} which is not selectable in this program",
                usize::MAX,
            )),
        );
    }

    #[test]
    fn test_reference_discharge_targets_from_targets_rejects_invalid_internal_targets() {
        let program = program_with_external_and_internal_reference_targets();
        let entry = program.entry();
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 7), output_index: 0 }],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include internal allocation at `^0[7]` output 0 which is not selectable \
                 in this program"
                    .to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 1), output_index: 0 }],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include internal allocation at `^0[1]` output 0 which is not selectable \
                 in this program"
                    .to_string(),
            ),
        );
        assert_eq!(
            ReferenceDischargeTargets::from_targets(
                &program,
                0,
                &[ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 0), output_index: 1 }],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include internal allocation at `^0[0]` output 1 which is not selectable \
                 in this program"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_program_reference_discharge_targets() {
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 3 })));
        let value = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let program = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![value], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();

        assert_eq!(
            program.reference_discharge_targets(0),
            Ok(vec![
                ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 }),
                ReferenceDischargeTarget::External(ReferenceSource::Input { index: 1 }),
            ]),
        );
        assert_eq!(
            program.reference_discharge_targets(1),
            Ok(vec![
                ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 }),
                ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 }),
            ]),
        );
        assert_eq!(
            program.reference_discharge_targets(2),
            Ok(vec![
                ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 }),
                ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 1 }),
            ]),
        );
        assert_eq!(program.reference_discharge_targets(3), program.reference_discharge_targets(2));
    }

    #[test]
    fn test_program_reference_discharge_targets_enumerates_nested_allocations_once_in_canonical_order() {
        // A callee region that allocates its own local allocation, so that enumeration is exercised across the complete
        // attached region closure rather than the entry region alone.
        let mut callee_builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation = callee_builder
            .add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None)
            .unwrap()[0];
        let frozen =
            callee_builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        let local = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let called = builder.add_instruction(ListOperation::Call, vec![callee], vec![initial], None).unwrap()[0];

        // The same callee region is attached twice, so its interior allocation must be enumerated once rather than
        // once per invocation.
        let repeated = builder.add_instruction(ListOperation::Call, vec![callee], vec![initial], None).unwrap()[0];
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![local], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(
                vec![called, repeated, frozen],
                vec![Placeholder],
                vec![Placeholder; 3],
            )
            .unwrap();

        // Closure traversal order is unspecified, so internal targets must be sorted by instruction and output
        // position. Importing the same region at two call sites must not duplicate the allocation it contains.
        assert_eq!(
            program.reference_discharge_targets(0),
            Ok(vec![
                ReferenceDischargeTarget::Internal { instruction: InstructionId::new(callee, 0), output_index: 0 },
                ReferenceDischargeTarget::Internal {
                    instruction: InstructionId::new(program.entry(), 0),
                    output_index: 0,
                },
            ]),
        );
    }

    #[test]
    fn test_program_reference_discharge_targets_returns_an_empty_set_for_a_reference_free_program() {
        assert_eq!(boundary_program(2, 1).reference_discharge_targets(1), Ok(Vec::new()));
    }

    #[test]
    fn test_program_reference_discharge_targets_rejects_an_oversized_capture_prefix() {
        assert_eq!(
            boundary_program(3, 0).reference_discharge_targets(4),
            Err(ProgramError::MalformedProgram(
                "reference discharge target enumeration requests 4 captures but the program has 3 inputs".to_string(),
            )),
        );
    }

    #[test]
    fn test_reference_discharge_result_into_program_without_external_references() {
        let local = ReferenceDischargeResult::try_from(
            PartialReferenceDischargeResult::new(boundary_program(1, 1), 0, 1, Vec::new()).unwrap(),
        )
        .unwrap();
        let program = local.into_program_without_external_references().unwrap();
        assert_eq!(program.input_count(), 1);
        assert_eq!(program.output_count(), 1);

        let external = ReferenceDischargeResult::try_from(
            PartialReferenceDischargeResult::new(
                boundary_program(1, 1),
                0,
                1,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)],
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            external.into_program_without_external_references().unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "reference discharge cannot discard the binding for external `input 0`".to_string(),
            },
        );
    }

    #[test]
    fn test_reference_discharge_result_try_from() {
        // Operation family that separates the two facts the reference-freedom proof must distinguish: an unrelated
        // ordered-state operation that discharge never touches, and a retained reference operation that it must reject
        // even though its boundary types contain no references.
        #[derive(Copy, Clone, Debug)]
        enum ProofOperation {
            OrderedIo,
            RetainedReference,
        }

        impl Display for ProofOperation {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.name())
            }
        }

        impl Operation for ProofOperation {
            type Type = ListIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::OrderedIo => "test.ordered_io",
                    Self::RetainedReference => "test.retained_reference",
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ListIrType],
                _region_interfaces: &[RegionInterface<ListIrType>],
            ) -> Result<Vec<ListIrType>, TypeError> {
                Ok(input_types.to_vec())
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(match self {
                    Self::OrderedIo => Effects::explicit(EffectClasses::single(EffectClass::OrderedIo)),
                    Self::RetainedReference => Effects::new(
                        EffectClasses::single(EffectClass::OrderedIo),
                        vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
                    )
                    .unwrap(),
                })
            }
        }

        let program = |operations: &[ProofOperation], input_type: ListIrType| {
            let mut builder = ProgramBuilder::<ListCapture, ProofOperation>::new();
            let mut value = builder.add_input(input_type);
            for operation in operations {
                value = builder.add_instruction(*operation, Vec::new(), vec![value], None).unwrap()[0];
            }
            builder
                .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![value], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let partial = |program| PartialReferenceDischargeResult::new(program, 0, 1, Vec::new()).unwrap();

        // Discharge normalizes references and nothing else, so an unrelated ordered-state operation is proof-neutral
        // and its program converts into the reference-free envelope unchanged.
        let discharged = ReferenceDischargeResult::try_from(partial(program(
            &[ProofOperation::OrderedIo],
            ListIrType::List(ListType { length: 2 }),
        )))
        .unwrap();
        assert_eq!(discharged.output_count(), 1);
        assert!(discharged.program().effects().classes().contains(EffectClass::OrderedIo));

        // A surviving reference-typed value is disqualifying wherever it appears, including on the boundary.
        assert_eq!(
            ReferenceDischargeResult::try_from(partial(program(
                &[ProofOperation::OrderedIo],
                ListIrType::Reference(ReferenceType::new(ListType { length: 2 }))
            )))
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge program still contains a reference-typed value and cannot form a full discharge"
                    .to_string(),
            ),
        );

        // A retained reference operation is disqualifying even when every value in the program is non-reference.
        // Checked construction refuses such an application outright, because its declared access names a non-reference
        // input, so the program is assembled unchecked: the proof's independent declaration scan exists precisely for
        // programs that bypassed construction-time validation.
        let retained = {
            let list = ListIrType::List(ListType { length: 2 });
            let mut builder = ProgramBuilder::<ListCapture, ProofOperation>::new();
            let input = builder.add_input(list.clone());
            let value = builder.add_instruction(ProofOperation::OrderedIo, Vec::new(), vec![input], None).unwrap()[0];
            let output = builder.add_variable(list);
            builder.add_instruction_unchecked(Instruction::new(
                ProofOperation::RetainedReference,
                vec![value],
                vec![output],
                Vec::new(),
            ));
            builder
                .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        assert_eq!(
            ReferenceDischargeResult::try_from(partial(retained)).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge program retains reference operation `test.retained_reference` at `^0[1]` and \
                 cannot form a full discharge"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_reference_discharge_result_try_from_checks_the_attached_region_closure() {
        // The entry boundary is reference-free, but its attached callee allocates and consumes a local reference.
        // Inspecting only the entry region would therefore accept this program incorrectly.
        let mut callee_builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation = callee_builder
            .add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None)
            .unwrap()[0];
        let value =
            callee_builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        let value = builder.add_instruction(ListOperation::Call, vec![callee], vec![initial], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let partial = PartialReferenceDischargeResult::new(program, 0, 1, Vec::new()).unwrap();

        assert_eq!(
            ReferenceDischargeResult::try_from(partial).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge program still contains a reference-typed value and cannot form a full discharge"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_partial_reference_discharge_result_new() {
        let bindings = vec![
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, Some(1)),
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None),
        ];
        let result = PartialReferenceDischargeResult::new(boundary_program(2, 2), 1, 1, bindings.clone()).unwrap();
        assert_eq!(result.program().input_count(), 2);
        assert_eq!(result.program().output_count(), 2);
        assert_eq!(result.capture_count(), 1);
        assert_eq!(result.output_count(), 1);
        assert_eq!(result.external_reference_bindings(), bindings);

        let (program, capture_count, output_count, external_reference_bindings) = result.into_parts();
        assert_eq!(program.input_count(), 2);
        assert_eq!(program.output_count(), 2);
        assert_eq!(capture_count, 1);
        assert_eq!(output_count, 1);
        assert_eq!(external_reference_bindings, bindings);
    }

    #[test]
    fn test_partial_reference_discharge_result_new_rejects_invalid_boundary_counts() {
        assert_eq!(
            PartialReferenceDischargeResult::new(boundary_program(0, 0), 1, 0, Vec::new()).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge reports 1 captures but discharged input count is 0".to_string(),
            ),
        );

        assert_eq!(
            PartialReferenceDischargeResult::new(boundary_program(0, 1), 0, 2, Vec::new()).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge reports 2 public outputs but discharged output count is 1".to_string(),
            ),
        );
    }

    #[test]
    fn test_partial_reference_discharge_result_new_rejects_invalid_external_sources() {
        assert_eq!(
            PartialReferenceDischargeResult::new(
                boundary_program(2, 0),
                1,
                0,
                vec![ExternalReferenceBinding::new(ReferenceSource::Capture { index: 1 }, None)],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference source capture 1 lies outside the capture prefix of length 1".to_string(),
            ),
        );
        assert_eq!(
            PartialReferenceDischargeResult::new(
                boundary_program(0, 0),
                0,
                0,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge state for `input 0` names input 0 but discharged input count is 0".to_string(),
            ),
        );

        let duplicate = vec![
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None),
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None),
        ];
        assert_eq!(
            PartialReferenceDischargeResult::new(boundary_program(2, 0), 1, 0, duplicate).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge state source `capture 0` does not follow source `capture 0` in canonical boundary \
                 order"
                    .to_string(),
            ),
        );

        let decreasing = vec![
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None),
            ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None),
        ];
        assert_eq!(
            PartialReferenceDischargeResult::new(boundary_program(2, 0), 1, 0, decreasing).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge state source `capture 0` does not follow source `input 0` in canonical boundary \
                 order"
                    .to_string(),
            ),
        );

        // A binding must name an input that discharge turned into a value; a still reference-typed input was not
        // discharged and cannot carry entering state.
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let undischarged = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![reference], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            PartialReferenceDischargeResult::new(
                undischarged,
                0,
                1,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None)],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge state for `input 0` names input 0, which still has the reference type \
                 `ref<list<2>>`"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_partial_reference_discharge_result_new_rejects_invalid_hidden_outputs() {
        // A program output not covered by the public prefix or a mutated binding is an unaccounted hidden output.
        assert_eq!(
            PartialReferenceDischargeResult::new(boundary_program(1, 1), 0, 0, Vec::new()).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge final states end at output 0 but discharged output count is 1".to_string(),
            ),
        );

        // A mutated binding cannot append a hidden output after the program's complete output boundary.
        assert_eq!(
            PartialReferenceDischargeResult::new(
                boundary_program(1, 1),
                0,
                1,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge final states end at output 2 but discharged output count is 1".to_string(),
            ),
        );

        // Mutated bindings tile the hidden suffix exactly in binding order; they cannot name a public output.
        assert_eq!(
            PartialReferenceDischargeResult::new(
                boundary_program(1, 2),
                0,
                1,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(0))],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge final-state output 0 for `input 0` does not match expected hidden output 1"
                    .to_string(),
            ),
        );

        // A hidden final-state output carries a value; a reference-typed output at that position was not discharged.
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation =
            builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let returns_reference = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![allocation], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            PartialReferenceDischargeResult::new(
                returns_reference,
                0,
                0,
                vec![ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(0))],
            )
            .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge final-state output 0 for `input 0` has the reference type `ref<list<2>>`"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_external_reference_binding_accessors_and_serialization() -> Result<(), serde_json::Error> {
        let read_only = ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None);
        let mutated = ExternalReferenceBinding::new(ReferenceSource::Input { index: 2 }, Some(3));

        assert_eq!(read_only.source(), ReferenceSource::Capture { index: 0 });
        assert!(!read_only.is_mutated());
        assert_eq!(read_only.output_index(), None);
        assert_eq!(mutated.source(), ReferenceSource::Input { index: 2 });
        assert!(mutated.is_mutated());
        assert_eq!(mutated.output_index(), Some(3));
        assert_eq!(read_only, read_only);
        assert_ne!(read_only, mutated);
        let bindings = HashMap::from([(read_only, "read-only"), (mutated, "mutated")]);
        assert_eq!(bindings.get(&read_only), Some(&"read-only"));
        assert_eq!(bindings.get(&mutated), Some(&"mutated"));
        assert_eq!(
            format!("{mutated:?}"),
            "ExternalReferenceBinding { source: Input { index: 2 }, output_index: Some(3) }",
        );
        let encoded = concat!(
            r#"[{"source":{"capture":{"index":0}},"output_index":null},"#,
            r#"{"source":{"input":{"index":2}},"output_index":3}]"#,
        );
        assert_eq!(serde_json::to_string(&[read_only, mutated])?, encoded);
        assert_eq!(serde_json::from_str::<[ExternalReferenceBinding; 2]>(encoded)?, [read_only, mutated]);
        Ok(())
    }

    #[test]
    fn test_reference_source_flat_input_index_round_trips() {
        for (flat_input_index, capture_count, source) in [
            (0, 0, ReferenceSource::Input { index: 0 }),
            (0, 2, ReferenceSource::Capture { index: 0 }),
            (1, 2, ReferenceSource::Capture { index: 1 }),
            (2, 2, ReferenceSource::Input { index: 0 }),
            (4, 2, ReferenceSource::Input { index: 2 }),
        ] {
            assert_eq!(ReferenceSource::from_flat_input_index(flat_input_index, capture_count), source);
            assert_eq!(source.flat_input_index(capture_count), Ok(flat_input_index));
        }
    }

    #[test]
    fn test_reference_source_flat_input_index_rejects_invalid_sources() {
        assert_eq!(
            ReferenceSource::Capture { index: 1 }.flat_input_index(1),
            Err(ProgramError::MalformedProgram(
                "reference source capture 1 lies outside the capture prefix of length 1".to_string(),
            )),
        );
        assert_eq!(
            ReferenceSource::Input { index: usize::MAX }.flat_input_index(1),
            Err(ProgramError::MalformedProgram(format!(
                "reference source input {} overflows the flat boundary after 1 captures",
                usize::MAX,
            ))),
        );
    }

    #[test]
    fn test_reference_source_ordering_rendering_and_serialization() {
        let first_capture = ReferenceSource::Capture { index: 0 };
        let second_capture = ReferenceSource::Capture { index: 1 };
        let first_input = ReferenceSource::Input { index: 0 };
        let second_input = ReferenceSource::Input { index: 1 };

        assert!(first_capture < second_capture);
        assert!(second_capture < first_input);
        assert!(first_input < second_input);
        assert_eq!(first_capture.to_string(), "capture 0");
        assert_eq!(second_input.to_string(), "input 1");
        assert_eq!(format!("{first_capture:?}"), "Capture { index: 0 }");
        assert_eq!(format!("{second_input:?}"), "Input { index: 1 }");
        assert_eq!(
            serde_json::to_string(&[first_capture, second_input]).unwrap(),
            r#"[{"capture":{"index":0}},{"input":{"index":1}}]"#,
        );
    }

    #[test]
    fn test_reference_discharge_value_reports_input_kind_mismatches() {
        // A rule that receives the wrong carrier kind gets a diagnostic naming what it expected, which is what keeps
        // an open set of third-party rules diagnosable without each of them inventing its own message.
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 1 });
        let allocated =
            ReferenceDischargeValue::from(context.bind_discharged(reference_type, ListIrValue::List(vec![1])).unwrap());
        let allocation = allocated.try_as_reference("the allocated allocation").unwrap().allocation_id();
        let value: ReferenceDischargeValue<ListDestination, ListReferenceDischarge> =
            ReferenceDischargeValue::Value(ListIrValue::List(vec![1]));

        assert_eq!(value.try_as_value("an update value"), Ok(&ListIrValue::List(vec![1])));
        assert_eq!(
            allocated.try_as_value("an update value"),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected an update value but received {allocation} ref<list<1>>",
            ))),
        );
        assert_eq!(
            value.try_as_reference("a reference to read"),
            Err(ProgramError::MalformedProgram(
                "reference discharge expected a reference to read but received a value".to_string(),
            )),
        );
    }

    #[test]
    fn test_reference_discharge_value_reports_its_type_and_display() {
        let context = ListDischargeContext::new(ListDestination::new());
        let value =
            ReferenceDischargeValue::<ListDestination, ListReferenceDischarge>::Value(ListIrValue::List(vec![1]));
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let reference = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap(),
        );

        // A value carrier reports the wrapped destination value's type, while a reference handle reports its own
        // reference type lifted into the destination universe.
        assert_eq!(value.r#type().into_owned(), ListIrType::List(ListType { length: 1 }));
        assert_eq!(reference.r#type().into_owned(), ListIrType::Reference(reference_type));
        assert_eq!(value.to_string(), "[1]");
        let allocation = reference.try_as_reference("the allocated allocation").unwrap().allocation_id();
        assert_eq!(reference.to_string(), format!("{allocation} ref<list<2>>"));
        assert_eq!(
            format!("{reference:?}"),
            format!(
                "Reference(ReferenceDischargeReference {{ allocation_id: {allocation:?}, type: ReferenceType {{ \
                 referent: ListType {{ length: 2 }} }}, alias: ListAlias \
                 {{ offset: 0, length: 2 }}, \
                 binding: Discharged }})",
            ),
        );
    }

    #[test]
    fn test_reference_discharge_allocation_id_display() {
        // Two allocations of one environment render with the same environment identity and consecutive positions. The
        // environment identity itself is process-global, so the first rendering pins it for the second.
        let context = ListDischargeContext::new(ListDestination::new());
        let first = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap()
            .allocation_id();
        let second = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![3, 4]))
            .unwrap()
            .allocation_id();
        let rendered = first.to_string();
        let environment = rendered.strip_prefix("reference allocation ").unwrap().strip_suffix(":0").unwrap();
        assert_eq!(second.to_string(), format!("reference allocation {environment}:1"));
        assert!(first < second);
    }

    #[test]
    fn test_reference_discharge_region_boundary() {
        let context = ListDischargeContext::new(ListDestination::new());
        let first = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 1 }), ListIrValue::List(vec![1]))
                .unwrap(),
        );
        let first = first.try_as_reference("the first boundary allocation").unwrap().allocation_id();
        let second = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 1 }), ListIrValue::List(vec![2]))
                .unwrap(),
        );
        let second = second.try_as_reference("the second boundary allocation").unwrap().allocation_id();

        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![Some(first), None],
            ReferenceDischargeRegionBoundaryInsertion::new(vec![second], 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(vec![first, second], 2).into()],
        );
        assert_eq!(
            boundary.declared_inputs(),
            &[ReferenceDischargeRegionInput::Allocation(first), ReferenceDischargeRegionInput::Value],
        );
        assert_eq!(boundary.capture_input_count(), None);
        assert_eq!(boundary.added_inputs().sources(), &[second]);
        assert_eq!(boundary.added_inputs().position(), 1);
        assert_eq!(
            boundary.added_outputs()[0].sources(),
            &[ReferenceDischargeRegionOutput::Allocation(first), ReferenceDischargeRegionOutput::Allocation(second)]
        );
        assert_eq!(boundary.added_outputs()[0].position(), 2);

        let symmetric = ReferenceDischargeRegionBoundary::symmetric(
            &ListOperation::Call,
            0,
            vec![Some(first)],
            ReferenceDischargeRegionBoundaryInsertion::new(vec![second], 1),
        );
        assert_eq!(symmetric.added_inputs().sources(), &[second]);
        assert_eq!(symmetric.added_inputs().position(), 1);
        assert_eq!(symmetric.added_outputs()[0].sources(), &[ReferenceDischargeRegionOutput::Allocation(second)]);
        assert_eq!(symmetric.added_outputs()[0].position(), 1);
    }

    #[test]
    fn test_reference_discharge_region_result_holds_the_replay_to_the_widening_that_sized_it() {
        // The boundary is sized from a summary computed before the region ran, so both validators exist to catch an
        // operation whose generic hooks disagree with what its closure actually does. Here the result is produced
        // honestly and then held to deliberately wrong predictions, which is the shape a lying third-party family
        // would present.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let previous = builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![reference, update], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(
                vec![previous, reference],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![Some(allocation), None],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2)],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();

        // The region writes its entering allocation, so a widening that published nothing lost that update.
        assert_eq!(
            result.validate_predicted_mutations(&[], "list.call"),
            Err(ProgramError::MalformedProgram(format!(
                "operation `list.call` mutated {allocation} in an attached region that its state widening did not \
                 predict",
            ))),
        );
        assert_eq!(result.validate_predicted_mutations(&[allocation], "list.call"), Ok(()));

        // The region returns that allocation at its second output, so a widening that predicted a value there
        // would have published the allocation's final state twice.
        assert_eq!(result.output_allocations(), &[None, Some(allocation)]);
        assert_eq!(
            result.validate_predicted_output_allocations(&[None, None], "list.call"),
            Err(ProgramError::MalformedProgram(
                "operation `list.call` attaches a region whose outputs do not denote the references its state \
                 widening expected"
                    .to_string(),
            )),
        );
        assert_eq!(result.validate_predicted_output_allocations(&[None, Some(allocation)], "list.call"), Ok(()));
    }

    #[test]
    fn test_reference_discharge_region_summary_new() {
        // A callee that replaces the state of the reference it receives, so the outer region's access to that
        // allocation is transitive rather than local.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee_reference =
            callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let previous = callee_builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![callee_reference, replacement], None)
            .unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![previous], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        // The outer region reads the caller's allocation directly, replaces it through the callee, and separately
        // allocates, reads, and returns an allocation of its own.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        let snapshot =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap()[0];
        let local = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![snapshot], None).unwrap()[0];
        let local_snapshot =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![local], None).unwrap()[0];
        let previous = builder
            .add_instruction(ListOperation::Call, vec![callee], vec![reference, replacement], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(
                vec![reference, local, snapshot, local_snapshot, previous],
                vec![Placeholder; 2],
                vec![Placeholder; 5],
            )
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        let summary = ReferenceDischargeRegionSummary::new(
            &ListOperation::Call,
            0,
            program.entry_region_ref(),
            &[Some(allocation), None],
            context.captures(),
        )
        .unwrap();

        // The caller allocation is reported as mutated because the nested callee replaces it, while the region's own
        // allocation crosses no boundary and is therefore absent from the summary entirely.
        assert_eq!(summary.accessed_allocations().collect::<Vec<_>>(), vec![allocation]);
        assert_eq!(
            summary.access_modes(allocation).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::ReadWrite],
        );
        assert!(summary.is_mutated(allocation));

        // A declared output resolves to the caller allocation it denotes: the first output returns the allocation
        // itself, the second returns a region-local allocation, and the remaining three are values.
        assert_eq!(summary.output_allocations(), &[Some(allocation), None, None, None, None]);
    }

    #[test]
    fn test_reference_discharge_region_summary_new_validates_input_bindings() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        builder.add_input(ListIrType::List(ListType { length: 2 }));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        let region = program.entry_region_ref();
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        let allocation = reference.allocation_id();

        // The boundary must have one entry per input, and only reference inputs carry allocation identities.
        assert_eq!(
            ReferenceDischargeRegionSummary::new(&ListOperation::Call, 0, region, &[], context.captures()),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        );
        assert_eq!(
            ReferenceDischargeRegionSummary::new(&ListOperation::Call, 0, region, &[None, None], context.captures()),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge allocation binding for region `{}` input 0 does not match its reference type",
                region.id(),
            ))),
        );
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region,
                &[Some(allocation), Some(allocation)],
                context.captures(),
            ),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge allocation binding for region `{}` input 1 does not match its reference type",
                region.id(),
            ))),
        );
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::ScopedCall { capture_count: Some(3), allowed: None, identity: false, dormant: false },
                0,
                region,
                &[Some(allocation), None],
                context.captures(),
            ),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge cannot establish a capture prefix of 3 for region `{}`, which declares 2 inputs",
                region.id(),
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_local_input_bindings() {
        /// Operation that creates a local input, owning any reference it lends to its computation region.
        #[derive(Clone, Debug)]
        struct LocalInputOperation;

        impl Display for LocalInputOperation {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.name())
            }
        }

        impl Operation for LocalInputOperation {
            type Type = ListIrType;

            fn name(&self) -> &'static str {
                "local_input"
            }

            fn infer_output_types(
                &self,
                _inputs: &[ListIrType],
                _regions: &[RegionInterface<ListIrType>],
            ) -> Result<Vec<ListIrType>, TypeError> {
                Ok(Vec::new())
            }

            fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
                if region_index == 0 && input_index == 0 {
                    InputRegionProvenance::Local
                } else {
                    InputRegionProvenance::None
                }
            }
        }

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder], Vec::new())
            .unwrap();
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        for binding in [None, Some(reference.allocation_id())] {
            assert_eq!(
                ReferenceDischargeRegionSummary::new(
                    &LocalInputOperation,
                    0,
                    program.entry_region_ref(),
                    &[binding],
                    context.captures(),
                ),
                Err(ProgramError::UnsupportedOperation {
                    message: "`local_input` constructs local reference input 0 of region 0; preserving or rewriting \
                              this boundary requires its owning reference discharge rule"
                        .to_string(),
                }),
            );
        }

        // Local ordinary values need no allocation binding or owner-specific reference discharge rule.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let summary = ReferenceDischargeRegionSummary::new(
            &LocalInputOperation,
            0,
            program.entry_region_ref(),
            &[None],
            context.captures(),
        )
        .unwrap();
        assert_eq!(summary.reached_allocations().count(), 0);
        assert_eq!(summary.accessed_allocations().count(), 0);
        assert_eq!(summary.output_allocations(), &[None]);
    }

    #[test]
    fn test_reference_discharge_region_summary_new_resolves_input_capture_aliases() {
        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let reference_type = ListIrType::Reference(ReferenceType::new(ListType { length: 2 }));
        let input = builder.add_input(reference_type.clone());
        let captured = builder.add_constant(ListCapture::new(0, reference_type));
        let program = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![input, captured], vec![Placeholder], vec![Placeholder; 2])
            .unwrap();
        let context = ListDischargeContext::new(ListDestination::new());
        let first = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap()
            .allocation_id();
        let second = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![3, 4]))
            .unwrap()
            .allocation_id();

        // A captured alias uses the input's representative; a different captured allocation keeps its own identity.
        let summary = ReferenceDischargeRegionSummary::new(
            &ListOperation::Call,
            0,
            program.entry_region_ref(),
            &[Some(first)],
            &ReferenceDischargeCaptureScope::new(vec![Some(first)]),
        )
        .unwrap();
        assert_eq!(summary.reached_allocations().collect::<Vec<_>>(), vec![first]);
        assert_eq!(summary.output_allocations(), &[Some(first), Some(first)]);
        let summary = ReferenceDischargeRegionSummary::new(
            &ListOperation::Call,
            0,
            program.entry_region_ref(),
            &[Some(first)],
            &ReferenceDischargeCaptureScope::new(vec![Some(second)]),
        )
        .unwrap();
        assert_eq!(summary.reached_allocations().collect::<Vec<_>>(), vec![first, second]);
        assert_eq!(summary.output_allocations(), &[Some(first), Some(second)]);
    }

    #[test]
    fn test_reference_discharge_region_summary_new_ignores_dead_reference_constants() {
        // Replay never materializes the unused reference, so it needs neither a capture binding nor a state input.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let value = builder.add_constant(ListIrValue::List(vec![1, 2]));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![value], Vec::new(), vec![Placeholder])
            .unwrap();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                program.entry_region_ref(),
                &[],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Ok(ReferenceDischargeRegionSummary { output_allocations: vec![None], ..Default::default() }),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_allows_local_consumption() {
        // Region-input restrictions apply to entering references, not to an allocation created and consumed locally.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let value = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let local = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![value], None).unwrap()[0];
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![local], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &SingleModeRegionOperation(ReferenceAccessMode::Read),
                0,
                program.entry_region_ref(),
                &[None],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Ok(ReferenceDischargeRegionSummary { output_allocations: vec![None], ..Default::default() }),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_resolves_local_captures() {
        // A reference allocated in the outer region remains bound when a nested region gives it a capture index.
        let region = summary_region_with_local_reference(
            ListOperation::ScopedCall { capture_count: Some(1), allowed: None, identity: false, dormant: false },
            ListOperation::Read(None),
            true,
        );
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region.entry_region_ref(),
                &[None],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Ok(ReferenceDischargeRegionSummary { output_allocations: vec![None], ..Default::default() }),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_validates_nested_local_accesses() {
        // Local to the outer closure does not mean local to its callee: the callee's input policy still applies.
        let region = summary_region_with_local_reference(
            ListOperation::ScopedCall {
                capture_count: None,
                allowed: Some(ReferenceAccessMode::Write),
                identity: false,
                dormant: false,
            },
            ListOperation::Read(None),
            false,
        );
        let entry = region.entry_region_ref();
        let local = ReferenceRoot::Allocation { instruction: InstructionId::new(entry.id(), 0), output_index: 0 };
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region.entry_region_ref(),
                &[None],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Err(ReferenceAnalysisError::DisallowedRegionAccess {
                operation: "test.scoped_call",
                instruction: InstructionId::new(entry.id(), 1),
                region_index: 0,
                root: local,
                mode: ReferenceAccessMode::Read,
            }
            .into()),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_rejects_nested_local_consumption() {
        // Only the allocation's creating region may consume it, even though the whole outer closure owns it.
        let region = summary_region_with_local_reference(ListOperation::Call, ListOperation::Freeze, false);
        let entry = region.entry_region_ref();
        let local = ReferenceRoot::Allocation { instruction: InstructionId::new(entry.id(), 0), output_index: 0 };
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region.entry_region_ref(),
                &[None],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Err(ReferenceAnalysisError::ConsumptionOutsideCreationScope {
                operation: "list.freeze",
                instruction: InstructionId::new(entry.instructions()[1].regions()[0], 0),
                region: entry.instructions()[1].regions()[0],
                root: local,
            }
            .into()),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_validates_output_identity() {
        // The callee swaps two references, contradicting the attaching operation's positional identity contract.
        let reference_type = ListIrType::Reference(ReferenceType::new(ListType { length: 2 }));
        let mut nested = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let first = nested.add_input(reference_type.clone());
        let second = nested.add_input(reference_type.clone());
        let nested = nested
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(
                vec![second, first],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let first = builder.add_input(reference_type.clone());
        let second = builder.add_input(reference_type);
        let nested = builder.import_program(nested);
        let outputs = builder
            .add_instruction(
                ListOperation::ScopedCall { capture_count: None, allowed: None, identity: true, dormant: false },
                vec![nested],
                vec![first, second],
                None,
            )
            .unwrap()
            .to_vec();
        let region = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let context = ListDischargeContext::new(ListDestination::new());
        let first = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        let second = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![3, 4]))
            .unwrap();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region.entry_region_ref(),
                &[Some(first.allocation_id()), Some(second.allocation_id())],
                context.captures(),
            ),
            Err(ReferenceAnalysisError::ReferenceRootMismatch {
                operation: "test.scoped_call",
                instruction: InstructionId::new(region.entry_region_ref().id(), 0),
                output_index: 0,
                region_index: 0,
                region_output_index: 0,
                expected: ReferenceRoot::RegionInput { region: region.entry_region_ref().id(), input_index: 0 },
                actual: ReferenceRoot::RegionInput { region: region.entry_region_ref().id(), input_index: 1 },
            }
            .into()),
        );
        // The same output declarations are consistent when both formal inputs name the same caller allocation.
        let summary = ReferenceDischargeRegionSummary::new(
            &ListOperation::Call,
            0,
            region.entry_region_ref(),
            &[Some(first.allocation_id()), Some(first.allocation_id())],
            context.captures(),
        )
        .unwrap();
        assert_eq!(summary.output_allocations(), &[Some(first.allocation_id()), Some(first.allocation_id())]);
    }

    #[test]
    fn test_reference_discharge_region_summary_new_validates_each_access_mode() {
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        let modes = [
            ReferenceAccessMode::Read,
            ReferenceAccessMode::Write,
            ReferenceAccessMode::ReadWrite,
            ReferenceAccessMode::Accumulate,
            ReferenceAccessMode::AtomicAccumulate,
        ];

        for accessed in modes {
            let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
            let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
            let replacement = builder.add_input(ListIrType::List(ListType { length: 2 }));
            match accessed {
                ReferenceAccessMode::Read => {
                    builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap();
                }
                ReferenceAccessMode::Write => {
                    builder
                        .add_instruction(ListOperation::Write(None), Vec::new(), vec![reference, replacement], None)
                        .unwrap();
                }
                ReferenceAccessMode::ReadWrite => {
                    builder
                        .add_instruction(ListOperation::Swap(None), Vec::new(), vec![reference, replacement], None)
                        .unwrap();
                }
                ReferenceAccessMode::Accumulate => {
                    builder
                        .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![reference, replacement], None)
                        .unwrap();
                }
                ReferenceAccessMode::AtomicAccumulate => {
                    builder
                        .add_instruction(
                            ListOperation::AtomicAddUpdate(None),
                            Vec::new(),
                            vec![reference, replacement],
                            None,
                        )
                        .unwrap();
                }
                ReferenceAccessMode::Consume => unreachable!(),
            }
            let region = builder
                .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
                .unwrap();

            for allowed in modes {
                let result = ReferenceDischargeRegionSummary::new(
                    &SingleModeRegionOperation(allowed),
                    0,
                    region.entry_region_ref(),
                    &[Some(allocation), None],
                    context.captures(),
                );
                if allowed == accessed {
                    let summary = result.unwrap();
                    assert_eq!(summary.access_modes(allocation).collect::<Vec<_>>(), vec![accessed]);
                    assert_eq!(
                        summary.is_mutated(allocation),
                        matches!(
                            accessed,
                            ReferenceAccessMode::Write
                                | ReferenceAccessMode::ReadWrite
                                | ReferenceAccessMode::Accumulate
                                | ReferenceAccessMode::AtomicAccumulate,
                        ),
                    );
                } else {
                    assert_eq!(
                        result,
                        Err(ProgramError::MalformedProgram(format!(
                            "operation `test.single_mode_region` does not allow region 0 to access {allocation} with \
                             mode `{accessed}`",
                        ))),
                    );
                }
            }
        }

        // A nested call's swap remains `ReadWrite` at the outer policy boundary.
        // Permitting `Write` cannot admit it through a lossy generic mutation fact.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        callee_builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![reference, replacement], None)
            .unwrap();
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        builder
            .add_instruction(ListOperation::Call, vec![callee], vec![reference, replacement], None)
            .unwrap();
        let region = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &SingleModeRegionOperation(ReferenceAccessMode::Write),
                0,
                region.entry_region_ref(),
                &[Some(allocation), None],
                context.captures(),
            ),
            Err(ProgramError::MalformedProgram(format!(
                "operation `test.single_mode_region` does not allow region 0 to access {allocation} with mode \
                 `read/write`",
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_rejects_a_consuming_closure() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // A consumed allocation has no successor state, so no state boundary can describe what became of it. The
        // summary rejects that outright rather than letting the caller keep threading state that is no longer live.
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                program.entry_region_ref(),
                &[Some(allocation)],
                context.captures(),
            ),
            Err(ReferenceAnalysisError::ExternalReferenceConsumption {
                operation: "list.freeze",
                instruction: InstructionId::new(program.entry_region_ref().id(), 0),
                root: ReferenceRoot::RegionInput { region: program.entry_region_ref().id(), input_index: 0 },
                external_source: ReferenceSource::Input { index: 0 },
            }
            .into()),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_rejects_unbound_reference_constants() {
        // A reference-typed constant that the capture scope does not bind denotes a reference that entered the region
        // neither through its boundary nor through its scope, whether the region accesses it or merely returns it.
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(reference_type.clone()));
        let observed = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![captured], None).unwrap()[0];
        let reads = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], Vec::<Placeholder>::new(), vec![Placeholder])
            .unwrap();
        let scope = ReferenceDischargeCaptureScope::default();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(&ListOperation::Call, 0, reads.entry_region_ref(), &[], &scope),
            Err(ReferenceAnalysisError::InvalidReferenceCapture {
                region: reads.entry_region_ref().id(),
                atom: captured,
                capture_index: 2,
                capture_count: 0,
            }
            .into()),
        );

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(reference_type));
        let returns = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![captured], Vec::<Placeholder>::new(), vec![Placeholder])
            .unwrap();
        assert_eq!(
            ReferenceDischargeRegionSummary::new(&ListOperation::Call, 0, returns.entry_region_ref(), &[], &scope),
            Err(ReferenceAnalysisError::InvalidReferenceCapture {
                region: returns.entry_region_ref().id(),
                atom: captured,
                capture_index: 2,
                capture_count: 0,
            }
            .into()),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_new_reaches_unread_captures() {
        // A closure can reach a capture-scoped allocation without ever accessing it, by passing the constant into a
        // nested region that ignores it. The replay still materializes the constant, because something consumes it, so
        // the allocation has to be threaded even though no reference access records it. In particular, materializing
        // the capture must not invent a semantic read that the enclosing operation's region policy could reject.
        let program = region_forwarding_an_unread_capture();
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the captured allocation").unwrap().allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));

        // The enclosing policy accepts writes only. Capture reachability still sizes the boundary, while the exact
        // access summary remains empty because neither closure semantically accesses the allocation.
        let summary = ReferenceDischargeRegionSummary::new(
            &SingleModeRegionOperation(ReferenceAccessMode::Write),
            0,
            program.entry_region_ref(),
            &[None],
            context.captures(),
        )
        .unwrap();
        assert_eq!(summary.accessed_allocations().collect::<Vec<_>>(), Vec::<ReferenceDischargeAllocationId>::new());
        assert_eq!(summary.access_modes(allocation).collect::<Vec<_>>(), Vec::<ReferenceAccessMode>::new());
        assert!(!summary.is_mutated(allocation));
        assert_eq!(summary.reached_allocations().collect::<Vec<_>>(), vec![allocation]);
    }

    #[test]
    fn test_reference_discharge_region_summary_new_skips_dormant_rule_regions() {
        // A dormant rule may contain a reference read without declaring how the attaching operation supplies it.
        let region = summary_region_with_local_reference(
            ListOperation::ScopedCall { capture_count: None, allowed: None, identity: false, dormant: true },
            ListOperation::Read(None),
            false,
        );
        assert_eq!(
            ReferenceDischargeRegionSummary::new(
                &ListOperation::Call,
                0,
                region.entry_region_ref(),
                &[None],
                &ReferenceDischargeCaptureScope::default(),
            ),
            Ok(ReferenceDischargeRegionSummary { output_allocations: vec![None], ..Default::default() }),
        );
    }

    #[test]
    fn test_reference_discharge_region_summary_reached_allocations() {
        let (_, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();
        assert_eq!(summary.reached_allocations().collect::<Vec<_>>(), vec![written, observed, forwarded]);
        assert_eq!(ReferenceDischargeRegionSummary::default().reached_allocations().collect::<Vec<_>>(), vec![]);
    }

    #[test]
    fn test_reference_discharge_region_summary_accessed_allocations() {
        let (_, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();
        assert_eq!(summary.accessed_allocations().collect::<Vec<_>>(), vec![written, observed, forwarded]);
        assert_eq!(ReferenceDischargeRegionSummary::default().accessed_allocations().collect::<Vec<_>>(), vec![]);
    }

    #[test]
    fn test_reference_discharge_region_summary_access_modes() {
        let (_, [written, observed, _], summary) = summarized_region_with_three_allocations();
        assert_eq!(summary.access_modes(written).collect::<Vec<_>>(), vec![ReferenceAccessMode::Write]);
        assert_eq!(summary.access_modes(observed).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        let absent = ReferenceDischargeAllocationId { index: usize::MAX, ..written };
        assert_eq!(summary.access_modes(absent).collect::<Vec<_>>(), vec![]);
    }

    #[test]
    fn test_reference_discharge_region_summary_output_allocations() {
        let (_, [_, _, forwarded], mut summary) = summarized_region_with_three_allocations();
        assert_eq!(summary.output_allocations(), &[None]);

        // The accessor preserves positions and repeated identities; it does not deduplicate declared outputs.
        summary.output_allocations = vec![Some(forwarded), None, Some(forwarded)];
        assert_eq!(summary.output_allocations(), &[Some(forwarded), None, Some(forwarded)]);
        assert_eq!(ReferenceDischargeRegionSummary::default().output_allocations(), &[]);
    }

    #[test]
    fn test_reference_discharge_region_summary_is_mutated() {
        let (_, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();
        assert!(summary.is_mutated(written));
        assert!(!summary.is_mutated(observed));
        assert!(!summary.is_mutated(forwarded));
        assert!(!ReferenceDischargeRegionSummary::default().is_mutated(written));
    }

    #[test]
    fn test_reference_discharge_region_summary_merge() {
        let (_, [first, second, third], _) = summarized_region_with_three_allocations();
        let mut left = ReferenceDischargeRegionSummary {
            reached_allocations: BTreeSet::from([first, second]),
            accessed_allocations: BTreeMap::from([(first, BTreeSet::from([ReferenceAccessMode::Read]))]),
            output_allocations: vec![Some(first), None],
        };
        let right = ReferenceDischargeRegionSummary {
            reached_allocations: BTreeSet::from([first, third]),
            accessed_allocations: BTreeMap::from([
                (first, BTreeSet::from([ReferenceAccessMode::Read, ReferenceAccessMode::Accumulate])),
                (third, BTreeSet::from([ReferenceAccessMode::Write])),
            ]),
            output_allocations: vec![Some(third)],
        };
        let original_right = right.clone();

        // Union includes references reached without an access and combines modes without duplicates.
        left.merge(&right);
        assert_eq!(left.reached_allocations().collect::<Vec<_>>(), vec![first, second, third]);
        assert_eq!(left.accessed_allocations().collect::<Vec<_>>(), vec![first, third]);
        assert_eq!(
            left.access_modes(first).collect::<Vec<_>>(),
            vec![ReferenceAccessMode::Read, ReferenceAccessMode::Accumulate]
        );
        assert_eq!(left.access_modes(third).collect::<Vec<_>>(), vec![ReferenceAccessMode::Write]);
        assert_eq!(left.output_allocations(), &[Some(first), None]);
        assert_eq!(right, original_right);

        // Repeated merges and an empty summary do not change the result or replace its output list.
        let merged = left.clone();
        left.merge(&right);
        left.merge(&ReferenceDischargeRegionSummary::default());
        assert_eq!(left, merged);
    }

    #[test]
    fn test_reference_discharge_policy_swap() {
        let destination = ListDestination::new();
        let current = ListIrValue::List(vec![1, 2, 3, 4]);
        let view = ListAlias { offset: 1, length: 2 };

        // The default implementation returns the value read through the view first and the complete updated value
        // second.
        assert_eq!(
            ListReferenceDischarge::swap(&destination, &current, ListIrValue::List(vec![20, 30]), &view),
            Ok((ListIrValue::List(vec![2, 3]), ListIrValue::List(vec![1, 20, 30, 4]))),
        );

        // Because the default implementation reads before writing, a read failure is returned directly.
        assert_eq!(
            ListReferenceDischarge::swap(
                &destination,
                &current,
                ListIrValue::List(vec![20, 30]),
                &ListAlias { offset: 3, length: 2 },
            ),
            Err(ProgramError::MalformedProgram("selection [3, 5) does not fit a list of length 4".to_string())),
        );
    }

    #[test]
    fn test_reference_discharge_driver_empty_region_driver() {
        let context = ListDischargeContext::new(ListDestination::new());
        let empty = ProgramBuilder::<ListIrValue, ListOperation>::new()
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), Vec::new(), Vec::new())
            .unwrap();
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            Vec::<ReferenceDischargeRegionInput>::new(),
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );

        assert_eq!(
            ReferenceDischargeDriver::<ListDestination, ListReferenceDischarge>::source_instruction_id(
                &EmptyRegionDriver,
            ),
            None,
        );
        assert_eq!(
            EmptyRegionDriver.inline_region(&context, 0, Vec::new()),
            Err(ProgramError::MalformedProgram("empty region driver cannot discharge a region".to_string())),
        );
        assert_eq!(
            EmptyRegionDriver.rebuild_region(&context, empty.entry_region_ref(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram("empty region driver cannot rebuild a region".to_string()),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_new() {
        let regions = AttachedRegions::from([ProgramBuilder::<ListIrValue, ListOperation>::new()
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), Vec::new(), Vec::new())
            .unwrap()]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);

        assert_eq!(driver.region_count(), 1);
    }

    #[test]
    fn test_recursive_reference_discharge_driver_source_instruction_id() {
        let source_instruction_id = InstructionId::new(RegionId::new(0), 3);
        let without_source = RecursiveReferenceDischargeDriver::new(&AttachedRegions::Empty, None);
        let with_source = RecursiveReferenceDischargeDriver::new(&AttachedRegions::Empty, Some(source_instruction_id));

        assert_eq!(
            ReferenceDischargeDriver::<ListDestination, ListReferenceDischarge>::source_instruction_id(&without_source),
            None,
        );
        assert_eq!(
            ReferenceDischargeDriver::<ListDestination, ListReferenceDischarge>::source_instruction_id(&with_source,),
            Some(source_instruction_id),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_inline_region() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let context = ListDischargeContext::new(ListDestination::new());
        let input = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]));
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        assert_eq!(driver.inline_region(&context, 0, vec![input.clone()]), Ok(vec![input]));

        // A reference stored as a program constant belongs to no allocation, so recursive replay rejects it rather
        // than allowing it to survive into the destination outside the allocation environment.
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let stored = builder.add_constant(ListIrValue::Reference(reference_type));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![stored], Vec::new(), vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        assert_eq!(
            driver.inline_region(&context, 0, Vec::new()),
            Err(ProgramError::MalformedProgram(
                "reference discharge cannot lift a constant of reference type `ref<list<2>>`; a reference enters a \
                 program through an input, a capture binding, or an allocation"
                    .to_string(),
            )),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region() {
        // A region that accumulates into the allocation it receives and returns that allocation unchanged,
        // which is the shape a structured rule threads state through.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_constant(ListIrValue::List(vec![10, 10]));
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![reference, update], None)
            .unwrap();
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![reference], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let destination = TracingContext::<ListIrValue, ListOperation>::new();
        let context = ReferenceDischargeContext::<_, ListReferenceDischarge>::new(destination.clone());
        let state = destination.input(ListIrType::List(ListType { length: 2 }));
        let allocated = ReferenceDischargeValue::from(
            context.bind_discharged(ReferenceType::new(ListType { length: 2 }), state).unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![Some(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1)],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();

        // The rebuilt region reports what it did in the caller's own terms, and the caller's environment is untouched:
        // the allocation is still unmutated and still holds the state it entered with.
        assert_eq!(result.mutated_allocations(), [allocation]);
        assert_eq!(result.output_allocations(), &[Some(allocation)]);
        assert!(!context.is_mutated(allocation).unwrap());
        assert_eq!(context.discharged_state(allocation).unwrap().atom_id().unwrap(), AtomId::new(0));
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = const [10, 10]
                    %2:list<2> = list.select %0
                    %3:list<2> = list.add %2 %1
                    %4:list<2> = list.splice %0 %3
                in (%4)"},
        );

        // A replay that fails leaves the caller's environment exactly as it was and yields no values at all, because
        // the rebuilt region's result type carries none. The checked append rejects a read of a consumed family at
        // construction, so the failing program is assembled through the unchecked rebuild hatch.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![reference], None).unwrap();
        let failing = builder.add_variable(ListIrType::List(ListType { length: 2 }));
        builder.add_instruction_unchecked(Instruction::new(
            ListOperation::Read(None),
            vec![reference],
            vec![failing],
            Vec::new(),
        ));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![failing], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        assert!(matches!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message))
                if message.starts_with("reference discharge accessed consumed reference allocation "),
        ));
        assert!(!context.is_mutated(allocation).unwrap());
        assert_eq!(context.discharged_state(allocation).unwrap().atom_id().unwrap(), AtomId::new(0));

        // Consuming the result yields the rebuilt program itself.
        let program = result.into_program();
        assert_eq!((program.input_count(), program.output_count()), (1, 1));
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_threads_unread_captures() {
        let program = region_forwarding_an_unread_capture();
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the captured allocation").unwrap().allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));

        // The rebuilt region therefore receives the allocation's entering state and hands it to its own callee.
        let regions = AttachedRegions::from([program.clone()]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![None],
            ReferenceDischargeRegionBoundaryInsertion::new(vec![allocation], 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:list<2> .
                let %2:list<2> = list.call %1 %0 [
                    callee={
                        lambda %0:list<2>, %1:list<2> .
                        in (%1)
                    },
                ]
                in (%2)"},
        );
        assert!(result.mutated_allocations().is_empty());
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_rebinds_capture_scope() {
        // A region whose closure reaches a caller allocation through a capture constant declares no boundary position
        // for it, so the rule threads it as added state. The region context rebinds the caller's scope onto the region
        // allocation corresponding to that caller allocation, which lets the rebuilt body resolve the same constant
        // against its own isolated environment.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let snapshot = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![captured], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], Vec::new(), vec![Placeholder])
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the captured allocation").unwrap().allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));

        // The summary reports the capture-scoped access in caller-allocation terms, which is what sizes the boundary.
        let summary = context.region_summary(&ListOperation::Call, 0, program.entry_region_ref(), &[]).unwrap();
        assert_eq!(summary.accessed_allocations().collect::<Vec<_>>(), vec![allocation]);
        assert!(!summary.is_mutated(allocation));
        assert_eq!(summary.output_allocations(), &[None]);

        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            Vec::<ReferenceDischargeRegionInput>::new(),
            ReferenceDischargeRegionBoundaryInsertion::new(vec![allocation], 0),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.select %0
                in (%1)"},
        );
        assert_eq!(result.output_allocations(), &[None]);
        assert!(result.mutated_allocations().is_empty());

        // The caller environment is untouched: the rebuilt region read its own threaded copy of the state.
        assert_eq!(context.discharged_state(allocation), Ok(ListIrValue::List(vec![1, 2])));
        assert_eq!(context.is_mutated(allocation), Ok(false));
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_output_groups() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let view = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 1 })));
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_constant(ListIrValue::List(vec![5]));
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![view, update], None)
            .unwrap();
        let snapshot = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![view], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let region_id = program.entry_region_ref().id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let viewed = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 7]))
            .unwrap()
            .allocation_id();
        let whole = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![2, 3]))
            .unwrap()
            .allocation_id();
        let declared = [ReferenceDischargeRegionInput::View(viewed), ReferenceDischargeRegionInput::Allocation(whole)];

        // A view output can precede declared outputs. Allocation and view outputs share one insertion mechanism,
        // and separate groups at the same position retain their supplied order.
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            declared,
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 0),
                ReferenceDischargeRegionBoundaryInsertion::new(
                    vec![ReferenceDischargeRegionOutput::Allocation(whole)],
                    0,
                ),
            ],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().interpret(vec![ListIrValue::List(vec![1]), ListIrValue::List(vec![2, 3])]),
            Ok(vec![ListIrValue::List(vec![6]), ListIrValue::List(vec![2, 3]), ListIrValue::List(vec![6])]),
        );
        assert_eq!(result.output_allocations(), &[None]);
        assert_eq!(context.discharged_state(viewed), Ok(ListIrValue::List(vec![1, 7])));

        // Output requests must name declared view inputs, not whole-allocation inputs or non-existent positions.
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            declared,
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(1)], 0)],
        );
        assert!(matches!(driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message)) if message == format!(
                "reference discharge publishes input 1 of region `{region_id}` as a boundary view, but it \
                 is not a declared view input",
            ),
        ));
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            declared,
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(2)], 0)],
        );
        assert!(matches!(driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message)) if message == format!(
                "reference discharge publishes input 2 of region `{region_id}` as a boundary view, but it \
                 is not a declared view input",
            ),
        ));

        // A view is published at most once, even when duplicate requests appear in different insertion groups.
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            declared,
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 0),
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 1),
            ],
        );
        assert!(matches!(driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message)) if message == format!(
                "reference discharge publishes boundary view input 0 of region `{region_id}` more than once",
            ),
        ));

        // Groups are already an ordered output specification; reject descending positions instead of reordering it.
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            declared,
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 1),
                ReferenceDischargeRegionBoundaryInsertion::new(
                    vec![ReferenceDischargeRegionOutput::Allocation(whole)],
                    0,
                ),
            ],
        );
        assert!(matches!(driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message)) if message == format!(
                "reference discharge output insertion positions for region `{region_id}` are not in \
                 non-decreasing order",
            ),
        ));
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_binds_boundary_transforms() {
        // A boundary view is region-local state typed by the region input rather than by the caller allocation. The
        // rebuilt region receives the view's initial state as a value, its accesses discharge against that state, and
        // a published view appends its final state after every declared output, while the caller's environment stays
        // untouched.
        let view_type = ReferenceType::new(ListType { length: 1 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let view = builder.add_input(ListIrType::Reference(view_type.clone()));
        let update = builder.add_constant(ListIrValue::List(vec![5]));
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![view, update], None)
            .unwrap();
        let snapshot = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![view], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the viewed allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let region = regions.region(0).unwrap().id();
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![ReferenceDischargeRegionInput::View(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [
                ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 1),
            ],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:list<1> .
                let %1:list<1> = const [5]
                    %2:list<1> = list.select %0
                    %3:list<1> = list.add %2 %1
                    %4:list<1> = list.splice %0 %3
                    %5:list<1> = list.select %4
                in (%5, %4)"},
        );
        assert_eq!(result.output_allocations(), &[None]);
        assert!(result.mutated_allocations().is_empty());
        assert_eq!(context.discharged_state(allocation), Ok(ListIrValue::List(vec![1, 2])));
        assert_eq!(context.is_mutated(allocation), Ok(false));

        // Rebuilding rejects a mutated view whose final state the boundary does not publish.
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![ReferenceDischargeRegionInput::View(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1)],
        );
        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge mutated the boundary view at input 0 of region `{region}` without publishing \
                 its final state",
            )),
        );

        // A view of a preserved allocation is a preserved reference-typed input whose accesses replay as the operations
        // the source performed, so it has no final state to publish.
        let preserved_type = ReferenceType::new(ListType { length: 2 });
        let preserved = ReferenceDischargeValue::from(
            context.bind_preserved(preserved_type.clone(), ListIrValue::Reference(preserved_type)).unwrap(),
        );
        let preserved = preserved.try_as_reference("the preserved allocation").unwrap().allocation_id();
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![ReferenceDischargeRegionInput::View(preserved)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1)],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:ref<list<1>> .
                let %1:list<1> = const [5]
                    () = list.add_update %0 %1
                    %2:list<1> = list.read %0
                in (%2)"},
        );
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![ReferenceDischargeRegionInput::View(preserved)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [
                ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
                ReferenceDischargeRegionBoundaryInsertion::new(vec![ReferenceDischargeRegionOutput::View(0)], 1),
            ],
        );
        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge publishes the boundary view of preserved {preserved} at input 0 of region \
                 `{region}`",
            )),
        );

        // A view enters only at a reference-typed position.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_input(ListIrType::List(ListType { length: 1 }));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder], Vec::new())
            .unwrap();
        let regions = AttachedRegions::from([program]);
        let region = regions.region(0).unwrap().id();
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![ReferenceDischargeRegionInput::View(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );
        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge assigns a boundary view of {allocation} to value input 0 of region `{region}`",
            )),
        );

        // A view never enters beside a complete handle of its allocation, whose threaded state it would diverge from.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        builder.add_input(ListIrType::Reference(view_type));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        let regions = AttachedRegions::from([program]);
        let region = regions.region(0).unwrap().id();
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![
                ReferenceDischargeRegionInput::Allocation(allocation),
                ReferenceDischargeRegionInput::View(allocation),
            ],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );
        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge passes {allocation} into region `{region}` both as a complete handle and as a \
                 boundary view",
            )),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_rejects_duplicate_added_allocations() {
        let builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let program = builder.build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), Vec::new(), Vec::new()).unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the added allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            Vec::<ReferenceDischargeRegionInput>::new(),
            ReferenceDischargeRegionBoundaryInsertion::new(vec![allocation, allocation], 0),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );

        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge adds {allocation} to region `{}` more than once",
                regions.region(0).unwrap().id(),
            )),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_rejects_added_declared_duplicate() {
        // A repeated _declared_ position deliberately aliases one caller allocation, but a synthesized state position
        // must never restate an allocation the boundary already declares: the rebuilt region would carry two boundary
        // positions for one state with no rule deciding which successor wins.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(Vec::new(), vec![Placeholder], Vec::new())
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the declared allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![Some(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(vec![allocation], 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );

        assert_eq!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "reference discharge adds {allocation} to region `{}`, which already carries it at a declared input",
                regions.region(0).unwrap().id(),
            )),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_propagates_consumed_allocation() {
        // This operation deliberately violates the generic contract: its summary claims no reference access, while its
        // discharge rule consumes the allocation. Rebuilt-region output validation must report that consumed allocation
        // instead of silently omitting it from the mutation report.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let frozen =
            builder.add_instruction(ListOperation::UnreportedFreeze, Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the caller allocation").unwrap().allocation_id();
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![Some(allocation)],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 1)],
        );

        assert!(matches!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message))
                if message.contains("reference discharge accessed consumed reference allocation"),
        ));
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_inserts_added_state() {
        // Added state is what a region closure reaches without receiving it as a declared input. No source construct
        // the interpreter currently accepts produces one (a reference reaches a region only through its boundary,
        // because a reference-typed constant is rejected outright) so the mechanics are exercised here directly,
        // against the boundary request a rule would make once capture-scoped references resolve.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![reference, update], None)
            .unwrap();
        let snapshot =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let destination = TracingContext::<ListIrValue, ListOperation>::new();
        let context = ReferenceDischargeContext::<_, ListReferenceDischarge>::new(destination.clone());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let accessed = ReferenceDischargeValue::from(
            context
                .bind_discharged(reference_type.clone(), destination.input(ListIrType::List(ListType { length: 2 })))
                .unwrap(),
        );
        let accessed = accessed.try_as_reference("the accessed allocation").unwrap().allocation_id();
        let carried = ReferenceDischargeValue::from(
            context
                .bind_discharged(reference_type, destination.input(ListIrType::List(ListType { length: 2 })))
                .unwrap(),
        );
        let carried = carried.try_as_reference("the carried allocation").unwrap().allocation_id();

        // The added input goes between the two declared inputs and the added output goes before the declared output,
        // which is the insertion arithmetic a scan's carry prefix depends on.
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![None, Some(accessed)],
            ReferenceDischargeRegionBoundaryInsertion::new(vec![carried], 1),
            [ReferenceDischargeRegionBoundaryInsertion::new(vec![carried], 0).into()],
        );
        let result = driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap();
        assert_eq!(
            result.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:list<2>, %2:list<2> .
                let %3:list<2> = list.select %2
                    %4:list<2> = list.add %3 %0
                    %5:list<2> = list.splice %2 %4
                    %6:list<2> = list.select %5
                in (%1, %6)"},
        );

        // Only the allocation the closure actually reached is reported as mutated; the carried one passes through,
        // which is why a symmetric boundary can thread it without claiming the region wrote it.
        assert_eq!(result.mutated_allocations(), [accessed]);
        assert_eq!(result.output_allocations(), &[None]);
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_rejects_malformed_boundaries() {
        // A region with one reference input and one value input, so that every way of describing its declared inputs
        // incorrectly can be exercised against it.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let value = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let region = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![value], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let region_id = region.entry_region_ref().id();
        let regions = AttachedRegions::from([region]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let allocation = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap()
            .allocation_id();
        let wider = context
            .bind_discharged(ReferenceType::new(ListType { length: 3 }), ListIrValue::List(vec![1, 2, 3]))
            .unwrap()
            .allocation_id();
        let rebuild = |declared: Vec<Option<ReferenceDischargeAllocationId>>,
                       inputs,
                       outputs: ReferenceDischargeRegionBoundaryInsertion| {
            let boundary =
                ReferenceDischargeRegionBoundary::new(&ListOperation::Call, 0, declared, inputs, [outputs.into()]);
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary).unwrap_err()
        };
        let none = || ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0);
        let _ = reference;

        // Added positions must lie within the declared boundaries.
        assert_eq!(
            rebuild(
                vec![Some(allocation), None],
                ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 3),
                none(),
            ),
            ProgramError::MalformedProgram(format!(
                "reference discharge inserts region state inputs at 3 but region `{region_id}` declares 2 inputs",
            )),
        );
        assert_eq!(
            rebuild(
                vec![Some(allocation), None],
                none(),
                ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 2),
            ),
            ProgramError::MalformedProgram(format!(
                "reference discharge inserts region state outputs at 2 but region `{region_id}` declares 1 outputs",
            )),
        );

        // Every declared position must agree with the region's input on being a reference and on its reference type.
        assert_eq!(
            rebuild(vec![None, None], none(), none()),
            ProgramError::MalformedProgram(format!(
                "reference discharge declares reference input 0 of region `{region_id}` without an allocation",
            )),
        );
        assert_eq!(
            rebuild(vec![Some(allocation), Some(allocation)], none(), none()),
            ProgramError::MalformedProgram(format!(
                "reference discharge assigns {allocation} to value input 1 of region `{region_id}`",
            )),
        );
        assert_eq!(
            rebuild(vec![Some(wider), None], none(), none()),
            ProgramError::MalformedProgram(format!(
                "reference discharge assigns {wider} of type `ref<list<3>>` to input 0 of region `{region_id}` with \
                 reference type `ref<list<2>>`",
            )),
        );

        // An added output must denote an allocation the boundary threads in.
        assert_eq!(
            rebuild(
                vec![Some(allocation), None],
                none(),
                ReferenceDischargeRegionBoundaryInsertion::new(vec![wider], 1),
            ),
            ProgramError::MalformedProgram(format!(
                "reference discharge publishes {wider} from region `{region_id}` without threading it in",
            )),
        );
    }

    #[test]
    fn test_recursive_reference_discharge_driver_rebuild_region_rejects_escaping_local_allocations() {
        // A region that allocates its own reference and returns it. The allocation exists only in the rebuilt region's
        // isolated environment, so no caller allocation can receive it.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let local = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let region = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![local], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let region_id = region.entry_region_ref().id();
        let regions = AttachedRegions::from([region]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let boundary = ReferenceDischargeRegionBoundary::new(
            &ListOperation::Call,
            0,
            vec![None],
            ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0),
            [ReferenceDischargeRegionBoundaryInsertion::new(Vec::new(), 0)],
        );
        let prefix = "reference discharge cannot publish reference allocation ";
        let suffix = format!(" from region `{region_id}`, whose caller did not thread that allocation");
        assert!(matches!(
            driver.rebuild_region(&context, driver.region(0).unwrap(), &boundary),
            Err(ProgramError::MalformedProgram(message)) if message.starts_with(prefix) && message.ends_with(&suffix),
        ));
    }

    #[test]
    fn test_reference_dischargeable_operation_discharge_references() {
        // A region-free application has no source instruction, so an allocation rule sees `None`, treats the allocation
        // as unconditionally discharged, and returns a discharged handle bound in the context.
        let context = ListDischargeContext::new(ListDestination::new());
        let input = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]));
        let driver = RecursiveReferenceDischargeDriver::new(&AttachedRegions::Empty, None);
        let outputs = ListOperation::ReferenceNew.discharge_references(&context, &driver, &[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        let allocated = outputs[0].try_as_reference("the discharged allocation").unwrap();
        assert!(context.selects_internal(None, 0));
        assert_eq!(context.is_allocation_discharged(allocated.allocation_id()), Ok(true));
        assert_eq!(context.read(allocated), Ok(ListIrValue::List(vec![1, 2])));
    }

    #[test]
    fn test_reference_dischargeable_operation_discharge_references_threads_state_through_replayed_program() {
        // The program allocates one local reference, creates a composed view, accumulates into that view, replaces it,
        // adds the replaced and current selections, and finally freezes the complete stored value.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 4 }));
        let allocation =
            builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let update = builder.add_constant(ListIrValue::List(vec![10, 20]));
        builder
            .add_instruction(
                ListOperation::AddUpdate(Some(ListAlias { offset: 1, length: 2 })),
                Vec::new(),
                vec![allocation, update],
                None,
            )
            .unwrap();
        let replacement = builder.add_constant(ListIrValue::List(vec![7, 8]));
        builder
            .add_instruction(
                ListOperation::Write(Some(ListAlias { offset: 1, length: 2 })),
                Vec::new(),
                vec![allocation, replacement],
                None,
            )
            .unwrap();
        let replaced = builder
            .add_instruction(
                ListOperation::Swap(Some(ListAlias { offset: 1, length: 2 })),
                Vec::new(),
                vec![allocation, replacement],
                None,
            )
            .unwrap()[0];
        let snapshot = builder
            .add_instruction(
                ListOperation::Read(Some(ListAlias { offset: 1, length: 2 })),
                Vec::new(),
                vec![allocation],
                None,
            )
            .unwrap()[0];
        let total = builder.add_instruction(ListOperation::Add, Vec::new(), vec![replaced, snapshot], None).unwrap()[0];
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![total, frozen], vec![Placeholder], vec![Placeholder; 2])
            .unwrap();

        // Replaying the program through the region driver rewrites every reference primitive into explicit state
        // threading, so the outputs are the values an eager reference execution would have produced.
        OBSERVED_ALLOCATION_POSITIONS.with_borrow_mut(Vec::clear);
        let context = ListDischargeContext::new(ListDestination::new());
        let input = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2, 3, 4]));
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let outputs = driver.inline_region(&context, 0, vec![input]).unwrap();
        assert_eq!(
            outputs,
            vec![
                ReferenceDischargeValue::Value(ListIrValue::List(vec![14, 16])),
                ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 7, 8, 4])),
            ],
        );

        // Every allocation the program created is gone once its `freeze` consumed it, so nothing leaks into the
        // context.
        assert_eq!(context.live_allocation_ids(), Vec::new());

        // Replaying through the driver supplies every instruction's source program location, which makes the
        // allocation selectable by a partial-discharge target.
        let observed = OBSERVED_ALLOCATION_POSITIONS.with_borrow(Vec::clone);
        assert_eq!(observed.len(), 1);
        assert!(observed[0].is_some());
    }

    #[test]
    fn test_reference_discharge_context_new_with_targets() {
        // Targets decide which allocations become state. An application without a source instruction is always
        // discharged, because no target can name it.
        let program = program_with_external_and_internal_reference_targets();
        let external = ReferenceSource::Input { index: 0 };
        let internal = InstructionId::new(program.entry(), 0);
        let targets =
            ReferenceDischargeTargets::from_targets(&program, 0, &[ReferenceDischargeTarget::External(external)])
                .unwrap();
        let context = ListDischargeContext::new_with_targets(ListDestination::new(), targets.clone());
        assert!(context.targets().selects(ReferenceDischargeTarget::External(external)));
        assert!(context.selects_external(external));
        assert!(!context.selects_internal(Some(internal), 0));
        assert!(context.selects_internal(None, 0));

        // The default context discharges everything and starts with an empty capture scope.
        let everything = ListDischargeContext::new(ListDestination::new());
        assert!(everything.selects_external(external));
        assert!(everything.selects_internal(Some(internal), 0));
        assert_eq!(everything.captures().allocations(), &[]);
        assert_eq!(everything.live_allocation_ids(), Vec::new());
    }

    #[test]
    fn test_reference_discharge_context_discharged_state() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let discharged = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        let allocation = discharged.allocation_id();
        assert_eq!(context.discharged_state(allocation), Ok(ListIrValue::List(vec![1, 2])));

        // Only discharged allocations have state. A preserved allocation, a consumed allocation, and an allocation of
        // an unrelated environment are each reported by name.
        let preserved = context
            .bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type.clone()))
            .unwrap();
        assert_eq!(
            context.discharged_state(preserved.allocation_id()),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {}",
                preserved.allocation_id(),
            ))),
        );
        context.consume(&discharged).unwrap();
        assert_eq!(
            context.discharged_state(allocation),
            Err(ProgramError::MalformedProgram(format!("reference discharge accessed consumed {allocation}"))),
        );
        let other = ListDischargeContext::new(ListDestination::new());
        let foreign = other.bind_discharged(reference_type, ListIrValue::List(vec![0, 0])).unwrap().allocation_id();
        let prefix =
            format!("reference discharge accessed {foreign}, which belongs to an environment other than the active");
        assert!(matches!(
            context.discharged_state(foreign),
            Err(ProgramError::MalformedProgram(message)) if message.starts_with(&prefix),
        ));
    }

    #[test]
    fn test_reference_discharge_context_set_discharged_state() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let wrong_state = ListIrValue::List(vec![1]);
        let error = ProgramError::MalformedProgram(
            "reference discharge state has type `list<1>` but allocation `ref<list<2>>` requires `list<2>`".to_string(),
        );

        // A malformed allocation is rejected before an allocation is inserted into the environment.
        assert_eq!(context.bind_discharged(reference_type.clone(), wrong_state.clone()), Err(error.clone()));
        assert_eq!(context.live_allocation_ids(), Vec::new());

        let allocated = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type, ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let reference = allocated.try_as_reference("the allocated allocation").unwrap();
        let allocation = reference.allocation_id();

        // Boundary reconciliation can install a successor without marking a read-only allocation as mutated.
        assert_eq!(context.set_discharged_state(allocation, ListIrValue::List(vec![3, 4]), false), Ok(()));
        assert_eq!(context.discharged_state(allocation), Ok(ListIrValue::List(vec![3, 4])));
        assert_eq!(context.is_mutated(allocation), Ok(false));

        // State updates validate before taking the mutable environment borrow, so failure preserves the prior state
        // and mutation bit.
        assert_eq!(context.set_discharged_state(allocation, wrong_state, true), Err(error));
        assert_eq!(context.read(reference), Ok(ListIrValue::List(vec![3, 4])));
        assert_eq!(context.is_mutated(allocation), Ok(false));
    }

    #[test]
    fn test_reference_discharge_context_is_mutated() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let discharged = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        let allocation = discharged.allocation_id();

        // A fresh allocation is unmutated; a write marks it and the mark is never cleared.
        assert_eq!(context.is_mutated(allocation), Ok(false));
        context.write(&discharged, ListIrValue::List(vec![3, 4])).unwrap();
        assert_eq!(context.is_mutated(allocation), Ok(true));
        assert_eq!(context.set_discharged_state(allocation, ListIrValue::List(vec![5, 6]), false), Ok(()));
        assert_eq!(context.is_mutated(allocation), Ok(true));

        // A preserved allocation has no mutation bit, because its writes replay in the destination.
        let preserved = context.bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type)).unwrap();
        assert_eq!(
            context.is_mutated(preserved.allocation_id()),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge queried mutation of preserved {}",
                preserved.allocation_id(),
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_live_allocation_ids() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        assert_eq!(context.live_allocation_ids(), Vec::new());
        let first = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        let second = context.bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type)).unwrap();
        assert_eq!(context.live_allocation_ids(), vec![first.allocation_id(), second.allocation_id()]);

        // Consumption removes an allocation from the live set.
        context.consume(&first).unwrap();
        assert_eq!(context.live_allocation_ids(), vec![second.allocation_id()]);
    }

    #[test]
    fn test_reference_discharge_context_is_allocation_discharged() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let discharged = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        let preserved = context.bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type)).unwrap();
        assert_eq!(context.is_allocation_discharged(discharged.allocation_id()), Ok(true));
        assert_eq!(context.is_allocation_discharged(preserved.allocation_id()), Ok(false));
        context.consume(&discharged).unwrap();
        assert_eq!(
            context.is_allocation_discharged(discharged.allocation_id()),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed consumed {}",
                discharged.allocation_id(),
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_allocation_reference() {
        // The reconstructed handle denotes the complete stored value of the allocation and agrees with the handle that
        // binding returned, including the destination reference value of a preserved allocation.
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let discharged = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap();
        assert_eq!(context.allocation_reference(discharged.allocation_id()), Ok(discharged.clone()));
        let destination_reference = ListIrValue::Reference(reference_type.clone());
        let preserved = context.bind_preserved(reference_type, destination_reference.clone()).unwrap();
        let reconstructed = context.allocation_reference(preserved.allocation_id()).unwrap();
        assert_eq!(reconstructed, preserved);
        assert_eq!(reconstructed.preserved(), Some(&destination_reference));
    }

    #[test]
    fn test_reference_discharge_context_bind_discharged() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 4 });

        // The initial state must carry the referent type, and a rejected binding inserts nothing.
        assert_eq!(
            context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1])),
            Err(ProgramError::MalformedProgram(
                "reference discharge state has type `list<1>` but allocation `ref<list<4>>` requires `list<4>`"
                    .to_string(),
            )),
        );
        assert_eq!(context.live_allocation_ids(), Vec::new());

        // A fresh allocation is live, discharged, and unmutated, and its handle denotes the complete stored value.
        let reference = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2, 3, 4])).unwrap();
        let allocation = reference.allocation_id();
        assert_eq!(context.live_allocation_ids(), vec![allocation]);
        assert_eq!(context.is_allocation_discharged(allocation), Ok(true));
        assert_eq!(context.is_mutated(allocation), Ok(false));
        assert_eq!(reference.r#type(), &reference_type);
        assert_eq!(reference.alias(), &ListAlias { offset: 0, length: 4 });
        assert_eq!(reference.preserved(), None);
        assert_eq!(context.discharged_state(allocation), Ok(ListIrValue::List(vec![1, 2, 3, 4])));
    }

    #[test]
    fn test_reference_discharge_context_bind_preserved() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });

        // Binding validates the destination value before inserting an allocation into the environment.
        assert_eq!(
            context.bind_preserved(reference_type.clone(), ListIrValue::List(vec![1, 2])),
            Err(ProgramError::MalformedProgram(
                "reference discharge preserved an allocation as `list<2>` which is not a reference type".to_string(),
            )),
        );
        assert_eq!(
            context.bind_preserved(
                reference_type.clone(),
                ListIrValue::Reference(ReferenceType::new(ListType { length: 1 })),
            ),
            Err(ProgramError::MalformedProgram(
                "reference discharge preserved an allocation as `ref<list<1>>` but its handle exposes `ref<list<2>>`"
                    .to_string(),
            )),
        );
        assert_eq!(context.live_allocation_ids(), Vec::new());

        let destination_reference = ListIrValue::Reference(reference_type.clone());
        let bound = ReferenceDischargeValue::from(
            context.bind_preserved(reference_type.clone(), destination_reference.clone()).unwrap(),
        );
        let reference = bound.try_as_reference("the preserved reference").unwrap().clone();
        let allocation = reference.allocation_id();

        // A preserved reference keeps its destination reference value, so a later access can replay verbatim without
        // reconstructing it.
        assert_eq!(reference.r#type(), &reference_type);
        assert_eq!(reference.preserved(), Some(&destination_reference));
        assert_eq!(context.is_allocation_discharged(allocation), Ok(false));
        assert_eq!(context.allocation_reference(allocation).map(ReferenceDischargeValue::from), Ok(bound.clone()));
        assert_eq!(
            context.boundary_value(&ReferenceDischargeValue::Reference(reference.clone())),
            Ok(destination_reference.clone()),
        );

        // Every discharged-state service rejects a preserved reference by name rather than silently treating it as
        // state.
        assert_eq!(
            context.read(&reference),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {allocation}",
            ))),
        );
        assert_eq!(
            context.is_mutated(allocation),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge queried mutation of preserved {allocation}"
            ))),
        );
        assert_eq!(
            context.set_discharged_state(allocation, ListIrValue::List(vec![0, 0]), true),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge updated the state of preserved {allocation}",
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_read() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 4 });
        let reference = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2, 3, 4])).unwrap();
        let transforms = [ListAlias { offset: 1, length: 2 }];

        // A complete-value handle reads the whole state and a view reads only its portion; neither marks a mutation.
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 2, 3, 4])));
        assert_eq!(context.read_through(&reference, &transforms, &[]), Ok(ListIrValue::List(vec![2, 3])));
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(false));

        // A preserved reference is read by replaying its source operation, never through this function.
        let preserved = context.bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type)).unwrap();
        assert_eq!(
            context.read(&preserved),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {}",
                preserved.allocation_id(),
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_write() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 4 }), ListIrValue::List(vec![1, 2, 3, 4]))
            .unwrap();
        let transforms = [ListAlias { offset: 1, length: 2 }];

        // Writing through a view replaces only its portion, and any write marks the allocation as mutated.
        assert_eq!(context.write_through(&reference, ListIrValue::List(vec![10, 11]), &transforms, &[]), Ok(()));
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 10, 11, 4])));
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(true));
        assert_eq!(context.write(&reference, ListIrValue::List(vec![5, 6, 7, 8])), Ok(()));
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![5, 6, 7, 8])));

        // A replacement that does not fit the view is rejected by the policy and leaves the state unchanged.
        assert_eq!(
            context.write_through(&reference, ListIrValue::List(vec![1, 2, 3, 4]), &transforms, &[]),
            Err(ProgramError::MalformedProgram("splice [1, 5) does not fit a list of length 4".to_string())),
        );
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![5, 6, 7, 8])));
    }

    #[test]
    fn test_reference_discharge_context_swap() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 4 }), ListIrValue::List(vec![1, 2, 3, 4]))
            .unwrap();
        let transforms = [ListAlias { offset: 1, length: 2 }];

        // Swapping returns the previous contents of the view and installs the replacement.
        assert_eq!(
            context.swap_through(&reference, ListIrValue::List(vec![20, 30]), &transforms, &[]),
            Ok(ListIrValue::List(vec![2, 3]))
        );
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 20, 30, 4])));
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(true));
    }

    #[test]
    fn test_reference_discharge_context_accumulate() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 4 }), ListIrValue::List(vec![1, 2, 3, 4]))
            .unwrap();
        let transforms = [ListAlias { offset: 1, length: 2 }];

        // Accumulation adds into the view and leaves everything outside it intact.
        assert_eq!(context.accumulate_through(&reference, ListIrValue::List(vec![1, 1]), &transforms, &[]), Ok(()));
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 3, 4, 4])));
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(true));
        assert_eq!(
            context.accumulate_through(&reference, ListIrValue::List(vec![1]), &transforms, &[]),
            Err(ProgramError::MalformedProgram("cannot add lists of lengths 2 and 1".to_string())),
        );
    }

    #[test]
    fn test_reference_discharge_context_consume() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 4 });
        let reference = context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2, 3, 4])).unwrap();
        let allocation = reference.allocation_id();

        // Through the complete-value handle it yields the state and unbinds the allocation, so every later access
        // through any handle of that allocation is reported against the exact allocation.
        assert_eq!(context.consume(&reference), Ok(ListIrValue::List(vec![1, 2, 3, 4])));
        assert_eq!(context.live_allocation_ids(), Vec::new());

        let consumed = ProgramError::MalformedProgram(format!("reference discharge accessed consumed {allocation}"));
        assert_eq!(context.read(&reference), Err(consumed.clone()));
        assert_eq!(context.set_discharged_state(allocation, ListIrValue::List(vec![0; 4]), true), Err(consumed));

        // A preserved allocation has no state to yield; its consumption replays in the destination instead.
        let preserved = context.bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type)).unwrap();
        assert_eq!(
            context.consume(&preserved),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge requested the discharged state of preserved {}",
                preserved.allocation_id(),
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_region_summary() {
        // The region writes the first caller allocation, reads the other two, and returns the third one's snapshot as
        // a value, so the summary records one mutated and two read-only allocations and no reference-typed output.
        let (context, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();
        assert_eq!(summary.reached_allocations().collect::<Vec<_>>(), vec![written, observed, forwarded]);
        assert_eq!(summary.accessed_allocations().collect::<Vec<_>>(), vec![written, observed, forwarded]);
        assert_eq!(summary.access_modes(written).collect::<Vec<_>>(), vec![ReferenceAccessMode::Write]);
        assert_eq!(summary.access_modes(observed).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert!(summary.is_mutated(written));
        assert!(!summary.is_mutated(forwarded));
        assert_eq!(summary.output_allocations(), &[None]);

        // The owning operation's region access policy is enforced against the summary.
        let region = list_region_writing_one_and_reading_two_references();
        assert_eq!(
            context.region_summary(
                &SingleModeRegionOperation(ReferenceAccessMode::Read),
                0,
                region.entry_region_ref(),
                &[Some(written), Some(observed), Some(forwarded), None],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "operation `test.single_mode_region` does not allow region 0 to access {written} with mode `{}`",
                ReferenceAccessMode::Write,
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_boundary_widening() {
        let (context, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();

        // Only discharged allocations are threaded as state and only the mutated one is published, while every reached
        // allocation that no declared position already carries enters, whether discharged or preserved.
        let widening = context.boundary_widening(&summary, &BTreeSet::from([written])).unwrap();
        assert_eq!(widening.threaded(), &BTreeSet::from([written, forwarded]));
        assert_eq!(widening.entering(), &[observed, forwarded]);
        assert_eq!(widening.published(), &[written]);
        let widening = context.boundary_widening(&summary, &BTreeSet::new()).unwrap();
        assert_eq!(widening.entering(), &[written, observed, forwarded]);

        // A reached allocation that is no longer live propagates the environment's own reason.
        context.consume(&context.allocation_reference(forwarded).unwrap()).unwrap();
        assert_eq!(
            context.boundary_widening(&summary, &BTreeSet::new()),
            Err(ProgramError::MalformedProgram(format!("reference discharge accessed consumed {forwarded}"))),
        );
    }

    #[test]
    fn test_reference_discharge_context_boundary_widening_preserves_unread_captures() {
        let program = region_forwarding_an_unread_capture();
        // The same reached capture remains an entering boundary allocation when partial discharge preserves it. It
        // leaves the state-threaded and published sets empty because it crosses as its destination reference instead.
        let preserved_context = ListDischargeContext::new(ListDestination::new());
        let preserved = ReferenceDischargeValue::from(
            preserved_context
                .bind_preserved(
                    ReferenceType::new(ListType { length: 2 }),
                    ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })),
                )
                .unwrap(),
        );
        let preserved_allocation =
            preserved.try_as_reference("the preserved captured allocation").unwrap().allocation_id();
        let preserved_context = preserved_context.with_captures(ReferenceDischargeCaptureScope::new(vec![
            None,
            None,
            Some(preserved_allocation),
        ]));
        let preserved_summary = ReferenceDischargeRegionSummary::new(
            &SingleModeRegionOperation(ReferenceAccessMode::Write),
            0,
            program.entry_region_ref(),
            &[None],
            preserved_context.captures(),
        )
        .unwrap();
        let widening = preserved_context.boundary_widening(&preserved_summary, &BTreeSet::new()).unwrap();
        assert_eq!(widening.threaded(), &BTreeSet::new());
        assert_eq!(widening.entering(), &[preserved_allocation]);
        assert_eq!(widening.published(), &[]);
    }

    #[test]
    fn test_reference_discharge_context_boundary_allocation() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });

        // A value input denotes no allocation, while discharged and preserved references denote theirs alike.
        let value = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]));
        assert_eq!(context.boundary_allocation(&value), Ok(None));
        let discharged = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let discharged_reference = discharged.try_as_reference("the discharged allocation").unwrap();
        let discharged_allocation = discharged_reference.allocation_id();
        assert_eq!(context.boundary_allocation(&discharged), Ok(Some(discharged_allocation)));
        let preserved = ReferenceDischargeValue::from(
            context
                .bind_preserved(reference_type.clone(), ListIrValue::Reference(reference_type.clone()))
                .unwrap(),
        );
        let preserved_allocation = preserved.try_as_reference("the preserved allocation").unwrap().allocation_id();
        assert_eq!(context.boundary_allocation(&preserved), Ok(Some(preserved_allocation)));

        // A consumed allocation is no longer live.
        context.consume(discharged_reference).unwrap();
        assert_eq!(
            context.boundary_allocation(&discharged),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed consumed {discharged_allocation}"
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_boundary_value() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });

        // A value input contributes itself.
        let value = ReferenceDischargeValue::Value(ListIrValue::List(vec![7, 8]));
        assert_eq!(context.boundary_value(&value), Ok(ListIrValue::List(vec![7, 8])));

        // A discharged reference contributes its current state, so a write is observed.
        let discharged = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let discharged_reference = discharged.try_as_reference("the discharged allocation").unwrap();
        assert_eq!(context.boundary_value(&discharged), Ok(ListIrValue::List(vec![1, 2])));
        context.write(discharged_reference, ListIrValue::List(vec![3, 4])).unwrap();
        assert_eq!(context.boundary_value(&discharged), Ok(ListIrValue::List(vec![3, 4])));

        // A preserved reference contributes its destination reference.
        let destination_reference = ListIrValue::Reference(reference_type.clone());
        let preserved = ReferenceDischargeValue::from(
            context.bind_preserved(reference_type, destination_reference.clone()).unwrap(),
        );
        assert_eq!(context.boundary_value(&preserved), Ok(destination_reference));

        // A consumed allocation is rejected.
        let discharged_allocation = discharged_reference.allocation_id();
        context.consume(discharged_reference).unwrap();
        assert_eq!(
            context.boundary_value(&discharged),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed consumed {discharged_allocation}"
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_boundary_value_from_allocation() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });

        // A discharged allocation contributes its current state and a preserved one its destination reference.
        let discharged = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type.clone(), ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let discharged_reference = discharged.try_as_reference("the discharged allocation").unwrap();
        let discharged_allocation = discharged_reference.allocation_id();
        assert_eq!(
            context
                .allocation_reference(discharged_allocation)
                .and_then(|reference| context.boundary_value(&ReferenceDischargeValue::Reference(reference))),
            Ok(ListIrValue::List(vec![1, 2])),
        );
        let destination_reference = ListIrValue::Reference(reference_type.clone());
        let preserved = ReferenceDischargeValue::from(
            context.bind_preserved(reference_type, destination_reference.clone()).unwrap(),
        );
        let preserved_allocation = preserved.try_as_reference("the preserved allocation").unwrap().allocation_id();
        assert_eq!(
            context
                .allocation_reference(preserved_allocation)
                .and_then(|reference| context.boundary_value(&ReferenceDischargeValue::Reference(reference))),
            Ok(destination_reference),
        );

        // A consumed allocation is rejected.
        context.consume(discharged_reference).unwrap();
        assert_eq!(
            context
                .allocation_reference(discharged_allocation)
                .and_then(|reference| context.boundary_value(&ReferenceDischargeValue::Reference(reference))),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge accessed consumed {discharged_allocation}"
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_merge_boundary_state() {
        let (context, [written, observed, forwarded], summary) = summarized_region_with_three_allocations();
        let widening = context.boundary_widening(&summary, &BTreeSet::new()).unwrap();
        assert_eq!(widening.threaded(), &BTreeSet::from([written, forwarded]));

        // A threaded allocation the summary reports as mutated receives the successor state and is marked mutated,
        // while a threaded read-only allocation receives its successor without being marked.
        assert_eq!(context.merge_boundary_state(&summary, &widening, written, ListIrValue::List(vec![9, 9])), Ok(()));
        assert_eq!(context.discharged_state(written), Ok(ListIrValue::List(vec![9, 9])));
        assert_eq!(context.is_mutated(written), Ok(true));
        assert_eq!(context.merge_boundary_state(&summary, &widening, forwarded, ListIrValue::List(vec![5, 6])), Ok(()));
        assert_eq!(context.is_mutated(forwarded), Ok(false));

        // An allocation outside the threaded set returned itself as a reference, so there is no successor to merge.
        assert_eq!(context.merge_boundary_state(&summary, &widening, observed, ListIrValue::List(vec![0, 0])), Ok(()));

        // A successor of the wrong type is rejected by the underlying state replacement.
        assert_eq!(
            context.merge_boundary_state(&summary, &widening, written, ListIrValue::List(vec![1])),
            Err(ProgramError::MalformedProgram(
                "reference discharge state has type `list<1>` but allocation `ref<list<2>>` requires `list<2>`"
                    .to_string(),
            )),
        );
    }

    #[test]
    fn test_reference_discharge_context_lift() {
        // A capture-lifted program names its caller's references through constants, and such a constant denotes the
        // allocation that capture position already binds rather than a second allocation of its own.
        let pair = ReferenceType::new(ListType { length: 2 });
        let triple = ReferenceType::new(ListType { length: 3 });
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context.bind_discharged(pair.clone(), ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let allocation = allocated.try_as_reference("the captured allocation").unwrap().allocation_id();
        let scoped = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));

        let lifted = scoped.lift(ListIrValue::Reference(pair.clone())).unwrap();
        let reference = lifted.try_as_reference("the resolved capture").unwrap();
        assert_eq!(reference.allocation_id(), allocation);
        assert_eq!(reference.r#type(), &pair);
        assert_eq!(scoped.live_allocation_ids(), vec![allocation]);

        // A non-reference constant is unaffected by the scope and lifts through the destination as usual.
        let value = scoped.lift(ListIrValue::List(vec![3, 4])).unwrap();
        assert_eq!(value, ReferenceDischargeValue::Value(ListIrValue::List(vec![3, 4])));

        // A capture position the scope does not bind keeps the unbound reference-constant rejection.
        assert_eq!(
            scoped.lift(ListIrValue::Reference(triple.clone())),
            Err(ProgramError::MalformedProgram(
                "reference discharge cannot lift a constant of reference type `ref<list<3>>`; a reference enters a \
                 program through an input, a capture binding, or an allocation"
                    .to_string(),
            )),
        );

        // A capture constant names the complete stored value its position binds, so a declared type the bound
        // allocation does not carry is reported rather than silently widened where the constant is used.
        let allocated =
            ReferenceDischargeValue::from(context.bind_discharged(triple, ListIrValue::List(vec![1, 2, 3])).unwrap());
        let wider = allocated.try_as_reference("the mismatched allocation").unwrap().allocation_id();
        let mismatched = scoped.with_captures(scoped.captures().with_allocations(vec![None, None, Some(wider)]));
        assert_eq!(
            mismatched.lift(ListIrValue::Reference(pair)),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge resolved a capture constant of reference type `ref<list<2>>` to {wider}, which \
                 carries the reference type `ref<list<3>>`",
            ))),
        );
    }

    #[test]
    fn test_reference_discharge_context_inline_region_consumes_a_preserved_allocation() {
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::Reference(reference_type.clone()));
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let destination = TracingContext::<ListIrValue, ListOperation>::new();
        let context = ReferenceDischargeContext::<_, ListReferenceDischarge>::new(destination.clone());
        let destination_reference = destination.input(ListIrType::Reference(reference_type.clone()));
        let preserved = ReferenceDischargeValue::from(
            context.bind_preserved(reference_type.clone(), destination_reference).unwrap(),
        );
        let reference = preserved.try_as_reference("the preserved reference").unwrap();
        let allocation = reference.allocation_id();

        // The original reference does denote the complete value. Once its destination operation has been staged,
        // the allocation entry disappears so every later access is diagnosed as a use-after-consume.
        assert!(context.inline_region(program.entry_region_ref(), vec![preserved]).is_ok());
        assert!(context.live_allocation_ids().is_empty());
        assert_eq!(
            context.allocation_entry(allocation).err(),
            Some(ProgramError::MalformedProgram(format!("reference discharge accessed consumed {allocation}"))),
        );
    }

    #[test]
    fn test_reference_discharge_context_replay_preserved_access() {
        // An access whose every declared reference input is preserved replays verbatim: the operation is bound again
        // over each handle's destination reference value. A staging destination is used because the eager destination
        // of this universe declines to execute a reference primitive, and recording is what production discharge does.
        let referent = ListType { length: 2 };
        let staging = TracingContext::<ListIrValue, ListOperation>::new();
        let builder = staging.builder().clone();
        let outputs = {
            let context = ReferenceDischargeContext::<_, ListReferenceDischarge>::new(staging.clone());
            let preserved = ReferenceDischargeValue::from(
                context
                    .bind_preserved(
                        ReferenceType::new(referent.clone()),
                        staging.input(ListIrType::Reference(ReferenceType::new(referent.clone()))),
                    )
                    .unwrap(),
            );
            let outputs = context
                .replay_preserved_access(&ListOperation::Read(None), std::slice::from_ref(&preserved))
                .unwrap()
                .unwrap();
            assert_eq!(outputs.len(), 1);
            vec![outputs[0].try_as_value("the replayed read result").unwrap().atom_id().unwrap()]
        };
        drop(staging);
        let program = Rc::try_unwrap(builder)
            .unwrap()
            .into_inner()
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<list<2>> .
                let %1:list<2> = list.read %0
                in (%1)"},
        );

        // Applications that are not preserved-only accesses are left to their own rule: an operation without reference
        // inputs, an operation that produces a reference, and an access to a discharged allocation.
        let context = ListDischargeContext::new(ListDestination::new());
        let value = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]));
        assert_eq!(context.replay_preserved_access(&ListOperation::Add, &[value.clone(), value.clone()]), Ok(None));
        assert_eq!(
            context.replay_preserved_access(&ListOperation::ReferenceNew, std::slice::from_ref(&value)),
            Ok(None),
        );
        let discharged = ReferenceDischargeValue::from(
            context.bind_discharged(ReferenceType::new(referent), ListIrValue::List(vec![1, 2])).unwrap(),
        );
        assert_eq!(
            context.replay_preserved_access(&ListOperation::Read(None), std::slice::from_ref(&discharged)),
            Ok(None),
        );
    }

    #[test]
    fn test_reference_discharge_context_clone() {
        let context = ListDischargeContext::new(ListDestination::new());
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let allocated = ReferenceDischargeValue::from(
            context.bind_discharged(reference_type, ListIrValue::List(vec![1, 2])).unwrap(),
        );
        let reference = allocated.try_as_reference("the allocated allocation").unwrap().clone();

        // A clone shares the environment rather than copying it, which is the contract every stateful Ryft context
        // follows: several handles can denote one allocation, and every one of them must observe the same current
        // state. Isolation is therefore never implicit; a structured rule that must not commit rebuilds its region
        // against an environment of its own through `rebuild_region`.
        let clone = context.clone();
        clone.accumulate(&reference, ListIrValue::List(vec![10, 10])).unwrap();
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![11, 12])));
        context.accumulate(&reference, ListIrValue::List(vec![1, 1])).unwrap();
        assert_eq!(clone.read(&reference), Ok(ListIrValue::List(vec![12, 13])));
    }

    #[test]
    fn test_reference_discharge_context_debug() {
        let context = ListDischargeContext::new(ListDestination::new());
        assert_eq!(format!("{context:?}"), "ReferenceDischargeContext { live_allocation_count: 0, .. }");
        context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        assert_eq!(format!("{context:?}"), "ReferenceDischargeContext { live_allocation_count: 1, .. }");
    }

    #[test]
    fn test_reference_discharge_capture_scope() {
        // A scope binds one allocation per capture position. Positions carrying a value, positions past the end of
        // the scope, and constants that name no capture position at all all resolve to nothing, which is what leaves
        // an unresolvable reference-typed constant to the rejection at the lift site.
        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the captured allocation").unwrap().allocation_id();

        let empty = ReferenceDischargeCaptureScope::default();
        assert_eq!(empty.allocations(), &[]);
        assert_eq!(empty.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 2 }))), None);

        let scope = ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]);
        assert_eq!(scope.allocations(), &[None, None, Some(allocation)]);
        assert_eq!(
            scope.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 2 }))),
            Some(allocation)
        );
        assert_eq!(scope.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 1 }))), None);
        assert_eq!(scope.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 9 }))), None);
        assert_eq!(scope.resolve(&ListIrValue::List(vec![1, 2])), None);

        // Rebinding keeps the capture resolver, which is how a nested region's scope and a rebuilt region's remapped
        // scope are built.
        let rebound = scope.with_allocations(vec![Some(allocation)]);
        assert_eq!(rebound.allocations(), &[Some(allocation)]);
        assert_eq!(
            rebound.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 0 }))),
            Some(allocation)
        );
    }

    #[test]
    fn test_reference_discharge_capture_scope_nested_scope() {
        let context = ListDischargeContext::new(ListDestination::new());
        let first = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap()
            .allocation_id();
        let second = context
            .bind_discharged(ReferenceType::new(ListType { length: 3 }), ListIrValue::List(vec![1, 2, 3]))
            .unwrap()
            .allocation_id();
        let scope = ReferenceDischargeCaptureScope::new(vec![Some(first)]);
        let region = RegionId::new(7);

        // A region without its own capture prefix inherits the scope unchanged, while a declared prefix rebinds the
        // scope to the leading region inputs.
        let inherited = scope.nested_scope(None, &[Some(second), None], region).unwrap();
        assert_eq!(inherited.allocations(), &[Some(first)]);
        let rebound = scope.nested_scope(Some(1), &[Some(second), None], region).unwrap();
        assert_eq!(rebound.allocations(), &[Some(second)]);
        assert_eq!(rebound.resolve(&ListIrValue::Reference(ReferenceType::new(ListType { length: 0 }))), Some(second));

        // A prefix longer than the region's boundary is rejected.
        assert_eq!(
            scope.nested_scope(Some(3), &[Some(second), None], region).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge cannot establish a capture prefix of 3 for region `^7`, which declares 2 inputs"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_reference_discharge_capture_scope_debug() {
        let context = ListDischargeContext::new(ListDestination::new());
        let allocation = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap()
            .allocation_id();
        let scope = ReferenceDischargeCaptureScope::new(vec![None, Some(allocation)]);
        assert_eq!(
            format!("{scope:?}"),
            format!("ReferenceDischargeCaptureScope {{ allocations: [None, Some({allocation:?})] }}"),
        );
    }

    #[test]
    fn test_program_discharge_references() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let previous = builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![reference, replacement], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![previous], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(discharged.capture_count(), 0);
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:list<2> .
                let %2:list<2> = list.select %0
                    %3:list<2> = list.splice %0 %1
                in (%2, %3)"},
        );
    }

    #[test]
    fn test_program_discharge_references_preserves_jvp() {
        // A program that allocates, writes, reads, accumulates into, and freezes a local reference has the same fused
        // JVP boundary and values as its discharged reference-free equivalent.
        let array_type = ArrayType::new_static(DataType::F32, [2]);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let initial = builder.add_input(array_type.clone().into());
        let replacement = builder.add_input(array_type.into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, replacement], None)
            .unwrap();
        let read =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, initial], None)
            .unwrap();
        let frozen =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![read, frozen],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let jvp = program.jvp().unwrap();
        let discharged =
            program.clone().discharge_references(0).unwrap().into_program_without_external_references().unwrap();
        let discharged_jvp = discharged.jvp().unwrap();
        assert_eq!(jvp.input_types(), discharged_jvp.input_types());
        assert_eq!(jvp.output_types(), discharged_jvp.output_types());

        let inputs = vec![
            ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![3.0f32, 4.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![5.0f32, 6.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![7.0f32, 8.0]).unwrap()),
        ];
        let expected = vec![
            ArrayIrValue::Array(Array::vector(vec![3.0f32, 4.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![4.0f32, 6.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![7.0f32, 8.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![12.0f32, 14.0]).unwrap()),
        ];
        assert_eq!(jvp.interpret(inputs.clone()), Ok(expected.clone()));
        assert_eq!(discharged_jvp.interpret(inputs), Ok(expected));
    }

    #[test]
    fn test_program_discharge_references_omits_a_dead_constant() {
        // A program that touches references is replayed into a fresh trace through the shared program replay path,
        // which lifts only the constants something still consumes, so a constant nothing reads does not survive the
        // rewrite. That is what every other transform already does, and it is why the reference-free fast path above
        // exists: a program with nothing to rewrite keeps its atoms exactly.
        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let update = builder.add_constant(DischargeValue::Array(Array::scalar::<f32>(2.0).unwrap()));
        let unused = builder.add_constant(DischargeValue::Array(Array::scalar::<f32>(5.0).unwrap()));
        let allocation =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![allocation, update], None)
            .unwrap();
        let frozen = builder
            .add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![allocation], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_ne!(unused, update);

        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = const 2.0
                    %2:f32[] = add %0 %1
                in (%2)"},
        );
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().interpret(vec![DischargeValue::Array(Array::scalar::<f32>(1.0).unwrap())]),
            Ok(vec![DischargeValue::Array(Array::scalar::<f32>(3.0).unwrap())])
        );
    }

    #[test]
    fn test_program_discharge_references_stages_immutable_array_state() {
        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let replacement = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let update = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        let first_snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![reference, replacement], None)
            .unwrap();
        let swapped_snapshot = builder
            .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![reference, replacement], None)
            .unwrap()[0];
        assert!(
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
                .unwrap()
                .is_empty(),
        );
        let final_snapshot =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![first_snapshot, swapped_snapshot, final_snapshot],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        // Allocation and every reference access disappear: the initializer becomes entering state, the read forwards
        // it, the write installs the replacement without producing a value, the swap forwards that replacement, and
        // only accumulation stages real work.
        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[], %2:f32[] .
                let %3:f32[] = add %1 %2
                in (%0, %1, %3)"},
        );
        assert_eq!(discharged.output_count(), 3);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(discharged.program().effects().classes(), EffectClasses::NONE);
    }

    #[test]
    fn test_program_discharge_references_generated_short_state_programs_match_eager_and_immutable_oracles() {
        /// One operation in a bounded generated state program.
        #[derive(Copy, Clone)]
        enum Step {
            /// Observe the current state.
            Read,

            /// Replace the current state without observing it.
            Write,

            /// Replace the current state with the shared replacement input.
            Swap,

            /// Add the shared update input to the current state.
            AddUpdate,
        }

        // Every bounded read/write/swap/accumulate sequence must agree with both an independent discharge_scalar oracle
        // and the eager reference interpreter, which pins the state-threading rewrite over all short primitive
        // orderings.
        for length in 0usize..=3 {
            for code in 0..4usize.pow(length as u32) {
                let mut remainder = code;
                let steps = (0..length)
                    .map(|_| {
                        let step = match remainder % 4 {
                            0 => Step::Read,
                            1 => Step::Write,
                            2 => Step::Swap,
                            3 => Step::AddUpdate,
                            _ => unreachable!(),
                        };
                        remainder /= 4;
                        step
                    })
                    .collect::<Vec<_>>();
                let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
                let initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
                let replacement = builder.add_input(ArrayType::scalar(DataType::F32).into());
                let update = builder.add_input(ArrayType::scalar(DataType::F32).into());
                let reference =
                    builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
                let mut outputs = Vec::new();
                let mut oracle_state = 2.0f32;
                let mut oracle_outputs = Vec::new();
                for step in steps {
                    match step {
                        Step::Read => {
                            outputs.push(
                                builder
                                    .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)
                                    .unwrap()[0],
                            );
                            oracle_outputs.push(DischargeValue::Array(Array::scalar::<f32>(oracle_state).unwrap()));
                        }
                        Step::Write => {
                            builder
                                .add_instruction(
                                    ReferenceWriteOperation::new(),
                                    Vec::new(),
                                    vec![reference, replacement],
                                    None,
                                )
                                .unwrap();
                            oracle_state = 7.0;
                        }
                        Step::Swap => {
                            outputs.push(
                                builder
                                    .add_instruction(
                                        ReferenceSwapOperation::new(),
                                        Vec::new(),
                                        vec![reference, replacement],
                                        None,
                                    )
                                    .unwrap()[0],
                            );
                            oracle_outputs.push(DischargeValue::Array(Array::scalar::<f32>(oracle_state).unwrap()));
                            oracle_state = 7.0;
                        }
                        Step::AddUpdate => {
                            builder
                                .add_instruction(
                                    ReferenceAddUpdateOperation::new(),
                                    Vec::new(),
                                    vec![reference, update],
                                    None,
                                )
                                .unwrap();
                            oracle_state += 3.0;
                        }
                    }
                }
                outputs.push(
                    builder
                        .add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None)
                        .unwrap()[0],
                );
                oracle_outputs.push(DischargeValue::Array(Array::scalar::<f32>(oracle_state).unwrap()));
                let output_count = outputs.len();
                let source = builder
                    .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                        outputs,
                        vec![Placeholder; 3],
                        vec![Placeholder; output_count],
                    )
                    .unwrap();
                let inputs = vec![
                    DischargeValue::Array(Array::scalar::<f32>(2.0).unwrap()),
                    DischargeValue::Array(Array::scalar::<f32>(7.0).unwrap()),
                    DischargeValue::Array(Array::scalar::<f32>(3.0).unwrap()),
                ];
                let eager = source.clone().interpret(inputs.clone()).unwrap();

                // Every generated program is discharged and then checked against the eager and hand-written immutable
                // oracles.
                let discharged = source.discharge_references(0).unwrap();
                let functional = discharged.program().interpret(inputs).unwrap();
                assert_eq!(eager, oracle_outputs);
                assert_eq!(functional, oracle_outputs);
            }
        }
    }

    #[test]
    fn test_program_discharge_references_orders_external_state_by_input() {
        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let reference_type = ReferenceType::new(ArrayType::scalar(DataType::F32));
        let first = builder.add_input(reference_type.clone().into());
        let second = builder.add_input(reference_type.into());
        let replacement = builder.add_input(ArrayType::scalar(DataType::F32).into());

        // Access the second allocation first so metadata order cannot accidentally follow access order.
        let second_snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![second], None).unwrap()[0];
        let first_snapshot = builder
            .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![first, replacement], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![second_snapshot, first_snapshot],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )
            .unwrap();

        // Discharge is deterministic: two independent runs over the same source agree on the rewritten program and on
        // the complete external-reference binding metadata, including its serialized form.
        let repeated = source.clone().discharge_references(0).unwrap();
        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(discharged.program().to_string(), repeated.program().to_string());
        assert_eq!(discharged.external_reference_bindings(), repeated.external_reference_bindings());
        assert_eq!(
            serde_json::to_string(discharged.external_reference_bindings()).unwrap(),
            serde_json::to_string(repeated.external_reference_bindings()).unwrap(),
        );
        assert_eq!(discharged.output_count(), 2);

        // Metadata follows entry-boundary order rather than access order, and only the swapped first allocation
        // receives a hidden final-state output after the public prefix.
        assert_eq!(
            discharged.external_reference_bindings(),
            &[
                ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(2)),
                ExternalReferenceBinding::new(ReferenceSource::Input { index: 1 }, None),
            ],
        );
        assert_eq!(
            serde_json::to_string(discharged.external_reference_bindings()).unwrap(),
            concat!(
                r#"[{"source":{"input":{"index":0}},"output_index":2},"#,
                r#"{"source":{"input":{"index":1}},"output_index":null}]"#,
            ),
        );
        assert_eq!(
            format!("{:?}", discharged.external_reference_bindings()),
            concat!(
                "[ExternalReferenceBinding { source: Input { index: 0 }, output_index: Some(2) }, ",
                "ExternalReferenceBinding { source: Input { index: 1 }, output_index: None }]",
            ),
        );
        assert_eq!(
            discharged.program().interpret(vec![
                DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(20.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(7.0).unwrap())
            ]),
            Ok(vec![
                DischargeValue::Array(Array::scalar::<f32>(20.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(7.0).unwrap())
            ]),
        );
    }

    #[test]
    fn test_program_discharge_references_widens_positional_callee() {
        /// Array-IR family extended with one positional call, mirroring how a backend attaches a compiled callee
        /// region, forwards its inputs positionally, and reports its outputs positionally.
        #[allow(clippy::large_enum_variant)]
        #[derive(Clone, Debug)]
        enum CallingOperation {
            /// Native array-IR operation.
            Native(DischargeOperation),

            /// Positional call of one attached callee region.
            Call,
        }

        impl Operation for CallingOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Native(operation) => operation.name(),
                    Self::Call => "test_call",
                }
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                match self {
                    Self::Native(operation) => operation.region_slots(),
                    Self::Call => const { &[RegionSlot::computation("callee")] },
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                match self {
                    Self::Native(operation) => operation.infer_output_types(input_types, region_interfaces),
                    Self::Call => Ok(region_interfaces[0].output_types().to_vec()),
                }
            }

            fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
                match self {
                    Self::Native(operation) => operation.input_region_provenance(region_index, input_index),
                    Self::Call => InputRegionProvenance::Input { index: input_index },
                }
            }

            fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
                match self {
                    Self::Native(operation) => operation.output_region_provenance(output_index),
                    Self::Call => vec![OutputRegionProvenance { region_index: 0, output_index }],
                }
            }

            fn effects(&self) -> Cow<'_, Effects> {
                match self {
                    Self::Native(operation) => operation.effects(),
                    Self::Call => Cow::Borrowed(Effects::empty()),
                }
            }

            fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
                match self {
                    Self::Native(operation) => operation.render(formatter, indentation),
                    Self::Call => formatter.write_str(self.name()),
                }
            }
        }

        // A third-party call-shaped family participates in structured discharge by reaching the shared positional
        // rewrite, exactly as the backend `call` does, with no companion declaration surface beyond the generic
        // provenance hooks it already implements. Its reference primitives delegate to the universe-generic rules the
        // primitives own, and every other native payload replays as the enclosing enum, which is the same split a
        // dispatch derive generates.
        impl<C, P> ReferenceDischargeableOperation<C, P> for CallingOperation
        where
            C: Context<Type = ArrayIrType, Operation = CallingOperation>,
            P: ReferenceAccumulationPolicy<C, Referent = ArrayType, Transform = ArrayReferenceTransform>,
        {
            fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
                &self,
                context: &ReferenceDischargeContext<C, P>,
                driver: &D,
                inputs: &[ReferenceDischargeValue<C, P>],
            ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
                match self {
                    Self::Native(ArrayIrOperation::ReferenceNew(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(ArrayIrOperation::ReferenceRead(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(ArrayIrOperation::ReferenceWrite(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(ArrayIrOperation::ReferenceSwap(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(ArrayIrOperation::ReferenceAddUpdate(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(ArrayIrOperation::ReferenceFreeze(operation)) => {
                        operation.discharge_references(context, driver, inputs)
                    }
                    Self::Native(_) => context.discharge_reference_free_operation(self, driver, inputs),
                    Self::Call => {
                        context.discharge_positional_region_operation(self, driver, inputs, 0, |_, _| Ok(self.clone()))
                    }
                }
            }
        }

        impl ReferenceAccessOperation for CallingOperation {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                match self {
                    Self::Native(operation) => operation.base_input_count(),
                    Self::Call => 0,
                }
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
                match self {
                    Self::Native(operation) => operation.reference_access_descriptor(input_index),
                    Self::Call => None,
                }
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<Self::Transform>,
            ) -> Result<Self, ProgramError> {
                match self {
                    Self::Native(operation) => {
                        operation.with_reference_access_transforms(input_index, transforms).map(Self::Native)
                    }
                    Self::Call => Err(ProgramError::UnsupportedOperation {
                        message: "calls do not carry reference access paths".to_owned(),
                    }),
                }
            }
        }

        impl OperationProjection<ArrayType> for CallingOperation {
            type Projected = ArrayOperation<Array>;
        }

        impl_guardless_operation!(CallingOperation);

        impl From<ArrayOperation<Array>> for CallingOperation {
            fn from(operation: ArrayOperation<Array>) -> Self {
                Self::Native(operation.into())
            }
        }

        impl From<AddOperation<ArrayIrType>> for CallingOperation {
            fn from(_operation: AddOperation<ArrayIrType>) -> Self {
                Self::Native(ArrayOperation::Add(AddOperation::<ArrayType>::new()).into())
            }
        }

        macro_rules! impl_calling_operation_from_reference_primitive {
            // Lifts one reference primitive into the calling family, which is the conversion seam a primitive rule
            // spends when it replays an access to a preserved reference. A dispatch derive generates the same seam.
            ($payload:ty) => {
                impl From<$payload> for CallingOperation {
                    fn from(operation: $payload) -> Self {
                        Self::Native(operation.into())
                    }
                }
            };
        }

        impl_calling_operation_from_reference_primitive!(ReferenceNewOperation<ArrayType, ArrayIrType>);
        impl_calling_operation_from_reference_primitive!(
            ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>
        );
        impl_calling_operation_from_reference_primitive!(
            ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>
        );
        impl_calling_operation_from_reference_primitive!(
            ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>
        );
        impl_calling_operation_from_reference_primitive!(
            ReferenceAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>
        );
        impl_calling_operation_from_reference_primitive!(ReferenceFreezeOperation<ArrayType, ArrayIrType>);

        // The callee mutates the allocation it receives and returns only the old snapshot, so its declared boundary
        // hides the final state that the call target needs after discharge.
        let mut callee_builder = ProgramBuilder::<DischargeValue, CallingOperation>::new();
        let reference = callee_builder.add_input(ReferenceType::new(ArrayType::scalar(DataType::F32)).into());
        let replacement = callee_builder.add_input(ArrayType::scalar(DataType::F32).into());
        let old = callee_builder
            .add_instruction(
                CallingOperation::Native(ReferenceSwapOperation::new().into()),
                Vec::new(),
                vec![reference, replacement],
                None,
            )
            .unwrap()[0];
        let callee = callee_builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(vec![old], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<DischargeValue, CallingOperation>::new();
        let callee = builder.import_region(callee.entry_region_ref());
        let initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let replacement = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let allocation = builder
            .add_instruction(
                CallingOperation::Native(ReferenceNewOperation::new().into()),
                Vec::new(),
                vec![initial],
                None,
            )
            .unwrap()[0];
        let old = builder
            .add_instruction(CallingOperation::Call, vec![callee], vec![allocation, replacement], None)
            .unwrap()[0];
        let final_snapshot = builder
            .add_instruction(
                CallingOperation::Native(ReferenceFreezeOperation::new().into()),
                Vec::new(),
                vec![allocation],
                None,
            )
            .unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![old, final_snapshot],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        // Discharge appends the callee's final state to its outputs and threads that result into the freeze, leaving
        // the call itself in place with its positional input and output contract intact.
        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[], %3:f32[] = test_call %0 %1 [
                    callee={
                        lambda %0:f32[], %1:f32[] .
                        in (%0, %1)
                    },
                ]
                in (%2, %3)"},
        );
    }

    #[test]
    fn test_program_discharge_references_returns_a_reference_free_program_unchanged() {
        // A program that touches no reference is its own discharge and is returned without being replayed, so its
        // rendering, including its instruction numbering, is unchanged.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let left = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let right = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let sum = builder.add_instruction(ListOperation::Add, Vec::new(), vec![left, right], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![sum], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let rendered = source.to_string();
        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(discharged.program().to_string(), rendered);
        assert_eq!(discharged.external_reference_bindings(), &[]);
    }

    #[test]
    fn test_program_discharge_references_replays_deferred_discharge() {
        // A program that touches no reference is still replayed when an operation in it defers part of its discharge,
        // so that its rule records the discharge, including inside a region.
        let list_type = ListIrType::List(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(list_type.clone());
        let output = builder
            .add_instruction(ListOperation::Deferred { discharged: false }, Vec::new(), vec![input], None)
            .unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            callee.clone().discharge_references(0).unwrap().program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = test.deferred [discharged=true] %0
                in (%1)"},
        );
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee = builder.import_program(callee);
        let input = builder.add_input(list_type);
        let output = builder.add_instruction(ListOperation::Call, vec![callee], vec![input], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            source.discharge_references(0).unwrap().program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        let %1:list<2> = test.deferred [discharged=true] %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_program_discharge_references_rejects_an_oversized_capture_prefix() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let observed =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            source.discharge_references(2).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge requests 2 captures but the program has 1 inputs".to_string()
            ),
        );
    }

    #[test]
    fn test_program_discharge_references_rejects_a_discharged_reference_output() {
        // A discharged reference became state and has no value to return at a public output.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![reference], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let prefix = "reference discharge expected a value for output 0 but received reference allocation ";
        assert!(matches!(
            source.discharge_references(0),
            Err(ProgramError::MalformedProgram(message)) if message.starts_with(prefix),
        ));
    }

    #[test]
    fn test_program_discharge_references_rejects_consumed_external_allocations() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let external = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![external], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert_eq!(
            source.discharge_references(0).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge consumed external input 0, whose state must remain owned by the caller"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_program_discharge_references_with_policy() {
        thread_local! {
            static POLICY_CALLS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        }

        /// Policy other than the canonical policy of [`ArrayIrType`] that records each of its calls and delegates
        /// the array semantics of every call to [`ArrayReferenceDischarge`].
        #[derive(Copy, Clone, Debug)]
        struct RecordingPolicy;

        impl<C: Context<Type = ArrayIrType, Operation = DischargeOperation>> ReferenceDischargePolicy<C> for RecordingPolicy {
            type Referent = ArrayType;
            type Transform = ArrayReferenceTransform;
            type Alias = ArrayReferenceTransformPath<C::Value>;

            fn storage_alias(referent: &ArrayType) -> Self::Alias {
                POLICY_CALLS.with_borrow_mut(|calls| calls.push("storage_alias"));
                <ArrayReferenceDischarge as ReferenceDischargePolicy<C>>::storage_alias(referent)
            }

            fn apply_transforms(
                context: &C,
                alias: &Self::Alias,
                transforms: &[ArrayReferenceTransform],
                bindings: &[C::Value],
            ) -> Result<Self::Alias, ProgramError> {
                POLICY_CALLS.with_borrow_mut(|calls| calls.push("apply_transforms"));
                ArrayReferenceDischarge::apply_transforms(context, alias, transforms, bindings)
            }

            fn read(context: &C, current: &C::Value, alias: &Self::Alias) -> Result<C::Value, ProgramError> {
                POLICY_CALLS.with_borrow_mut(|calls| calls.push("read"));
                ArrayReferenceDischarge::read(context, current, alias)
            }

            fn write(
                context: &C,
                current: &C::Value,
                replacement: C::Value,
                alias: &Self::Alias,
            ) -> Result<C::Value, ProgramError> {
                POLICY_CALLS.with_borrow_mut(|calls| calls.push("write"));
                ArrayReferenceDischarge::write(context, current, replacement, alias)
            }
        }

        impl<C: Context<Type = ArrayIrType, Operation = DischargeOperation>> ReferenceAccumulationPolicy<C>
            for RecordingPolicy
        {
            fn accumulate(
                context: &C,
                current: &C::Value,
                update: C::Value,
                alias: &Self::Alias,
            ) -> Result<C::Value, ProgramError> {
                POLICY_CALLS.with_borrow_mut(|calls| calls.push("accumulate"));
                ArrayReferenceDischarge::accumulate(context, current, update, alias)
            }
        }

        // `f(initial, index, update) = { r = new(initial); r[index] += update; (r[index], freeze(r)) }`.
        let view = vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }];
        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let initial = builder.add_input(ArrayType::new_static(DataType::F32, [3]).into());
        let index = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let update = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![initial], None).unwrap()[0];
        builder
            .add_instruction(
                ReferenceAddUpdateOperation::new().with_transforms(view.clone()),
                Vec::new(),
                vec![reference, update, index],
                None,
            )
            .unwrap();
        let observed = builder
            .add_instruction(
                ReferenceReadOperation::new().with_transforms(view),
                Vec::new(),
                vec![reference, index],
                None,
            )
            .unwrap()[0];
        let frozen =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![observed, frozen],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )
            .unwrap();

        // Every view reconstruction goes through the explicit policy rather than the canonical one.
        POLICY_CALLS.with_borrow_mut(Vec::clear);
        let discharged = source.clone().discharge_references_with_policy::<RecordingPolicy>(0).unwrap();
        assert_eq!(
            POLICY_CALLS.with_borrow(Vec::clone),
            vec!["storage_alias", "apply_transforms", "accumulate", "apply_transforms", "read"],
        );
        assert_eq!(discharged.output_count(), 2);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[3], %1:i32[], %2:f32[] .
                let %3:f32[1] = dynamic_slice [sizes=[1]] %0 %1
                    %4:f32[] = reshape [shape=[]] %3
                    %5:f32[] = add %4 %2
                    %6:f32[1] = reshape [shape=[1]] %5
                    %7:f32[3] = dynamic_update_slice %0 %6 %1
                    %8:f32[1] = dynamic_slice [sizes=[1]] %7 %1
                    %9:f32[] = reshape [shape=[]] %8
                in (%9, %7)"},
        );

        // The discharged program computes what the source computes eagerly.
        let inputs = vec![
            DischargeValue::Array(Array::vector(vec![2.0f32, 3.0, 5.0]).unwrap()),
            DischargeValue::Array(Array::scalar(1i32).unwrap()),
            DischargeValue::Array(Array::scalar(7.0f32).unwrap()),
        ];
        let outputs = vec![
            DischargeValue::Array(Array::scalar(10.0f32).unwrap()),
            DischargeValue::Array(Array::vector(vec![2.0f32, 10.0, 5.0]).unwrap()),
        ];
        assert_eq!(source.interpret(inputs.clone()), Ok(outputs.clone()));
        assert_eq!(discharged.program().interpret(inputs), Ok(outputs));
    }

    #[test]
    fn test_program_discharge_references_in_capture_lifted_program() {
        // The attached region names the caller-owned reference only through a capture constant. Capture lifting moves
        // that reference into the entry input prefix while leaving the nested constant for the discharge transform to
        // resolve through its capture scope.
        let closed = closed_list_program_with_nested_reference_capture();
        let lifted = closed.to_program_with_lifted_captures().unwrap();

        let targets = lifted.reference_discharge_targets(1).unwrap();
        assert_eq!(targets, vec![ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 })]);

        let discharged = lifted.discharge_references_in_capture_lifted_program(1).unwrap();
        assert_eq!(discharged.capture_count(), 1);
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None)],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        let %1:list<2> = list.select %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_program_partially_discharge_references() {
        // The kernel-pipeline shape, in a universe that mentions no arrays: one caller-owned allocation is selected
        // and becomes threaded state, while the other survives as a reference the rewritten program still accesses
        // through the very operations the source used.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let pipeline = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let kernel = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let observed = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![kernel], None).unwrap()[0];
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![pipeline, update], None)
            .unwrap();
        builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![kernel, observed], None)
            .unwrap();
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();

        let targets = source.reference_discharge_targets(0).unwrap();
        assert_eq!(
            targets,
            vec![
                ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 }),
                ReferenceDischargeTarget::External(ReferenceSource::Input { index: 1 }),
            ],
        );
        let discharged = source.partially_discharge_references(0, &targets[..1]);
        let discharged = discharged.unwrap();

        // The selected allocation became a state value input at its own boundary position and publishes its final
        // state as a hidden output; the preserved reference kept its reference type, so it binds nothing at all.
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:ref<list<2>>, %2:list<2> .
                let %3:list<2> = list.read %1
                    %4:list<2> = list.select %0
                    %5:list<2> = list.add %4 %2
                    %6:list<2> = list.splice %0 %5
                    %7:list<2> = list.swap %1 %3
                in (%3, %6)"},
        );

        // The result deliberately proves nothing about reference freedom, and asking for the proof reports the
        // surviving reference rather than converting.
        assert_eq!(
            ReferenceDischargeResult::try_from(discharged).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge program still contains a reference-typed value and cannot form a full discharge"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_program_partially_discharge_references_keeps_kernel_references_beside_discharged_pipeline_state() {
        // The shape the kernel pipeline needs: the pipeline's own allocation is normalized into explicit array state
        // while the allocation a kernel body addresses stays a reference, including its view and the accesses through
        // that view.
        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let pipeline_initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let kernel_initial = builder.add_input(ArrayType::new_static(DataType::F32, [3]).into());
        let step = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let pipeline = builder
            .add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![pipeline_initial], None)
            .unwrap()[0];
        let kernel = builder
            .add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![kernel_initial], None)
            .unwrap()[0];
        builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![pipeline, step], None)
            .unwrap();
        let previous = builder
            .add_instruction(
                ReferenceSwapOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(1),
                }]),
                Vec::new(),
                vec![kernel, step],
                None,
            )
            .unwrap()[0];
        let pipeline_final =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![pipeline], None).unwrap()[0];
        let kernel_final =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![kernel], None).unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![previous, pipeline_final, kernel_final],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        // Both allocations are selectable in their own right, and the pipeline's is the only one selected.
        let entry = source.entry_region_ref().id();
        let targets = source.reference_discharge_targets(0).unwrap();
        assert_eq!(
            targets,
            vec![
                ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 0), output_index: 0 },
                ReferenceDischargeTarget::Internal { instruction: InstructionId::new(entry, 1), output_index: 0 },
            ],
        );
        let discharged = source.clone().partially_discharge_references(0, &targets[..1]).unwrap();

        // The selected allocation disappeared into threaded array state, while the unselected allocation, its viewed
        // swap, and its freeze survive as the reference operations the source performed. Neither allocation is
        // caller-owned, so the mixed program reports no external-reference bindings and keeps exactly its source
        // boundary.
        assert_eq!(discharged.output_count(), 3);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[3], %2:f32[] .
                let %3:ref<f32[3]> = reference_new %1
                    %4:f32[] = add %0 %2
                    %5:f32[] = reference_swap [transforms=[index(axis=0, index=1)]] %3 %2
                    %6:f32[3] = reference_freeze %3
                in (%5, %4, %6)"},
        );

        // Eager reference semantics stay the oracle: the mixed program computes exactly what the source program does.
        let inputs = vec![
            DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
            DischargeValue::Array(Array::vector::<f32>(vec![1.0, 2.0, 3.0]).unwrap()),
            DischargeValue::Array(Array::scalar::<f32>(7.0).unwrap()),
        ];
        let expected = vec![
            DischargeValue::Array(Array::scalar::<f32>(2.0).unwrap()),
            DischargeValue::Array(Array::scalar::<f32>(17.0).unwrap()),
            DischargeValue::Array(Array::vector::<f32>(vec![1.0, 7.0, 3.0]).unwrap()),
        ];
        assert_eq!(source.clone().interpret(inputs.clone()), Ok(expected.clone()));
        assert_eq!(discharged.program().interpret(inputs), Ok(expected));

        // The mixed program proves nothing about reference freedom, and asking for the proof reports the surviving
        // references instead of converting.
        assert_eq!(
            ReferenceDischargeResult::try_from(discharged).unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge program still contains a reference-typed value and cannot form a full discharge"
                    .to_string(),
            ),
        );

        // Selecting both allocations is the everything-selected case, so it must agree with full discharge exactly.
        let selected = ReferenceDischargeResult::try_from(
            source.clone().partially_discharge_references(0, targets.as_slice()).unwrap(),
        )
        .unwrap();
        assert_eq!(selected.program().to_string(), source.discharge_references(0).unwrap().program().to_string());
    }

    #[test]
    fn test_program_partially_discharge_references_widens_nothing_for_a_preserved_allocation_a_region_writes() {
        // Read-only pruning and preservation meet here: the discharged reference is only read, so it gains no appended
        // output, and the preserved reference is *written* inside a branch, which still gains it nothing, because the
        // write replayed into the rebuilt branch as the operation the source performed. The condition therefore keeps
        // its source boundary exactly.
        let reference_type = ReferenceType::new(ArrayType::scalar(DataType::F32));
        let branch = |writes: bool| {
            let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
            let pipeline = builder.add_input(reference_type.clone().into());
            let kernel = builder.add_input(reference_type.clone().into());
            let observed =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![pipeline], None).unwrap()[0];
            if writes {
                builder
                    .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![kernel, observed], None)
                    .unwrap();
            }
            builder
                .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                    vec![observed],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let true_branch = branch(true);
        let false_branch = branch(false);

        let mut builder = ProgramBuilder::<DischargeValue, DischargeOperation>::new();
        let true_branch = builder.import_region(true_branch.entry_region_ref());
        let false_branch = builder.import_region(false_branch.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let pipeline_initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let kernel_initial = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let pipeline = builder
            .add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![pipeline_initial], None)
            .unwrap()[0];
        let kernel = builder
            .add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![kernel_initial], None)
            .unwrap()[0];
        let observed = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![true_branch, false_branch],
                vec![predicate, pipeline, kernel],
                None,
            )
            .unwrap()[0];
        let pipeline_final =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![pipeline], None).unwrap()[0];
        let kernel_final =
            builder.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![kernel], None).unwrap()[0];
        let source = builder
            .build::<Vec<DischargeValue>, Vec<DischargeValue>>(
                vec![observed, pipeline_final, kernel_final],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();

        let targets = source.reference_discharge_targets(0).unwrap();
        let discharged = source.clone().partially_discharge_references(0, &targets[..1]).unwrap();
        assert_eq!(discharged.output_count(), 3);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[], %2:f32[] .
                let %3:ref<f32[]> = reference_new %2
                    %4:f32[] = condition %0 %1 %3 [
                        true={
                            lambda %0:f32[], %1:ref<f32[]> .
                            let () = reference_write %1 %0
                            in (%0)
                        },
                        false={
                            lambda %0:f32[], %1:ref<f32[]> .
                            in (%0)
                        },
                    ]
                    %5:f32[] = reference_freeze %3
                in (%4, %1, %5)"},
        );

        for (predicate, kernel_final) in [(true, 10.0_f32), (false, 3.0)] {
            let inputs = vec![
                DischargeValue::Array(Array::scalar(predicate).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(3.0).unwrap()),
            ];
            let outputs = vec![
                DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(10.0).unwrap()),
                DischargeValue::Array(Array::scalar::<f32>(kernel_final).unwrap()),
            ];
            assert_eq!(source.clone().interpret(inputs.clone()), Ok(outputs.clone()));
            assert_eq!(discharged.program().interpret(inputs), Ok(outputs));
        }
    }

    #[test]
    fn test_program_partially_discharge_references_preserves_an_unselected_internal_target() {
        // An interior allocation is selectable in its own right, so a program can normalize its pipeline state while
        // the allocation a kernel body addresses is allocated, viewed, accessed, and consumed as a reference
        // throughout.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 4 }));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation =
            builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        builder
            .add_instruction(
                ListOperation::AddUpdate(Some(ListAlias { offset: 1, length: 2 })),
                Vec::new(),
                vec![allocation, update],
                None,
            )
            .unwrap();
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        // Selecting nothing preserves the allocation and its viewed access. The access keeps the path in its payload
        // and directly names the allocation returned by the replayed constructor.
        let discharged = source.clone().partially_discharge_references(0, &[]);
        let discharged = discharged.unwrap();
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<4>, %1:list<2> .
                let %2:ref<list<4>> = list.reference_new %0
                    () = list.add_update [transforms=[slice(offset=1, length=2)]] %2 %1
                    %3:list<4> = list.freeze %2
                in (%3)"},
        );

        // Selecting the allocation instead discharges it, which is the everything-selected case and therefore has to
        // agree with full discharge exactly.
        let targets = source.reference_discharge_targets(0).unwrap();
        assert_eq!(
            targets,
            vec![ReferenceDischargeTarget::Internal {
                instruction: InstructionId::new(source.entry_region_ref().id(), 0),
                output_index: 0,
            }],
        );
        let selected = source.clone().partially_discharge_references(0, targets.as_slice());
        let selected = ReferenceDischargeResult::try_from(selected.unwrap()).unwrap();
        let full = source.discharge_references(0).unwrap();
        assert_eq!(selected.program().to_string(), full.program().to_string());
    }

    #[test]
    fn test_program_partially_discharge_references_selects_an_internal_target_inside_a_region() {
        // The allocation lives inside the callee region, so whether it is discharged is decided while the callee is
        // rebuilt, from the replay location that the region driver reports for the allocating instruction.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let allocation = callee_builder
            .add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None)
            .unwrap()[0];
        let frozen =
            callee_builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        let value = builder.add_instruction(ListOperation::Call, vec![callee], vec![initial], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![value], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // Selecting nothing preserves the allocation inside the rebuilt callee.
        let preserved = source.clone().partially_discharge_references(0, &[]).unwrap();
        assert_eq!(preserved.external_reference_bindings(), &[]);
        assert_eq!(
            preserved.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        let %1:ref<list<2>> = list.reference_new %0
                            %2:list<2> = list.freeze %1
                        in (%2)
                    },
                ]
                in (%1)"},
        );

        // Selecting the enumerated interior target discharges the allocation completely.
        let targets = source.reference_discharge_targets(0).unwrap();
        assert_eq!(
            targets,
            vec![ReferenceDischargeTarget::Internal { instruction: InstructionId::new(callee, 0), output_index: 0 }],
        );
        let selected = source.partially_discharge_references(0, targets.as_slice()).unwrap();
        let selected = ReferenceDischargeResult::try_from(selected).unwrap();
        assert_eq!(selected.external_reference_bindings(), &[]);
        assert_eq!(
            selected.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        in (%0)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_program_partially_discharge_references_allows_consuming_a_preserved_external_allocation() {
        // A preserved reference has no external binding to describe: the program keeps the consuming operation, and
        // the caller passes its reference to that operation directly, so partial discharge preserves the source
        // program's consumption.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let external = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![external], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![frozen], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let preserved = source.partially_discharge_references(0, &[]).unwrap();
        assert_eq!(preserved.external_reference_bindings(), &[]);
        assert_eq!(
            preserved.program().to_string(),
            indoc! {"
                lambda %0:ref<list<2>> .
                let %1:list<2> = list.freeze %0
                in (%1)"},
        );
        // Returning the allocation afterwards is a use of it like any other, so the consumed allocation is reported at
        // the output that names it rather than published as a stale reference.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let external = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![external], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(
                vec![frozen, external],
                vec![Placeholder],
                vec![Placeholder; 2],
            )
            .unwrap();

        // An allocation rendering embeds the identity of the environment that minted it, which is process-global,
        // so the assertion pins everything around it.
        let error = source.partially_discharge_references(0, &[]).unwrap_err();
        let ProgramError::MalformedProgram(message) = &error else {
            panic!("expected a malformed-program rejection but got {error:?}");
        };
        assert!(message.starts_with("reference discharge accessed consumed reference allocation "), "{message}");
        assert!(message.ends_with(":0"), "{message}");
    }

    #[test]
    fn test_program_partially_discharge_references_threads_a_preserved_allocation_beside_discharged_state() {
        // A structured boundary carries both kinds of allocation at once: a discharged carry crosses as immutable
        // state and is widened with a published successor, while a preserved carry crosses as the reference it already
        // is, at its own declared input position, and widens nothing at all.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee_state = callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let callee_kernel = callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let observed = callee_builder
            .add_instruction(ListOperation::Read(None), Vec::new(), vec![callee_kernel], None)
            .unwrap()[0];
        callee_builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![callee_state, observed], None)
            .unwrap();
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let pipeline = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let kernel = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let callee = builder.import_program(callee);
        let observed =
            builder.add_instruction(ListOperation::Call, vec![callee], vec![pipeline, kernel], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let targets = source.reference_discharge_targets(0).unwrap();
        let discharged = source.partially_discharge_references(0, &targets[..1]).unwrap();

        // The selected allocation's entering state occupies its own input position and its successor is appended as
        // a published output; the preserved reference's input position still carries a reference, and the rebuilt
        // callee performs the read on it exactly as the source did.
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:ref<list<2>> .
                let %2:list<2>, %3:list<2> = list.call %0 %1 [
                    callee={
                        lambda %0:list<2>, %1:ref<list<2>> .
                        let %2:list<2> = list.read %1
                            %3:list<2> = list.select %0
                            %4:list<2> = list.add %3 %2
                            %5:list<2> = list.splice %0 %4
                        in (%2, %5)
                    },
                ]
                in (%2, %3)"},
        );
    }

    #[test]
    fn test_program_partially_discharge_references_replays_preserved_accesses_inside_their_source_provenance() {
        // The dispatch path replays a preserved-allocation access itself, before any rule runs, and that replay must
        // still happen inside the source instruction's recorded origin. Provenance renders only under `WithProvenance`,
        // so no semantic rendering can catch an unwrapped replay dropping it.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let origin = |name: &str| Some(Provenance::scope(ProvenanceScope::new(name), Provenance::unknown()));
        builder
            .add_instruction(ListOperation::Write(None), Vec::new(), vec![reference, update], origin("probe_write"))
            .unwrap();
        let observed = builder
            .add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], origin("probe_read"))
            .unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let preserved = source.partially_discharge_references(0, &[]).unwrap();
        let rendered = std::fmt::from_fn(|formatter| {
            preserved.program().render(formatter, 0, ProgramRenderingMode::WithProvenance)
        })
        .to_string();
        assert!(rendered.contains("; provenance=probe_write"), "write provenance lost:\n{rendered}");
        assert!(rendered.contains("; provenance=probe_read"), "read provenance lost:\n{rendered}");
    }

    #[test]
    fn test_program_partially_discharge_references_validates_targets_against_the_program() {
        // The targets are checked before anything is replayed, so a target this program does not expose is reported
        // against the program rather than surfacing later as an allocation that never appeared.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let external = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let observed = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![external], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![observed], vec![Placeholder], vec![Placeholder])
            .unwrap();

        assert_eq!(
            source
                .partially_discharge_references(
                    0,
                    &[ReferenceDischargeTarget::External(ReferenceSource::Input { index: 3 })],
                )
                .unwrap_err(),
            ProgramError::MalformedProgram(
                "reference discharge targets include external input 3 which is not selectable in this program"
                    .to_string(),
            ),
        );
    }

    #[test]
    fn test_program_partially_discharge_references_in_capture_lifted_program() {
        // Selecting nothing preserves the capture as a reference and explicitly threads it into the nested region.
        let closed = closed_list_program_with_nested_reference_capture();
        let lifted = closed.to_program_with_lifted_captures().unwrap();
        let discharged = lifted.partially_discharge_references_in_capture_lifted_program(1, &[], &[]).unwrap();

        assert_eq!(discharged.capture_count(), 1);
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:ref<list<2>> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:ref<list<2>> .
                        let %1:list<2> = list.read %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_closed_program_discharge_references() {
        let closed = closed_list_program_with_nested_reference_capture();
        let discharged = closed.discharge_references().unwrap();

        assert_eq!(discharged.capture_count(), 1);
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, None)],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        let %1:list<2> = list.select %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_closed_program_discharge_references_resolves_transitively_nested_reference_captures() {
        let reference_type = ReferenceType::new(ArrayType::scalar(DataType::F32));
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let mut leaf_builder = ProgramBuilder::<DischargeCapture, DischargeCaptureOperation>::new();
        let reference = leaf_builder.add_constant(DischargeCapture::new(0, reference_type.into()));
        let value = leaf_builder
            .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)
            .unwrap()[0];
        let leaf = leaf_builder
            .build::<Vec<DischargeCapture>, Vec<DischargeCapture>>(vec![value], Vec::new(), vec![Placeholder])
            .unwrap();

        let mut middle_builder = ProgramBuilder::<DischargeCapture, DischargeCaptureOperation>::new();
        let leaf = middle_builder.import_region(leaf.entry_region_ref());
        let predicate = middle_builder.add_constant(DischargeCapture::new(1, predicate_type.clone().into()));
        let value = middle_builder
            .add_instruction(ConditionOperation::<ArrayIrType>::new(), vec![leaf, leaf], vec![predicate], None)
            .unwrap()[0];
        let middle = middle_builder
            .build::<Vec<DischargeCapture>, Vec<DischargeCapture>>(vec![value], Vec::new(), vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<DischargeCapture, DischargeCaptureOperation>::new();
        let middle = builder.import_region(middle.entry_region_ref());
        let predicate = builder.add_constant(DischargeCapture::new(1, predicate_type.into()));
        let value = builder
            .add_instruction(ConditionOperation::<ArrayIrType>::new(), vec![middle, middle], vec![predicate], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<DischargeCapture>, Vec<DischargeCapture>>(vec![value], Vec::new(), vec![Placeholder])
            .unwrap();
        let reference = ArrayReference::new(Array::scalar(4.0f32).unwrap());
        let closed = ClosedProgram::new(
            program,
            vec![ArrayIrValue::Reference(reference), DischargeValue::Array(Array::scalar(true).unwrap())],
        )
        .unwrap();

        let discharged = closed.discharge_references().unwrap();
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(discharged.external_reference_bindings().len(), 1);
        assert_eq!(discharged.external_reference_bindings()[0].source(), ReferenceSource::Capture { index: 0 });
        assert!(!discharged.external_reference_bindings()[0].is_mutated());
    }

    #[test]
    fn test_discharge_reference_free_operation() {
        // Value inputs replay verbatim through the destination, which executes the operation eagerly here.
        let context = ListDischargeContext::new(ListDestination::new());
        let inputs = vec![
            ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2])),
            ReferenceDischargeValue::Value(ListIrValue::List(vec![10, 20])),
        ];
        assert_eq!(
            context.discharge_reference_free_operation(&ListOperation::Add, &EmptyRegionDriver, inputs.as_slice()),
            Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![11, 22]))]),
        );

        // A reference input is rejected, because an operation that receives a reference owns its own rule.
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the allocated allocation").unwrap().allocation_id();
        assert_eq!(
            context.discharge_reference_free_operation(
                &ListOperation::Add,
                &EmptyRegionDriver,
                &[allocated, inputs[1].clone()],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected a value input 0 of `list.add` but received {allocation} ref<list<2>>",
            ))),
        );
    }

    #[test]
    fn test_discharge_reference_free_operation_rejects_regions_that_touch_references() {
        // A region-carrying application whose closure touches a reference is rejected rather than replayed,
        // because how a reference boundary widens is knowledge that belongs to the operation.
        let context = ListDischargeContext::new(ListDestination::new());
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 1 })));
        let read = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![input], None).unwrap()[0];
        let stateful = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![read], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([stateful]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let inputs = [
            ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2])),
            ReferenceDischargeValue::Value(ListIrValue::List(vec![10, 20])),
        ];
        assert_eq!(
            context.discharge_reference_free_operation(&ListOperation::Add, &driver, &inputs),
            Err(ProgramError::UnsupportedOperation {
                message: "`list.add` carries reference state but has no reference discharge rule".to_string(),
            }),
        );
    }

    #[test]
    fn test_discharge_reference_free_operation_replays_reference_free_regions() {
        // An operation that declares a region slot replays its region into the destination as it stands, which is the
        // complete rewrite for a region-carrying operation whose closure holds no state to thread.
        let context = ListDischargeContext::new(ListDestination::new());
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee_input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let doubled = builder
            .add_instruction(ListOperation::Add, Vec::new(), vec![callee_input, callee_input], None)
            .unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let inputs = [
            ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2])),
            ReferenceDischargeValue::Value(ListIrValue::List(vec![10, 20])),
        ];
        assert_eq!(
            context.discharge_reference_free_operation(&ListOperation::Call, &driver, &inputs[..1]),
            Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![2, 4]))]),
        );

        // The operation's own contract still governs the replayed regions: `list.add` declares no region slots.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 1 }));
        let reference_free = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([reference_free]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        assert_eq!(
            context.discharge_reference_free_operation(&ListOperation::Add, &driver, &inputs),
            Err(ProgramError::MalformedProgram(
                "operation `list.add` declares no region slots but 1 regions were attached".to_string(),
            )),
        );
    }

    #[test]
    fn test_discharge_reference_free_operation_rebuilds_regions_with_deferred_discharge() {
        // A reference-free region whose closure defers part of its discharge is rebuilt rather than copied,
        // so that the deferring operation inside it records its discharge.
        let list_type = ListIrType::List(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee_input = builder.add_input(list_type.clone());
        let deferred = builder
            .add_instruction(ListOperation::Deferred { discharged: false }, Vec::new(), vec![callee_input], None)
            .unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![deferred], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let staging = TracingContext::<ListIrValue, ListOperation>::new();
        let builder = staging.builder().clone();
        let outputs = {
            let context = ReferenceDischargeContext::<_, ListReferenceDischarge>::new(staging.clone());
            let input = ReferenceDischargeValue::Value(staging.input(list_type));
            let outputs = context.discharge_reference_free_operation(&ListOperation::Call, &driver, &[input]).unwrap();
            vec![outputs[0].try_as_value("the call output").unwrap().atom_id().unwrap()]
        };
        drop(staging);
        let program = Rc::try_unwrap(builder)
            .unwrap()
            .into_inner()
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:list<2> .
                let %1:list<2> = list.call %0 [
                    callee={
                        lambda %0:list<2> .
                        let %1:list<2> = test.deferred [discharged=true] %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_discharge_local_reference_operation() {
        // The destination cannot interpret reference primitives: executing the rebuilt callee therefore also
        // verifies that its local allocation, update, and consumption were discharged into ordinary values.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let reference = builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![input], None).unwrap()[0];
        builder
            .add_instruction(ListOperation::AddUpdate(None), Vec::new(), vec![reference, input], None)
            .unwrap();
        let output = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![reference], None).unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        assert_eq!(
            context.discharge_local_reference_operation(
                &ListOperation::Call,
                &driver,
                &[ReferenceDischargeValue::Value(ListIrValue::List(vec![3, 4]))],
            ),
            Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![6, 8]))]),
        );
        assert_eq!(
            context.discharge_local_reference_operation(
                &ListOperation::Call,
                &driver,
                &[ReferenceDischargeValue::Value(ListIrValue::List(vec![7, 8]))],
            ),
            Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![14, 16]))]),
        );
    }

    #[test]
    fn test_discharge_local_reference_operation_rejects_reference_inputs() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        assert_eq!(
            context.discharge_local_reference_operation(&ListOperation::Call, &driver, &[reference.clone().into()]),
            Err(ProgramError::UnsupportedOperation {
                message: "`list.call` does not thread external references through discharge, but input 0 is a \
                          reference; pass reference-free inputs or discharge external references first"
                    .to_string(),
            }),
        );
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 2])));
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(false));
    }

    #[test]
    fn test_discharge_local_reference_operation_rejects_reference_region_inputs() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let output = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        assert_eq!(
            context.discharge_local_reference_operation(
                &ListOperation::Call,
                &driver,
                &[ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]))],
            ),
            Err(ProgramError::UnsupportedOperation {
                message: "`list.call` does not thread external references through discharge, but input 0 of region 0 \
                          is a reference; pass reference-free inputs or discharge external references first"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_discharge_local_reference_operation_rejects_captured_references() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let output = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![captured], None).unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], Vec::new(), vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let reference = context
            .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
            .unwrap();
        let allocation = reference.allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));
        assert_eq!(
            context.discharge_local_reference_operation(&ListOperation::Call, &driver, &[]),
            Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "`list.call` does not thread external references through discharge, but its region 0 reaches \
                     {allocation}; discharge external references first",
                ),
            }),
        );
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 2])));
        assert_eq!(context.is_mutated(allocation), Ok(false));
    }

    #[test]
    fn test_reference_discharge_context_validate_skipped_region() {
        // The first callee reads a captured reference and the second one only doubles its value input.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let output = builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![captured], None).unwrap()[0];
        let capturing = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], Vec::new(), vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let doubled = builder.add_instruction(ListOperation::Add, Vec::new(), vec![input, input], None).unwrap()[0];
        let isolated = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let context_skipping = |region: RegionId| {
            let context = ListDischargeContext::new_with_targets(
                ListDestination::new(),
                ReferenceDischargeTargets { targets: None, skipped_regions: Some(Rc::new(BTreeSet::from([region]))) },
            );
            let reference = context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap();
            let captures = ReferenceDischargeCaptureScope::new(vec![None, None, Some(reference.allocation_id())]);
            (context.with_captures(captures), reference)
        };

        // Every rule helper rejects a skipped region that names a captured reference, because the verbatim copy would
        // keep naming a capture that discharge rewrites as state.
        let regions = AttachedRegions::from([capturing]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let (context, reference) = context_skipping(driver.region(0).unwrap().id());
        let error = Err(ProgramError::UnsupportedOperation {
            message: "cannot skip region 0 of `list.call` with reference inputs, outputs, or captured references"
                .to_string(),
        });
        assert_eq!(context.discharge_reference_free_operation(&ListOperation::Call, &driver, &[]), error);
        assert_eq!(context.discharge_local_reference_operation(&ListOperation::Call, &driver, &[]), error);
        assert_eq!(
            context.discharge_positional_region_operation(&ListOperation::Call, &driver, &[], 0, |_, _| Ok(
                ListOperation::Call
            )),
            error,
        );
        assert_eq!(context.read(&reference), Ok(ListIrValue::List(vec![1, 2])));

        // Every rule helper copies a skipped region that is isolated from the references of its caller, even though the
        // capture scope of the application holds a reference.
        let regions = AttachedRegions::from([isolated]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let (context, reference) = context_skipping(driver.region(0).unwrap().id());
        let inputs = [ReferenceDischargeValue::Value(ListIrValue::List(vec![3, 4]))];
        let outputs = Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![6, 8]))]);
        assert_eq!(context.discharge_reference_free_operation(&ListOperation::Call, &driver, &inputs), outputs);
        assert_eq!(context.discharge_local_reference_operation(&ListOperation::Call, &driver, &inputs), outputs);
        assert_eq!(
            context.discharge_positional_region_operation(&ListOperation::Call, &driver, &inputs, 0, |_, _| Ok(
                ListOperation::Call
            )),
            outputs,
        );
        assert_eq!(context.is_mutated(reference.allocation_id()), Ok(false));

        // A nested region that binds a fresh capture scope resolves its constants in that scope, so a constant in it
        // that names the position of the captured reference of the application does not name that reference.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let doubled = builder.add_instruction(ListOperation::Add, Vec::new(), vec![input, input], None).unwrap()[0];
        let scoped = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let scoped = builder.import_region(scoped.entry_region_ref());
        let operation =
            ListOperation::ScopedCall { capture_count: Some(0), allowed: None, identity: false, dormant: false };
        let output = builder.add_instruction(operation, vec![scoped], vec![input], None).unwrap()[0];
        let nesting = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([nesting]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let (context, _) = context_skipping(driver.region(0).unwrap().id());
        assert_eq!(context.discharge_reference_free_operation(&ListOperation::Call, &driver, &inputs), outputs);
    }

    #[test]
    fn test_discharge_local_reference_operation_validates_region_count() {
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let input = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);
        let context = ListDischargeContext::new(ListDestination::new());
        let input = ReferenceDischargeValue::Value(ListIrValue::List(vec![1, 2]));
        assert_eq!(
            context.discharge_local_reference_operation(&ListOperation::Add, &driver, &[input.clone(), input]),
            Err(ProgramError::MalformedProgram(
                "operation `list.add` declares no region slots but 1 regions were attached".to_string(),
            )),
        );
    }

    #[test]
    fn test_discharge_positional_region_operation() {
        // The callee writes the forwarded reference and returns a snapshot of it. The forwarded allocation is
        // discharged, so the rewritten call publishes its final state through an appended output, which the rule merges
        // back into the caller's allocation while reporting only the declared snapshot output.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        builder
            .add_instruction(ListOperation::Write(None), Vec::new(), vec![reference, update], None)
            .unwrap();
        let snapshot =
            builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![reference], None).unwrap()[0];
        let callee = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let regions = AttachedRegions::from([callee]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let forwarded = allocated.try_as_reference("the forwarded allocation").unwrap();
        let allocation = forwarded.allocation_id();
        let inputs = [allocated.clone(), ReferenceDischargeValue::Value(ListIrValue::List(vec![7, 8]))];
        assert_eq!(
            context.discharge_positional_region_operation(&ListOperation::Call, &driver, &inputs, 0, |_, _| {
                Ok(ListOperation::Call)
            }),
            Ok(vec![ReferenceDischargeValue::Value(ListIrValue::List(vec![7, 8]))]),
        );
        assert_eq!(context.read(forwarded), Ok(ListIrValue::List(vec![7, 8])));
        assert_eq!(context.is_mutated(allocation), Ok(true));

        // Fewer inputs than the leading count, or a reference among the leading inputs, are malformed.
        assert_eq!(
            context.discharge_positional_region_operation(&ListOperation::Call, &driver, &inputs, 3, |_, _| {
                Ok(ListOperation::Call)
            }),
            Err(ProgramError::MalformedProgram(
                "operation `list.call` forwards its inputs after 3 leading inputs but the application has 2 inputs"
                    .to_string(),
            )),
        );
        assert_eq!(
            context.discharge_positional_region_operation(&ListOperation::Call, &driver, &inputs, 1, |_, _| {
                Ok(ListOperation::Call)
            }),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected a value leading input 0 of `list.call` but received {allocation} \
                 ref<list<2>>",
            ))),
        );

        // Forwarding inputs to no region at all is malformed.
        assert_eq!(
            context.discharge_positional_region_operation(
                &ListOperation::Call,
                &EmptyRegionDriver,
                &inputs,
                0,
                |_, _| Ok(ListOperation::Call)
            ),
            Err(ProgramError::MalformedProgram(
                "operation `list.call` forwards its inputs but attaches no regions".to_string()
            )),
        );
    }

    #[test]
    fn test_discharge_positional_region_operation_recovers_a_returned_capture_scoped_allocation() {
        // This allocation reaches the region through its inherited capture scope, not through any forwarded input.
        // The declared result must therefore be recovered from the context rather than from the empty input list.
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(ReferenceType::new(ListType { length: 2 })));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![captured], Vec::new(), vec![Placeholder])
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let allocated = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ListType { length: 2 }), ListIrValue::List(vec![1, 2]))
                .unwrap(),
        );
        let allocation = allocated.try_as_reference("the capture-scoped allocation").unwrap().allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);

        // The captured allocation enters through one input appended after the declared ones.
        let widened_operation_fn = |appended_input_count, _: &[_]| {
            assert_eq!(appended_input_count, 1);
            Ok(ListOperation::Call)
        };
        let results = context
            .discharge_positional_region_operation(&ListOperation::Call, &driver, &[], 0, widened_operation_fn)
            .unwrap();
        assert_eq!(results.len(), 1);
        let returned = results[0].try_as_reference("the returned capture-scoped allocation").unwrap();
        assert_eq!(returned.allocation_id(), allocation);
        assert_eq!(context.read(returned), Ok(ListIrValue::List(vec![1, 2])));
        assert_eq!(context.is_mutated(allocation), Ok(false));
    }

    #[test]
    fn test_discharge_positional_region_operation_recovers_a_returned_preserved_capture_scoped_allocation() {
        // Same as above, but the capture-scoped allocation is preserved, so the returned handle denotes the destination
        // reference itself and there is no state to merge.
        let reference_type = ReferenceType::new(ListType { length: 2 });
        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let captured = builder.add_constant(ListIrValue::Reference(reference_type.clone()));
        let program = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![captured], Vec::new(), vec![Placeholder])
            .unwrap();

        let context = ListDischargeContext::new(ListDestination::new());
        let destination_reference = ListIrValue::Reference(reference_type.clone());
        let preserved = ReferenceDischargeValue::from(
            context.bind_preserved(reference_type, destination_reference.clone()).unwrap(),
        );
        let allocation = preserved.try_as_reference("the preserved capture-scoped allocation").unwrap().allocation_id();
        let context = context.with_captures(ReferenceDischargeCaptureScope::new(vec![None, None, Some(allocation)]));
        let regions = AttachedRegions::from([program]);
        let driver = RecursiveReferenceDischargeDriver::new(&regions, None);

        let results = context
            .discharge_positional_region_operation(&ListOperation::Call, &driver, &[], 0, |_, _| {
                Ok(ListOperation::Call)
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        let returned = results[0].try_as_reference("the returned preserved capture-scoped allocation").unwrap();
        assert_eq!(returned.allocation_id(), allocation);
        assert_eq!(returned.preserved(), Some(&destination_reference));
        assert_eq!(context.boundary_value(&results[0]), Ok(destination_reference));
    }

    #[test]
    fn test_discharge_positional_region_operation_preserves_aliasing_between_repeated_declared_allocations() {
        // Both declared callee inputs denote one caller allocation. A write through the first must therefore be
        // visible to a read through the second even though the rebuilt boundary retains both declared positions.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let written = callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let observed = callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let replacement = callee_builder.add_constant(ListIrValue::List(vec![7, 8]));
        callee_builder
            .add_instruction(ListOperation::Write(None), Vec::new(), vec![written, replacement], None)
            .unwrap();
        let snapshot =
            callee_builder.add_instruction(ListOperation::Read(None), Vec::new(), vec![observed], None).unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let reference = builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let callee = builder.import_program(callee);
        let snapshot = builder
            .add_instruction(ListOperation::Call, vec![callee], vec![reference, reference], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![snapshot], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // Full discharge turns the shared allocation into state. The public snapshot and hidden final-state output
        // both observe the write, proving that the duplicate boundary position did not mint an independent region
        // allocation.
        let discharged = source.clone().discharge_references(0).unwrap();
        assert_eq!(
            discharged.program().interpret(vec![ListIrValue::List(vec![1, 2])]),
            Ok(vec![ListIrValue::List(vec![7, 8]), ListIrValue::List(vec![7, 8])]),
        );

        // Partial discharge preserves the same alias as a reference. Both declared positions remain present in the
        // callee boundary, but its second input is unused and both accesses replay through the first canonical value.
        let preserved = source.partially_discharge_references(0, &[]).unwrap();
        assert_eq!(
            preserved.program().to_string(),
            indoc! {"
                lambda %0:ref<list<2>> .
                let %1:list<2> = list.call %0 %0 [
                    callee={
                        lambda %0:ref<list<2>>, %1:ref<list<2>> .
                        let %2:list<2> = const [7, 8]
                            () = list.write %0 %2
                            %3:list<2> = list.read %0
                        in (%3)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_discharge_positional_region_operation_threads_state_through_a_callee() {
        // The whole structured rewrite is universe-generic, so the prototype universe exercises it end to end. A callee
        // mutates the allocation it receives and returns only the previous snapshot, and discharge widens the call
        // with the final state the caller needs afterwards.
        let mut callee_builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let callee_reference =
            callee_builder.add_input(ListIrType::Reference(ReferenceType::new(ListType { length: 2 })));
        let update = callee_builder.add_input(ListIrType::List(ListType { length: 2 }));
        let previous = callee_builder
            .add_instruction(ListOperation::Swap(None), Vec::new(), vec![callee_reference, update], None)
            .unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(vec![previous], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListIrValue, ListOperation>::new();
        let initial = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let update = builder.add_input(ListIrType::List(ListType { length: 2 }));
        let callee = builder.import_program(callee);
        let allocation =
            builder.add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![initial], None).unwrap()[0];
        let previous =
            builder.add_instruction(ListOperation::Call, vec![callee], vec![allocation, update], None).unwrap()[0];
        let frozen = builder.add_instruction(ListOperation::Freeze, Vec::new(), vec![allocation], None).unwrap()[0];
        let source = builder
            .build::<Vec<ListIrValue>, Vec<ListIrValue>>(
                vec![previous, frozen],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(discharged.output_count(), 2);
        assert_eq!(discharged.external_reference_bindings(), &[]);
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:list<2>, %1:list<2> .
                let %2:list<2>, %3:list<2> = list.call %0 %1 [
                    callee={
                        lambda %0:list<2>, %1:list<2> .
                        let %2:list<2> = list.select %0
                            %3:list<2> = list.splice %0 %1
                        in (%2, %3)
                    },
                ]
                in (%2, %3)"},
        );
        assert_eq!(
            discharged.program().interpret(vec![ListIrValue::List(vec![1, 2]), ListIrValue::List(vec![7, 8])]),
            Ok(vec![ListIrValue::List(vec![1, 2]), ListIrValue::List(vec![7, 8])]),
        );
    }

    #[test]
    fn test_partially_discharge_references_with_skipped_regions_validates_targets_and_regions() {
        let list_type = ListIrType::List(ListType { length: 2 });
        let mut callee_builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let callee_input = callee_builder.add_input(list_type.clone());
        let callee_reference = callee_builder
            .add_instruction(ListOperation::ReferenceNew, Vec::new(), vec![callee_input], None)
            .unwrap()[0];
        let callee_read = callee_builder
            .add_instruction(ListOperation::Read(None), Vec::new(), vec![callee_reference], None)
            .unwrap()[0];
        let callee = callee_builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![callee_read], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<ListCapture, ListOperation>::new();
        let input = builder.add_input(list_type);
        let callee_region = builder.import_region(callee.entry_region_ref());
        let output = builder.add_instruction(ListOperation::Call, vec![callee_region], vec![input], None).unwrap()[0];
        let numeric_program = builder
            .build::<Vec<ListCapture>, Vec<ListCapture>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // A target naming a non-reference input (such as one validated against a different program) is rejected.
        let wrong_target = [ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 })];
        assert!(matches!(
            numeric_program
                .clone()
                .partially_discharge_references_in_capture_lifted_program(
                    0,
                    &wrong_target,
                    &[],
                ),
            Err(ProgramError::MalformedProgram(message)) if message.contains("not selectable in this program"),
        ));

        // Skipping the entry region or an out-of-range region is rejected.
        let entry = numeric_program.entry_region_ref().id();
        assert!(matches!(
            numeric_program
                .clone()
                .partially_discharge_references_in_capture_lifted_program(0, &[], &[entry]),
            Err(ProgramError::MalformedProgram(message)) if message.contains("not a nested region of this program"),
        ));
        let out_of_range = RegionId::new(numeric_program.regions().len());
        assert!(matches!(
            numeric_program
                .clone()
                .partially_discharge_references_in_capture_lifted_program(
                    0,
                    &[],
                    &[out_of_range],
                ),
            Err(ProgramError::MalformedProgram(message)) if message.contains("not a nested region of this program"),
        ));

        // Selecting an internal target inside a skipped region is rejected.
        let internal_targets = numeric_program.reference_discharge_targets(0).unwrap();
        assert_eq!(internal_targets.len(), 1);
        assert!(matches!(
            numeric_program.partially_discharge_references_in_capture_lifted_program(
                0,
                &internal_targets,
                &[callee_region],
            ),
            Err(ProgramError::MalformedProgram(message)) if message.contains("lies inside skipped region"),
        ));

        // A selected reference passed into a call must cross its boundary as state. Keeping that callee verbatim
        // would give it a value where its body expects a reference.
        let program = summary_region_with_local_reference(ListOperation::Call, ListOperation::Read(None), false);
        let targets = program.reference_discharge_targets(0).unwrap();
        let callee = program.instructions()[1].regions()[0];
        assert!(matches!(
            program.partially_discharge_references_in_capture_lifted_program(0, &targets, &[callee]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "cannot skip region 0 of `list.call` with reference inputs, outputs, or captured references",
        ));
    }

    #[test]
    fn test_partially_discharge_references_with_skipped_regions_checks_paths_to_nested_targets() {
        type Capture = CaptureReference<ArrayIrType>;
        type Op = ArrayIrOperation<Array>;
        let scalar = ArrayIrType::from(ArrayType::scalar(DataType::F32));

        let mut builder = ProgramBuilder::<Capture, Op>::new();
        let input = builder.add_input(scalar.clone());
        let reference = builder.add_instruction(ReferenceNewOperation::new(), vec![], vec![input], None).unwrap()[0];
        let output = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let callee = builder
            .build::<Vec<Capture>, Vec<Capture>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<Capture, Op>::new();
        let input = builder.add_input(scalar.clone());
        let callee_id = builder.import_region(callee.entry_region_ref());
        let output = builder.add_instruction(CallOperation::new(0), vec![callee_id], vec![input], None).unwrap()[0];
        let fallback = builder
            .build::<Vec<Capture>, Vec<Capture>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let definition = CustomRuleRegistration::new(CustomRuleDefinition::<ArrayIrValue<Array>, Op>::new("fallback"));
        let composite = Op::from(CompositeOperation::new(definition.reference()));
        for (skipped_operation, has_live_call) in
            [(composite.clone(), false), (composite, true), (Op::from(CallOperation::new(0)), true)]
        {
            let mut builder = ProgramBuilder::<Capture, Op>::new();
            let input = builder.add_input(scalar.clone());
            let regions = [fallback.entry_region_ref(), fallback.region_ref(callee_id).unwrap()];
            let imported = builder.import_regions(&regions).unwrap();
            let output = builder.add_instruction(skipped_operation, vec![imported[0]], vec![input], None).unwrap()[0];
            let mut outputs = vec![output];
            if has_live_call {
                outputs.extend(
                    builder.add_instruction(CallOperation::new(0), vec![imported[1]], vec![input], None).unwrap(),
                );
            }
            let output_count = outputs.len();
            let program = builder
                .build::<Vec<Capture>, Vec<Capture>>(outputs, vec![Placeholder], vec![Placeholder; output_count])
                .unwrap();
            let targets = program.reference_discharge_targets(0).unwrap();
            assert_eq!(
                targets,
                vec![ReferenceDischargeTarget::Internal {
                    instruction: InstructionId::new(imported[1], 0),
                    output_index: 0,
                }],
            );
            let result = program.partially_discharge_references_in_capture_lifted_program(0, &targets, &imported[..1]);
            if has_live_call {
                let result = result.unwrap();
                let program = result.program();
                let [skipped, call] = program.instructions() else { panic!("expected both calls") };
                assert!(program.region_ref(skipped.regions()[0]).unwrap().contains_references_in_closure());
                assert!(!program.region_ref(call.regions()[0]).unwrap().contains_references_in_closure());
            } else {
                assert!(matches!(
                    result,
                    Err(ProgramError::MalformedProgram(message))
                        if message == format!("reference discharge target {} is only reachable through skipped regions", targets[0]),
                ));
            }
        }
    }
}
