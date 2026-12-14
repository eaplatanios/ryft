use std::any::TypeId;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Display};
use std::rc::Rc;

use crate::contexts::{Context, Domain, ValueResolution};
use crate::interpretation::ReplayTypeIdentities;
use crate::macros::check_count;
use crate::operations::GuardOperation;
use crate::parameters::{Parameter, Placeholder};
use crate::partial::evaluations::PartialEvaluation;
use crate::partial::operations::{
    PartialEvaluationDriver, PartiallyEvaluatableOperation, RecursivePartialEvaluationDriver,
};
use crate::partial::partitions::{EffectOrdering, PartitionedProgram};
use crate::partial::residuals::{
    ResidualPlacement, ResidualPolicyReference, ResidualRecomputation, ResidualRounding, RoundedResidualPlacement,
};
use crate::partial::values::{
    PartialEvaluationInput, PartialEvaluationOutput, PartialEvaluationValue, PartialValue, PartialValueMaterialization,
    ResidualInputSource,
};
use crate::programs::operations::OperationFoldReplacement;
use crate::programs::{
    AtomId, AttachedRegions, EffectClasses, FlatProgram, InstructionId, Operation, OperationPayloadProjection,
    OperationProvider, Program, ProgramBuilder, ProgramError, ProjectedValue, Provenance, ProvenanceScope,
    ProvenanceState, ReferenceAnalysis, ReferenceIdentity, RegionDriver, RegionRef, RegionReplayMappings, RegionRole,
    ReplayRegionDriver, Type, TypeError, TypeIdentityPosition, TypeRefinements, Typed, Value, ValueDomainDispatch,
    ValueProjection,
};
use crate::tracing::TracingContext;

/// Placement of _known_ reference operations when the known-side [`Context`] of a [`PartialEvaluationContext`] is
/// eager. Under a [`StagingContext`](crate::StagingContext) known side the two placements coincide, because folding
/// stages an operation into the outer program instead of executing it, and both follow the ordering rules on
/// [`PartialEvaluationContext`]: once an ordered effect is deferred, later ordered effects remain residual too.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ReferencePlacement {
    /// Known reference operations fold like every other ordered effect. Under an eager known side they execute at
    /// partial evaluation time unless an earlier ordered effect has been deferred. This is the placement of
    /// linearization, whose known side _is_ the evaluation of the primal program at the linearization point, so the
    /// primal accesses must run (and mutate the primal references) exactly as forward mode would, while the tangent
    /// accesses, which consume unknown tangent references, stage into the linear program.
    Execute,

    /// Under an eager known side, every reference operation (i.e., an operation with a reference-typed input or output,
    /// or a region-carrying operation whose closure touches references) stages into the residual program, and the live
    /// handles it touches are passed as known reference inputs (i.e., [`PartialEvaluation::known_reference_inputs`]),
    /// so partial evaluation never reads, mutates, or allocates live state and every access runs once per residual
    /// program run, observing the state of that run. This is the placement of specialization (i.e.,
    /// [`Program::partially_evaluate`] and the other program-replay entry points): the residual program is a reusable
    /// program that runs at some later time, possibly repeatedly and after the state has changed. An eager known side
    /// also has no way to prove that an allocation's complete lifecycle stays internal to the folded prefix, which is
    /// why allocations stage too. Under a staging known side this placement is inert, exactly like
    /// [`Execute`](Self::Execute): a known reference operation folds into the outer program and runs once per execution
    /// of that program, ahead of the residual program, unless an earlier ordered operation has residualized. The
    /// per-run guarantee therefore holds for the residual program relative to the outer program that consumes it,
    /// and not for the folded known accesses on their own.
    Stage,
}

/// Active [`Context`] that folds known work through a parent context `C` and records unknown-dependent work in a
/// residual [`ProgramBuilder`]. It drives [`Program::partially_evaluate`], [`Program::partially_evaluate_in_context`],
/// and transform interpreters that bind operations directly over [`PartialTracer`]s.
///
/// Each [`Context::bind`] dispatches the operation's [`PartiallyEvaluatableOperation::partially_evaluate`]
/// implementation. The default [`fold_or_residualize`](Self::fold_or_residualize) policy first applies supported
/// [`Operation::fold`] substitutions, then binds eligible all-known operations through the parent context or emits
/// residual work. Specialized rules can instead inline nested programs or preserve more known work.
///
/// # Evaluation Pipeline
///
/// ```text
///   ┌────────────────────────────────────────────────────┐
///   │ Inputs Classified as Known Values or Unknown Types │
///   └───┬────────────────────────────────────────────────┘
///       ▼
///   ┌────────────────────────────────────────────────────┐
///   │ `PartialEvaluationContext`                         │
///   └───┬────────────────────────────────────────────────┘
///       ▼
///   ┌────────────────────────────────────────────────────┐          mixed or unknown
///   │ Operation Partial-Evaluation Rules                 ├─────────────────────────────────────┐
///   └───┬────────────────────────────────────────────────┘                                     │
///       │ all inputs known                                                                     │
///       ▼                                                                                      │
///   ┌────────────────────────────┐                   ┌───────────────────────────────────────┐ │
///   │ Known-Side Parent Context  │                   │ Unknown Inputs and Residual Variables │ │
///   └───┬────────────────────────┘                   └──────────────────┬────────────────────┘ │
///       │ execute eagerly or append to an outer program                 │                      │
///       ▼                                                               ▼                      │
///   ┌────────────────────────────┐                                ┌──────────────────────────┐ │
/// ┌─┤ Known Result Values        │                                │ Residualize Operation    │◀┘
/// │ └───┬────────────────────────┘                                └───────────────────────┬──┘
/// │     │ needed by residual work                                                         │
/// │     ▼                                                                                 │
/// │ ┌────────────────────────────┐                                                        │
/// │ │ Materialization Policy     ├───────┐                                                │
/// │ └───┬────────────────────────┘       │                                                │
/// │     │                                │ literal or designated constant                 │
/// │     │ known variable                 │                                                │
/// │     ▼                                ▼                                                ▼
/// │ ┌────────────────────────────┐  ┌──────────────────────────┐  ┌──────────────────────────┐
/// │ │ Residual Input Feeder      │  │ Inline Residual Constant ├─▶│ Residual Program Builder │
/// │ └────────────────┬───────────┘  └──────────────────────────┘  └───────────────┬──────────┘
/// │                  │                                                  ▲         │
/// │                  └──────────────────────────────────────────────────┘         │
/// │ ┌────────────────────────────────────────────────────┐                        │
/// └▶│ Finalize Boundary Mappings                         │◀───────────────────────┘
///   └───┬────────────────────────────────────────────────┘
///       ▼
///   ┌────────────────────────────────────────────────────┐
///   │ Residual Program with Input and Output Wiring      │
///   └────────────────────────────────────────────────────┘
/// ```
///
/// # Preserving Effect Order
///
/// The split executes all known work before residual work. Once any ordered operation residualizes, every later
/// ordered operation residualizes too, irrespective of its input knowledge, reference root, or effect class. This
/// preserves the order in which reference accesses can fail or synchronize relative to later mutations, assertions,
/// and I/O. Pure operations keep folding whenever their inputs permit.
///
///   | Work                                    | Default Placement                                     |
///   | --------------------------------------- | ----------------------------------------------------- |
///   | Pure operation with known inputs        | Parent context                                        |
///   | Operation with an unknown input         | Residual program                                      |
///   | Ordered effect with none yet deferred   | Parent context when its inputs are known              |
///   | Ordered effect after one is deferred    | Residual program, including effects on distinct roots |
///   | Any effect in a deferred sibling        | Residual program, even with known inputs              |
///   | Eager reference work with `Stage`       | Residual program, including allocation and accesses   |
///
/// [`deferred_sibling`](Self::deferred_sibling) retains every effect in residual execution, including allocations with
/// known initializers. Pure known computations still fold through the parent. Separately invoked programs require an
/// explicit source-level partition that validates their dependencies and allocation lifetimes; changing a context does
/// not implicitly establish independence between reference roots.
///
/// Control flow rules preserve the same contract. A known `condition` inlines only its selected branch under the
/// enclosing context's ordering constraints, and an unknown ordered `condition` residualizes whole. Ordinary `scan`
/// partitioning keeps a body whole when ordered effects would run on both sides. One-sided effects retain their
/// iteration order. Ordered `while` operations stay whole. Dormant derivative regions contribute neither effects nor
/// reference accesses until a transform invokes them. Speculative probes never execute effects through the live parent
/// or change its recorded ordering constraints; structural discovery uses fresh staging builders.
///
/// Mutable state is shared behind `Rc<RefCell<...>>` handles. Cloning this context therefore keeps every clone writing
/// to the same residual program, input descriptors, staged-feeder table, and ordering state, and lets rules re-enter
/// the context (e.g., to inline a selected condition branch through [`inline_program`](Self::inline_program)).
pub struct PartialEvaluationContext<C: Context> {
    /// Shared configuration and residual state. Configuration updates detach this handle while preserving the
    /// identities of the shared parent, builder, and residual bookkeeping.
    state: Rc<PartialEvaluationContextState<C>>,
}

impl<C: Context> PartialEvaluationContext<C> {
    /// Creates a fresh [`PartialEvaluationContext`] that folds known work through `parent` and accumulates residual
    /// work in a new residual [`ProgramBuilder`], with the [`Execute`](ReferencePlacement::Execute) placement of known
    /// reference operations. Refer to [`Self::with_reference_placement`] for the specialization placement.
    #[inline]
    pub fn new(parent: C) -> Self {
        Self::from_shared_parent(Rc::new(parent))
    }

    /// Creates fresh residual state around a shared parent, retaining its identity for known-value imports.
    fn from_shared_parent(parent: Rc<C>) -> Self {
        let provenance = Rc::new(ProvenanceState::seeded(parent.provenance()));
        Self {
            state: Rc::new(PartialEvaluationContextState {
                parent,
                builder: Rc::new(RefCell::new(ProgramBuilder::new())),
                inputs: Rc::new(RefCell::new(Vec::new())),
                staged_feeders: Rc::new(RefCell::new(HashMap::new())),
                imported_known_values: Rc::new(RefCell::new(HashMap::new())),
                constant_reference_identities: Rc::new(RefCell::new(HashMap::new())),
                provenance,
                reference_placement: ReferencePlacement::Execute,
                allow_effect_folding: true,
                allow_copy_folding: true,
                defer_ordered_effects: Rc::new(Cell::new(false)),
                residual_placement: None,
                error: Rc::new(RefCell::new(None)),
            }),
        }
    }

    /// Returns this context with the provided [`ReferencePlacement`] for known reference operations under an eager
    /// parent. For example, use [`Stage`](ReferencePlacement::Stage) for specialization so reference operations run
    /// when the residual program is called rather than while it is constructed. Under a staging parent, both placements
    /// record known work in the parent program, subject to effect-ordering constraints.
    ///
    /// Note that this function changes the configuration of the returned context without creating a new residual
    /// program or changing previously emitted work. Existing clones retain their own placement setting.
    #[inline]
    pub fn with_reference_placement(mut self, reference_placement: ReferencePlacement) -> Self {
        Rc::make_mut(&mut self.state).reference_placement = reference_placement;
        self
    }

    /// Returns this context with the provided permission to fold effectful operations with known inputs into the parent
    /// context. When `false`, effectful operations remain in the residual program while pure known work can still fold.
    /// When `true`, reference placement and effect-ordering constraints can still prevent folding.
    ///
    /// This function changes only the returned context's configuration, without creating a new residual program or
    /// changing previously emitted work. Existing clones retain their own effect-folding setting.
    #[inline]
    pub fn with_allow_effect_folding(mut self, allow_effect_folding: bool) -> Self {
        Rc::make_mut(&mut self.state).allow_effect_folding = allow_effect_folding;
        self
    }

    /// Returns this context with the provided permission to fold operations whose results must have storage of their
    /// own for every execution (e.g., a placement that forces a copy) when their inputs are known. When `false`, such
    /// operations remain in the residual program, so that every execution of that program produces fresh storage. This
    /// is what specialization (refer to [`Program::partially_evaluate`]) needs, because the residual program that it
    /// produces is executed many times. When `true`, which is the default, such an operation folds like any other,
    /// which is what a single evaluation (e.g., linearization) needs. Nested partial evaluations and partitions of
    /// regions inherit this setting.
    ///
    /// The setting reaches every route by which known work folds. [`Self::fold_or_residualize`] enforces it for every
    /// operation, so that rules need not check it themselves. It keeps an application whose inputs are all known
    /// residual when its operation, or an operation in one of its executable computation regions (including the
    /// computation regions nested within them), requires fresh storage (refer to [`Operation::requires_fresh_storage`]).
    /// This includes the members of heterogeneous operation families and region-carrying operations (e.g., `scan`,
    /// `rematerialize`, or a composite call) whose regions it would otherwise evaluate whole. Dormant rule regions
    /// (e.g., the transpose region of a `linear_call`) do not run when the application runs, so they do not keep it
    /// residual. Splits on residual demand (refer to [`Self::partition_residual_demand`]) partition their regions with
    /// this setting as well, so they only reach regions that fold whole under it, which can therefore not contain such
    /// work. Rules that retain partitions across partial evaluations must include this setting in their cache keys.
    ///
    /// This function changes only the returned context's configuration, without creating a new residual program or
    /// changing previously emitted work. Existing clones retain their own copy-folding setting.
    #[inline]
    pub fn with_allow_copy_folding(mut self, allow_copy_folding: bool) -> Self {
        Rc::make_mut(&mut self.state).allow_copy_folding = allow_copy_folding;
        self
    }

    /// Returns this context configured to place the residuals of its nested partitions according to `policy`.
    /// The split rules of region-carrying operations (e.g., `scan` and `condition`) partition their bodies through
    /// [`PartialEvaluationDriver::partition_program`], which then places the residuals of each such partition
    /// according to `policy` and carries `policy` into the partitions nested within it. Refer to
    /// [`PartitionedProgram::with_residual_policy`] for how a policy places known values. This has implications for
    /// various region-carrying operation types. For example, it means that decisions apply per iteration of a `scan`
    /// operation and per branch of a `condition` operation, and that a `scan` operation recomputes the changing known
    /// carries that its residual work reads from their initial values instead of saving them on every iteration (refer
    /// to [`PartitionedProgram::with_residual_policy`]). When the residuals of an enclosing partition are placed, the
    /// policy first classifies each demanded output. Replaying a region-carrying operation also requires recomputation
    /// of every live value needed for that output, so that decisions of a split rule that already placed the body's
    /// residuals are never undone. Unused sibling outputs and dormant derivative regions do not contribute residual
    /// demand. An all-known operation whose selected region work is entirely recomputed can therefore be replayed even
    /// when unrelated primal outputs would be saved or rejected. An all-known operation whose replay would recompute
    /// values that the policy saves is instead split on residual demand when its rule supports that (refer to
    /// [`PartiallyEvaluatableOperation::split_on_residual_demand`]), so that a `condition` or a `scan` saves those
    /// values rather than its outputs. A `while` loop is an exception that saves nothing, because its residual loop
    /// re-runs every iteration, and so its split rule partitions its regions without the policy.
    ///
    /// This function changes only the returned context's configuration, without creating a new residual program
    /// or changing previously emitted work. Existing clones retain their own residual policy. The resulting partitions
    /// keep the values that they save unrounded, unlike the partitions of the rematerialization rules. Refer to
    /// [`residual_rounding_type`](Self::residual_rounding_type) for more information on the latter.
    #[inline]
    pub fn with_residual_policy(self, policy: &ResidualPolicyReference<C::Type>) -> Self
    where
        C::Type: 'static,
        C::Operation: OperationPayloadProjection,
    {
        self.with_residual_placement(Some(Rc::new(policy.clone())))
    }

    /// Returns this context configured like [`with_residual_policy`](Self::with_residual_policy), except that every
    /// partition whose residuals it places also rounds the values that it computes and saves with `rounding`, right
    /// after their producers inside its known program (refer to [`RoundedResidualPlacement`]). This includes the
    /// partitions of the regions of nested region-carrying operations and the known parts of their splits on residual
    /// demand, so that the known work inside those regions consumes the same rounded values that the residual work
    /// receives. The rematerialization rules use this to round saved values whose types a backend may compute at a
    /// higher precision.
    #[inline]
    pub(crate) fn with_rounded_residual_policy<R: 'static + ResidualRounding<C::Type>>(
        self,
        policy: &ResidualPolicyReference<C::Type>,
        rounding: R,
    ) -> Self
    where
        C::Type: 'static,
        C::Operation: OperationPayloadProjection,
    {
        self.with_residual_placement(Some(Rc::new(RoundedResidualPlacement::new(policy.clone(), rounding))))
    }

    /// Returns this context without a residual policy, for split rules whose residual programs do not consume
    /// saved values (e.g., a `while` loop, whose residual loop re-runs every iteration). Refer to
    /// [`with_residual_policy`](Self::with_residual_policy) for the inverse operation.
    #[inline]
    pub fn without_residual_policy(self) -> Self {
        self.with_residual_placement(None)
    }

    /// Sets whether ordered effects must remain residual, using a new flag that is independent
    /// of existing context clones. Future clones of the returned context share the new flag.
    /// Refer to [`defer_ordered_effects`](Self::defer_ordered_effects) for more information.
    ///
    /// Per-reference replay uses this to initialize each instruction's deferral flag according to whether its effects
    /// conflict with earlier deferred work.
    #[inline]
    pub(super) fn with_defer_ordered_effects(mut self, defer_ordered_effects: bool) -> Self {
        Rc::make_mut(&mut self.state).defer_ordered_effects = Rc::new(Cell::new(defer_ordered_effects));
        self
    }

    /// Returns this context with the provided residual placement, which nested contexts inherit
    /// from their parents.
    #[inline]
    pub(super) fn with_residual_placement(
        mut self,
        residual_placement: Option<Rc<dyn ResidualPlacement<C::Constant, C::Operation>>>,
    ) -> Self {
        Rc::make_mut(&mut self.state).residual_placement = residual_placement;
        self
    }

    /// Creates a fresh sibling [`PartialEvaluationContext`] that folds pure known work into this context's parent
    /// and retains every effectful operation in its residual program, even when all inputs are known. Each residual
    /// invocation therefore executes its own effects, including fresh reference allocations. The shared parent identity
    /// permits explicit known-value transfers between these contexts without relying on constant-value resolution.
    /// The sibling preserves this context's reference placement, including staging folded reference accesses under
    /// an eager parent.
    #[inline]
    pub fn deferred_sibling(&self) -> Self {
        Self::from_shared_parent(self.state.parent.clone())
            .with_reference_placement(self.state.reference_placement)
            .with_allow_effect_folding(false)
            .with_allow_copy_folding(self.state.allow_copy_folding)
            .with_residual_placement(self.state.residual_placement.clone())
    }

    /// Returns the known-side parent [`Context`] of this [`PartialEvaluationContext`] which is used
    /// to fold known subcomputations.
    #[inline]
    pub fn parent(&self) -> &C {
        &self.state.parent
    }

    /// Returns the [`ReferencePlacement`] of known reference operations under an eager known-side parent for this
    /// [`PartialEvaluationContext`]. That placement specifies whether known reference operations execute or remain
    /// residual when the parent is eager. Specialization retains these operations so they observe state when the
    /// specialized program is called.
    #[inline]
    pub fn reference_placement(&self) -> ReferencePlacement {
        self.state.reference_placement
    }

    /// Returns whether effectful operations with known inputs may run in the parent [`Context`] of this
    /// [`PartialEvaluationContext`]. Refer to [`with_allow_effect_folding`](Self::with_allow_effect_folding)
    /// for more information.
    #[inline]
    pub fn allow_effect_folding(&self) -> bool {
        self.state.allow_effect_folding
    }

    /// Returns whether operations whose results must have storage of their own for every execution may fold when
    /// their inputs are known. Refer to [`with_allow_copy_folding`](Self::with_allow_copy_folding) for more
    /// information.
    #[inline]
    pub fn allow_copy_folding(&self) -> bool {
        self.state.allow_copy_folding
    }

    /// Returns the [`ResidualPolicyReference`] configured by [`with_residual_policy`](Self::with_residual_policy),
    /// or `None` when no policy is configured. The reference borrows the installed policy without cloning it.
    /// Higher-order rules, including backend call rules, inspect this configuration to expose pure known computations
    /// to the enclosing residual planner when keeping their boundary opaque would prevent the policy from selecting
    /// interior values (e.g., to key the splits on residual demand that they retain for a shared callee by policy).
    /// Reading this configuration does not classify a value or establish that an operation can be safely split or
    /// inlined. Rules must still preserve effects, references, captures, and type identities.
    #[inline]
    pub fn residual_policy(&self) -> Option<&ResidualPolicyReference<C::Type>> {
        self.state.residual_placement.as_ref().map(|placement| placement.policy())
    }

    /// Returns an opaque [`TypeId`] identifying the configured residual rounding implementation, or [`None`] when no
    /// rounding is configured. For an implementation of Rust type `R`, this returns `Some(TypeId::of::<R>())`. Every
    /// instance of `R` must have identical rounding behavior for each residual type. The implementation selects
    /// operations based on that residual type, so `Some(id)` is returned even when the current residuals need no
    /// rounding operations.
    ///
    /// Backend call rules include this identifier alongside the [residual policy](Self::residual_policy) and other
    /// partition arguments in cache keys, so partitions built with different rounding implementations are cached
    /// separately. Use the identifier for equality comparisons and hashing in memory. [`TypeId`] values are not
    /// guaranteed to be stable across builds and must not be used as persistent cache identifiers.
    ///
    /// The partial evaluation and differentiation rules of [`RematerializeOperation`](crate::RematerializeOperation)
    /// configure rounding immediately after saved values' producers in the known program. This makes known work and
    /// residual work observe the same values even when a backend computes them at a higher precision than their types.
    #[inline]
    pub fn residual_rounding_type(&self) -> Option<TypeId> {
        self.state.residual_placement.as_ref().and_then(|placement| placement.rounding_type())
    }

    /// Returns whether ordered effects must currently remain residual to preserve execution order, which is the case
    /// once an ordered operation has been staged (or has failed) in this context or in a clone that shares its flag.
    #[inline]
    pub(super) fn defer_ordered_effects(&self) -> bool {
        self.state.defer_ordered_effects.get()
    }

    /// Returns the residual placement of this [`PartialEvaluationContext`], if a residual policy was set (refer to
    /// [`with_residual_policy`](Self::with_residual_policy)).
    #[inline]
    pub(super) fn residual_placement(&self) -> Option<Rc<dyn ResidualPlacement<C::Constant, C::Operation>>> {
        self.state.residual_placement.clone()
    }

    /// Returns the first binding error that this [`PartialEvaluationContext`] retained for finalization, if any (refer
    /// to [`fold_or_residualize`](Self::fold_or_residualize) for more information). Rules that perform work outside of
    /// the context (e.g., by interpreting a program in its [`parent`](Self::parent)) report this error before doing so,
    /// as binding through the context does.
    #[inline]
    pub(crate) fn error(&self) -> Option<ProgramError> {
        self.state.error.borrow().clone()
    }

    /// Imports a known value from another [`PartialEvaluationContext`] sharing this context's parent. The first import
    /// gets a fresh residual materialization slot. Repeated imports reuse that slot, preserving input/constant intent
    /// without copying source atom identifiers. Values already belonging to this context are returned unchanged,
    /// including unknown values. Foreign unknown values and different parent identities are rejected. A deferred
    /// binding failure instead produces a poisoned value in this context and is retained until finalization, preserving
    /// infallible operator syntax. Importing a reference preserves its live handle; it does not snapshot the referenced
    /// contents.
    pub fn import_known(&self, value: &PartialTracer<C>) -> Result<PartialTracer<C>, ProgramError> {
        let error = self
            .state
            .error
            .borrow()
            .clone()
            .or_else(|| value.context.state.error.borrow().clone())
            .or_else(|| value.value().err());
        if let Some(error) = error {
            self.state.error.borrow_mut().get_or_insert_with(|| error.clone());
            return Ok(PartialTracer::poisoned(self.clone(), error, value.r#type().into_owned()));
        }
        let partial = value.value()?;
        if Rc::ptr_eq(&self.state.builder, &value.context.state.builder) {
            return Ok(value.clone());
        }
        if !Rc::ptr_eq(&self.state.parent, &value.context.state.parent) {
            return Err(ProgramError::MalformedProgram(
                "cannot import a value from a partial-evaluation context with a different parent context".to_string(),
            ));
        }
        let known = partial.as_known().ok_or_else(|| {
            ProgramError::MalformedProgram(
                "cannot import an unknown value from another partial-evaluation context".to_string(),
            )
        })?;
        let source_slot = partial.materialization_slot();
        let source_key = Rc::as_ptr(source_slot) as usize;
        if let Some((_, imported)) = self.state.imported_known_values.borrow().get(&source_key) {
            return Ok(PartialTracer::new(self.clone(), imported.clone()));
        }
        let mut imported = match partial.materialization() {
            PartialValueMaterialization::Constant { .. } => PartialEvaluationValue::known_constant(known.clone()),
            PartialValueMaterialization::Input { .. } => PartialEvaluationValue::known_input(known.clone()),
            PartialValueMaterialization::Undecided => PartialEvaluationValue::known(known.clone()),
            PartialValueMaterialization::Variable { .. } => unreachable!("known values never name residual variables"),
        };
        if let Some(declaration) = partial.declared_type() {
            imported.set_declared_type(declaration)?;
        }
        self.state
            .imported_known_values
            .borrow_mut()
            .insert(source_key, (Rc::clone(source_slot), imported.clone()));
        Ok(PartialTracer::new(self.clone(), imported))
    }

    /// Creates a fresh unknown value backed by a new residual-program input of the provided type, recorded as an
    /// [`Unknown`](PartialEvaluationInput::Unknown) feeder carrying `index`. This is how drivers seed the unknown
    /// inputs of an evaluation. The program-replay driver behind [`Program::partially_evaluate_in_context`] seeds one
    /// per unknown program input (with the original program input index as the ordinal), and closure drivers seed one
    /// per traced unknown (e.g., one tangent input per primal in linearization), in order.
    ///
    /// # Parameters
    ///
    ///   - `r#type`: [`Type`] of the unknown value.
    ///   - `index`: Index recorded in the resulting [`Unknown`](PartialEvaluationInput::Unknown) feeder, which
    ///     [`PartialEvaluation::interpret`] uses to align runtime values with unknown feeders.
    #[inline]
    pub fn unknown_input(&self, r#type: C::Type, index: usize) -> PartialEvaluationValue<C::Value> {
        let atom = self.state.builder.borrow_mut().add_input(r#type.clone());
        self.state.inputs.borrow_mut().push(PartialEvaluationInput::Unknown(index));
        PartialEvaluationValue::variable(r#type, atom)
    }

    /// Wraps a value from the known-side parent [`Context`] as a known [`PartialEvaluationValue`]. Custom partial
    /// evaluation rules use this after computing a value in [`parent`](Self::parent).
    ///
    /// A constant value that defines a type identity is embedded as a residual-program constant when consumed by
    /// residual work, preserving its role as the identity's producer. So is a constant value that its type determines
    /// completely (refer to [`Value::singleton`]), such as a static first-class dimension, which a residual program
    /// can therefore embed without threading it as an input. Symbolic known values remain residual inputs because
    /// their known-side producer stays live.
    ///
    /// # Parameters
    ///
    ///   - `value`: Value belonging to this context's known-side parent. Its context membership is not checked.
    pub fn known_value(&self, value: C::Value) -> PartialEvaluationValue<C::Value> {
        let r#type = value.r#type();
        let defines_identity = r#type.identities().any(|(position, _)| position == TypeIdentityPosition::Definition);
        let determined_by_type = C::Value::singleton(r#type.as_ref()).is_some();
        if (defines_identity || determined_by_type) && self.state.parent.resolve(&value).is_constant() {
            PartialEvaluationValue::known_constant(value)
        } else {
            PartialEvaluationValue::known(value)
        }
    }

    /// Returns whether the provided effects may execute in the known-side context at this point. A retained binding
    /// error prevents subsequent work from folding so that a later failure cannot hide it. Reference placement and
    /// input knowledge impose additional constraints in [`Self::fold_or_residualize`].
    #[inline]
    pub fn can_fold_effects(&self, effects: EffectClasses) -> bool {
        self.state.error.borrow().is_none()
            && (self.state.allow_effect_folding || effects.is_empty())
            && (!effects.contains_ordered_class() || !self.state.defer_ordered_effects.get())
    }

    /// Applies the default partial evaluation policy to the provided `operation`. When all inputs are known, the
    /// operation is [`bind`](Context::bind)ed in the known-side [`Context`] (i.e., interpreting it under an eager
    /// context and staging it into the outer program under a [`StagingContext`](crate::StagingContext)), and its
    /// outputs become known trace values. When any input is residual, all inputs are materialized into the residual
    /// program and the operation is emitted unchanged.
    ///
    /// Before that execution policy, regionless operations without references can use [`Operation::fold`] to return
    /// existing inputs, even when unknown, or known constants determined by their inferred output types. Those
    /// substitutions prove that the operation has no observable behavior to execute; they preserve input
    /// materialization and do not alter previously recorded effect ordering.
    ///
    /// An operation that carries deferred work, directly or in one of its executable computation regions, is always
    /// residualized, even when all of its inputs are known, because folding it would discharge its unresolved
    /// transformation obligation (refer to the [Deferred Work](crate::Effects#deferred-work) section of the
    /// [`Effects`](crate::Effects) documentation). Dormant rule regions do not contribute deferred work.
    /// Rules that call this function therefore need not check deferred work themselves.
    ///
    /// The same holds for work that must produce storage of its own on every execution when this context does not
    /// allow copies to fold (refer to [`Self::with_allow_copy_folding`]). An operation that requires fresh storage, or
    /// one whose executable computation regions contain such an operation at any depth, is residualized, even when all
    /// of its inputs are known, so that the work runs every time that the residual program runs. Dormant rule regions
    /// are not inspected. Under the default setting, this costs a single branch per application.
    ///
    /// # Effect Placement Contract
    ///
    /// Known inputs permit folding only when doing so preserves effect order. Once an ordered operation is deferred,
    /// later ordered operations remain residual so they cannot run ahead of it, even when their inputs are known.
    ///
    /// An eager parent attempts to execute known operations. A pure operation without reference inputs or outputs,
    /// whose executable computation regions (if any) involve no references either, remains residual if execution
    /// returns [`ProgramError::UnsupportedOperation`], allowing execution environments that support it to run it
    /// later. This covers a region-carrying operation whose region contains such work (e.g., a loop whose body reduces
    /// over a manual mesh axis) as well as the work itself. Other failures propagate. [`ReferencePlacement::Stage`]
    /// residualizes every operation touching references, including allocation and aliasing, so eager specialization
    /// cannot observe or mutate live reference state. [`ReferencePlacement::Execute`] permits known reference
    /// operations to execute. A staging parent appends folded operations to its outer program, which executes before
    /// the residual program; reference placement adds no restriction there. A deferred sibling still retains all
    /// effects regardless of whether its parent is eager or staged.
    ///
    /// Fixed-point probes must never fold effectful programs through the live parent context as each probe would
    /// execute or stage the effects again. Control flow rules instead retain such programs whole, without changing
    /// the active context's ordering state during speculative analysis.
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] to fold into the known-side context when all inputs are known, or to emit into
    ///     the residual [`Program`] otherwise.
    ///   - `regions`: Attached regions in the order defined by [`Operation::region_slots`], accepting the same
    ///     representations as [`Context::bind`]. Owned programs are moved when imported, shared callees are interned
    ///     by [`Arc`](std::sync::Arc) identity, and replay attachments preserve their source mappings. Folding borrows
    ///     shared callees directly. Regions are materialized only when replay mappings belong to another builder or
    ///     when eager execution must be retried with owned programs.
    ///   - `inputs`: Partially evaluated inputs supplied to `operation`, in [`Operation`]-defined order. Their
    ///     known-ness determines whether the operation is folded or residualized.
    ///   - `validated_output_types`: Output types already validated for this operation's staged inputs and regions.
    ///     Folded outputs retain these declarations. With `None`, the context infers output types as needed and
    ///     retains them on folded outputs when an input carries a staged declaration.
    ///
    /// # Errors
    ///
    /// Returns the context's retained binding error, if any, or an error when the inputs or regions cannot be prepared
    /// or the operation cannot be bound, including when a folded output does not refine its declaration.
    /// Unsupported pure eager work follows the residual fallback described above.
    #[inline]
    pub fn fold_or_residualize<'r, P: Into<C::Operation>, R: Into<AttachedRegions<'r, C::Constant, C::Operation>>>(
        &self,
        operation: P,
        regions: R,
        inputs: &[PartialEvaluationValue<C::Value>],
        validated_output_types: Option<&[C::Type]>,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError>
    where
        C::Constant: 'r,
        C::Operation: 'r,
    {
        self.fold_or_residualize_operation(operation.into(), regions.into(), inputs, validated_output_types)
    }

    // Keep the operation and region conversions outside this body, so it is compiled once per context.
    fn fold_or_residualize_operation(
        &self,
        operation: C::Operation,
        regions: AttachedRegions<'_, C::Constant, C::Operation>,
        inputs: &[PartialEvaluationValue<C::Value>],
        validated_output_types: Option<&[C::Type]>,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        if let Some(error) = self.error() {
            return Err(error);
        }

        let preserve_output_types =
            validated_output_types.is_some() || inputs.iter().any(|input| input.declared_type().is_some());
        let mut output_types = validated_output_types.map(Cow::Borrowed);

        // Specifies whether this operation may stay in the residual program when an eager parent reports that it cannot
        // execute it (i.e., returns `ProgramError::UnsupportedOperation`), rather than failing partial evaluation. This
        // is how work that has no eager value on this backend, such as a reduction over a manual mesh axis, survives
        // for an execution environment that supports it. The flag starts as `false` and becomes `true` only after the
        // validation below proves that no input, output, effect declaration, or executable computation region of the
        // operation involves references, as deferring such an operation cannot skip observable state changes. The
        // eager binding further down also requires the operation, including its regions, to have no effects before
        // it acts on this flag.
        let mut can_defer_unsupported = false;

        // Reference and region applications retain their existing binding and failure-ordering paths. Local
        // regionless folds resolve before substitution: an input replacement preserves that input's shared
        // materialization slot, and a singleton replacement becomes a known constant of the inferred output type.
        if regions.region_count() == 0 && !operation.effects().has_reference_effects() {
            let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            if !input_types.iter().any(Type::is_reference) {
                let replacements = (|| -> Result<_, ProgramError> {
                    operation.validate_region_interfaces(&[])?;
                    if output_types.is_none() {
                        output_types = Some(Cow::Owned(operation.infer_output_types(&input_types, &[])?));
                    }
                    let output_types = output_types.as_deref().unwrap();
                    operation.effects().validate_application(operation.name(), &input_types, output_types)?;
                    can_defer_unsupported = !output_types.iter().any(Type::is_reference);
                    Ok(operation.resolve_fold::<C::Constant>(&input_types, &[], output_types)?)
                })()
                .inspect_err(|_| {
                    // A failed ordered application must not let later known effects run ahead of the failed work.
                    if operation.effects().classes().contains_ordered_class() {
                        self.state.defer_ordered_effects.set(true);
                    }
                })?;

                if let Some(replacements) = replacements {
                    let outputs = replacements
                        .into_iter()
                        .map(|replacement| match replacement {
                            OperationFoldReplacement::Input(index) => Ok(inputs[index].clone()),
                            OperationFoldReplacement::Constant(constant) => {
                                Ok(PartialEvaluationValue::known_constant(self.state.parent.lift(constant)?))
                            }
                        })
                        .collect::<Result<Vec<_>, ProgramError>>()?;
                    return if preserve_output_types {
                        PartialEvaluationValue::with_declared_output_types(outputs, output_types.as_deref().unwrap())
                    } else {
                        Ok(outputs)
                    };
                }
            }
        }

        // Combine the operation's effects with those of its executable computation regions. Dormant derivative rules
        // and other non-computation regions do not contribute effects or deferred work when this operation runs.
        let summary = regions
            .regions()
            .enumerate()
            .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
            .fold(operation.effects().summary(), |effects, (_, region)| effects.union(region.effects()));
        let effects = summary.classes();

        // Check reference placement only if the cheaper conditions have not already required residual execution.
        // Under eager specialization, reference accesses and root forwarding must remain residual so they do not
        // observe live state before the specialized program runs. Dormant rule regions do not execute here.
        let must_defer_references = || {
            self.state.reference_placement == ReferencePlacement::Stage
                && self.state.parent.is_eager()
                && (inputs.iter().any(|input| input.r#type().is_reference())
                    || operation.effects().has_reference_effects()
                    || regions.regions().enumerate().any(|(index, region)| {
                        operation.region_role(index) == Some(RegionRole::Computation)
                    // Checked reference-effect endpoints are reference-typed, so inspecting atoms covers
                    // allocations, accesses, and aliases without rescanning their declarations.
                    && region.computation_regions().any(|region| {
                    region.atoms().iter().any(|atom| atom.r#type().is_reference())
                })
                    }))
        };

        // Under a context that does not allow copies to fold, work that must produce storage of its own on every
        // execution remains residual, so that it runs every time that the residual program runs. Folding a
        // region-carrying application whole would bypass the rules of the operations in its regions, so those are
        // inspected too. Dormant rule regions do not run when this operation runs. A context that allows copies to
        // fold evaluates its known work once (e.g., the primal of linearization), so it makes each such copy once,
        // and neither the operation nor its regions are inspected.
        let must_defer_copies = || {
            !self.state.allow_copy_folding
                && (operation.requires_fresh_storage()
                    || regions.regions().enumerate().any(|(index, region)| {
                        operation.region_role(index) == Some(RegionRole::Computation)
                            && region.computation_regions().any(|region| {
                                region
                                    .instructions()
                                    .iter()
                                    .any(|instruction| instruction.operation().requires_fresh_storage())
                            })
                    }))
        };

        // Deferred work always remains residual because folding it would discharge its transformation obligation.
        if !inputs.iter().all(PartialEvaluationValue::is_known)
            || summary.has_deferred_work()
            || !self.can_fold_effects(effects)
            || must_defer_references()
            || must_defer_copies()
        {
            return self.residualize_with_effects(operation, regions, inputs, effects);
        }

        // Infer staged types before binding known values if the rule has not supplied them and folding must carry
        // declarations forward. The residual builder checks and types any operation left in the residual program.
        if preserve_output_types && output_types.is_none() {
            let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            output_types = Some(Cow::Owned(operation.infer_output_types(&input_types, &regions.region_interfaces())?));
        }

        // A region-carrying operation can be deferred like a regionless one (e.g., a loop whose body contains work that
        // the eager parent cannot execute) when neither its boundary nor any of its executable computation regions
        // involves references. Its effect summary above already includes those regions. Note that only pure eager
        // execution can use this fallback. Residual, staged, and effectful applications perform their ordinary
        // validation when they are bound, without the discarded output inference and closure scan of this probe.
        if self.state.parent.is_eager() && effects.is_empty() && regions.region_count() > 0 {
            can_defer_unsupported = !inputs.iter().any(|input| input.r#type().is_reference())
                && !operation.effects().has_reference_effects()
                && match output_types.as_deref() {
                    Some(output_types) => !output_types.iter().any(Type::is_reference),
                    None => {
                        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                        operation
                            .infer_output_types(&input_types, &regions.region_interfaces())
                            .is_ok_and(|output_types| !output_types.iter().any(Type::is_reference))
                    }
                }
                && !regions.regions().enumerate().any(|(index, region)| {
                    operation.region_role(index) == Some(RegionRole::Computation)
                        && region
                            .computation_regions()
                            .any(|region| region.atoms().iter().any(|atom| atom.r#type().is_reference()))
                });
        }

        let known = inputs.iter().map(|value| value.as_known().cloned().unwrap()).collect::<Vec<_>>();
        let outputs = if self.state.parent.is_eager() && can_defer_unsupported && effects.is_empty() {
            // Unsupported pure work can remain residual without repeating observable work. The validation above
            // excludes references; execution errors other than unsupported kernels remain failures.
            match self.state.parent.bind(operation.clone(), regions.region_programs(), &known) {
                Err(ProgramError::UnsupportedOperation { .. }) => {
                    return self.residualize_with_effects(operation, regions, inputs, effects);
                }
                outputs => outputs?,
            }
        } else {
            self.state.parent.bind(operation, regions, &known)?
        };

        let outputs = outputs.into_iter().map(|value| self.known_value(value)).collect();
        if preserve_output_types {
            PartialEvaluationValue::with_declared_output_types(outputs, output_types.as_deref().unwrap())
        } else {
            Ok(outputs)
        }
    }

    /// _Residualizes_ the provided [`Operation`] into the residual [`Program`], materializing each known input into
    /// a residual program [`Atom`](crate::Atom) according to its [`PartialValueMaterialization`], and returns the
    /// operation's outputs as [`PartialEvaluationValue`]s, in output order. Materializing a known value deduplicates
    /// it two ways so a value consumed by several residualized [`Instruction`](crate::Instruction)s yields one
    /// residual input (or inline constant): through the value's shared [`PartialValueMaterialization`] slot, which
    /// records the residual atom assigned on first materialization and is visible to every clone of the value, and,
    /// for inputs, by its *staged* identity across the whole evaluation when it [`resolve`](Context::resolve)s as a
    /// [`Staged`](ValueResolution::Staged) instance in the known-side context. A
    /// [`Constant`](PartialValueMaterialization::Constant) materialization is only ever attached to values that
    /// originated as literals (i.e., replayed-program constants lifted into the known-side context, or rule-produced
    /// [`known_constant`](PartialEvaluationValue::known_constant) values), and so recovering its payload through
    /// [`Context::resolve`] is expected to succeed. This is what keeps the residual program in the staged-constant
    /// space, since under a staging known-side context a known value is a [`Tracer`](crate::Tracer) that can never
    /// itself be a residual-program constant. A known reference-typed input value materializes as a residual input
    /// (i.e., a residual reference) holding the live handle itself, while a reference-typed program constant (e.g., a
    /// captured reference) follows its [`Constant`](PartialValueMaterialization::Constant) materialization and embeds
    /// inline like every other constant, so it is never reported by [`PartialEvaluation::known_reference_inputs`].
    ///
    /// Note that emitting an ordered operation records that later ordered effects must remain residual too. This also
    /// applies to rules that emit residual work directly (e.g., the residual half of a partitioned boundary), so those
    /// rules preserve the same execution order as the default partial evaluation rule.
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] to emit into the residual [`Program`].
    ///   - `regions`: Attached regions in the order defined by [`Operation::region_slots`], accepting the same
    ///     representations as [`Context::bind`]. Shared callees are interned by [`Arc`](std::sync::Arc) identity
    ///     rather than copied into the residual program. Regions are specialized when materialized input types refine
    ///     their declared inputs and the operation requests specialization. If preparation or replay fails, or the
    ///     operation rejects the specialized signatures, the declared programs are used when ordinary validation
    ///     accepts them.
    ///   - `inputs`: Partially evaluated inputs supplied to `operation`, in [`Operation`]-defined order. Known inputs
    ///     are materialized as residual program inputs or constants, while unknown inputs reuse their existing residual
    ///     atoms.
    ///
    /// # Errors
    ///
    /// Returns the context's retained binding error, if any, or an error when the inputs cannot be materialized,
    /// the attached regions cannot be prepared, or the operation cannot be bound in the residual program.
    #[inline]
    pub fn residualize<'r, P: Into<C::Operation>, R: Into<AttachedRegions<'r, C::Constant, C::Operation>>>(
        &self,
        operation: P,
        regions: R,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError>
    where
        C::Constant: 'r,
        C::Operation: 'r,
    {
        if let Some(error) = self.error() {
            return Err(error);
        }
        self.residualize_attached_regions(operation.into(), regions.into(), inputs)
    }

    /// Internal helper that residualizes an already converted [`Operation`] with its [`AttachedRegions`].
    /// This is the body of [`residualize`](Self::residualize), which only converts its operation and regions,
    /// so this body is compiled once per context rather than once per input operation or region representation.
    fn residualize_attached_regions(
        &self,
        operation: C::Operation,
        regions: AttachedRegions<'_, C::Constant, C::Operation>,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        // Combine the operation's effect classes with those of its executable computation regions. Dormant
        // derivative rules and other non-computation regions do not contribute effects when this operation runs.
        let effects = regions
            .regions()
            .enumerate()
            .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
            .fold(operation.effects().summary(), |effects, (_, region)| effects.union(region.effects()))
            .classes();
        self.residualize_with_effects(operation, regions, inputs, effects)
    }

    /// Residualizes `operation` using its already computed [`EffectClasses`]. This is the emission behind
    /// [`Self::residualize`] and the residual branch of [`Self::fold_or_residualize`].
    fn residualize_with_effects(
        &self,
        operation: C::Operation,
        regions: AttachedRegions<'_, C::Constant, C::Operation>,
        inputs: &[PartialEvaluationValue<C::Value>],
        effects: EffectClasses,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        // Record the ordering restriction before emission, which may fail partway through. Even if binding retains that
        // failure as poisoned outputs, later ordered operations must not execute ahead of the failed work. Retaining
        // the restriction without an emitted instruction can only defer additional ordered operations.
        if effects.contains_ordered_class() {
            self.state.defer_ordered_effects.set(true);
        }

        // Replayed regions import through mappings that belong to their replay's destination builder, so they are
        // materialized before they are imported into the residual builder.
        let regions = match regions {
            AttachedRegions::Replay(_) => AttachedRegions::Owned(regions.region_programs()),
            regions => regions,
        };

        // Materialize each known input into a residual-program atom. The deduplication fast-paths return early,
        // and a genuine error rides `?` out through the `collect` into `residualize`.
        let input_atoms =
            inputs.iter().map(|input| self.residual_atom_id(input)).collect::<Result<Vec<_>, ProgramError>>()?;

        // Propagate the materialized inputs' refinements through attached regions, just as replay into a trace does.
        // Release the builder borrow before specialization replays any body into its own fresh trace. Keep the original
        // effect-based deferral restriction: replay can fold away effects, so that restriction is conservative.
        // Regions that need no specialization are imported as attached (e.g., shared callees are interned by `Arc`
        // identity, as when staging), so that residualized calls of one shared body keep sharing one region, while
        // specialized regions are new programs that are moved into the residual builder. An attached region still has
        // its type identities instantiated at the materialized inputs wherever one structural substitution expresses
        // them, as when staging, so that its boundary agrees with this application before the residual builder infers
        // the output types (e.g., a residual call that receives a dimension which a known call returns under an
        // identity of its own, while its callee declares that dimension under the identity of the source callee).
        let (specialized, region_input_types) = if regions.region_count() == 0 {
            (None, Vec::new())
        } else {
            let interfaces = regions.region_interfaces();
            operation.validate_region_interfaces(&interfaces)?;
            let input_types = {
                let builder = self.state.builder.borrow();
                input_atoms
                    .iter()
                    .map(|atom| {
                        builder
                            .atoms()
                            .get(atom.index())
                            .map(|atom| atom.r#type().into_owned())
                            .ok_or(ProgramError::UnboundAtomId { id: *atom })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            let specialized =
                FlatProgram::<C>::specialize_attached_regions(&operation, &input_types, regions.regions())?;
            let region_input_types = match &specialized {
                Some(_) => Vec::new(),
                None => operation
                    .infer_region_input_types(&input_types, &interfaces)?
                    .into_iter()
                    .zip(interfaces.iter())
                    .map(|(requested, interface)| match requested {
                        Some(requested) => {
                            Ok(FlatProgram::<C>::region_requires_specialization(interface.input_types(), &requested)?
                                .and(Some(requested)))
                        }
                        None => Ok(None),
                    })
                    .collect::<Result<Vec<_>, TypeError>>()?,
            };
            (specialized, region_input_types)
        };

        // Specialization replays the regions, which may introduce ordered work that their original effects did not
        // declare (e.g., an entry guard for a relationship that the specialized inputs leave unproven). Later ordered
        // operations must not move ahead of it either.
        let specialized_effects_are_ordered = match &specialized {
            Some(specialized) => specialized.iter().enumerate().any(|(index, region)| {
                operation.region_role(index) == Some(RegionRole::Computation)
                    && region.effects().classes().contains_ordered_class()
            }),
            None => regions.regions().enumerate().any(|(index, region)| {
                operation.region_role(index) == Some(RegionRole::Computation)
                    && region.effects().classes().contains_ordered_class()
            }),
        };
        if specialized_effects_are_ordered {
            self.state.defer_ordered_effects.set(true);
        }

        // Residualized regions splice into the residual builder's arena in region order.
        let region_ids = match specialized {
            Some(specialized) => {
                let mut builder = self.state.builder.borrow_mut();
                specialized.into_iter().map(|region| builder.import_program(region)).collect::<Vec<_>>()
            }
            None => regions.import_into(&self.state.builder, &region_input_types)?,
        };
        let output_atoms = self
            .state
            .builder
            .borrow_mut()
            .add_instruction(operation, region_ids, input_atoms, Some(self.state.provenance.current()))?
            .to_vec();

        let builder = self.state.builder.borrow();
        Ok(output_atoms
            .into_iter()
            .map(|atom| {
                let r#type = builder.atoms()[atom.index()].r#type().into_owned();
                PartialEvaluationValue::variable(r#type, atom)
            })
            .collect())
    }

    /// Partitions `region` with every input known, like [`PartialEvaluationDriver::partition_program`], except that
    /// its residual program also returns the outputs that `demanded_outputs` marks. The resulting partition reports
    /// the outputs of `region` as known, followed by one residual output per demanded output, in output order, and the
    /// residual policy of this context decides which values its known program saves for the residual program to
    /// recompute the demanded outputs from. Operations use this to split an application on residual demand
    /// (refer to [`PartiallyEvaluatableOperation::split_on_residual_demand`]). Like
    /// [`partition_program`](PartialEvaluationDriver::partition_program), it stages both programs in fresh
    /// traces with the effect-folding configuration of this context, without executing effects or changing the
    /// ordering state of this context.
    ///
    /// The bound on the operation family is stated on this function rather than on this implementation block, so that
    /// rules can call it from [`PartiallyEvaluatableOperation::split_on_residual_demand`], which states the same bound,
    /// without requiring the partial evaluation of their own family in their implementations, which would be cyclic.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] when this context has no residual policy, and the errors of
    /// partitioning and placing residuals otherwise.
    #[inline]
    pub fn partition_residual_demand(
        &self,
        region: RegionRef<'_, C::Constant, C::Operation>,
        demanded_outputs: &[bool],
    ) -> Result<PartitionedProgram<C::Constant, C::Operation>, ProgramError>
    where
        C::Operation: PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
    {
        let Some(residual_placement) = self.residual_placement() else {
            return Err(ProgramError::InvalidArgument {
                message: "partitioning a region on residual demand requires a residual policy".to_string(),
            });
        };
        region.partition_with_residual_demand(
            demanded_outputs,
            self.allow_effect_folding(),
            self.allow_copy_folding(),
            residual_placement,
        )
    }

    /// Plans how residual work recomputes the values of the atoms `values` of `known_program` under the residual
    /// policy of this context, and returns the program that recomputes them, or [`None`] when this context has no
    /// residual policy. `known_program` is the known program of a partition whose residuals were already placed and
    /// whose edges are the atoms `saved`. The inputs of `known_program` and the atoms of `saved` are available without
    /// consulting the policy, and every other demanded value is planned like a demanded value of the placement, so
    /// the decisions of the policy apply to the recomputation as well (refer to [`ResidualRecomputation`] for what
    /// the result contains). When replaying a demanded output of an all-known region-carrying instruction would
    /// recompute values that the policy saves, that instruction is split on residual demand through `driver` (refer
    /// to [`PartialEvaluationDriver::split_instruction_on_residual_demand`]). Loop rules use this to recompute the
    /// changing known carries that their residual bodies read instead of saving them on every iteration.
    ///
    /// # Errors
    ///
    /// Returns the errors of classifying values with the policy, of splitting instructions on residual demand,
    /// and of building the recomputation.
    pub(crate) fn plan_recomputation<D: PartialEvaluationDriver<C>>(
        &self,
        driver: &D,
        known_program: &Program<C::Constant, C::Operation, Vec<C::Constant>, Vec<C::Constant>>,
        saved: &[AtomId],
        values: &[AtomId],
    ) -> Result<Option<ResidualRecomputation<C::Constant, C::Operation>>, ProgramError> {
        let Some(residual_placement) = self.residual_placement() else {
            return Ok(None);
        };
        let demand_splitter =
            |region: RegionRef<'_, C::Constant, C::Operation>, instruction_index: usize, demanded_outputs: &[bool]| {
                driver.split_instruction_on_residual_demand(self, region, instruction_index, demanded_outputs)
            };
        residual_placement
            .plan_recomputation(known_program, saved, values, Some(&demand_splitter))
            .map(Some)
    }

    /// Replays the provided [`Program`] through this context using the provided `inputs` bound to its input
    /// [`Atom`](crate::Atom)s in input order, and returns the replay value of each program output, in output order.
    /// The replay is [`Program::interpret_with`] instantiated at this context's protocol (i.e., the same one
    /// [`bind`](Context::bind) applies operation by operation). Each live program constant is [`lift`](Context::lift)ed
    /// into the known-side context as an inline-constant known (rebuilt in the residual program through
    /// [`Context::resolve`] if residual work consumes it), and each [`Instruction`](crate::Instruction) dispatches to
    /// its [`PartiallyEvaluatableOperation::partially_evaluate`] implementation, folding all-known work through the
    /// known-side [`Context`] and emitting residual work into this context's residual [`ProgramBuilder`].
    /// [`Operation`]-specific rules can call this function to recursively replay nested programs over selected inputs,
    /// so that an operation can rewrite itself into transformed work. For example, a known-predicate `condition` can
    /// inline its selected branch.
    ///
    /// Inlining removes the program's entry, so the identity relationships of its input types that the types of
    /// `inputs` leave unproven are first checked by entry guards, staged before anything that the body stages, exactly
    /// as when an operation's partial evaluation rule inlines an attached region. Unlike such a region, the program is
    /// replayed at the root of the residual program: its unknown inputs are the residual program's own inputs, which a
    /// separate invocation supplies, so a relationship between a known input and an unknown input can only be checked
    /// when the residual program runs. When the program has effects, its entry guard therefore also checks those
    /// relationships, so that the effects, which could otherwise fold into the known side, wait for that check.
    ///
    /// # Parameters
    ///
    ///   - `program`: [`Program`] whose entry [`Region`](crate::Region) is replayed through this
    ///     [`PartialEvaluationContext`].
    ///   - `inputs`: Partially evaluated values bound to `program`'s input [`Atom`](crate::Atom)s in input order.
    ///
    /// # Errors
    ///
    /// Returns an error when the types of `inputs` do not refine the input types of `program`, when its entry needs a
    /// guard that this context's operation family cannot provide (refer to [`OperationProvider`]), or when replaying
    /// one of its instructions fails.
    #[inline]
    pub fn inline_program(
        &self,
        program: &Program<C::Constant, C::Operation, Vec<C::Constant>, Vec<C::Constant>>,
        inputs: Vec<PartialEvaluationValue<C::Value>>,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError>
    where
        C::Operation:
            PartiallyEvaluatableOperation<C> + PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
    {
        let region = program.entry_region_ref();
        let inputs = self.guard_inputs(&region.input_types(), inputs, !region.effects().classes().is_empty())?;
        self.inline_region(region, inputs, &HashSet::new(), None, None)
    }

    /// Replays a borrowed [`Region`](crate::Region) without materializing it as a standalone source [`Program`].
    /// Input binding and output ordering follow [`inline_program`](Self::inline_program). Each call tracks its own
    /// source instruction indices, including recursive calls into shared regions.
    ///
    /// The caller must have prepared `inputs` for the region's entry through [`guard_inputs`](Self::guard_inputs) or
    /// [`prepare_root_inputs`](Self::prepare_root_inputs), which check the supplied signature against the entry and
    /// guard every relationship that it leaves unproven, so replay performs no entry check of its own. The prepared
    /// types can still differ from the declared ones (e.g., they can rename array axes or carry the exact facts that
    /// the entry proves), so replay relates them to the region's declarations through scoped facts (refer to
    /// [`TypeRefinements::from_local_declarations`]), which treat the declared identities as local to the
    /// region instead of as names that the prepared types may share.
    ///
    /// # Parameters
    ///
    ///   - `region`: Borrowed region to replay through this context.
    ///   - `inputs`: Partially evaluated values bound to the region's input atoms in input order.
    ///   - `deferred_instructions`: Region-qualified instruction IDs that must emit residual work regardless of input
    ///     knownness. Replay checks IDs in the source region, before rebuilding instructions in the residual program.
    ///   - `residual_instructions`: Optional vector to which replay appends the IDs of source instructions that emit
    ///     residual work or produce unknown outputs, in source order. This includes instructions with no outputs.
    ///     Recording these observations does not affect placement.
    ///   - `reference_analysis`: Canonical source reference analysis for replay with repeated residual calls. When
    ///     absent, replay preserves ordering across all ordered effects rather than separating independent references.
    pub(super) fn inline_region(
        &self,
        region: RegionRef<'_, C::Constant, C::Operation>,
        inputs: Vec<PartialEvaluationValue<C::Value>>,
        deferred_instructions: &HashSet<InstructionId>,
        residual_instructions: Option<&RefCell<Vec<InstructionId>>>,
        reference_analysis: Option<&ReferenceAnalysis>,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError>
    where
        C::Operation:
            PartiallyEvaluatableOperation<C> + PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
    {
        check_count!("input", inputs, region.input_ids().len(), ProgramError);
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();

        // Residual replay stages even when the known-side parent is eager.
        let refinements = <C::Type as Type>::Refinements::from_local_declarations(region.input_types(), &input_types)?;
        let type_identities = ReplayTypeIdentities::new(region, &input_types, refinements, true)?;
        let deferred_effect_ordering = RefCell::new(EffectOrdering::default());
        let instruction_index = Cell::new(0);
        let region_mappings = RegionReplayMappings::new();
        region.interpret_with::<_, ProgramError, _, _>(
            inputs,
            |_, constant| {
                Ok(PartialEvaluationValue::known_constant(
                    self.state.parent.lift(type_identities.rename_constant(constant)?)?,
                ))
            },
            |instruction, inputs| {
                // Preparation and the consuming rule belong to the same source instruction. Count any emitted
                // check before dispatch so an otherwise known result still records its deferred assertion.
                let residual_instruction_count =
                    residual_instructions.map(|_| self.state.builder.borrow().instructions().len());
                let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                let prepared = if let Some((guard, members)) =
                    type_identities.instruction_guard(region, instruction, &input_types)?
                {
                    let guarded = members.iter().map(|&index| inputs[index].clone()).collect::<Vec<_>>();
                    let outputs = self.invoke_with_provenance_origin(instruction.provenance().clone(), || {
                        self.fold_or_residualize(
                            C::Operation::provide(
                                guard,
                                &members.iter().map(|&index| &input_types[index]).collect::<Vec<_>>(),
                            )?,
                            Vec::new(),
                            &guarded,
                            None,
                        )
                    })?;
                    check_count!(
                        "output",
                        outputs,
                        members.iter().filter(|&&index| !input_types[index].is_reference()).count(),
                        ProgramError,
                    );

                    // Replace only unknown operands and operands whose type the guard changes. A known operand with
                    // an unchanged type keeps its knownness, so that the consuming instruction can still fold, while
                    // its check survives as an ordered residual effect. This differs from `RegionInterpreter::step`,
                    // which substitutes every non-reference member.
                    let mut prepared = inputs.to_vec();
                    let mut outputs = outputs.into_iter();
                    for index in members {
                        if !input_types[index].is_reference() {
                            let output = outputs.next().unwrap();
                            if inputs[index].is_unknown() || output.r#type().as_ref() != inputs[index].r#type().as_ref()
                            {
                                prepared[index] = output;
                            }
                        }
                    }
                    Some(prepared)
                } else {
                    None
                };

                let inputs = prepared.as_deref().unwrap_or(inputs);
                let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                let renaming = type_identities.instruction_renaming(region, instruction, &input_types)?;
                let operation = instruction.operation().rename_type_identities(&renaming)?;
                let regions = AttachedRegions::from(
                    ReplayRegionDriver::new(region, instruction.regions(), &region_mappings)?
                        .with_type_identity_renaming(&renaming)?,
                );
                let index = instruction_index.get();
                instruction_index.set(index + 1);
                let driver = RecursivePartialEvaluationDriver {
                    regions: &regions,
                    repeated_residual: reference_analysis.is_some(),
                };

                // Evaluate inside the source instruction's recorded origin so that residualized instructions,
                // like the instruction guard above, record where they came from.
                let outputs = self.invoke_with_provenance_origin(instruction.provenance().clone(), || {
                    driver.partially_evaluate_instruction(
                        self,
                        region,
                        index,
                        &operation,
                        inputs,
                        deferred_instructions,
                        &deferred_effect_ordering,
                        reference_analysis,
                    )
                })?;

                let output_types = outputs.iter().map(|output| output.r#type().into_owned()).collect::<Vec<_>>();
                type_identities.record_outputs(region, instruction, &output_types, Some(&input_types))?;

                // Record the source instruction if it produces unknown outputs or emits residual work. Checking
                // builder growth also catches effects with no outputs and rules that emit effects but return known
                // values. The initial count exists whenever observations are requested, so the `unwrap` is safe.
                if let Some(residual_instructions) = residual_instructions
                    && (outputs.iter().any(PartialEvaluationValue::is_unknown)
                        || self.state.builder.borrow().instructions().len() > residual_instruction_count.unwrap())
                {
                    residual_instructions.borrow_mut().push(InstructionId::new(region.id(), index));
                }

                Ok(outputs)
            },
        )
    }

    /// Inlines a [`PartitionedProgram`] into this walk as two boundary operations, consuming the partitioned program
    /// and returning the reassembled original boundary outputs, in original output order. This is the shared emission
    /// protocol of online boundary partial-evaluation rules (i.e., the boundary-wise counterpart of the
    /// instruction-wise [`inline_program`](Self::inline_program)). The partitioned program's known [`Program`] is
    /// wrapped through `build_known_operation` and [folded-or-residualized](Self::fold_or_residualize) over the
    /// original known boundary inputs that it uses. The residual program is wrapped through `build_residual_operation`
    /// and [residualized](Self::residualize) over the values that its
    /// [`residual_inputs`](PartitionedProgram::residual_inputs) name: original boundary inputs (unknown ones and,
    /// once [forwarded](PartitionedProgram::forward_residuals), known ones), fully known outputs of the known-side
    /// operation, and its residual edge outputs. Each original output is picked from the known-side or residual-side
    /// operation's outputs per the partitioned program's [`outputs`](PartitionedProgram::outputs). The number of inputs
    /// is validated before the known-side operation is bound, so that a missing input never leaves known work behind
    /// ([`PartitionedProgram::from_parts`] already validates the wiring itself). Consuming the partitioned program
    /// in a single step keeps it whole until it is gone, so no partially moved partition state can ever be observed.
    ///
    /// Partitioning seeds both programs at the declared input types of `region`, so neither side checks a relationship
    /// that the region's entry checks between a known and an unknown input (e.g., a known `f32[3]` next to an unknown
    /// `f32[n]`, both entering at `n`). This function therefore guards `inputs` through
    /// [`guard_inputs`](Self::guard_inputs) (with `guard_shared_identities` unset, because both operations are bound
    /// within this evaluation) before binding either operation, and both operations consume the guarded values. A
    /// known input that the guard leaves unknown makes the known-side operation residual instead of folding it.
    ///
    /// # Parameters
    ///
    ///   - `program`: [`PartitionedProgram`] to inline, produced by [`Program::partition`] and typically forwarded
    ///     through [`PartitionedProgram::forward_residuals`], so that the known-side operation does not return the
    ///     same value twice or route its own inputs back out.
    ///   - `region`: Region that `program` was partitioned from, whose entry the two operations replace, or [`None`]
    ///     when `inputs` do not enter that region directly and the boundary that they enter relates no inputs through
    ///     identities (e.g., the static global boundary of a `shard_map`, whose body declares local types).
    ///   - `inputs`: Input [`PartialEvaluationValue`]s in the order of the original program's input, pre-partitioning.
    ///   - `build_known_operation`: Wraps the provided known [`Program`] in the known-side boundary [`Operation`]
    ///     together with the owned [`Region`](crate::Region) programs (in region order) that the emitted instruction
    ///     attaches. Operations that carry the program in their payload return no regions.
    ///   - `build_residual_operation`: Wraps the provided residual [`Program`] in the residual boundary [`Operation`],
    ///     with the same [`Region`](crate::Region) contract as `build_known_operation`.
    pub fn inline_partitioned_program<
        V: Value<Type = C::Type>,
        O: Operation<Type = C::Type>,
        P: Into<C::Operation>,
        BuildKnownProgramOperation: FnOnce(Program<V, O, Vec<V>, Vec<V>>) -> (P, Vec<FlatProgram<C>>),
        BuildResidualProgramOperation: FnOnce(Program<V, O, Vec<V>, Vec<V>>) -> (P, Vec<FlatProgram<C>>),
    >(
        &self,
        program: PartitionedProgram<V, O>,
        region: Option<RegionRef<'_, C::Constant, C::Operation>>,
        inputs: &[PartialEvaluationValue<C::Value>],
        build_known_operation: BuildKnownProgramOperation,
        build_residual_operation: BuildResidualProgramOperation,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        check_count!("input", inputs, program.original_input_count(), ProgramError);

        // Guard the region's entry before either operation is bound, so that the guard precedes all known work.
        let inputs = match region {
            Some(region) => self.guard_inputs(&region.input_types(), inputs.to_vec(), false)?,
            None => inputs.to_vec(),
        };

        // Bind the known-side operation into the known-side context over the original known inputs that it uses.
        let (known_program, residual_program, known_input_indices, residual_inputs, outputs) = program.into_parts();
        let known_inputs = known_input_indices.iter().map(|&index| inputs[index].clone()).collect::<Vec<_>>();
        let (known_program_operation, known_regions) = build_known_operation(known_program);
        let known_outputs =
            self.fold_or_residualize(known_program_operation, known_regions, known_inputs.as_slice(), None)?;

        // Emit the residual operation over its sources (i.e., original boundary inputs, fully known outputs, and the
        // residual edges, which trail the fully known outputs among the known-side operation's outputs). The emission
        // is unconditional meaning that a residual program without outputs can still carry effectful residual
        // instructions whose effects must be preserved, and an entirely empty residual program only yields a
        // dead pure operation that the walk's final simplification removes.
        let known_output_count = outputs.iter().filter(|output| output.is_known()).count();
        let known_output = |index: usize| {
            known_outputs.get(index).cloned().ok_or_else(|| {
                ProgramError::MalformedProgram(format!("known program partition produced no output {index}"))
            })
        };
        let residual_inputs = residual_inputs
            .iter()
            .map(|source| match *source {
                ResidualInputSource::UnknownInput(index) | ResidualInputSource::KnownInput(index) => {
                    Ok(inputs[index].clone())
                }
                ResidualInputSource::KnownOutput(index) => known_output(index),
                ResidualInputSource::ResidualEdge(index) => known_output(known_output_count + index),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (residual_program_operation, residual_regions) = build_residual_operation(residual_program);
        let residual_outputs =
            self.residualize(residual_program_operation, residual_regions, residual_inputs.as_slice())?;

        // Reassemble the original outputs from the two operations' outputs.
        outputs
            .iter()
            .map(|source| match source {
                PartialEvaluationOutput::Known(index) => known_outputs.get(*index).cloned().ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "known program partition produced no output for known output {index}",
                    ))
                }),
                PartialEvaluationOutput::Unknown(index) => residual_outputs.get(*index).cloned().ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "residual program partition produced no output for residual output {index}",
                    ))
                }),
            })
            .collect()
    }

    /// Recovers the staged-constant payload of the provided known value `value` through [`Context::resolve`], reporting
    /// a [`ProgramError`] when the known-side [`Context`] cannot resolve the provided value to a program constant.
    /// Higher-order rules use this when they must embed a known value *inside* a nested residual program (e.g., a
    /// folded loop-invariant carry spliced into a rebuilt `scan` body), where only a program constant can represent
    /// it (nested programs cannot reference atoms of the enclosing residual program or of the outer known-side
    /// program). Under an eager known-side context this always succeeds. Under a
    /// [`StagingContext`](crate::StagingContext) it succeeds only for literal-backed values, and the caller must treat
    /// the error as "this rewrite is not available" and fall back to a conservative alternative.
    #[inline]
    pub fn known_constant(&self, value: &C::Value) -> Result<C::Constant, ProgramError> {
        self.state.parent.resolve(value).into_constant().ok_or_else(|| {
            ProgramError::MalformedProgram(
                "a known value crossing into a nested residual program does not resolve to a constant in the active \
                 known-side context"
                    .to_string(),
            )
        })
    }

    /// Returns `true` if every [`Known`](PartialEvaluationInput::Known) residual input and
    /// [`Known`](PartialEvaluationOutput::Known) output of the provided [`PartialEvaluation`] resolves to a program
    /// constant in the known-side [`Context`] of this [`PartialEvaluationContext`] (i.e., if a nested program rebuild
    /// that embeds those knowns as inline program constants through [`Self::known_constant`] can succeed). Under a
    /// staging known-side context, a probe's folds can produce known values that are genuine tracers into the live
    /// trace (e.g., a constant-only chain staged by the fold). Rules that rebuild nested programs from a live context
    /// probe must check this and fall back to a conservative rewrite when it returns `false`.
    #[inline]
    pub fn all_knowns_are_constants(&self, evaluation: &PartialEvaluation<C>) -> bool {
        evaluation.inputs.iter().all(|input| match input {
            PartialEvaluationInput::Known(value) => self.state.parent.resolve(value).is_constant(),
            PartialEvaluationInput::Unknown(_) => true,
        }) && evaluation.outputs.iter().all(|output| match output {
            PartialEvaluationOutput::Known(value) => self.state.parent.resolve(value).is_constant(),
            PartialEvaluationOutput::Unknown(_) => true,
        })
    }

    /// Consumes this [`PartialEvaluationContext`] and finalizes it into a [`PartialEvaluation`] whose outputs are the
    /// provided evaluation values: known outputs fold to their carried values, unknown outputs become the residual
    /// program's outputs in order, and the accumulated residual program is built and simplified. This is the shared
    /// epilogue of every partial-evaluation driver (the program-replay entry points and the closure-driven trace).
    /// Any deferred binding failure is returned first, even if the failed operation's outputs were discarded.
    /// Finalization recovers sole ownership of the accumulated residual state, and so every clone of this context
    /// (e.g., contexts stamped on [`PartialTracer`]s) must have been dropped by the time this is called; otherwise
    /// this returns [`ProgramError::EscapedProgramBuilder`], mirroring [`TracingContext`]'s trace boundary.
    ///
    /// # Parameters
    ///
    ///   - `outputs`: [`PartialEvaluationValue`] of each original output, in original output order.
    pub fn into_evaluation(
        self,
        outputs: Vec<PartialEvaluationValue<C::Value>>,
    ) -> Result<PartialEvaluation<C>, ProgramError> {
        if let Some(error) = self.error() {
            return Err(error);
        }

        // Assemble outputs. Folded values return directly and residual values index the residual program's outputs.
        let mut evaluation_outputs = Vec::with_capacity(outputs.len());
        let mut residual_output_atoms: Vec<AtomId> = Vec::new();
        for output in outputs {
            let materialization = output.materialization();
            match output.into_value() {
                PartialValue::Known(value) => evaluation_outputs.push(PartialEvaluationOutput::Known(value)),
                PartialValue::Unknown(_) => {
                    let PartialValueMaterialization::Variable { residual_atom } = materialization else {
                        return Err(ProgramError::MalformedProgram(
                            "partial evaluation produced an unknown output without a residual atom".to_string(),
                        ));
                    };
                    evaluation_outputs.push(PartialEvaluationOutput::Unknown(residual_output_atoms.len()));
                    residual_output_atoms.push(residual_atom);
                }
            }
        }

        let output_count = residual_output_atoms.len();
        let state = Rc::try_unwrap(self.state).map_err(|_| ProgramError::EscapedProgramBuilder)?;
        let inputs = Rc::try_unwrap(state.inputs).map_err(|_| ProgramError::EscapedProgramBuilder)?.into_inner();
        let builder = Rc::try_unwrap(state.builder).map_err(|_| ProgramError::EscapedProgramBuilder)?.into_inner();
        let program = builder
            .build::<Vec<C::Constant>, Vec<C::Constant>>(
                residual_output_atoms,
                vec![Placeholder; inputs.len()],
                vec![Placeholder; output_count],
            )?
            .into_simplified()?;
        Ok(PartialEvaluation { program, inputs, outputs: evaluation_outputs })
    }

    /// Prepares the inputs of `region` for replay at the root of a fresh residual program (refer to
    /// [`Self::guard_inputs`] for the shared entry contract; the residual program's unknown inputs are supplied
    /// by a separate invocation). Returns one seed value per region input (known values narrowed by the facts that the
    /// entry proves, and unknowns allocated as residual inputs of their supplied types). Known values whose identities
    /// connect, directly or through other known values, to an identity of an unknown input are also retained as
    /// residual inputs, even when replay never consumes them, because they witness the extents that the unknown's
    /// symbolic dimensions take at runtime.
    ///
    /// # Parameters
    ///
    ///   - `region`: Region whose body the caller replays in place of its entry.
    ///   - `inputs`: Known values and the actual types of unknown inputs, in input order.
    pub(super) fn prepare_root_inputs(
        &self,
        region: RegionRef<'_, C::Constant, C::Operation>,
        inputs: &[PartialValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        // Replaying the body removes the entry check of `region`, so the body is specialized at the exact facts that
        // the entry proves about the actual inputs (e.g., an unknown `f32[n]` next to a known `f32[2]`, both entering
        // `f32[n]`, is replayed as `f32[2]`), while the residual entry keeps the supplied unknown types, so that the
        // residual program accepts every value that the source program accepts. The unknown inputs are the residual
        // program's own inputs, supplied by a separate invocation.
        let seed = self.prepare_entry_inputs(
            &region.input_types(),
            inputs
                .iter()
                .map(|input| input.as_known().map(|value| PartialEvaluationValue::known_input(value.clone())))
                .collect(),
            inputs.iter().map(|input| input.r#type().into_owned()).collect(),
            !region.effects().classes().is_empty(),
        )?;

        // A symbolic known value can constrain the extent of an unknown's dimension without fixing it (e.g., a known
        // `ref<f32[n]>` next to an unknown `f32[n]` needs no guard, yet witnesses `n`). Keep such values as ordinary
        // residual inputs, following transitive links through members that carry several identities. Consumers tolerate
        // such unconsumed inputs, including known references under a staging parent, whose partitions drop them from
        // their residual programs.
        let mut identities = seed
            .iter()
            .filter(|input| input.is_unknown())
            .flat_map(|input| input.r#type().identities().map(|(_, identity)| identity.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut retained = vec![false; seed.len()];
        loop {
            let mut changed = false;
            for (index, input) in seed.iter().enumerate() {
                if input.is_known() && !retained[index] {
                    let r#type = input.r#type();
                    if r#type.identities().any(|(_, identity)| identities.contains(identity)) {
                        self.residual_atom_id(input)?;
                        identities.extend(r#type.identities().map(|(_, identity)| identity.clone()));
                        retained[index] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Ok(seed)
    }

    /// Guards the values in `inputs` against `declared_types` before replaying, splitting, or rebuilding a boundary.
    /// Region callers supply the region's input types; operation rules supply the complete boundary types, including
    /// inputs and relationships that no region declares (e.g., a `scan`'s runtime length and its stacked leading axes).
    /// When the types of `inputs` leave identity relationships of the boundary unproven (refer to
    /// [`GuardOperation::for_entry`]), entry guards are staged before anything that the body stages, so that no
    /// known-side effect folds before them. The relationships among known inputs alone are checked first, by a guard
    /// that folds into the known side and whose narrowed outputs replace the known inputs. The remaining relationships
    /// are checked by a guard whose narrowed outputs replace unknown inputs and known inputs whose required
    /// representation changes. Reference identities take precedence over known representations. An unknown input can
    /// connect otherwise independent known classes, so changing a known representation can require the residual check
    /// even without references. A guard with an unknown input stays in the residual program together with its known
    /// witnesses, and its ordered effect defers later ordered known effects. A partial-evaluation rule that splits an
    /// attached region by knownness and binds operations that it rebuilds from the partitions itself (i.e., neither
    /// through [`partially_evaluate_region`](crate::PartialEvaluationDriver::partially_evaluate_region) nor through
    /// [`inline_partitioned_program`](Self::inline_partitioned_program), which both guard their entries) must call this
    /// function on the inputs that it binds those operations over. The returned values replace `inputs` in every
    /// operation that the caller binds in place of the boundary.
    ///
    /// Set `guard_shared_identities` when the unknown inputs are supplied by a separate residual-program invocation
    /// and the body has effects. An identity shared by a known and an unknown input then relates values that only that
    /// invocation supplies. Its entry checks the relationship when it runs, after any effects that partial evaluation
    /// folds into the known side. The guard additionally checks such relationships, even when the input types prove
    /// them, so that those effects wait for the check. Callers choose the flag as follows:
    ///
    ///   - Attached-region inlining from an operation's partial-evaluation rule (i.e., through
    ///     [`partially_evaluate_region`](crate::PartialEvaluationDriver::partially_evaluate_region)) passes `false`:
    ///     the region is inlined within one evaluation, whose unknown values were already checked where they entered
    ///     it, so the identities that they share with known inputs need no additional check.
    ///   - Splitting a `condition` or a `scan`, and [`inline_partitioned_program`](Self::inline_partitioned_program),
    ///     pass `false` for the same reason: their rebuilt operations replace the boundary within one evaluation.
    ///   - [`inline_program`](Self::inline_program) sets the flag when the program has effects: it replays a program
    ///     at the root of the residual program, whose unknown inputs are supplied by a separate invocation.
    ///
    /// # Parameters
    ///
    ///   - `declared_types`: Declared types of the boundary, in input order.
    ///   - `inputs`: Partially evaluated values bound to the boundary, in input order.
    ///   - `guard_shared_identities`: Whether to also guard identities shared by known and unknown inputs,
    ///     to defer effects until a separate residual invocation checks them, as described above.
    ///
    /// # Errors
    ///
    /// Returns an error when the inputs do not refine `declared_types`, or when the boundary needs a guard but this
    /// context's operation family cannot provide one (refer to [`OperationProvider`]).
    #[inline]
    pub fn guard_inputs(
        &self,
        declared_types: &[C::Type],
        inputs: Vec<PartialEvaluationValue<C::Value>>,
        guard_shared_identities: bool,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
        self.prepare_entry_inputs(
            declared_types,
            inputs.into_iter().map(Some).collect(),
            input_types,
            guard_shared_identities,
        )
    }

    /// Prepares one complete entry before replay. Existing values keep their shared materialization state. [`None`]
    /// marks an unallocated root unknown whose supplied type belongs to the residual header. Both entry guards (i.e.,
    /// the one over the known inputs alone and the one over the complete entry that [`Self::plan_entry_guard`] plans)
    /// are requested from the operation family before anything is folded, residualized, or allocated, so that a
    /// rejection leaves this context unchanged.
    ///
    /// # Parameters
    ///
    ///   - `declared_types`: Declared input types of the entry.
    ///   - `inputs`: Entry values in input order, with [`None`] marking root unknowns that are not allocated yet.
    ///   - `input_types`: Actual types of `inputs`, in input order.
    ///   - `guard_shared_identities`: Refer to [`Self::plan_entry_guard`] for information on this argument.
    fn prepare_entry_inputs(
        &self,
        declared_types: &[C::Type],
        mut inputs: Vec<Option<PartialEvaluationValue<C::Value>>>,
        mut input_types: Vec<C::Type>,
        guard_shared_identities: bool,
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        check_count!("input", inputs, declared_types.len(), ProgramError);
        check_count!("input", input_types, inputs.len(), ProgramError);

        // Plan the narrowing of the known members of the entry by the relationships among the known inputs alone.
        // Known values keep their types in the body that partial evaluation replays, so a known symbolic value that
        // such a relationship fixes (e.g., a known `f32[n, m]` next to a known `dimension<2>` entering
        // `[f32[n, m], dimension<m>]`) would otherwise disagree with the values that the body computes from the exact
        // one (e.g., a `zero[m]` of type `f32[2]`). An entry guard over the known members checks those relationships
        // before anything that the body stages. Its outputs replace only members whose type changes, so a deferred
        // guard does not make unchanged known values residual. The guard retains the identities of known references,
        // which cannot be cast. Relationships that involve unknown inputs are left to the complete entry's guard below.
        // No guard is needed when the known types prove every such relationship. Staging or residualizing the guard
        // produces outputs of exactly the types that its operation infers for its non-reference members, while an
        // eager known side supplies exact types, which leave no relationship among known inputs unproven. Planning
        // mutates no state, so that every entry guard is requested before any of them is applied.
        let known = inputs
            .iter()
            .map(|input| input.as_ref().is_some_and(PartialEvaluationValue::is_known))
            .collect::<Vec<_>>();
        let indices = (0..known.len()).filter(|&index| known[index]).collect::<Vec<_>>();
        let known_declared = indices.iter().map(|&index| declared_types[index].clone()).collect::<Vec<_>>();
        let known_types = indices.iter().map(|&index| input_types[index].clone()).collect::<Vec<_>>();
        if let Some((guard, members)) = GuardOperation::for_entry("partial evaluation", &known_declared, &known_types)?
        {
            let member_types = members.iter().map(|&member| known_types[member].clone()).collect::<Vec<_>>();
            let pinned_identities = Self::pinned_identities(member_types.iter().map(|r#type| (false, r#type)));
            let guard = guard.retaining(&member_types, &pinned_identities)?;
            let guard = C::Operation::provide(guard, &member_types.iter().collect::<Vec<_>>())?;
            let output_types = guard.infer_output_types(&member_types, &[])?;
            let output_indices = members
                .iter()
                .filter(|&&member| !known_declared[member].is_reference())
                .map(|&member| indices[member])
                .collect::<Vec<_>>();
            check_count!("output", output_types, output_indices.len(), ProgramError);
            let members = members.into_iter().map(|member| indices[member]).collect::<Vec<_>>();
            let outputs = output_indices.into_iter().zip(output_types).collect::<Vec<_>>();

            // Request the complete entry's guard before the known guard folds or residualizes, so that a family that
            // rejects either guard leaves this context unchanged. The known guard's outputs carry the types that its
            // operation infers, which stand in for the narrowed known inputs in this request. The applied guard is
            // planned again below from the actual narrowed values, because a known guard that remains residual turns
            // the members whose types it changes into unknown values.
            let mut narrowed_types = input_types.clone();
            for (index, r#type) in &outputs {
                narrowed_types[*index] = r#type.clone();
            }
            Self::plan_entry_guard(declared_types, &inputs, &mut narrowed_types, guard_shared_identities)?;

            // Apply the known guard, replacing only the known members whose types it changes.
            let guarded = members.iter().map(|&index| inputs[index].clone().unwrap()).collect::<Vec<_>>();
            let narrowed = self.fold_or_residualize(guard, Vec::new(), &guarded, None)?;
            check_count!("output", narrowed, outputs.len(), ProgramError);
            for ((index, _), output) in outputs.into_iter().zip(narrowed) {
                if inputs[index].as_ref().unwrap().r#type() != output.r#type() {
                    input_types[index] = output.r#type().into_owned();
                    inputs[index] = Some(output);
                }
            }
        }

        // Plan and apply the guard over the complete entry, whose known members are now narrowed.
        let (members, guard) =
            Self::plan_entry_guard(declared_types, &inputs, &mut input_types, guard_shared_identities)?;
        let mut inputs = inputs
            .into_iter()
            .zip(input_types)
            .enumerate()
            .map(|(index, (input, r#type))| input.unwrap_or_else(|| self.unknown_input(r#type, index)))
            .collect::<Vec<_>>();
        let Some(guard) = guard else {
            return Ok(inputs);
        };
        let guarded = members.iter().map(|&index| inputs[index].clone()).collect::<Vec<_>>();
        let output_members =
            members.iter().copied().filter(|&index| !declared_types[index].is_reference()).collect::<Vec<_>>();
        let outputs = self.fold_or_residualize(guard, Vec::new(), &guarded, None)?;
        check_count!("output", outputs, output_members.len(), ProgramError);
        for (index, output) in output_members.into_iter().zip(outputs) {
            if inputs[index].is_unknown() || inputs[index].r#type() != output.r#type() {
                inputs[index] = output;
            }
        }

        Ok(inputs)
    }

    /// Determines the guard over a complete entry without applying it. This function stages, folds, and allocates
    /// nothing, so that [`Self::prepare_entry_inputs`] can request every entry guard from the operation family before
    /// it applies any of them, and a rejected guard leaves the context unchanged. Returns the positions of the guarded
    /// members, in increasing order, together with the guard operation that this context's operation family provides
    /// for them, or [`None`] when the input types leave no relationship of the entry unproven.
    ///
    /// The guard re-checks the known members of every class that an unknown input joins, even though the known-input
    /// guard of [`Self::prepare_entry_inputs`] has already established their relationships among themselves. Dropping
    /// such members is not safe in general: a known member can be the only one that ties a formal identity to the
    /// class (e.g., two known `f32[b]` entering `f32[n]` and `f32[m]`, next to unknowns entering both), and reference
    /// precedence can change the representation of every known member of the class, which only guard outputs carry.
    ///
    /// # Parameters
    ///
    ///   - `declared_types`: Declared input types of the entry.
    ///   - `inputs`: Current entry values in input order, with known members already narrowed among themselves and
    ///     [`None`] marking root unknowns that are not allocated yet.
    ///   - `input_types`: Actual types of `inputs`, in input order. Unallocated root unknowns outside the guard are
    ///     narrowed in place, by the singleton bounds of their own identities only.
    ///   - `guard_shared_identities`: Whether the guard also checks every input that carries an identity which a known
    ///     input and an unknown input share, even when the input types prove its relationships. Callers set it when
    ///     the unknown inputs are supplied by a separate invocation and the entry's body has effects (refer to
    ///     [`Self::guard_inputs`]).
    fn plan_entry_guard(
        declared_types: &[C::Type],
        inputs: &[Option<PartialEvaluationValue<C::Value>>],
        input_types: &mut [C::Type],
        guard_shared_identities: bool,
    ) -> Result<(Vec<usize>, Option<C::Operation>), ProgramError> {
        let mut members = GuardOperation::for_entry("partial evaluation", declared_types, input_types)?
            .map(|(_, members)| members)
            .unwrap_or_default();
        let pinned = Self::pinned_identities(
            inputs
                .iter()
                .zip(input_types.iter())
                .map(|(input, r#type)| (input.as_ref().is_some_and(PartialEvaluationValue::is_known), r#type)),
        );

        if inputs.iter().any(Option::is_none) {
            // Outside guarded members, only an actual identity's own singleton bounds can narrow an unknown.
            // Guarded representations always stay inside the body, so checked unknown headers remain unchanged.
            let refinements = <C::Type as Type>::Refinements::new(declared_types.iter(), input_types.iter())?;
            for (index, (input_type, input)) in input_types.iter_mut().zip(inputs).enumerate() {
                if input.is_none() && !input_type.is_reference() && !members.contains(&index) {
                    *input_type = refinements.refine_actual(input_type, &pinned)?;
                }
            }
        }

        if guard_shared_identities {
            let identities_of = |known: bool| {
                inputs
                    .iter()
                    .zip(input_types.iter())
                    .filter(|(input, _)| input.as_ref().is_some_and(PartialEvaluationValue::is_known) == known)
                    .flat_map(|(_, r#type)| {
                        r#type.identities().map(|(_, identity)| identity.clone()).collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            let (known_identities, unknown_identities) = (identities_of(true), identities_of(false));
            for (index, r#type) in input_types.iter().enumerate() {
                if r#type
                    .identities()
                    .any(|(_, identity)| known_identities.contains(identity) && unknown_identities.contains(identity))
                    && !members.contains(&index)
                {
                    members.push(index);
                }
            }
            members.sort_unstable();
        }

        if members.is_empty() {
            return Ok((members, None));
        }

        let member_types = members.iter().map(|&index| input_types[index].clone()).collect::<Vec<_>>();
        let member_declared_types = members.iter().map(|&index| declared_types[index].clone()).collect();
        let guard =
            GuardOperation::new("partial evaluation", member_declared_types).retaining(&member_types, &pinned)?;
        let guard = C::Operation::provide(guard, &member_types.iter().collect::<Vec<_>>())?;
        Ok((members, Some(guard)))
    }

    /// Returns the identities whose representations an entry guard keeps, in priority order (i.e., those of reference
    /// inputs, known or unknown, because a reference cannot be cast, followed by those of the inputs that `inputs`
    /// marks as pinned). The known-input guard pins nothing beyond references, so that exact facts narrow the known
    /// inputs among themselves. The complete-entry guard pins the known inputs, because a guard that stays residual
    /// turns every member whose type it changes into an unknown value, and pinning keeps such known inputs known.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Whether each input's identities are pinned, paired with its type, in input order.
    fn pinned_identities<'o, I: IntoIterator<Item = (bool, &'o C::Type)>>(inputs: I) -> Vec<<C::Type as Type>::Identity>
    where
        C::Type: 'o,
    {
        let inputs = inputs.into_iter().collect::<Vec<_>>();
        let mut identities = Vec::new();
        for (_, r#type) in inputs
            .iter()
            .filter(|(_, r#type)| r#type.is_reference())
            .chain(inputs.iter().filter(|(known, r#type)| *known && !r#type.is_reference()))
        {
            for (_, identity) in r#type.identities() {
                if !identities.contains(identity) {
                    identities.push(identity.clone());
                }
            }
        }
        identities
    }

    /// Returns the [`AtomId`] of the residual atom that carries `value`, materializing it on first use according to its
    /// [`PartialValueMaterialization`]: an unknown is already a residual variable, a known value becomes an inline
    /// residual constant or a residual input (an [`Undecided`](PartialValueMaterialization::Undecided) value becomes
    /// an input), and the assignment is recorded in the value's shared slot so that every clone reuses it. Known values
    /// with their original type that resolve to the same staged atom of the parent share one residual input.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when an unknown value carries a known materialization,
    /// or when a value placed as a constant does not resolve to a constant in the parent context.
    fn residual_atom_id(&self, value: &PartialEvaluationValue<C::Value>) -> Result<AtomId, ProgramError> {
        // A residual variable is already a residual atom, and an already-materialized known value's shared
        // slot carries the residual atom assigned on first materialization. Every other known value differs
        // only in whether it materializes as an inline constant.
        let constant = match value.materialization() {
            PartialValueMaterialization::Undecided => false,
            PartialValueMaterialization::Input { residual_atom: None } => false,
            PartialValueMaterialization::Input { residual_atom: Some(atom) } => return Ok(atom),
            PartialValueMaterialization::Constant { residual_atom: None } => true,
            PartialValueMaterialization::Constant { residual_atom: Some(atom) } => return Ok(atom),
            PartialValueMaterialization::Variable { residual_atom } => return Ok(residual_atom),
        };

        let known = value.as_known().ok_or_else(|| {
            ProgramError::MalformedProgram(
                "residual materialization marked an unknown value as a known residual".to_string(),
            )
        })?;

        let atom = if constant {
            let constant = self.state.parent.resolve(known).into_constant().ok_or_else(|| {
                ProgramError::MalformedProgram(
                    "residual materialization required a constant payload for a known value that is \
                     not resolvable to a constant in the active known-side context"
                        .to_string(),
                )
            })?;
            let reference_identity =
                known.r#type().is_reference().then(|| self.state.parent.reference_identity(known)).transpose()?;
            let atom = self.state.builder.borrow_mut().add_constant(constant);
            if let Some(key) = reference_identity {
                self.state.constant_reference_identities.borrow_mut().insert(atom, key);
            }
            atom
        } else {
            // A feeder whose type differs from its known-side atom needs its own residual input.
            let staged_atom = match self.state.parent.resolve(known) {
                ValueResolution::Staged(atom) if value.r#type() == known.r#type() => Some(atom),
                _ => None,
            };
            let existing = staged_atom.and_then(|staged| self.state.staged_feeders.borrow().get(&staged).copied());
            if let Some(atom) = existing {
                atom
            } else {
                let atom = self.state.builder.borrow_mut().add_input(value.r#type().into_owned());
                self.state.inputs.borrow_mut().push(PartialEvaluationInput::Known(known.clone()));
                if let Some(staged_atom) = staged_atom {
                    self.state.staged_feeders.borrow_mut().insert(staged_atom, atom);
                }
                atom
            }
        };

        // Record the assignment in the value's shared slot so that every clone of this value reuses the same
        // residual atom instead of materializing the value again.
        value.materialization_slot().set(match constant {
            true => PartialValueMaterialization::Constant { residual_atom: Some(atom) },
            false => PartialValueMaterialization::Input { residual_atom: Some(atom) },
        });

        Ok(atom)
    }
}

impl<C: Context> PartialEvaluationContext<C>
where
    C::Operation:
        PartiallyEvaluatableOperation<C> + PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
{
    /// Internal helper that binds an already converted [`Operation`]. This is the body of [`Context::bind`] for this
    /// context, which only converts its input operation and regions, so that this body is compiled once per context
    /// rather than once per input operation type or way of supplying regions.
    fn bind_operation(
        &self,
        operation: C::Operation,
        regions: AttachedRegions<'_, C::Constant, C::Operation>,
        inputs: &[PartialTracer<C>],
    ) -> Result<Vec<PartialTracer<C>>, ProgramError> {
        // Unwrap the input tracers into context-free partial-evaluation values, dispatch the operation's partial
        // evaluation rule against those, and rewrap the produced values with this context, mirroring how
        // `DifferentiationContext::bind` unwraps to `DifferentiationDual`s and rewraps.
        operation.validate_region_interfaces(&regions.region_interfaces())?;
        let input_values = match self.state.error.borrow().clone() {
            Some(error) => Err(error),
            None => inputs
                .iter()
                .map(|input| {
                    if !Rc::ptr_eq(&self.state.builder, &input.context.state.builder) {
                        return Err(ProgramError::MalformedProgram(
                            "cannot bind a value belonging to another partial-evaluation context; \
                         import known values explicitly"
                                .to_string(),
                        ));
                    }
                    input.value()
                })
                .collect::<Result<Vec<_>, _>>(),
        };
        let error = match input_values {
            Ok(input_values) => {
                let input_values = input_values.into_iter().cloned().collect::<Vec<_>>();
                let driver = RecursivePartialEvaluationDriver { regions: &regions, repeated_residual: false };
                match operation.partially_evaluate(self, &driver, &input_values) {
                    Ok(outputs) => {
                        return Ok(outputs.into_iter().map(|value| PartialTracer::new(self.clone(), value)).collect());
                    }
                    Err(error) => error,
                }
            }
            // A poisoned input means an earlier bind already failed and deferred. Propagate its error.
            Err(error) => error,
        };

        // Retain the first error even when this operation has no outputs or its outputs are discarded. Poison lets
        // infallible operator syntax finish the closure without executing subsequent operations. If output inference
        // also fails, the output arity is unknowable and the error surfaces immediately instead.
        self.state.error.borrow_mut().get_or_insert_with(|| error.clone());
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let region_interfaces = regions.region_interfaces();
        let Ok(output_types) = operation.infer_output_types(input_types.as_slice(), region_interfaces.as_ref()) else {
            return Err(error);
        };

        Ok(output_types
            .into_iter()
            .map(|r#type| PartialTracer::poisoned(self.clone(), error.clone(), r#type))
            .collect())
    }
}

impl<C: Context> Clone for PartialEvaluationContextState<C> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            parent: self.parent.clone(),
            builder: self.builder.clone(),
            inputs: self.inputs.clone(),
            staged_feeders: self.staged_feeders.clone(),
            imported_known_values: self.imported_known_values.clone(),
            constant_reference_identities: self.constant_reference_identities.clone(),
            provenance: self.provenance.clone(),
            reference_placement: self.reference_placement,
            allow_effect_folding: self.allow_effect_folding,
            allow_copy_folding: self.allow_copy_folding,
            defer_ordered_effects: self.defer_ordered_effects.clone(),
            residual_placement: self.residual_placement.clone(),
            error: self.error.clone(),
        }
    }
}

impl<C: Context> Clone for PartialEvaluationContext<C> {
    #[inline]
    fn clone(&self) -> Self {
        Self { state: Rc::clone(&self.state) }
    }
}

impl<C: Context> Domain for PartialEvaluationContext<C> {
    type Type = C::Type;
    type Value = PartialTracer<C>;
    type Constant = C::Constant;
    type Operation = C::Operation;
}

impl<C: Context> Context for PartialEvaluationContext<C>
where
    C::Operation:
        PartiallyEvaluatableOperation<C> + PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
{
    #[inline]
    fn lift(&self, constant: C::Constant) -> Result<PartialTracer<C>, ProgramError> {
        // Lifting a staged constant produces a known value carrying an inline-constant materialization, so that
        // residual work consuming it rebuilds it as a residual-program constant rather than a residual input.
        Ok(PartialTracer::new(self.clone(), PartialEvaluationValue::known_constant(self.state.parent.lift(constant)?)))
    }

    #[inline]
    fn bind<'r, O: Into<C::Operation>, R: Into<AttachedRegions<'r, Self::Constant, Self::Operation>>>(
        &self,
        operation: O,
        regions: R,
        inputs: &[PartialTracer<C>],
    ) -> Result<Vec<PartialTracer<C>>, ProgramError>
    where
        Self::Constant: 'r,
        Self::Operation: 'r,
    {
        self.bind_operation(operation.into(), regions.into(), inputs)
    }

    #[inline]
    fn is_eager(&self) -> bool {
        // A partial-evaluation context is eager exactly when its known-side inner context is: known values are then
        // concrete, so concretizing extractions (e.g., branching on a known predicate) succeed on the known side,
        // while unknown (residual) values never concretize regardless of the inner context.
        self.state.parent.is_eager()
    }

    #[inline]
    fn provenance(&self) -> Provenance {
        // A `PartialEvaluationContext` is a staging boundary for the residual program. It owns provenance state seeded
        // from its parent instead of delegating reads to the (often terminal eager context) known side.
        self.state.provenance.current()
    }

    #[inline]
    fn resolve(&self, value: &PartialTracer<C>) -> ValueResolution<C::Constant> {
        // A known value resolves exactly as the known-side inner context resolves its payload (a constant under an
        // eager inner context, staged for live tracers of an enclosing trace), while an unknown value is opaque: it
        // names a residual program variable whose value does not exist until the residual program runs.
        match &value.state {
            PartialTracerState::Live(value) => match value.value() {
                PartialValue::Known(known) => self.state.parent.resolve(known),
                PartialValue::Unknown(_) => ValueResolution::Opaque,
            },
            PartialTracerState::Poison { .. } => ValueResolution::Opaque,
        }
    }

    fn reference_identity(&self, value: &PartialTracer<C>) -> Result<Option<ReferenceIdentity>, ProgramError> {
        // The default implementation of this function recovers only runtime identities from a value or its resolved
        // constant. Partial evaluation also needs the parent's symbolic identities for known references and the
        // residual builder's allocation identities for unknown references, which resolve as opaque values. This
        // override follows those identities through aliases and checks that the tracer belongs to the correct
        // underlying residual builder.
        if !Rc::ptr_eq(&self.state.builder, &value.context().state.builder) {
            return Ok(None);
        }

        // Resolve through the parent for known values and through the residual builder for unknown values. Known input
        // feeders and materialized constants retain their parent identities. Inherited capture constants without
        // recorded parent identities remain unresolved; querying must not lift constants or invent identities.
        let value = value.value()?;
        if !value.r#type().is_reference() {
            return Ok(None);
        }
        match value.value() {
            PartialValue::Known(known) => self.state.parent.reference_identity(known),
            PartialValue::Unknown(_) => {
                let PartialValueMaterialization::Variable { residual_atom } = value.materialization() else {
                    unreachable!("unknown values always carry a residual variable")
                };
                let builder = self.state.builder.borrow();
                let (root, constant) = builder.resolve_reference(residual_atom)?;
                if let Some(key) = self.state.constant_reference_identities.borrow().get(&root) {
                    return Ok(*key);
                }
                if let Some(constant) = constant {
                    return Ok(if constant.capture_index().is_some() {
                        None
                    } else {
                        constant.reference_id().map(ReferenceIdentity::Runtime)
                    });
                }
                if let Some(index) = builder.input_ids().iter().position(|input| *input == root)
                    && let PartialEvaluationInput::Known(known) = &self.state.inputs.borrow()[index]
                {
                    return self.state.parent.reference_identity(known);
                }
                builder.reference_identity(residual_atom, Rc::as_ptr(&self.state.builder) as usize)
            }
        }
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

/// State held by [`PartialEvaluationContext`], shallowly copied only when one clone changes its configuration.
struct PartialEvaluationContextState<C: Context> {
    /// Parent context in which known operations are evaluated or staged. An `Rc` shares the exact parent object across
    /// clones and deferred siblings instead of cloning `C`, whose `Clone` implementation need not preserve object
    /// identity. Imports compare these shared allocations to verify that a value comes from the same parent, even
    /// when the parent cannot resolve the value's identity. Independently constructed contexts have distinct parent
    /// allocations, while deferred siblings share the parent but build separate residual programs.
    parent: Rc<C>,

    /// [`ProgramBuilder`] accumulating the residual program's [`Atom`](crate::Atom)s and
    /// [`Instruction`](crate::Instruction)s. Shared across clones of this context (and held behind a [`RefCell`] for
    /// interior mutability) for the same reason that [`TracingContext`] shares its builder (i.e., values stamped with
    /// cloned contexts must keep accumulating into the _same_ residual program).
    builder: Rc<RefCell<ProgramBuilder<C::Constant, C::Operation>>>,

    /// Describes where each residual program input comes from, in input order, and is shared alongside the builder.
    inputs: Rc<RefCell<Vec<PartialEvaluationInput<C::Value>>>>,

    /// Map that is used for deduplication of residual _input_ feeders by the known value's _staged_ identity
    /// (i.e., the outer program [`Atom`](crate::Atom) a known value names when it [`resolve`](Context::resolve)s as a
    /// [`Staged`](ValueResolution::Staged) instance in a staging known-side context), mapping the staged atom to the
    /// residual input already created for it. This complements the per-value shared [`PartialValueMaterialization`]
    /// slots along the axis that value-identity deduplication cannot reach: two _distinct_ known values (with distinct
    /// slots) naming the same outer atom collapse to one residual input, even when rule-produced. It holds only under a
    /// _staging_ known-side context because an eager context resolves knowns as [`Constant`](ValueResolution::Constant)
    /// rather than [`Staged`](ValueResolution::Staged), and so nothing is ever recorded in that case, and inline
    /// constants are excluded because they carry no staged identity.
    staged_feeders: Rc<RefCell<HashMap<AtomId, AtomId>>>,

    /// Cache containing known values imported from sibling contexts keyed by the address of their source
    /// materialization slot. Each import needs a slot in this context because source atom identifiers belong to a
    /// different residual builder; repeated imports reuse that slot. Retaining the source slot prevents its address
    /// from being reused for another value while the cache entry exists. Clones share the cache alongside the builder.
    imported_known_values:
        Rc<RefCell<HashMap<usize, (Rc<Cell<PartialValueMaterialization>>, PartialEvaluationValue<C::Value>)>>>,

    /// Maps materialized reference constants to their identities in the parent context. Residual uses of those
    /// constants must retain the same allocation identity, but constants have no entry in the input descriptors from
    /// which to recover it. A stored [`None`] value records that the parent identity is unresolved, preventing fallback
    /// to a misleading identity in the residual builder. Clones share this map alongside the builder.
    constant_reference_identities: Rc<RefCell<HashMap<AtomId, Option<ReferenceIdentity>>>>,

    /// Active [`ProvenanceState`] that residual [`Instruction`](crate::Instruction)s snapshot.
    /// [`PartialEvaluationContext`]s are staging boundaries (i.e., they own the residual [`ProgramBuilder`] and emit
    /// into it directly), and so they own provenance state exactly like tracing contexts instead of delegating reads
    /// to their known-side parents, which are often terminal eager contexts that would erase source provenance from
    /// every residual program. The state is seeded from the parent context's current provenance at construction and
    /// shared across clones.
    provenance: Rc<ProvenanceState>,

    /// Specifies whether known reference operations execute or remain residual when the parent is eager.
    /// Specialization retains these operations so they observe state when the specialized program is called.
    reference_placement: ReferencePlacement,

    /// Specifies whether effectful operations with known inputs may run in the parent context. Deferred sibling
    /// contexts disable this so that every residual call performs its own effects, including allocations with known
    /// initial values. Pure known work can still fold; reference placement and previously deferred ordered effects
    /// can further restrict folding.
    allow_effect_folding: bool,

    /// Specifies whether operations whose results must have storage of their own for every execution (e.g., a
    /// placement that forces a copy) may fold when their inputs are known. Specialization disables this, because it
    /// produces a residual program that is executed many times, and folding would make the copy once and return the
    /// same storage from every execution. A single evaluation (e.g., linearization) keeps it enabled.
    allow_copy_folding: bool,

    /// Specifies whether ordered effects must remain residual to preserve execution order. Clones share this flag so
    /// that nested operations cannot move effects ahead of already deferred work. During replay with per-reference
    /// ordering, each instruction receives a separate flag initialized from its conflicts with earlier deferred work;
    /// the reference sets themselves remain local to that replay.
    defer_ordered_effects: Rc<Cell<bool>>,

    /// Residual placement applied by partitions that split rules construct through
    /// [`PartialEvaluationDriver::partition_program`], if a policy was set. Use
    /// [`PartialEvaluationContext::with_residual_policy`] or [`PartialEvaluationContext::with_rounded_residual_policy`]
    /// to configure it.
    residual_placement: Option<Rc<dyn ResidualPlacement<C::Constant, C::Operation>>>,

    /// First binding error retained for finalization, even if the failed operation has no outputs or its poisoned
    /// outputs are discarded. Once set, later binds propagate poison without executing operations. Clones share the
    /// error so a failure in nested work cannot be lost when returning to the enclosing computation.
    error: Rc<RefCell<Option<ProgramError>>>,
}

/// State carried by a [`PartialTracer`] that indicates whether this tracer is _live_ and has a corresponding
/// [`PartialEvaluationValue`], or a *poison* recording an error that a failed [`bind`](Context::bind) deferred
/// mirroring [`Tracer`](crate::Tracer)'s poison state. Because the closures driven through a
/// [`PartialEvaluationContext`] use infallible operator sugar with no deferral point of their own,
/// [`bind`](Context::bind) turns its errors into poisoned outputs (and propagates poison from inputs to outputs), so
/// the original error surfaces as a plain `Err` at the evaluation boundary instead of panicking mid-closure. The
/// context also retains the first error independently of these outputs and skips subsequent operations. Unlike
/// [`Tracer`](crate::Tracer)'s poison, the deferred [`ProgramError`] itself is carried, so boundaries report the
/// original failure rather than a generic poison error.
#[derive(Clone)]
pub(crate) enum PartialTracerState<C: Context> {
    /// The corresponding [`PartialTracer`] is _live_ and has a corresponding [`PartialEvaluationValue`].
    Live(PartialEvaluationValue<C::Value>),

    /// The corresponding [`PartialTracer`] has been _poisoned_, meaning that it corresponds to an error and
    /// will propagate that error wherever it is used (i.e., it will _poison_ those corresponding downstream
    /// [`PartialTracer`]s too).
    Poison {
        /// [`ProgramError`] that the failed bind deferred.
        error: ProgramError,

        /// [`Type`] of the output the failed bind would have produced.
        r#type: C::Type,
    },
}

/// Value flowing through [`PartialEvaluationContext`]s. This is a [`PartialEvaluationValue`] stamped with the context
/// it flows through, so that closures and transform interpreters can drive partial evaluation directly (it is the
/// closure-facing counterpart of the program-replay driver behind [`Program::partially_evaluate_in_context`]). A known
/// [`PartialTracer`] carries a concrete known-side value (i.e., a concrete value under an eager known-side inner
/// context, and a [`Tracer`](crate::Tracer) into the enclosing trace under a staging one), so concretizing extractions
/// such as [`Concretizable::concretize`](crate::Concretizable::concretize) succeed on it exactly when they succeed on
/// the carried value. This is what lets host control flow branch on known values while partial evaluation is in
/// progress. An unknown [`PartialTracer`] names a residual program variable and carries only its type.
#[derive(Clone)]
pub struct PartialTracer<C: Context> {
    /// [`PartialEvaluationContext`] this value flows through, used to dispatch [`Operation`]s that involve it.
    context: PartialEvaluationContext<C>,

    /// [`PartialTracerState`] of this [`PartialTracer`].
    state: PartialTracerState<C>,
}

impl<C: Context> PartialTracer<C> {
    /// Creates a new live [`PartialTracer`] from a context-free [`PartialEvaluationValue`] and the
    /// [`PartialEvaluationContext`] it flows through.
    #[inline]
    pub fn new(context: PartialEvaluationContext<C>, value: PartialEvaluationValue<C::Value>) -> Self {
        Self { context, state: PartialTracerState::Live(value) }
    }

    /// Creates a poisoned [`PartialTracer`] deferring the provided error. Refer to the documentation of
    /// [`PartialTracerState`] for more information.
    #[inline]
    fn poisoned(context: PartialEvaluationContext<C>, error: ProgramError, r#type: C::Type) -> Self {
        Self { context, state: PartialTracerState::Poison { error, r#type } }
    }

    /// Returns the [`PartialEvaluationContext`] this value flows through.
    #[inline]
    pub fn context(&self) -> &PartialEvaluationContext<C> {
        &self.context
    }

    /// Returns the underlying context-free [`PartialEvaluationValue`], or the deferred error if this value
    /// is poisoned.
    #[inline]
    pub fn value(&self) -> Result<&PartialEvaluationValue<C::Value>, ProgramError> {
        match &self.state {
            PartialTracerState::Live(value) => Ok(value),
            PartialTracerState::Poison { error, .. } => Err(error.clone()),
        }
    }

    /// Consumes this value and returns the underlying context-free [`PartialEvaluationValue`], or the deferred error
    /// if this value is poisoned.
    #[inline]
    pub fn into_value(self) -> Result<PartialEvaluationValue<C::Value>, ProgramError> {
        match self.state {
            PartialTracerState::Live(value) => Ok(value),
            PartialTracerState::Poison { error, .. } => Err(error),
        }
    }
}

// `PartialTracer` equality is *value identity* and not payload equality. Two values are equal if and only if they are
// clones of one logical partial-evaluation value (witnessed by sharing one materialization slot). Two values that would
// evaluate to equal payloads but were produced separately are considered unequal, which is the conservative answer that
// analyses comparing flowing values need (mirroring `Tracer`'s staging-identity `PartialEq`).
impl<C: Context> PartialEq for PartialTracer<C> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.state, &other.state) {
            (PartialTracerState::Live(left), PartialTracerState::Live(right)) => {
                Rc::ptr_eq(left.materialization_slot(), right.materialization_slot())
            }
            _ => {
                // Poisoned values never compare equal: equality answers identity questions for analyses such as the
                // loop-invariance probes, and a deferred error has no identity to assert.
                false
            }
        }
    }
}

impl<C: Context> Debug for PartialTracer<C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.state {
            PartialTracerState::Live(value) => formatter.debug_struct("PartialTracer").field("value", value).finish(),
            PartialTracerState::Poison { error, r#type } => {
                formatter.debug_struct("PartialTracer").field("error", error).field("type", r#type).finish()
            }
        }
    }
}

impl<C: Context> Display for PartialTracer<C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match &self.state {
            PartialTracerState::Live(value) => value,
            PartialTracerState::Poison { r#type, .. } => return write!(formatter, "<poison:{}>", r#type),
        };
        match (value.value(), value.materialization()) {
            (PartialValue::Known(value), _) => write!(formatter, "{value}"),
            (PartialValue::Unknown(_), PartialValueMaterialization::Variable { residual_atom }) => {
                write!(formatter, "{residual_atom}")
            }
            (PartialValue::Unknown(r#type), _) => write!(formatter, "<unknown:{}>", r#type),
        }
    }
}

impl<C: Context> Typed for PartialTracer<C> {
    type Type = C::Type;

    #[inline]
    fn r#type(&self) -> Cow<'_, C::Type> {
        match &self.state {
            PartialTracerState::Live(value) => value.r#type(),
            PartialTracerState::Poison { r#type, .. } => Cow::Borrowed(r#type),
        }
    }
}

impl<C: Context> Parameter for PartialTracer<C> {}

impl<C: Context> Value for PartialTracer<C> {
    type Dispatch = ValueDomainDispatch;
    type Domain = PartialEvaluationContext<C>;

    #[inline]
    fn domain(&self) -> PartialEvaluationContext<C> {
        self.context().clone()
    }

    #[inline]
    fn relocatable_type(&self) -> Option<C::Type> {
        // Linearization can explicitly declare a known value at its relocatable type. It stays movable under that
        // declaration. A different staged declaration constrains the value, as does a residual variable.
        let value = self.value().ok()?;
        let declaration = value.as_known()?.relocatable_type()?;
        value.declared_type().is_none_or(|declared| declared == &declaration).then_some(declaration)
    }
}

impl<C: Context, T: Type> ValueProjection<T> for PartialTracer<C>
where
    for<'t> &'t T: TryFrom<&'t C::Type, Error = TypeError>,
{
    type Projected = ProjectedValue<T, Self>;
    type ProjectedRef<'v>
        = ProjectedValue<T, &'v Self>
    where
        Self: 'v,
        T: 'v;

    #[inline]
    fn from_projected(value: Self::Projected) -> Self {
        value.into_value()
    }

    #[inline]
    fn projected<'v>(&'v self) -> Result<Self::ProjectedRef<'v>, TypeError>
    where
        T: 'v,
    {
        Ok(ProjectedValue::new(self, <&T>::try_from(self.r#type().as_ref())?.clone()))
    }

    #[inline]
    fn into_projected(self) -> Result<Self::Projected, TypeError> {
        let r#type = <&T>::try_from(self.r#type().as_ref())?.clone();
        Ok(ProjectedValue::new(self, r#type))
    }

    #[inline]
    fn projected_relocatable_type(&self) -> Option<T> {
        <&T>::try_from(&self.relocatable_type()?).ok().cloned()
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;
    use std::fmt::Debug;
    use std::rc::Rc;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReference, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArrayType, DataType, Dimension, DimensionBounds, DimensionError, DimensionType,
        DimensionValue, DimensionVariable, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding,
    };
    use crate::captures::CaptureReference;
    use crate::contexts::{Context, EagerContext, StagingContext, ValueResolution};
    use crate::interpretation::{InterpretableOperation, InterpretationDriver};
    use crate::macros::impl_guardless_operation;
    use crate::operations::{
        AddOperation, AssertOperation, CallOperation, ConditionOperation, CustomCallOperation, DimensionAddOperation,
        DimensionSizeOperation, DimensionSubOperation, LinearCallOperation, MulOperation, NegOperation, PlaceOperation,
        PrintOperation, ReferenceAddUpdateOperation, ReferenceNewOperation, ReferenceReadOperation,
        ReferenceSwapOperation, ReferenceWriteOperation, RematerializeOperation, SubOperation, WhileOperation, Zero,
        ZeroOperation,
    };
    use crate::parameters::Placeholder;
    use crate::partial::evaluations::PartialEvaluation;
    use crate::partial::residuals::{
        NoStorage, ResidualCandidate, ResidualDecision, ResidualPolicy, ResidualRejection,
    };
    use crate::partial::tests::{
        TestCapture, TestCaptureOperation, TestOperation, TestValue, reference_ordering_program,
        replay_reference_ordering_program,
    };
    use crate::partial::values::{
        PartialEvaluationInput, PartialEvaluationOutput, PartialEvaluationValue, PartialValue,
        PartialValueMaterialization,
    };
    use crate::programs::{
        AtomId, Concretizable, EffectClass, EffectClasses, Effects, InstructionId, Operation, ProgramBuilder,
        ProgramError, Provenance, ProvenanceScope, ReferenceError, ReferenceIdentity, ReferenceType, RegionInterface,
        RegionSlot, TypeError, Typed, TypedProgram, ValueDirectDispatch,
    };
    use crate::tests::{TestArrayContext, TestArrayTracingContext, TestOrderedStateOperation, TestRegionOperation};
    use crate::tracing::TracingContext;

    use super::*;

    /// Returns a residual policy over [`ArrayIrType`] that recomputes every residual.
    fn save_nothing() -> ResidualPolicyReference<ArrayIrType> {
        struct SaveNothing;

        impl ResidualPolicy<ArrayIrType> for SaveNothing {
            type Storage = NoStorage;

            fn name(&self) -> &str {
                "save_nothing"
            }

            fn classify(
                &self,
                _candidate: &ResidualCandidate<'_, ArrayIrType>,
            ) -> Result<ResidualDecision<NoStorage>, ResidualRejection> {
                Ok(ResidualDecision::Recompute)
            }
        }

        ResidualPolicyReference::new(SaveNothing)
    }

    #[test]
    fn test_partial_evaluation_context_new() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        assert_eq!(context.reference_placement(), ReferencePlacement::Execute);
        assert!(context.allow_effect_folding());
        assert!(context.allow_copy_folding());
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert!(context.state.inputs.borrow().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_clone() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let builder_owners = Rc::strong_count(&context.state.builder);
        let cloned = context.clone();
        assert!(Rc::ptr_eq(&context.state, &cloned.state));
        assert_eq!(Rc::strong_count(&context.state.builder), builder_owners);

        let configured = cloned.with_reference_placement(ReferencePlacement::Stage);
        assert!(!Rc::ptr_eq(&context.state, &configured.state));
        assert_eq!(context.reference_placement(), ReferencePlacement::Execute);
        assert_eq!(configured.reference_placement(), ReferencePlacement::Stage);
        assert!(Rc::ptr_eq(&context.state.parent, &configured.state.parent));
        assert!(Rc::ptr_eq(&context.state.builder, &configured.state.builder));
        assert!(Rc::ptr_eq(&context.state.inputs, &configured.state.inputs));
        assert!(Rc::ptr_eq(&context.state.staged_feeders, &configured.state.staged_feeders));
        assert!(Rc::ptr_eq(&context.state.imported_known_values, &configured.state.imported_known_values));
        assert!(Rc::ptr_eq(
            &context.state.constant_reference_identities,
            &configured.state.constant_reference_identities
        ));
        assert!(Rc::ptr_eq(&context.state.provenance, &configured.state.provenance));
        assert!(Rc::ptr_eq(&context.state.defer_ordered_effects, &configured.state.defer_ordered_effects));
        assert!(Rc::ptr_eq(&context.state.error, &configured.state.error));
    }

    #[test]
    fn test_partial_evaluation_context_with_reference_placement() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let input = context.unknown_input(ArrayType::scalar(DataType::F32).into(), 0);
        let configured = context.clone().with_reference_placement(ReferencePlacement::Stage);
        assert_eq!(context.reference_placement(), ReferencePlacement::Execute);
        assert_eq!(configured.reference_placement(), ReferencePlacement::Stage);
        let restored = configured.clone().with_reference_placement(ReferencePlacement::Execute);
        assert_eq!(restored.reference_placement(), ReferencePlacement::Execute);
        assert_eq!(configured.reference_placement(), ReferencePlacement::Stage);
        // Reconfiguration shares the accumulated residual state rather than starting a fresh program.
        let outputs = configured.residualize(ReferenceNewOperation::new(), Vec::new(), &[input]).unwrap();
        drop((context, configured));
        let evaluation = restored.into_evaluation(outputs).unwrap();
        assert_eq!(evaluation.inputs, vec![PartialEvaluationInput::Unknown(0)]);
        assert_eq!(evaluation.program.instructions().len(), 1);
        let outputs = evaluation
            .interpret(&EagerContext::new(), &[TestValue::Array(Array::scalar(3.0_f32).unwrap())])
            .unwrap();
        assert!(
            matches!(&outputs[0], TestValue::Reference(reference) if reference.read() == Ok(Array::scalar(3.0_f32).unwrap())),
        );
    }

    #[test]
    fn test_partial_evaluation_context_with_allow_effect_folding() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let input = context.unknown_input(ArrayType::scalar(DataType::F32).into(), 0);
        let configured = context.clone().with_allow_effect_folding(false);
        assert!(context.allow_effect_folding());
        assert!(!configured.allow_effect_folding());
        let restored = configured.clone().with_allow_effect_folding(true);
        assert!(restored.allow_effect_folding());
        assert!(!configured.allow_effect_folding());
        // Enabling folding again must restore behavior, while preserving the previously created residual input.
        let initial = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2.0_f32).unwrap()));
        let allocated = restored
            .fold_or_residualize(ReferenceNewOperation::new(), Vec::new(), std::slice::from_ref(&initial), None)
            .unwrap();
        assert!(
            matches!(allocated[0].as_known(), Some(TestValue::Reference(reference)) if reference.read() == Ok(Array::scalar(2.0_f32).unwrap())),
        );
        let deferred =
            configured.fold_or_residualize(ReferenceNewOperation::new(), Vec::new(), &[initial], None).unwrap();
        assert!(deferred[0].is_unknown());
        drop((configured, restored));
        let evaluation = context.into_evaluation(vec![input, deferred[0].clone()]).unwrap();
        assert_eq!(evaluation.inputs.len(), 2);
        let outputs = evaluation
            .interpret(&EagerContext::new(), &[TestValue::Array(Array::scalar(5.0_f32).unwrap())])
            .unwrap();
        assert_eq!(outputs[0], TestValue::Array(Array::scalar(5.0_f32).unwrap()));
        assert!(
            matches!(&outputs[1], TestValue::Reference(reference) if reference.read() == Ok(Array::scalar(2.0_f32).unwrap())),
        );
    }

    #[test]
    fn test_partial_evaluation_context_with_allow_copy_folding() {
        // Contexts allow copies to fold by default. A configured context keeps its setting, existing clones keep
        // theirs, and deferred siblings inherit it.
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let configured = context.clone().with_allow_copy_folding(false);
        assert!(context.allow_copy_folding());
        assert!(!configured.allow_copy_folding());
        assert!(configured.allow_effect_folding());
        assert!(Rc::ptr_eq(&context.state.builder, &configured.state.builder));
        assert!(!configured.clone().allow_copy_folding());
        assert!(!configured.deferred_sibling().allow_copy_folding());
        assert!(context.deferred_sibling().allow_copy_folding());
        let restored = configured.clone().with_allow_copy_folding(true);
        assert!(restored.allow_copy_folding());
        assert!(!configured.allow_copy_folding());
    }

    #[test]
    fn test_partial_evaluation_context_with_residual_policy() {
        // Contexts carry no residual policy by default. Configured contexts carry theirs into clones and deferred
        // siblings, while existing clones keep their own configuration.
        let policy = save_nothing();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let configured = context.clone().with_residual_policy(&policy);
        assert!(context.residual_placement().is_none());
        assert!(configured.residual_placement().is_some());
        assert!(configured.clone().residual_placement().is_some());
        assert!(configured.deferred_sibling().residual_placement().is_some());

        // The carried residual placement follows the policy: `f(x, t) = -x * t` with `x` known recomputes
        // the negation in the residual program instead of saving it.
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let t = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let negated = builder
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![x], None)
            .unwrap()[0];
        let product = builder
            .add_instruction(ArrayOperation::from(MulOperation::new()), Vec::new(), vec![negated, t], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let planned = configured
            .residual_placement()
            .unwrap()
            .place_residuals(program.partition(&[true, false]).unwrap(), None)
            .unwrap();
        assert_eq!(
            planned.residual_program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = neg %1
                    %3:f32[] = mul %2 %0
                in (%3)"},
        );
    }

    #[test]
    fn test_partial_evaluation_context_with_rounded_residual_policy() {
        let policy = save_nothing();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let configured = context.clone().with_rounded_residual_policy(&policy, |_: &ArrayIrType| None);
        assert!(context.residual_policy().is_none());
        assert_eq!(configured.residual_policy(), Some(&policy));
        assert!(configured.residual_rounding_type().is_some());
        assert!(configured.clone().residual_rounding_type().is_some());
        let sibling = configured.deferred_sibling();
        assert_eq!(sibling.residual_policy(), Some(&policy));
        assert_eq!(sibling.residual_rounding_type(), configured.residual_rounding_type());

        // Replacing a rounded placement with an ordinary policy affects only the returned context.
        let plain = configured.clone().with_residual_policy(&policy);
        assert_eq!(plain.residual_rounding_type(), None);
        assert!(configured.residual_rounding_type().is_some());
    }

    #[test]
    fn test_partial_evaluation_context_without_residual_policy() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_residual_policy(&save_nothing());
        let without_policy = context.clone().without_residual_policy();
        assert!(without_policy.residual_placement().is_none());
        assert!(without_policy.deferred_sibling().residual_placement().is_none());
        assert!(context.residual_placement().is_some());
    }

    #[test]
    fn test_partial_evaluation_context_with_defer_ordered_effects() {
        // Clones share their ordered-effect deferral, while a context with its own deferral no longer does.
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let detached = context.clone().with_defer_ordered_effects(true);
        assert!(!context.defer_ordered_effects());
        assert!(detached.defer_ordered_effects());
        context.clone().state.defer_ordered_effects.set(true);
        assert!(context.defer_ordered_effects());
        let detached = context.clone().with_defer_ordered_effects(false);
        assert!(!detached.defer_ordered_effects());
        assert!(context.defer_ordered_effects());
    }

    #[test]
    fn test_partial_evaluation_context_deferred_sibling() {
        let parent = TracingContext::<TestValue, TestOperation>::new();
        let source = PartialEvaluationContext::new(parent.clone());
        let context = source.deferred_sibling();
        assert!(Rc::ptr_eq(&source.state.parent, &context.state.parent));
        assert!(Rc::ptr_eq(&context.state.parent, &context.clone().state.parent));
        assert!(!Rc::ptr_eq(&source.state.builder, &context.state.builder));
        assert!(!Rc::ptr_eq(&source.state.parent, &PartialEvaluationContext::new(parent.clone()).state.parent));
        let zero = context.lift(TestValue::Array(Array::scalar(0.0_f32).unwrap())).unwrap();
        let allocated = context.bind(ReferenceNewOperation::new(), Vec::new(), std::slice::from_ref(&zero)).unwrap();
        assert!(allocated[0].value().unwrap().is_unknown());
        assert!(parent.builder().borrow().instructions().is_empty());

        // Pure known work can still execute in the parent after a residual effect.
        let folded = context.clone().bind(AddOperation::new(), Vec::new(), &[zero.clone(), zero]).unwrap();
        assert!(folded[0].value().unwrap().is_known());
        assert_eq!(parent.builder().borrow().instructions().len(), 1);
        assert_eq!(context.state.builder.borrow().instructions().len(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_deferred_sibling_preserves_reference_placement() {
        let source = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_reference_placement(ReferencePlacement::Stage);
        let target = source.deferred_sibling();
        assert_eq!(target.reference_placement(), ReferencePlacement::Stage);
        let reference = ArrayReference::new(Array::vector(vec![1.0_f32, 2.0]).unwrap());
        let source_reference = source.lift(TestValue::Reference(reference)).unwrap();
        let target_reference = target.import_known(&source_reference).unwrap();
        let viewed = target
            .bind(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }]),
                Vec::new(),
                &[target_reference],
            )
            .unwrap();
        assert!(viewed[0].value().unwrap().is_unknown());
        assert_eq!(target.state.builder.borrow().instructions().len(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_parent() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        assert_eq!(
            context.parent().bind(
                AddOperation::new(),
                Vec::new(),
                &[Array::scalar(1.0).unwrap(), Array::scalar(2.0).unwrap()]
            ),
            Ok(vec![Array::scalar(3.0).unwrap()]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_residual_policy() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        assert_eq!(context.residual_policy(), None);
        let policy = save_nothing();
        let configured = context.clone().with_residual_policy(&policy);
        let cloned = configured.clone();
        let sibling = configured.deferred_sibling();
        assert_eq!(configured.residual_policy(), Some(&policy));
        assert_eq!(cloned.residual_policy(), Some(&policy));
        assert_eq!(sibling.residual_policy(), Some(&policy));
        assert_eq!(configured.without_residual_policy().residual_policy(), None);
        assert_eq!(cloned.residual_policy(), Some(&policy));
        assert_eq!(sibling.residual_policy(), Some(&policy));
        assert_eq!(context.residual_policy(), None);
    }

    #[test]
    fn test_partial_evaluation_context_error() {
        // The first binding failure is retained, and clones share it.
        let frozen = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        assert_eq!(frozen.freeze(), Ok(Array::scalar(1.0_f32).unwrap()));
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        assert_eq!(context.error(), None);
        let reference = context.lift(TestValue::Reference(frozen)).unwrap();
        drop(context.clone().bind(ReferenceReadOperation::new(), Vec::new(), &[reference]).unwrap());
        let error = context.error().unwrap();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
    }

    #[test]
    fn test_partial_evaluation_context_import_known() {
        let parent = TracingContext::<TestValue, TestOperation>::new();
        let source = PartialEvaluationContext::new(parent.clone());
        let target = source.deferred_sibling();
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let known =
            PartialTracer::new(source.clone(), PartialEvaluationValue::known(parent.input(scalar_type.clone())));
        source
            .residualize(
                ArrayOperation::Add(AddOperation::new()),
                Vec::new(),
                &[known.value().unwrap().clone(), known.value().unwrap().clone()],
            )
            .unwrap();
        assert!(matches!(
            known.value().unwrap().materialization(),
            PartialValueMaterialization::Input { residual_atom: Some(_) },
        ),);
        let imported = target.import_known(&known).unwrap();
        assert_eq!(
            imported.value().unwrap().materialization(),
            PartialValueMaterialization::Input { residual_atom: None },
        );
        assert_eq!(target.import_known(&imported).unwrap(), imported);

        let configured = target.clone().with_reference_placement(ReferencePlacement::Stage);
        let imported_again = configured.import_known(&known).unwrap();
        assert!(Rc::ptr_eq(
            imported.value().unwrap().materialization_slot(),
            imported_again.value().unwrap().materialization_slot(),
        ));

        let reference = parent.input(ReferenceType::new(ArrayType::scalar(DataType::F32)).into());
        let known_reference = PartialTracer::new(source.clone(), PartialEvaluationValue::known(reference));
        let imported_reference = target.import_known(&known_reference).unwrap();
        assert_eq!(target.reference_identity(&imported_reference), source.reference_identity(&known_reference));

        let unknown = PartialTracer::new(source.clone(), source.unknown_input(scalar_type.clone(), 0));
        assert!(matches!(target.import_known(&unknown), Err(ProgramError::MalformedProgram(message))
            if message == "cannot import an unknown value from another partial-evaluation context",),);
        let other_parent = TracingContext::<TestValue, TestOperation>::new();
        let foreign = PartialTracer::new(
            PartialEvaluationContext::new(other_parent.clone()),
            PartialEvaluationValue::known(other_parent.input(scalar_type)),
        );
        assert!(matches!(target.import_known(&foreign), Err(ProgramError::MalformedProgram(message))
            if message == "cannot import a value from a partial-evaluation context with a different parent context",),);

        // Binding a foreign value cannot reinterpret its atom identifier in this builder, including in release builds.
        let poisoned =
            target.bind(ArrayOperation::Add(AddOperation::new()), Vec::new(), &[known.clone(), known]).unwrap();
        assert!(matches!(poisoned[0].value(), Err(ProgramError::MalformedProgram(message))
            if message == "cannot bind a value belonging to another partial-evaluation context; import known values explicitly",),);
        assert!(target.state.builder.borrow().instructions().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_import_known_deduplicates_eager_inputs() {
        let source = PartialEvaluationContext::new(TestArrayContext::new());
        let target = source.deferred_sibling();
        let input =
            PartialTracer::new(source.clone(), PartialEvaluationValue::known_input(Array::scalar(3.0).unwrap()));
        let first = target.import_known(&input).unwrap();
        let second = target.import_known(&input).unwrap();
        assert_eq!(first, second);
        let outputs = target
            .residualize(
                AddOperation::new(),
                Vec::new(),
                &[first.value().unwrap().clone(), second.value().unwrap().clone()],
            )
            .unwrap();
        drop(first);
        drop(second);
        let evaluation = target.into_evaluation(outputs).unwrap();
        assert_eq!(evaluation.inputs(), &[PartialEvaluationInput::Known(Array::scalar(3.0).unwrap())]);
        assert_eq!(evaluation.program().inputs().count(), 1);
        assert_eq!(evaluation.interpret(source.parent(), &[]), Ok(vec![Array::scalar(6.0).unwrap()]));
    }

    #[test]
    fn test_partial_evaluation_context_import_known_retains_discarded_errors() {
        let source = PartialEvaluationContext::new(TestArrayContext::new());
        let target = source.deferred_sibling();
        let known = source.lift(Array::scalar(3.0).unwrap()).unwrap();
        assert_eq!(
            source.bind(AddOperation::new(), Vec::new(), std::slice::from_ref(&known)),
            Err(ProgramError::Type(TypeError::invalid("expected 2 inputs but got 1"))),
        );
        let imported = target.import_known(&known).unwrap();
        assert_eq!(
            imported.value().unwrap_err(),
            ProgramError::Type(TypeError::invalid("expected 2 inputs but got 1")),
        );
        drop(imported);
        assert_eq!(
            target.into_evaluation(Vec::new()).unwrap_err(),
            ProgramError::Type(TypeError::invalid("expected 2 inputs but got 1")),
        );
    }

    #[test]
    fn test_partial_evaluation_context_known_value() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let vector = TestValue::Array(Array::vector(vec![1f32, 2.0]).unwrap());

        // A value that its type does not determine keeps an undecided materialization, so residual work that consumes
        // it receives it as a residual input.
        assert_eq!(context.known_value(vector.clone()).materialization(), PartialValueMaterialization::Undecided);

        // An eager fold produces a static first-class dimension, which its type determines completely. Residual work
        // that consumes it therefore embeds it as a constant instead of receiving it as a residual input.
        let size = DimensionSizeOperation::new(&vector_type, 0).unwrap();
        let extent = context.parent().bind(size, Vec::new(), &[vector]).unwrap().remove(0);
        let extent = context.known_value(extent);
        assert_eq!(extent.materialization(), PartialValueMaterialization::Constant { residual_atom: None });
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let unknown = context.unknown_input(n.clone().into(), 0);
        let sum = DimensionAddOperation::new(&DimensionType::from(Dimension::Static(2)), &n).unwrap();
        let outputs = context.residualize(sum, Vec::new(), &[extent, unknown]).unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(evaluation.inputs(), &[PartialEvaluationInput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:dimension<n ∈ [1, 8)> .
                let %1:dimension<2> = const 2
                    %2:dimension<2 + n ∈ [3, 10)> = dimension_add %1 %0
                in (%2)"},
        );

        // A symbolic value of a staging parent stays undecided, because its known-side producer stays live.
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let staging = PartialEvaluationContext::new(outer.clone());
        assert_eq!(
            staging.known_value(outer.input(n.into())).materialization(),
            PartialValueMaterialization::Undecided,
        );
    }

    #[test]
    fn test_partial_evaluation_context_can_fold_effects() {
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        assert!(context.can_fold_effects(assertion));
        let restricted = context.clone().with_allow_effect_folding(false);
        assert!(!restricted.can_fold_effects(assertion));
        assert!(restricted.can_fold_effects(EffectClasses::NONE));

        // A failed bind retains the error even when it produces no poisoned output to pass to the next rule.
        let predicate = context.lift(TestValue::Array(Array::scalar(false).unwrap())).unwrap();
        let outputs = context.bind(AssertOperation::<ArrayIrType>::new("first"), vec![], &[predicate]).unwrap();
        assert!(outputs.is_empty());
        assert!(!context.can_fold_effects(assertion));
        assert!(!context.can_fold_effects(EffectClasses::NONE));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        // `fold_or_residualize` folds an all-known operation through the known-side context, and so its outputs
        // are known values with no residual materialization decision yet.
        let inputs = [
            PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
            PartialEvaluationValue::known(Array::scalar(3.0).unwrap()),
        ];
        let folded = context.fold_or_residualize(MulOperation::new(), Vec::new(), &inputs, None).unwrap();
        assert_eq!(folded.len(), 1);
        assert!(folded[0].is_known());
        assert!(!folded[0].is_unknown());
        assert_eq!(folded[0].as_known(), Some(&Array::scalar(6.0).unwrap()));
        assert_eq!(folded[0].materialization(), PartialValueMaterialization::Undecided);
        assert_eq!(folded[0].r#type().into_owned(), ArrayType::scalar(DataType::F64));
        assert!(matches!(folded[0].value(), PartialValue::Known(value) if *value == Array::scalar(6.0).unwrap()));

        let unknown = context.unknown_input(ArrayType::scalar(DataType::F64), 0);
        let mixed = context.fold_or_residualize(NegOperation::new(), Vec::new(), &[unknown], None).unwrap();
        let evaluation = context.into_evaluation(mixed).unwrap();
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::scalar(7.0).unwrap()]),
            Ok(vec![Array::scalar(-7.0).unwrap()])
        );
    }

    #[test]
    fn test_partial_evaluation_context_fold_preserves_declared_output_type() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let declaration = ArrayType::scalar(DataType::F32);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let placed_type = declaration.clone().with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let mut input = PartialEvaluationValue::known(Array::from_elements(placed_type.clone(), &[2.0f32]).unwrap());
        input.set_declared_type(&declaration).unwrap();

        let outputs = context.fold_or_residualize(NegOperation::new(), Vec::new(), &[input], None).unwrap();
        assert_eq!(outputs[0].declared_type(), Some(&declaration));
        assert_eq!(outputs[0].as_known(), Some(&Array::from_elements(placed_type, &[-2.0f32]).unwrap()));

        let mut input = PartialEvaluationValue::known(Array::scalar(2.0f32).unwrap());
        input.set_declared_type(&declaration).unwrap();
        assert_eq!(input.declared_type(), Some(&declaration));
        assert_eq!(input.materialization(), PartialValueMaterialization::Undecided);
        let outputs = context.fold_or_residualize(NegOperation::new(), Vec::new(), &[input], None).unwrap();
        assert_eq!(outputs[0].declared_type(), Some(&declaration));
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(-2.0f32).unwrap()));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_requires_fresh_storage() {
        // A copy of a known input folds under the default setting. A context that does not allow copies to fold keeps
        // it residual, also when a heterogeneous family holds it through a projected member, while a placement whose
        // output may share storage with its input still folds.
        let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let known = PartialEvaluationValue::known(TestValue::Array(input.clone()));
        let copy = TestOperation::Array(ArrayOperation::Place(PlaceOperation::new(None, None).with_may_alias(false)));
        let alias = TestOperation::Array(ArrayOperation::Place(PlaceOperation::new(None, None)));
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let outputs =
            context.fold_or_residualize(copy.clone(), Vec::new(), std::slice::from_ref(&known), None).unwrap();
        assert_eq!(outputs[0].as_known(), Some(&TestValue::Array(input.clone())));
        assert!(context.state.builder.borrow().instructions().is_empty());
        let context = context.with_allow_copy_folding(false);
        let outputs = context.fold_or_residualize(alias, Vec::new(), std::slice::from_ref(&known), None).unwrap();
        assert_eq!(outputs[0].as_known(), Some(&TestValue::Array(input.clone())));
        let outputs = context.fold_or_residualize(copy, Vec::new(), std::slice::from_ref(&known), None).unwrap();
        assert!(outputs[0].is_unknown());
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[2] .
                let %1:f32[2] = place [may_alias=false] %0
                in (%1)"
            },
        );

        // A region-carrying application folds whole unless one of its executable computation regions copies. A copy in
        // a dormant region (e.g., the transpose region of a `linear_call`), which a fold does not execute, does not
        // keep it residual.
        let region = |may_alias: bool| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F32));
            let copy = PlaceOperation::new(None, None).with_may_alias(may_alias);
            let output = builder.add_instruction(copy, Vec::new(), vec![input], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let input = Array::scalar(4.0f32).unwrap();
        let known = PartialEvaluationValue::known(input.clone());
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new())
            .with_allow_copy_folding(false);
        let outputs = context
            .fold_or_residualize(
                LinearCallOperation::new(0),
                vec![region(true), region(false)],
                std::slice::from_ref(&known),
                None,
            )
            .unwrap();
        assert_eq!(outputs[0].as_known(), Some(&input));
        let outputs = context
            .fold_or_residualize(
                LinearCallOperation::new(0),
                vec![region(false), region(true)],
                std::slice::from_ref(&known),
                None,
            )
            .unwrap();
        assert!(outputs[0].is_unknown());
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = linear_call [residual_count=0] %0 [
                    forward={
                        lambda %0:f32[] .
                        let %1:f32[] = place [may_alias=false] %0
                        in (%1)
                    },
                    transpose={
                        lambda %0:f32[] .
                        let %1:f32[] = place %0
                        in (%1)
                    },
                ]
                in (%1)"
            },
        );

        // Under the default setting, the same application folds whole, because a single evaluation of its known inputs
        // makes the copy of its region once.
        let known = PartialEvaluationValue::known(input.clone());
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let outputs = context
            .fold_or_residualize(
                LinearCallOperation::new(0),
                vec![region(false), region(true)],
                std::slice::from_ref(&known),
                None,
            )
            .unwrap();
        assert_eq!(outputs[0].as_known(), Some(&input));
        assert!(context.state.builder.borrow().instructions().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_preserves_fresh_storage_input_requirements() {
        #[derive(Clone, Debug)]
        struct MovableArray(Array);

        impl Display for MovableArray {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                Display::fmt(&self.0, formatter)
            }
        }

        impl Parameter for MovableArray {}

        impl Typed for MovableArray {
            type Type = ArrayType;

            fn r#type(&self) -> Cow<'_, ArrayType> {
                self.0.r#type()
            }
        }

        impl Value for MovableArray {
            type Dispatch = ValueDirectDispatch;
            type Domain = EagerContext<Self, FreshCopy>;

            fn domain(&self) -> Self::Domain {
                EagerContext::new()
            }

            fn relocatable_type(&self) -> Option<ArrayType> {
                self.r#type().into_owned().with_sharding(None).ok()
            }
        }

        #[derive(Clone, Debug)]
        struct FreshCopy;

        impl Operation for FreshCopy {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "fresh_copy"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                regions: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                check_count!("region", regions, 0, TypeError);
                if input_types[0].sharding().is_some() {
                    return Err(TypeError::invalid("fresh copy requires an input without declared sharding"));
                }
                Ok(input_types.to_vec())
            }

            fn requires_fresh_storage(&self) -> bool {
                true
            }
        }

        impl_guardless_operation!(FreshCopy);

        impl InterpretableOperation<EagerContext<MovableArray, FreshCopy>> for FreshCopy {
            fn interpret<D: InterpretationDriver<EagerContext<MovableArray, FreshCopy>>>(
                &self,
                _context: &EagerContext<MovableArray, FreshCopy>,
                _driver: &D,
                inputs: &[MovableArray],
            ) -> Result<Vec<MovableArray>, ProgramError> {
                let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                let [r#type] = self.infer_output_types(&types, &[])?.try_into().unwrap();
                let data = inputs[0].0.elements::<f32>().unwrap();
                Ok(vec![MovableArray(Array::from_elements(r#type, &data).unwrap())])
            }
        }

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let r#type = ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let input = MovableArray(Array::from_elements(r#type, &[1.0f32]).unwrap());
        let context = PartialEvaluationContext::new(input.domain()).with_allow_copy_folding(false);
        let input = context.known_value(input);
        assert_eq!(
            context.fold_or_residualize(FreshCopy, Vec::new(), &[input], None).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("fresh copy requires an input without declared sharding"))),
        );
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_stages_regions_without_eager_probe() {
        /// Checked region application whose output-inference count exposes an eager-only fallback probe.
        #[derive(Clone, Debug)]
        struct CountedRegionOperation {
            /// Number of complete hypothetical application checks performed so far.
            queries: Rc<Cell<usize>>,
        }

        impl Operation for CountedRegionOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "counted_region"
            }

            fn region_slots(&self) -> &'static [crate::programs::RegionSlot] {
                const { &[crate::programs::RegionSlot::computation("body")] }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                regions: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                self.queries.set(self.queries.get() + 1);
                check_count!("input", input_types, 1, TypeError);
                check_count!("region", regions, 1, TypeError);
                Ok(regions[0].output_types().to_vec())
            }
        }

        impl_guardless_operation!(CountedRegionOperation);

        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Array, CountedRegionOperation>::new();
        let input = builder.add_input(scalar_type.clone());
        let body = builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let queries = Rc::new(Cell::new(0));
        let parent = TracingContext::<Array, CountedRegionOperation>::new();
        let input = PartialEvaluationValue::known(parent.input(scalar_type));
        let context = PartialEvaluationContext::new(parent);
        let outputs = context
            .fold_or_residualize(
                CountedRegionOperation { queries: Rc::clone(&queries) },
                vec![body.clone()],
                &[input],
                None,
            )
            .unwrap();
        assert_eq!(queries.get(), 1);
        let output = outputs[0].as_known().unwrap().atom_id().unwrap();
        let program = context
            .parent()
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = counted_region %0 [
                    body={
                        lambda %0:f32[] .
                        in (%0)
                    },
                ]
                in (%1)"},
        );

        // Staging still rejects malformed applications through the checked builder, with the original error.
        let parent = TracingContext::<Array, CountedRegionOperation>::new();
        let context = PartialEvaluationContext::new(parent);
        queries.set(0);
        assert_eq!(
            context
                .fold_or_residualize(CountedRegionOperation { queries: Rc::clone(&queries) }, vec![body], &[], None)
                .unwrap_err(),
            ProgramError::Type(TypeError::invalid("expected 1 input but got 0")),
        );
        assert_eq!(queries.get(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_unsupported_eager_execution() {
        let unsupported = ProgramError::UnsupportedOperation { message: "kernel is unavailable".to_string() };
        let operation =
            TestOrderedStateOperation::Unavailable { error: unsupported.clone(), effects: Effects::empty().clone() };
        let inputs = [PartialEvaluationValue::known(Array::scalar(2.0_f32).unwrap())];
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        let outputs = context.fold_or_residualize(operation.clone(), Vec::new(), &inputs, None).unwrap();
        assert!(outputs[0].is_unknown());
        assert_eq!(outputs[0].r#type().into_owned(), ArrayType::scalar(DataType::F32));
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(evaluation.program.instructions().len(), 1);
        assert_eq!(evaluation.program.instructions()[0].operation().name(), "unavailable");

        // Staging a known operation does not attempt execution, so its outputs stay known.
        let parent = TracingContext::<Array, TestOrderedStateOperation>::new();
        let input = PartialEvaluationValue::known(parent.input(ArrayType::scalar(DataType::F32)));
        let context = PartialEvaluationContext::new(parent);
        let outputs = context.fold_or_residualize(operation.clone(), Vec::new(), &[input], None).unwrap();
        assert!(outputs[0].is_known());
        assert_eq!(outputs[0].r#type().into_owned(), ArrayType::scalar(DataType::F32));

        // A failed effectful execution cannot be retried later because it might have already performed effects.
        let effectful = TestOrderedStateOperation::Unavailable {
            error: unsupported.clone(),
            effects: Effects::new(EffectClasses::single(EffectClass::OrderedIo), Vec::new()).unwrap(),
        };
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        assert_eq!(context.fold_or_residualize(effectful, Vec::new(), &inputs, None).unwrap_err(), unsupported);

        // Unsupported execution does not conceal malformed boundaries or other runtime errors.
        assert_eq!(
            context.fold_or_residualize(operation.clone(), Vec::new(), &[], None).unwrap_err(),
            ProgramError::Type(TypeError::invalid("expected 1 input but got 0")),
        );
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        let invalid = ProgramError::Type(TypeError::invalid("invalid kernel input"));
        let operation =
            TestOrderedStateOperation::Unavailable { error: invalid.clone(), effects: Effects::empty().clone() };
        assert_eq!(context.fold_or_residualize(operation, Vec::new(), &inputs, None).unwrap_err(), invalid);
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_unsupported_eager_execution_in_regions() {
        // A pure region-carrying operation whose region contains work that the eager parent cannot execute remains
        // residual like that work itself, instead of failing partial evaluation.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(scalar_type.clone());
        let output = builder
            .add_instruction(
                CustomCallOperation::new("kernel", vec![scalar_type.clone()]),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let branch =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let inputs = [
            PartialEvaluationValue::known(Array::scalar(true).unwrap()),
            PartialEvaluationValue::known(Array::scalar(2f32).unwrap()),
        ];
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let outputs = context
            .fold_or_residualize(ConditionOperation::new(), vec![branch.clone(), branch], &inputs, None)
            .unwrap();
        assert!(outputs[0].is_unknown());
        assert_eq!(
            context.into_evaluation(outputs).unwrap().program().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[] .
                let %2:f32[] = condition %0 %1 [
                    true={
                        lambda %0:f32[] .
                        let %1:f32[] = custom_call [target=kernel] %0
                        in (%1)
                    },
                    false={
                        lambda %0:f32[] .
                        let %1:f32[] = custom_call [target=kernel] %0
                        in (%1)
                    },
                ]
                in (%2)"},
        );

        // A branch that prints before running the kernel may already have printed when execution fails, so the failure
        // propagates instead of deferring the condition and printing again later.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(scalar_type.clone());
        let printed = builder.add_instruction(PrintOperation::new("input"), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder
            .add_instruction(CustomCallOperation::new("kernel", vec![scalar_type]), Vec::new(), vec![printed], None)
            .unwrap()[0];
        let branch =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        assert_eq!(
            context
                .fold_or_residualize(ConditionOperation::new(), vec![branch.clone(), branch], &inputs, None)
                .unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "the reference array backend cannot execute the foreign kernel `kernel`".to_string(),
            },
        );
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_preserves_order_for_unrooted_state() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        let known = [PartialEvaluationValue::known(Array::scalar(1.0).unwrap())];
        let unknown = [context.unknown_input(scalar_type, 0)];

        // Ordered state folds like any other all-known operation before any ordered effect has been deferred.
        let folded =
            context.fold_or_residualize(TestOrderedStateOperation::State(0), Vec::new(), &known, None).unwrap();
        assert_eq!(folded[0].as_known(), Some(&Array::scalar(1.0).unwrap()));

        // A state access with an unknown input stages. All later ordered operations must then stage too, even with
        // known inputs and no shared reference allocation. Pure work keeps folding.
        let staged = context
            .fold_or_residualize(TestOrderedStateOperation::State(0), Vec::new(), &unknown, None)
            .unwrap();
        assert!(staged[0].is_unknown());
        let later = context.fold_or_residualize(TestOrderedStateOperation::State(0), Vec::new(), &known, None).unwrap();
        assert!(later[0].is_unknown());
        let pure = context.fold_or_residualize(TestOrderedStateOperation::Pure, Vec::new(), &known, None).unwrap();
        assert_eq!(pure[0].as_known(), Some(&Array::scalar(1.0).unwrap()));
        let evaluation = context.into_evaluation(vec![later[0].clone()]).unwrap();
        assert_eq!(
            evaluation.inputs,
            vec![PartialEvaluationInput::Unknown(0), PartialEvaluationInput::Known(Array::scalar(1.0).unwrap())],
        );
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = state %0
                    %3:f64[] = state %1
                in (%3)
            "}
            .trim_end(),
        );

        // Direct residual emission also records that ordered work was deferred, so later ordered operations
        // remain residual just as they do after the default rule defers an operation.
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        let known = [PartialEvaluationValue::known(Array::scalar(1.0).unwrap())];
        context.residualize(TestOrderedStateOperation::State(0), Vec::new(), &known).unwrap();
        let later = context.fold_or_residualize(TestOrderedStateOperation::State(0), Vec::new(), &known, None).unwrap();
        assert!(later[0].is_unknown());
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_stages_reference_operations_under_stage_placement() {
        let live = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        let reference = PartialEvaluationValue::known(TestValue::Reference(live.clone()));
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_reference_placement(ReferencePlacement::Stage);
        assert_eq!(context.reference_placement(), ReferencePlacement::Stage);
        assert_eq!(
            PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new()).reference_placement(),
            ReferencePlacement::Execute,
        );

        // Under the specialization placement every reference operation stages, all-known inputs notwithstanding:
        // the update leaves the live state untouched, the allocation is deferred to the residual program, and only
        // reference-free work (pure or ordered) folds.
        let update = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2.0_f32).unwrap()));
        let initial = PartialEvaluationValue::known(TestValue::Array(Array::scalar(3.0_f32).unwrap()));
        let add_update = TestOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new());
        assert!(
            context
                .fold_or_residualize(add_update, Vec::new(), &[reference.clone(), update], None)
                .unwrap()
                .is_empty(),
        );
        assert_eq!(live.read(), Ok(Array::scalar(1.0_f32).unwrap()));
        let allocation = TestOperation::ReferenceNew(ReferenceNewOperation::new());
        let allocated =
            context.fold_or_residualize(allocation, Vec::new(), std::slice::from_ref(&initial), None).unwrap();
        assert!(allocated[0].is_unknown());
        let product = TestOperation::from(ArrayOperation::from(MulOperation::new()));
        let folded =
            context.fold_or_residualize(product, Vec::new(), &[initial.clone(), initial.clone()], None).unwrap();
        assert_eq!(folded[0].as_known(), Some(&TestValue::Array(Array::scalar(9.0_f32).unwrap())));

        // The live handle crosses into the residual program by identity as a residual reference, so replaying the
        // residual program performs the deferred accesses against the same allocation.
        let evaluation = context.into_evaluation(allocated).unwrap();
        assert_eq!(evaluation.known_reference_inputs().collect::<Vec<_>>(), vec![0]);
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:ref<f32[]>, %1:f32[], %2:f32[] .
                let () = reference_add_update %0 %1
                    %3:ref<f32[]> = reference_new %2
                in (%3)
            "}
            .trim_end(),
        );
        let outputs = evaluation.interpret(&EagerContext::<TestValue, TestOperation>::new(), &[]).unwrap();
        assert_eq!(live.read(), Ok(Array::scalar(3.0_f32).unwrap()));
        let TestValue::Reference(allocated) = &outputs[0] else {
            panic!("residual replay returned {:?} instead of the deferred allocation", outputs[0]);
        };
        assert_eq!(allocated.read(), Ok(Array::scalar(3.0_f32).unwrap()));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_preserves_reference_failure_order() {
        // An unused read can fail, so later I/O must not execute during specialization ahead of that failure.
        let frozen = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        frozen.freeze().unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_reference_placement(ReferencePlacement::Stage);
        let reference = PartialEvaluationValue::known(TestValue::Reference(frozen));
        let read = TestOperation::ReferenceRead(ReferenceReadOperation::new());
        let output = context.fold_or_residualize(read, Vec::new(), &[reference], None).unwrap();
        assert!(output[0].is_unknown());
        let value = PartialEvaluationValue::known(TestValue::Array(Array::scalar(42.0_f32).unwrap()));
        let print = TestOperation::from(ArrayOperation::from(PrintOperation::new("after_read")));
        let printed = context.fold_or_residualize(print, Vec::new(), &[value], None).unwrap();
        assert!(printed[0].is_unknown());
        let evaluation = context.into_evaluation(printed).unwrap();
        assert_eq!(
            evaluation
                .program
                .instructions()
                .iter()
                .map(|instruction| instruction.operation().name())
                .collect::<Vec<_>>(),
            vec!["reference_read", "print"],
        );
        let error = evaluation.interpret(&EagerContext::<TestValue, TestOperation>::new(), &[]).unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_preserves_order_across_reference_roots() {
        // The default execution policy must also preserve order when the earlier reference is an unknown input.
        // Its failure prevents a later write to another root, including when that write has entirely known inputs.
        let frozen = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        frozen.freeze().unwrap();
        let other = ArrayReference::new(Array::scalar(2.0_f32).unwrap());
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let reference = context.unknown_input(ReferenceType::new(ArrayType::scalar(DataType::F32)).into(), 0);
        let read = TestOperation::ReferenceRead(ReferenceReadOperation::new());
        let output = context.fold_or_residualize(read, Vec::new(), &[reference], None).unwrap();
        let target = PartialEvaluationValue::known(TestValue::Reference(other.clone()));
        let value = PartialEvaluationValue::known(TestValue::Array(Array::scalar(7.0_f32).unwrap()));
        let write = TestOperation::ReferenceWrite(ReferenceWriteOperation::new());
        assert!(context.fold_or_residualize(write, Vec::new(), &[target, value], None).unwrap().is_empty());
        assert_eq!(other.read(), Ok(Array::scalar(2.0_f32).unwrap()));
        let evaluation = context.into_evaluation(output).unwrap();
        let error = evaluation
            .interpret(&EagerContext::<TestValue, TestOperation>::new(), &[TestValue::Reference(frozen)])
            .unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
        assert_eq!(other.read(), Ok(Array::scalar(2.0_f32).unwrap()));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_excludes_dormant_effects() {
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32));
        let output = builder
            .add_instruction(TestRegionOperation::Effectful(EffectClass::OrderedState), Vec::new(), vec![input], None)
            .unwrap()[0];
        let rule = builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let outer = TracingContext::<Array, TestRegionOperation>::new();
        let context = PartialEvaluationContext::new(outer.clone());
        let known = PartialEvaluationValue::known(outer.input(ArrayType::scalar(DataType::F32)));
        let unknown = context.unknown_input(ArrayType::scalar(DataType::F32), 0);
        let operation = TestRegionOperation::WithRegions(const { &[RegionSlot::rule("derivative")] });
        context.fold_or_residualize(operation, vec![rule], &[unknown], None).unwrap();
        let retained = context
            .fold_or_residualize(TestRegionOperation::Effectful(EffectClass::OrderedIo), Vec::new(), &[known], None)
            .unwrap();
        assert!(retained[0].is_known());
        assert_eq!(outer.builder().borrow().instructions().len(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_residualizes_deferred_work() {
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32));
        let output = builder.add_instruction(TestRegionOperation::Deferred, Vec::new(), vec![input], None).unwrap()[0];
        let body = builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let outer = TracingContext::<Array, TestRegionOperation>::new();
        let context = PartialEvaluationContext::new(outer.clone());
        let known = PartialEvaluationValue::known(outer.input(ArrayType::scalar(DataType::F32)));

        // Deferred work stays residual even when all inputs are known, whether the operation declares it directly
        // or carries it in an executable computation region, because folding it would discharge its obligation.
        let direct = context
            .fold_or_residualize(TestRegionOperation::Deferred, Vec::new(), std::slice::from_ref(&known), None)
            .unwrap();
        assert!(direct[0].is_unknown());
        let computation = TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] });
        let computation = context
            .fold_or_residualize(computation, vec![body.clone()], std::slice::from_ref(&known), None)
            .unwrap();
        assert!(computation[0].is_unknown());
        assert_eq!(context.state.builder.borrow().instructions().len(), 2);
        assert!(outer.builder().borrow().instructions().is_empty());

        // A dormant rule region (i.e., a registered but unselected derivative) creates no obligation,
        // so its application folds into the known-side context.
        let rule = TestRegionOperation::WithRegions(const { &[RegionSlot::rule("derivative")] });
        let rule = context.fold_or_residualize(rule, vec![body], &[known], None).unwrap();
        assert!(rule[0].is_known());
        assert_eq!(context.state.builder.borrow().instructions().len(), 2);
        assert_eq!(outer.builder().borrow().instructions().len(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_executes_reference_operations_under_execute_placement() {
        let live = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        let other = ArrayReference::new(Array::scalar(5.0_f32).unwrap());
        let reference = PartialEvaluationValue::known(TestValue::Reference(live.clone()));
        let other_reference = PartialEvaluationValue::known(TestValue::Reference(other.clone()));
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let u = context.unknown_input(ArrayType::scalar(DataType::F32).into(), 0);
        let add_update = TestOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new());
        let write = TestOperation::ReferenceWrite(ReferenceWriteOperation::new());
        let read = TestOperation::ReferenceRead(ReferenceReadOperation::new());

        // Under the execution placement an all-known reference operation executes at partial-evaluation time like any
        // other known ordered effect. This is the known side of an eager linearization (i.e., the forward pass).
        let update = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2.0_f32).unwrap()));
        assert!(
            context
                .fold_or_residualize(add_update, Vec::new(), &[reference.clone(), update], None)
                .unwrap()
                .is_empty(),
        );
        assert_eq!(live.read(), Ok(Array::scalar(3.0_f32).unwrap()));
        assert!(context.state.builder.borrow().instructions().is_empty());

        // A write of the unknown value stages and prevents later ordered effects from folding: later known reads stage
        // even on a different allocation, preserving failure and synchronization order.
        assert!(context.fold_or_residualize(write, Vec::new(), &[reference.clone(), u], None).unwrap().is_empty());
        assert_eq!(live.read(), Ok(Array::scalar(3.0_f32).unwrap()));
        let staged = context.fold_or_residualize(read.clone(), Vec::new(), &[reference], None).unwrap();
        assert!(staged[0].is_unknown());
        let other_read = context.fold_or_residualize(read, Vec::new(), &[other_reference], None).unwrap();
        assert!(other_read[0].is_unknown());
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_retains_ordering_after_type_error() {
        // A write of an unknown `f64` into an `f32` reference fails at residual emission (type inference rejects the
        // mismatch) after recording that later ordered effects must remain residual, so a later all-known read of that
        // root stages instead of executing against state the failed write attempted to mutate.
        let live = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        let reference = PartialEvaluationValue::known(TestValue::Reference(live.clone()));
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let mismatched = context.unknown_input(ArrayType::scalar(DataType::F64).into(), 0);
        let write = TestOperation::ReferenceWrite(ReferenceWriteOperation::new());
        assert!(matches!(
            context.fold_or_residualize(write, Vec::new(), &[reference.clone(), mismatched], None),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "`reference_write` replacement type `f64[]` must exactly \
                               match reference referent type `f32[]`",
        ),);
        let read = TestOperation::ReferenceRead(ReferenceReadOperation::new());
        let staged = context.fold_or_residualize(read, Vec::new(), &[reference], None).unwrap();
        assert!(staged[0].is_unknown());
        assert_eq!(live.read(), Ok(Array::scalar(1.0_f32).unwrap()));
    }

    #[test]
    fn test_partial_evaluation_context_fold_or_residualize_preserves_shared_callees() {
        let mut body = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = body.add_input(ArrayType::scalar(DataType::F32).into());
        let output = body
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![input], None)
            .unwrap()[0];
        let body = Arc::new(
            body.build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let known = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2f32).unwrap()));
        let folded = context
            .fold_or_residualize(
                RematerializeOperation::new(save_nothing()),
                AttachedRegions::Callees(std::slice::from_ref(&body)),
                &[known],
                None,
            )
            .unwrap();
        assert_eq!(folded[0].as_known(), Some(&TestValue::Array(Array::scalar(-2f32).unwrap())));
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert_eq!(context.state.builder.borrow().regions.len(), 0);

        let input = context.unknown_input(ArrayType::scalar(DataType::F32).into(), 0);
        let first = context
            .fold_or_residualize(
                RematerializeOperation::new(save_nothing()),
                AttachedRegions::Callees(std::slice::from_ref(&body)),
                &[input],
                None,
            )
            .unwrap();
        let second = context
            .fold_or_residualize(
                RematerializeOperation::new(save_nothing()),
                AttachedRegions::Callees(std::slice::from_ref(&body)),
                &first,
                None,
            )
            .unwrap();
        let evaluation = context.into_evaluation(second).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = rematerialize [policy=\"save_nothing\"] %0 [
                    body=^0={
                        lambda %0:f32[] .
                        let %1:f32[] = neg %0
                        in (%1)
                    },
                ]
                    %2:f32[] = rematerialize [policy=\"save_nothing\"] %1 [
                        body=^0,
                    ]
                in (%2)"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[TestValue::Array(Array::scalar(2f32).unwrap())]),
            Ok(vec![TestValue::Array(Array::scalar(2f32).unwrap())]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let inputs = [
            PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
            PartialEvaluationValue::known(Array::scalar(3.0).unwrap()),
        ];
        // `residualize` emits the operation into the residual program, materializing each known input as a fresh
        // residual input (i.e., atoms 0 and 1) and returning the instruction output as a residual variable
        // (i.e., atom 2).
        let residual = context.residualize(AddOperation::new(), Vec::new(), &inputs).unwrap();
        assert_eq!(residual.len(), 1);
        assert!(residual[0].is_unknown());
        assert_eq!(residual[0].as_known(), None);
        assert_eq!(residual[0].r#type().into_owned(), ArrayType::scalar(DataType::F64));
        assert_eq!(
            residual[0].materialization(),
            PartialValueMaterialization::Variable { residual_atom: AtomId::new(2) },
        );

        // `fold_or_residualize` residualizes as soon as any input is unknown. `neg` lands in the residual program
        // over the residual variable, producing the next residual atom.
        let mixed = context.fold_or_residualize(NegOperation::new(), Vec::new(), &[residual[0].clone()], None).unwrap();
        assert_eq!(mixed[0].materialization(), PartialValueMaterialization::Variable { residual_atom: AtomId::new(3) });

        // Materializing the same known value twice reuses the residual atom assigned on first materialization through
        // the value's shared materialization slot, so a value consumed by several residualized instructions yields a
        // single residual input.
        let shared = PartialEvaluationValue::known_input(Array::scalar(4.0).unwrap());
        let first = context.residualize(NegOperation::new(), Vec::new(), std::slice::from_ref(&shared)).unwrap();
        let second = context.residualize(AddOperation::new(), Vec::new(), &[shared.clone(), shared.clone()]).unwrap();
        assert_eq!(
            shared.materialization(),
            PartialValueMaterialization::Input { residual_atom: Some(AtomId::new(4)) },
        );
        assert!(first[0].is_unknown() && second[0].is_unknown());
        assert_eq!(context.state.inputs.borrow().len(), 3);
    }

    #[test]
    fn test_partial_evaluation_context_residualize_specializes_dependent_regions() {
        // The transpose boundary depends on the forward output. Specializing only the forward region would leave
        // an invalid `linear_call`, so residual emission must re-infer the transpose inputs after replaying forward.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let mut forward = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = forward.add_input(dynamic_type.clone());
        let output = forward.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let forward =
            forward.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut transpose = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = transpose.add_input(dynamic_type);
        let output = transpose.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let transpose = transpose
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let static_type = ArrayType::new_static(DataType::F64, [3]);
        let input = context.unknown_input(static_type.clone(), 0);

        // Specialization preparation validates malformed inputs and attached-region arity before replaying bodies.
        let unbound = AtomId::new(usize::MAX);
        let invalid = PartialEvaluationValue::variable(static_type, unbound);
        assert!(matches!(
            context.residualize(
                LinearCallOperation::new(0),
                vec![forward.clone(), transpose.clone()],
                &[invalid],
            ),
            Err(ProgramError::UnboundAtomId { id }) if id == unbound,
        ));
        assert!(matches!(
            context.residualize(LinearCallOperation::new(0), vec![forward.clone()], std::slice::from_ref(&input)),
            Err(ProgramError::MalformedProgram(message))
                if message == "operation `linear_call` declares 2 region slots but 1 regions were attached",
        ));

        let callees = [Arc::new(forward.clone()), Arc::new(transpose.clone())];
        let outputs = context.residualize(LinearCallOperation::new(0), vec![forward, transpose], &[input]).unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = linear_call [residual_count=0] %0 [
                    forward={
                        lambda %0:f64[3] .
                        let %1:f64[3] = neg %0
                        in (%1)
                    },
                    transpose={
                        lambda %0:f64[3] .
                        let %1:f64[3] = neg %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap()]),
            Ok(vec![Array::vector(vec![-1.0f64, -2.0, -3.0]).unwrap()]),
        );

        // Shared source callees specialize into the same concrete bodies, without changing their declarations.
        let shared = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let input = shared.unknown_input(ArrayType::new_static(DataType::F64, [3]), 0);
        let outputs = shared
            .residualize(LinearCallOperation::new(0), AttachedRegions::Callees(&callees), &[input])
            .unwrap();
        let shared = shared.into_evaluation(outputs).unwrap();
        assert_eq!(shared.program.to_string(), evaluation.program.to_string());
        assert_ne!(callees[0].input_types(), shared.program.input_types());
        assert_eq!(
            shared.interpret(&EagerContext::new(), &[Array::vector(vec![1f64, 2., 3.]).unwrap()]),
            Ok(vec![Array::vector(vec![-1f64, -2., -3.]).unwrap()]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize_propagates_region_preparation_errors() {
        // Ordinary output validation accepts this application, but must not conceal a failed preparation request.
        let state_type = ArrayType::scalar(DataType::F32);
        let mut body = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = body.add_input(state_type.clone());
        let body = body.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let context = PartialEvaluationContext::new(TracingContext::<Array, TestRegionOperation>::new());
        let input = context.unknown_input(state_type.clone(), 0);
        assert_eq!(
            TestRegionOperation::PreparationFailure
                .infer_output_types(&[state_type], std::slice::from_ref(body.interface())),
            Ok(vec![ArrayType::scalar(DataType::F32)]),
        );
        assert!(matches!(
            context.residualize(TestRegionOperation::PreparationFailure, AttachedRegions::Callees(&[Arc::new(body)]), &[input]),
            Err(ProgramError::Type(TypeError::Invalid { message })) if message == "region preparation failed",
        ));
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert_eq!(context.state.builder.borrow().regions.len(), 0);
    }

    #[test]
    fn test_partial_evaluation_context_residualize_falls_back_to_declared_regions() {
        // A specialized body that replaces a sharded carry with an unsharded constant no longer maps its carry
        // to itself. The declared body is valid and must remain available when specialized interfaces are rejected.
        let state_type = ArrayType::scalar(DataType::F32);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let sharded_type = state_type.clone().with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let mut condition = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        condition.add_input(state_type.clone());
        let predicate = condition.add_constant(Array::scalar(false).unwrap());
        let condition = condition
            .build::<Vec<Array>, Vec<Array>>(vec![predicate], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        body.add_input(state_type.clone());
        let replacement = body.add_constant(Array::scalar(1f32).unwrap());
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![replacement], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let input = context.unknown_input(sharded_type, 0);
        let outputs =
            context.residualize(WhileOperation::new(), vec![condition.clone(), body.clone()], &[input]).unwrap();
        assert_eq!(outputs[0].r#type().into_owned(), state_type);
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=2:auto]>, []}] .
                let %1:f32[] = while %0 [
                    condition={
                        lambda %0:f32[] .
                        let %1:bool[] = const false
                        in (%1)
                    },
                    body={
                        lambda %0:f32[] .
                        let %1:f32[] = const 1.0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // Invalid inputs fail preparation; fallback is reserved for valid signatures that cannot be specialized.
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let input = context.unknown_input(ArrayType::scalar(DataType::F64), 0);
        assert_eq!(
            context.residualize(WhileOperation::new(), vec![condition, body], &[input]).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid("type f64[] cannot instantiate declared type f32[]"))),
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize_instantiates_region_type_identities() {
        // The callee declares its dimension input under one identity and receives a dimension of another identity
        // with the same bounds, which needs no specialization. The attached callee is still instantiated at that
        // input, so the call accepts it and returns the dimension of the caller.
        let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
        let callee_type = ArrayIrType::Dimension(DimensionType::from(DimensionVariable::new("rows", bounds)));
        let caller_type = ArrayIrType::Dimension(DimensionType::from(DimensionVariable::new("rows", bounds)));
        let mut callee = ProgramBuilder::<TestValue, TestOperation>::new();
        let dimension = callee.add_input(callee_type);
        let callee = Arc::new(
            callee
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![dimension], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let input = context.unknown_input(caller_type.clone(), 0);
        let outputs = context
            .residualize(
                CallOperation::<ArrayIrType>::new(0),
                AttachedRegions::Callees(std::slice::from_ref(&callee)),
                &[input],
            )
            .unwrap();
        assert_eq!(outputs[0].r#type().into_owned(), caller_type);
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:dimension<rows ∈ [0, 8)> .
                let %1:dimension<rows ∈ [0, 8)> = call %0 [
                    callee={
                        lambda %0:dimension<rows ∈ [0, 8)> .
                        in (%0)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize_retains_effect_order_after_region_fold() {
        let left_type = DimensionType::new("left", DimensionBounds::new(0, Some(9)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(0, Some(5)).unwrap());
        let mut body = ProgramBuilder::<TestValue, TestOperation>::new();
        let left = body.add_input(left_type.clone().into());
        let right = body.add_input(right_type.clone().into());
        let subtraction = DimensionSubOperation::new(&left_type, &right_type).unwrap();
        let difference = body.add_instruction(subtraction, Vec::new(), vec![left, right], None).unwrap()[0];
        let body = body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![difference], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(body.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));

        let live = ArrayReference::new(Array::scalar(1f32).unwrap());
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_reference_placement(ReferencePlacement::Execute);
        let left = context.unknown_input(left_type.clone().into(), 0);
        let zero = PartialEvaluationValue::known(TestValue::Dimension(DimensionValue::constant(0).unwrap()));
        let outputs = context
            .residualize(
                RematerializeOperation::new(save_nothing()),
                AttachedRegions::Callees(&[Arc::new(body)]),
                &[left, zero],
            )
            .unwrap();

        // Narrowing the right input to zero folds checked subtraction away. Its original assertion classification
        // conservatively keeps subsequent ordered work residual even though the specialized region is pure.
        assert!(context.state.defer_ordered_effects.get());
        let target = PartialEvaluationValue::known(TestValue::Reference(live.clone()));
        let replacement = PartialEvaluationValue::known(TestValue::Array(Array::scalar(7f32).unwrap()));
        assert!(
            context
                .fold_or_residualize(ReferenceWriteOperation::new(), Vec::new(), &[target, replacement], None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(live.read(), Ok(Array::scalar(1f32).unwrap()));
        let evaluation = context.into_evaluation(outputs).unwrap();
        // Simplification may schedule the write before the now-pure body; the original assertion still prevented
        // preparation from executing the write. The declared rematerialization boundary retains its unused zero input.
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:dimension<left ∈ [0, 9)>, %1:dimension<0>, %2:ref<f32[]>, %3:f32[] .
                let %4:dimension<left ∈ [0, 9)> = rematerialize [policy=\"save_nothing\"] %0 %1 [
                    body={
                        lambda %0:dimension<left ∈ [0, 9)>, %1:dimension<0> .
                        in (%0)
                    },
                ]
                    () = reference_write %2 %3
                in (%4)
            "}
            .trim_end(),
        );
        let left = TestValue::Dimension(DimensionValue::new(left_type, 3).unwrap());
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&left)), Ok(vec![left]),);
        assert_eq!(live.read(), Ok(Array::scalar(7f32).unwrap()));
    }

    #[test]
    fn test_partial_evaluation_context_residualize_preserves_shared_callees() {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut body = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = body.add_input(scalar_type.clone().into());
        let output = body
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![input], None)
            .unwrap()[0];
        let body = Arc::new(
            body.build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );

        // Two applications of one shared callee with known inputs land in the residual program, where they share one
        // interned region instead of copying the callee for each application.
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let input = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2f32).unwrap()));
        let operation = RematerializeOperation::new(save_nothing());
        let first = context
            .residualize(operation.clone(), AttachedRegions::Callees(std::slice::from_ref(&body)), &[input])
            .unwrap();
        assert!(first[0].is_unknown());
        let second = context
            .residualize(operation, AttachedRegions::Callees(std::slice::from_ref(&body)), &first)
            .unwrap();
        let evaluation = context.into_evaluation(second).unwrap();
        let instructions = evaluation.program.instructions();
        assert_eq!(instructions[0].regions(), instructions[1].regions());
        assert!(
            evaluation
                .program
                .region_ref(instructions[0].regions()[0])
                .unwrap()
                .interned_callee()
                .is_some_and(|callee| Arc::ptr_eq(callee, &body)),
        );
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = rematerialize [policy=\"save_nothing\"] %0 [
                    body=^0={
                        lambda %0:f32[] .
                        let %1:f32[] = neg %0
                        in (%1)
                    },
                ]
                    %2:f32[] = rematerialize [policy=\"save_nothing\"] %1 [
                        body=^0,
                    ]
                in (%2)"},
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize_replay_attachments() {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut body = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = body.add_input(scalar_type.clone().into());
        let output = body
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![input], None)
            .unwrap()[0];
        let source = body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let roots = [source.entry()];
        let mappings = RegionReplayMappings::new();
        let other_builder = Rc::new(RefCell::new(ProgramBuilder::<TestValue, TestOperation>::new()));
        AttachedRegions::from(ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings).unwrap())
            .import_into(&other_builder, &[None])
            .unwrap();

        // A prior import into another builder cannot supply region identifiers to residual emission.
        let mut identity = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = identity.add_input(scalar_type.into());
        let identity = identity
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let input = PartialEvaluationValue::known(TestValue::Array(Array::scalar(2f32).unwrap()));
        let first = context.residualize(RematerializeOperation::new(save_nothing()), vec![identity], &[input]).unwrap();
        let replay = ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings).unwrap();
        let second = context.residualize(RematerializeOperation::new(save_nothing()), replay, &first).unwrap();
        let evaluation = context.into_evaluation(vec![first[0].clone(), second[0].clone()]).unwrap();
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = rematerialize [policy=\"save_nothing\"] %0 [
                    body={
                        lambda %0:f32[] .
                        in (%0)
                    },
                ]
                    %2:f32[] = rematerialize [policy=\"save_nothing\"] %1 [
                        body={
                            lambda %0:f32[] .
                            let %1:f32[] = neg %0
                            in (%1)
                        },
                    ]
                in (%1, %2)"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[]),
            Ok(vec![TestValue::Array(Array::scalar(2f32).unwrap()), TestValue::Array(Array::scalar(-2f32).unwrap())]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_residualize_propagates_retained_error() {
        let reference = ArrayReference::new(Array::scalar(1f32).unwrap());
        reference.freeze().unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let reference = context.lift(TestValue::Reference(reference)).unwrap();
        let poisoned = context.bind(ReferenceReadOperation::new(), Vec::new(), &[reference]).unwrap();
        assert_eq!(poisoned[0].value().unwrap_err().downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
        let mut body = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = body.add_input(ArrayType::scalar(DataType::F32).into());
        let body = Arc::new(
            body.build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );
        let error = context
            .residualize(
                RematerializeOperation::new(save_nothing()),
                AttachedRegions::Callees(&[body]),
                &[PartialEvaluationValue::known(TestValue::Array(Array::scalar(2f32).unwrap()))],
            )
            .unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert_eq!(context.state.builder.borrow().regions.len(), 0);
    }

    #[test]
    fn test_partial_evaluation_context_partition_residual_demand() {
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let first = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let second = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let first = builder
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![first], None)
            .unwrap()[0];
        let second = builder
            .add_instruction(ArrayOperation::from(NegOperation::new()), Vec::new(), vec![second], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![first, second], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new())
            .with_residual_policy(&save_nothing())
            .with_defer_ordered_effects(true);
        let partition = context.partition_residual_demand(program.entry_region_ref(), &[false, true]).unwrap();
        assert_eq!(
            partition.to_string(),
            indoc! {"
                partition [
                    known_inputs=[0, 1],
                    residual_inputs=[ResidualEdge(0)],
                    outputs=[Known(0), Known(1), Unknown(0)],
                ]
                known={
                    lambda %0:f32[], %1:f32[] .
                    let %2:f32[] = neg %0
                        %3:f32[] = neg %1
                    in (%2, %3, %1)
                }
                residual={
                    lambda %0:f32[] .
                    let %1:f32[] = neg %0
                    in (%1)
                }"},
        );
        assert!(context.defer_ordered_effects());
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert!(context.state.inputs.borrow().is_empty());
        assert_eq!(context.error(), None);
        let known = partition
            .known_program()
            .interpret(vec![
                TestValue::Array(Array::scalar(2f32).unwrap()),
                TestValue::Array(Array::scalar(3f32).unwrap()),
            ])
            .unwrap();
        assert_eq!(
            known,
            vec![
                TestValue::Array(Array::scalar(-2f32).unwrap()),
                TestValue::Array(Array::scalar(-3f32).unwrap()),
                TestValue::Array(Array::scalar(3f32).unwrap()),
            ],
        );
        assert_eq!(partition.residual_program().interpret(vec![known[2].clone()]), Ok(vec![known[1].clone()]));
    }

    #[test]
    fn test_partial_evaluation_context_partition_residual_demand_requires_policy() {
        let program = ProgramBuilder::<TestValue, TestOperation>::new()
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::<AtomId>::new(), Vec::new(), Vec::new())
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        assert_eq!(
            context.partition_residual_demand(program.entry_region_ref(), &[]).map(|_| ()),
            Err(ProgramError::InvalidArgument {
                message: "partitioning a region on residual demand requires a residual policy".to_string(),
            }),
        );
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert!(!context.defer_ordered_effects());
    }

    #[test]
    fn test_partial_evaluation_context_inline_program() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        // `inline_program` replays a program over seed values. All-known seeds fold every instruction, lifting the
        // program constant into the known-side context, and so the replay returns folded values.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(ArrayType::scalar(DataType::F64));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let c = builder.add_constant(Array::scalar(1.0).unwrap());
        let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![a, x], None).unwrap()[0];
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![product, c], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![sum], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let outputs = context
            .inline_program(
                &program,
                vec![
                    PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
                    PartialEvaluationValue::known(Array::scalar(3.0).unwrap()),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(7.0).unwrap()));

        // Mixed seeds fold the known work and residualize the rest, and so the walk returns residual variables.
        let outputs = context
            .inline_program(
                &program,
                vec![
                    PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
                    context.unknown_input(ArrayType::scalar(DataType::F64), 0),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_unknown());
        assert!(matches!(outputs[0].materialization(), PartialValueMaterialization::Variable { .. }));

        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::scalar(5.0).unwrap()]),
            Ok(vec![Array::scalar(11.0).unwrap()])
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_program_guards_the_entry() {
        // Inlining `[f32[n], f32[n]] -> first` with a known `f32[2]` and an unknown `f32[n]` removes the program's
        // entry, so the inlined residual checks `n` exactly like the source program and accepts only extent 2.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type: ArrayIrType = ArrayType::new(DataType::F32, Shape::new(vec![n.dimension().clone()])).into();
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let first = builder.add_input(vector_type.clone());
        builder.add_input(vector_type.clone());
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![first], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let vector = |extent| TestValue::Array(Array::vector(vec![1f32; extent]).unwrap());
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let outputs = context
            .inline_program(
                &program,
                vec![PartialEvaluationValue::known(vector(2)), context.unknown_input(vector_type, 1)],
            )
            .unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:f32[n], %1:f32[2] .
                let %2:f32[2], %3:f32[2] = guard [boundary="partial evaluation", declared_types=[f32[n], f32[n]]] %1 %0
                in ()"#},
        );
        let eager = EagerContext::<TestValue, TestOperation>::new();
        assert_eq!(evaluation.interpret(&eager, &[vector(2)]), Ok(vec![vector(2)]));
        assert_eq!(evaluation.interpret(&eager, &[vector(3)]), program.interpret(vec![vector(2), vector(3)]));
    }

    #[test]
    fn test_partial_evaluation_context_inline_program_preserves_exact_definitions_with_retained_references() {
        // A singleton actual matrix joins two formal identities. The reference retains its wider identity, but that
        // name cannot replace the narrower formal axis: preparation must keep a source-admissible representation.
        let narrow = DimensionType::new("narrow", DimensionBounds::new(1, Some(4)).unwrap());
        let wide = DimensionType::new("wide", DimensionBounds::new(1, Some(8)).unwrap());
        let exact = DimensionType::new("exact", DimensionBounds::new(3, Some(4)).unwrap());
        let vector =
            |dimension: &DimensionType| ArrayType::new(DataType::F32, Shape::new(vec![dimension.dimension().clone()]));
        let reference_type: ArrayIrType = ReferenceType::new(vector(&wide)).into();
        let matrix_type =
            ArrayType::new(DataType::F32, Shape::new(vec![narrow.dimension().clone(), wide.dimension().clone()]));
        let actual_matrix_type =
            ArrayType::new(DataType::F32, Shape::new(vec![exact.dimension().clone(), exact.dimension().clone()]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder.add_input(reference_type.clone());
        let dimension = builder.add_input(narrow.clone().into());
        builder.add_input(matrix_type.into());
        let output =
            builder.add_instruction(ZeroOperation::new(vector(&narrow)), vec![], vec![dimension], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        let reference =
            |extent| ArrayIrValue::Reference(ArrayReference::new(Array::vector(vec![1f32; extent]).unwrap()));
        let dimension = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());
        let matrix = ArrayIrValue::Array(Array::matrix(3, 3, vec![1f32; 9]).unwrap());
        let expected = program.interpret(vec![reference(3), dimension.clone(), matrix.clone()]).unwrap();
        let context =
            PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new());
        let inputs = vec![
            context.unknown_input(reference_type, 0),
            PartialEvaluationValue::known(dimension.clone()),
            context.unknown_input(actual_matrix_type.into(), 2),
        ];
        let outputs = context.inline_program(&program, inputs).unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:ref<f32[wide]>, %1:f32[exact, exact] .
                let %2:f32[3, wide] = guard [
                    boundary="partial evaluation",
                    declared_types=[ref<f32[wide]>, f32[narrow, wide]],
                    retained_identities=[wide],
                ] %0 %1
                in ()"#},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[reference(3), matrix.clone()]), Ok(expected));
        let direct_error = program.interpret(vec![reference(4), dimension, matrix.clone()]);
        assert_eq!(
            direct_error,
            Err(ProgramError::Type(TypeError::custom(DimensionError::InputDimensionMismatch {
                dimension: "wide".to_owned(),
                expected: 4,
                actual: 3,
            }))),
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[reference(4), matrix]), direct_error);
    }

    #[test]
    fn test_partial_evaluation_context_inline_program_rejects_unguardable_entries() {
        // An operation family without an entry guard cannot preserve an unproven entry relationship, so inlining a
        // program with a mixed signature is rejected instead of dropping its entry check.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![n.dimension().clone()]));
        let mut builder = ProgramBuilder::<Array, TestOrderedStateOperation>::new();
        let first = builder.add_input(vector_type.clone());
        builder.add_input(vector_type.clone());
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![first], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        assert_eq!(
            context
                .inline_program(
                    &program,
                    vec![
                        PartialEvaluationValue::known(Array::vector(vec![1f32; 2]).unwrap()),
                        context.unknown_input(vector_type, 1),
                    ],
                )
                .map(|_| ()),
            Err(ProgramError::UnsupportedOperation {
                message: "the input types of `partial evaluation` leave identity relationships unproven, but the \
                          operation family cannot represent the guard required to preserve these input checks"
                    .to_string(),
            }),
        );
        assert!(context.state.builder.borrow().instructions().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_inline_program_replays_repeated_and_forced_renamed_dimensions() {
        // Each replay rebuilds its constant and defines a fresh arithmetic result. Both copies share one actual `q`,
        // but their result identities must remain distinct and their zeros must use the corresponding definition.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, q] = ["n", "q"].map(|name| DimensionType::new(name, bounds));
        let one_type = DimensionType::from(Dimension::Static(1));
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let dimension = builder.add_input(n.clone().into());
        let one = builder.add_constant(TestValue::Dimension(DimensionValue::constant(1).unwrap()));
        let result = builder
            .add_instruction(DimensionAddOperation::new(&n, &one_type).unwrap(), Vec::new(), vec![dimension, one], None)
            .unwrap()[0];
        let ArrayIrType::Dimension(result_type) = builder.atoms()[result.index()].r#type().into_owned() else {
            panic!("expected a dimension result");
        };
        let zero = builder
            .add_instruction(
                TestOperation::Zero(ZeroOperation::new(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![result_type.simplified_dimension()]),
                ))),
                Vec::new(),
                vec![result],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![result, zero], vec![Placeholder], vec![Placeholder; 2])
            .unwrap();
        let parent = EagerContext::<TestValue, TestOperation>::new();
        let context = PartialEvaluationContext::new(parent);
        let input = context.unknown_input(q.clone().into(), 0);
        let first = context.inline_program(&program, vec![input.clone()]).unwrap();
        let second = context.inline_program(&program, vec![input]).unwrap();
        let evaluation = context.into_evaluation(first.into_iter().chain(second).collect()).unwrap();
        let types = evaluation.program().output_types();
        assert_ne!(types[0], types[2]);
        let (ArrayIrType::Dimension(first), ArrayIrType::Dimension(second)) = (&types[0], &types[2]) else {
            panic!("expected two dimension results");
        };
        assert_eq!(types[1], ArrayType::new(DataType::F32, Shape::new(vec![first.simplified_dimension()])).into());
        assert_eq!(types[3], ArrayType::new(DataType::F32, Shape::new(vec![second.simplified_dimension()])).into());
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
            lambda %0:dimension<q ∈ [1, 8)> .
            let %1:dimension<1> = const 1
                %2:dimension<n + 1 ∈ [2, 9)> = dimension_add %0 %1
                %3:f32[n + 1] = zero [type=f32[n + 1]] %2
                %4:dimension<1> = const 1
                %5:dimension<n + 1 ∈ [2, 9)> = dimension_add %0 %4
                %6:f32[n + 1] = zero [type=f32[n + 1]] %5
            in (%2, %3, %5, %6)"},
        );
        let result = TestValue::Dimension(DimensionValue::constant(3).unwrap());
        let zero = TestValue::Array(Array::vector(vec![0f32; 3]).unwrap());
        assert_eq!(
            evaluation.interpret(&parent, &[TestValue::Dimension(DimensionValue::constant(2).unwrap())]),
            Ok(vec![result.clone(), zero.clone(), result, zero]),
        );

        // Explicit deferral uses the renamed arithmetic payload even with a known symbolic parent tracer.
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let context = PartialEvaluationContext::new(outer.clone());
        let known = context.known_value(outer.input(q.into()));
        let region = program.entry_region_ref();
        let deferred = HashSet::from([InstructionId::new(region.id(), 0)]);
        let outputs = context.inline_region(region, vec![known], &deferred, None, None).unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
            lambda %0:dimension<q ∈ [1, 8)> .
            let %1:dimension<1> = const 1
                %2:dimension<n + 1 ∈ [2, 9)> = dimension_add %0 %1
                %3:f32[n + 1] = zero [type=f32[n + 1]] %2
            in (%2, %3)"},
        );
        assert!(matches!(
            evaluation.outputs(),
            [PartialEvaluationOutput::Unknown(0), PartialEvaluationOutput::Unknown(1)],
        ));
        let outputs = evaluation.interpret(&outer, &[]).unwrap();
        let atoms = outputs.iter().map(|output| output.atom_id().unwrap()).collect();
        let replayed = outer
            .builder()
            .borrow()
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(atoms, vec![Placeholder], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            replayed.interpret(vec![TestValue::Dimension(DimensionValue::constant(3).unwrap())]),
            Ok(vec![
                TestValue::Dimension(DimensionValue::constant(4).unwrap()),
                TestValue::Array(Array::vector(vec![0f32; 4]).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_region_observation() {
        let program = reference_ordering_program();
        let region = program.entry_region_ref();
        let observations = RefCell::new(Vec::new());
        let (known, residual) = replay_reference_ordering_program(region, None, None);
        let (observed_known, observed_residual) = replay_reference_ordering_program(region, Some(&observations), None);

        // Recording source instructions must not change ordering or either emitted program. The nested read has no
        // public outputs, so it must be recorded based on the residual instructions it emits.
        assert_eq!(known.to_string(), observed_known.to_string());
        assert_eq!(residual.to_string(), observed_residual.to_string());
        assert_eq!(known.instructions().len(), 0);
        assert_eq!(
            *observations.borrow(),
            vec![InstructionId::new(region.id(), 0), InstructionId::new(region.id(), 1)],
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_region_observation_with_reference_analysis() {
        let program = reference_ordering_program();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(None, true, &[]).unwrap();
        let observations = RefCell::new(Vec::new());
        let (known, residual) = replay_reference_ordering_program(region, None, Some(analysis.as_ref()));
        let (observed_known, observed_residual) =
            replay_reference_ordering_program(region, Some(&observations), Some(analysis.as_ref()));

        // Recording source instructions must not change ordering or either emitted program. The nested read has no
        // public outputs, so it must be recorded based on the residual instructions it emits.
        assert_eq!(known.to_string(), observed_known.to_string());
        assert_eq!(residual.to_string(), observed_residual.to_string());
        assert_eq!(known.instructions().len(), 1);
        assert_eq!(*observations.borrow(), vec![InstructionId::new(region.id(), 0)]);
    }

    #[test]
    fn test_partial_evaluation_context_inline_region_observation_preserves_validation() {
        let program = reference_ordering_program();
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis_with_configuration(None, true, &[]).unwrap();
        let observations = RefCell::new(Vec::new());
        let context = PartialEvaluationContext::new(TracingContext::<TestValue, TestOperation>::new());

        // Invalid input arity is rejected before replay, regardless of observation or reference analysis.
        assert!(matches!(
            context.inline_region(region, Vec::new(), &HashSet::new(), None, None),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        ),);
        assert!(matches!(
            context.inline_region(region, Vec::new(), &HashSet::new(), Some(&observations), None),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        ),);
        assert!(matches!(
            context.inline_region(region, Vec::new(), &HashSet::new(), None, Some(analysis.as_ref())),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        ),);
        assert!(matches!(
            context.inline_region(region, Vec::new(), &HashSet::new(), Some(&observations), Some(analysis.as_ref())),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
        ),);
        assert!(observations.borrow().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_inline_region_replays_renamed_regions_on_shared_reference_fallback() {
        // Passing the same source root twice keeps the conditional whole even with a known predicate. That fallback
        // must receive the renamed attached regions, not the source branch's `zero<n>` beside a `dimension<q>` input.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, q] = ["n", "q"].map(|name| DimensionType::new(name, bounds));
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type: ArrayIrType = ReferenceType::new(scalar_type).into();
        let mut branch = ProgramBuilder::<TestValue, TestOperation>::new();
        let dimension = branch.add_input(n.clone().into());
        let reference = branch.add_input(reference_type.clone());
        branch.add_input(reference_type.clone());
        let read = branch.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let zero = branch
            .add_instruction(
                TestOperation::Zero(ZeroOperation::new(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![n.simplified_dimension()]),
                ))),
                Vec::new(),
                vec![dimension],
                None,
            )
            .unwrap()[0];
        let branch = branch
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![zero, read], vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let branch = builder.import_program(branch);
        let dimension = builder.add_input(n.into());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let reference = builder.add_input(reference_type);
        let outputs = builder
            .add_instruction(
                ConditionOperation::new(),
                vec![branch, branch],
                vec![predicate, dimension, reference, reference],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let parent = EagerContext::<TestValue, TestOperation>::new();
        let context = PartialEvaluationContext::new(parent).with_reference_placement(ReferencePlacement::Stage);
        let dimension = context.unknown_input(q.into(), 0);
        let predicate = context.known_value(TestValue::Array(Array::scalar(true).unwrap()));
        let reference = ArrayReference::new(Array::scalar(7f32).unwrap());
        let reference = context.known_value(TestValue::Reference(reference));
        let region = program.entry_region_ref();
        let analysis = region.reference_analysis(0).unwrap();
        let outputs = context
            .inline_region(region, vec![dimension, predicate, reference], &HashSet::new(), None, Some(&analysis))
            .unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:dimension<q ∈ [1, 8)>, %1:bool[], %2:ref<f32[]> .
                let %3:f32[q], %4:f32[] = condition %1 %0 %2 %2 [
                    true={
                        lambda %0:dimension<q ∈ [1, 8)>, %1:ref<f32[]>, %2:ref<f32[]> .
                        let %3:f32[] = reference_read %1
                            %4:f32[q] = zero [type=f32[q]] %0
                        in (%4, %3)
                    },
                    false={
                        lambda %0:dimension<q ∈ [1, 8)>, %1:ref<f32[]>, %2:ref<f32[]> .
                        let %3:f32[] = reference_read %1
                            %4:f32[q] = zero [type=f32[q]] %0
                        in (%4, %3)
                    },
                ]
                in (%3, %4)"},
        );
        assert_eq!(
            evaluation.interpret(&parent, &[TestValue::Dimension(DimensionValue::constant(3).unwrap())]),
            Ok(vec![
                TestValue::Array(Array::vector(vec![0f32; 3]).unwrap()),
                TestValue::Array(Array::scalar(7f32).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_region_retains_incoming_guard_barriers() {
        // An unknown `ref<f32[n]>` next to a known exact `f32[3]` requires an entry guard, which defers the known print
        // of the body. Reference-aware replay of the guarded region must retain that incoming barrier too: its source
        // analysis starts after the guard, and must not clear the barrier merely because no source instruction has
        // deferred yet.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let array_type = ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension()]));
        let reference_type: ArrayIrType = ReferenceType::new(array_type.clone()).into();
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        builder.add_input(reference_type.clone());
        builder.add_input(array_type.into());
        let scalar = builder.add_input(scalar_type.clone());
        builder
            .add_instruction(
                TestOperation::Array(ArrayOperation::from(PrintOperation::<ArrayType>::new("known"))),
                Vec::new(),
                vec![scalar],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder; 3], Vec::new())
            .unwrap();
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let scalar = outer.input(scalar_type);
        let context = PartialEvaluationContext::new(outer.clone());
        let reference = context.unknown_input(reference_type, 0);
        let array = context.known_value(outer.constant(TestValue::Array(Array::vector(vec![1f32; 3]).unwrap())));
        let scalar = context.known_value(scalar);
        let region = program.entry_region_ref();
        let inputs = context
            .guard_inputs(&region.input_types(), vec![reference, array, scalar], !region.effects().classes().is_empty())
            .unwrap();
        let analysis = region.reference_analysis(0).unwrap();
        let outputs = context.inline_region(region, inputs, &HashSet::new(), None, Some(&analysis)).unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:ref<f32[n]>, %1:f32[3], %2:f32[] .
                let %3:f32[n] = guard [
                    boundary="partial evaluation",
                    declared_types=[ref<f32[n]>, f32[n]],
                    retained_identities=[n],
                ] %0 %1
                    %4:f32[] = print [label=known] %2
                in ()"#},
        );
        let parent = outer
            .builder()
            .borrow()
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder], Vec::new())
            .unwrap();
        assert_eq!(
            parent.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[3] = const [1.0, 1.0, 1.0]
                in ()"},
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program() {
        // Partition `x - -a` with `a` known. Its single-operation halves can serve as boundary operations;
        // subtraction makes swapping the known coefficient and unknown input observable in the result.
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(ArrayType::scalar(DataType::F64));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let difference = builder.add_instruction(SubOperation::new(), Vec::new(), vec![x, negated], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![difference], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let partition = program.partition(&[true, false]).unwrap().forward_residuals().unwrap();
        let outputs = context
            .inline_partitioned_program(
                partition,
                Some(program.entry_region_ref()),
                &[
                    PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
                    context.unknown_input(ArrayType::scalar(DataType::F64), 0),
                ],
                |_| (ArrayOperation::Neg(NegOperation::new()), Vec::new()),
                |_| (ArrayOperation::Sub(SubOperation::new()), Vec::new()),
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_unknown());
        assert!(matches!(outputs[0].materialization(), PartialValueMaterialization::Variable { .. }));

        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.inputs,
            vec![PartialEvaluationInput::Unknown(0), PartialEvaluationInput::Known(Array::scalar(-2.0_f64).unwrap())],
        );
        assert_eq!(evaluation.outputs, vec![PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(evaluation.program.instructions()[0].inputs(), &[AtomId::new(0), AtomId::new(1)]);
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::scalar(5.0).unwrap()]),
            Ok(vec![Array::scalar(5.0 - (-2.0_f64)).unwrap()]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program_forwards_known_outputs() {
        // Partition `(-a, x - -a)` with `a` known. The residual input that `-a` feeds is the known output itself,
        // so the known-side operation returns `-a` once and the residual operation consumes that output.
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(ArrayType::scalar(DataType::F64));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let difference = builder.add_instruction(SubOperation::new(), Vec::new(), vec![x, negated], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![negated, difference], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let partition = program.partition(&[true, false]).unwrap().forward_residuals().unwrap();
        assert_eq!(
            partition.residual_inputs(),
            &[ResidualInputSource::UnknownInput(1), ResidualInputSource::KnownOutput(0)]
        );
        let outputs = context
            .inline_partitioned_program(
                partition,
                Some(program.entry_region_ref()),
                &[
                    PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
                    context.unknown_input(ArrayType::scalar(DataType::F64), 0),
                ],
                |_| (ArrayOperation::Neg(NegOperation::new()), Vec::new()),
                |_| (ArrayOperation::Sub(SubOperation::new()), Vec::new()),
            )
            .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(-2.0f64).unwrap()));
        assert!(outputs[1].is_unknown());

        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.inputs,
            vec![PartialEvaluationInput::Unknown(0), PartialEvaluationInput::Known(Array::scalar(-2.0f64).unwrap())],
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::scalar(5.0).unwrap()]),
            Ok(vec![Array::scalar(-2.0f64).unwrap(), Array::scalar(5.0 - (-2.0f64)).unwrap()]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program_all_known() {
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![negated], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let partition = program.partition(&[true]).unwrap().forward_residuals().unwrap();

        // Preserve the empty residual program's boundary with a region wrapper. It emits no outputs and is removed
        // by finalization because it has no observable effects.
        let outputs = context
            .inline_partitioned_program(
                partition,
                Some(program.entry_region_ref()),
                &[PartialEvaluationValue::known(Array::scalar(2.0).unwrap())],
                |_| (ArrayOperation::Neg(NegOperation::new()), Vec::new()),
                |program| (ArrayOperation::LinearCall(LinearCallOperation::new(0)), vec![program.clone(), program]),
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(-2.0_f64).unwrap()));
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert!(evaluation.inputs.is_empty());
        assert_eq!(evaluation.outputs, vec![PartialEvaluationOutput::Known(Array::scalar(-2.0_f64).unwrap())]);
        assert!(evaluation.program.instructions().is_empty());
        assert!(evaluation.program.input_ids().is_empty());
        assert!(evaluation.program.output_ids().is_empty());
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(vec![Array::scalar(-2.0_f64).unwrap()]));
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program_without_forwarding() {
        // Partition `(-a, x - -a, -a * x)` with `a` known. The ordinary partition returns `-a` as a known output and
        // again as a residual edge, while the forwarded one feeds the residual program from the known output. Both
        // wirings must reassemble the same outputs.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(ArrayType::scalar(DataType::F64));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let difference = builder.add_instruction(SubOperation::new(), Vec::new(), vec![x, negated], None).unwrap()[0];
        let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![negated, x], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(
                vec![negated, difference, product],
                vec![Placeholder; 2],
                vec![Placeholder; 3],
            )
            .unwrap();
        let ordinary = program.partition(&[true, false]).unwrap();
        let forwarded = program.partition(&[true, false]).unwrap().forward_residuals().unwrap();
        assert_eq!(
            ordinary.residual_inputs(),
            &[ResidualInputSource::UnknownInput(1), ResidualInputSource::ResidualEdge(0)]
        );
        assert_eq!(
            forwarded.residual_inputs(),
            &[ResidualInputSource::UnknownInput(1), ResidualInputSource::KnownOutput(0)],
        );
        assert_eq!(ordinary.known_program().output_ids().len(), 2);
        assert_eq!(forwarded.known_program().output_ids().len(), 1);
        let inline = |partition| {
            let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
            let inputs = [
                PartialEvaluationValue::known(Array::scalar(2.0).unwrap()),
                context.unknown_input(ArrayType::scalar(DataType::F64), 0),
            ];
            let outputs = context
                .inline_partitioned_program(
                    partition,
                    Some(program.entry_region_ref()),
                    &inputs,
                    |program| (ArrayOperation::LinearCall(LinearCallOperation::new(0)), vec![program.clone(), program]),
                    |program| (ArrayOperation::LinearCall(LinearCallOperation::new(0)), vec![program.clone(), program]),
                )
                .unwrap();
            assert_eq!(outputs[0].as_known(), Some(&Array::scalar(-2.0f64).unwrap()));
            context
                .into_evaluation(outputs)
                .unwrap()
                .interpret(&EagerContext::new(), &[Array::scalar(5.0).unwrap()])
        };
        let expected = vec![
            Array::scalar(-2.0f64).unwrap(),
            Array::scalar(5.0 - (-2.0f64)).unwrap(),
            Array::scalar(-2.0f64 * 5.0).unwrap(),
        ];
        assert_eq!(inline(ordinary), Ok(expected.clone()));
        assert_eq!(inline(forwarded), Ok(expected));
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program_rejects_missing_inputs() {
        // Partition `x - -a` with `a` known. A call that omits the unknown input `x` is rejected before the known-side
        // operation is even built, so no known work is left behind.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(ArrayType::scalar(DataType::F64));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let difference = builder.add_instruction(SubOperation::new(), Vec::new(), vec![x, negated], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![difference], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let built = Cell::new(false);
        assert_eq!(
            context
                .inline_partitioned_program(
                    program.partition(&[true, false]).unwrap(),
                    Some(program.entry_region_ref()),
                    &[PartialEvaluationValue::known(Array::scalar(2.0).unwrap())],
                    |_| {
                        built.set(true);
                        (ArrayOperation::Neg(NegOperation::new()), Vec::new())
                    },
                    |_| (ArrayOperation::Sub(SubOperation::new()), Vec::new()),
                )
                .map(|outputs| outputs.len()),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
        );
        assert!(!built.get());
    }

    #[test]
    fn test_partial_evaluation_context_inline_partitioned_program_guards_boundary_entry() {
        // Partition `x - -a` over `[f64[n], f64[n]]` with `a` known as an exact `f64[3]` and `x` unknown at `f64[n]`.
        // Both partitions are seeded at the declared types, so neither checks that `x` has length `3`. The boundary's
        // entry check must survive as a residual guard, so that the residual program rejects every input that the
        // source program rejects.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = builder.add_input(vector_type.clone());
        let x = builder.add_input(vector_type.clone());
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let difference = builder.add_instruction(SubOperation::new(), Vec::new(), vec![x, negated], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![difference], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let partition = program.partition(&[true, false]).unwrap().forward_residuals().unwrap();
        let known = Array::vector(vec![2.0f64; 3]).unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let outputs = context
            .inline_partitioned_program(
                partition,
                Some(program.entry_region_ref()),
                &[PartialEvaluationValue::known(known.clone()), context.unknown_input(vector_type, 0)],
                |_| (ArrayOperation::Neg(NegOperation::new()), Vec::new()),
                |_| (ArrayOperation::Sub(SubOperation::new()), Vec::new()),
            )
            .unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:f64[n], %1:f64[3], %2:f64[3] .
                let %3:f64[3], %4:f64[3] = guard [boundary="partial evaluation", declared_types=[f64[n], f64[n]]] %1 %0
                    %5:f64[3] = sub %4 %2
                in (%5)"#},
        );
        let conforming = Array::vector(vec![1.0f64; 3]).unwrap();
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&conforming)),
            Ok(vec![Array::vector(vec![3.0f64; 3]).unwrap()]),
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&conforming)),
            program.interpret(vec![known.clone(), conforming]),
        );
        let nonconforming = Array::vector(vec![1.0f64; 4]).unwrap();
        assert!(program.interpret(vec![known.clone(), nonconforming.clone()]).is_err());
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&nonconforming)),
            program.interpret(vec![known, nonconforming]),
        );
    }

    #[test]
    fn test_partial_evaluation_context_known_constant() {
        // `known_constant` recovers a known value's staged-constant payload. An eager known value always resolves
        // to a constant, while under a staging known-side context only literal-backed tracers do.
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        assert_eq!(context.known_constant(&Array::scalar(5.0).unwrap()), Ok(Array::scalar(5.0).unwrap()));
        let staging = TestArrayTracingContext::new();
        let staging_context = PartialEvaluationContext::new(staging.clone());
        let symbolic = staging.input(ArrayType::scalar(DataType::F64));
        let literal = staging.constant(Array::scalar(4.0).unwrap());
        assert_eq!(staging_context.known_constant(&literal), Ok(Array::scalar(4.0).unwrap()));
        assert!(matches!(
            staging_context.known_constant(&symbolic),
            Err(ProgramError::MalformedProgram(message))
                if message == "a known value crossing into a nested residual program does not resolve to a constant \
                    in the active known-side context",
        ),);
    }

    #[test]
    fn test_partial_evaluation_context_all_knowns_are_constants() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let staging = TestArrayTracingContext::new();
        let staging_context = PartialEvaluationContext::new(staging.clone());
        let symbolic = staging.input(ArrayType::scalar(DataType::F64));
        let literal = staging.constant(Array::scalar(4.0).unwrap());

        // A known feeder still occupies an input of the residual program.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();

        assert!(context.all_knowns_are_constants(&PartialEvaluation::<TestArrayContext> {
            program: program.clone(),
            inputs: vec![PartialEvaluationInput::Known(Array::scalar(1.0).unwrap())],
            outputs: vec![
                PartialEvaluationOutput::Unknown(0),
                PartialEvaluationOutput::Known(Array::scalar(2.0).unwrap())
            ],
        }),);

        assert!(!staging_context.all_knowns_are_constants(&PartialEvaluation::<TestArrayTracingContext> {
            program: program.clone(),
            inputs: vec![PartialEvaluationInput::Known(symbolic.clone())],
            outputs: vec![PartialEvaluationOutput::Unknown(0)],
        }),);

        assert!(staging_context.all_knowns_are_constants(&PartialEvaluation::<TestArrayTracingContext> {
            program: program.clone(),
            inputs: vec![PartialEvaluationInput::Known(literal.clone())],
            outputs: vec![PartialEvaluationOutput::Unknown(0), PartialEvaluationOutput::Known(literal)],
        }),);

        // Symbolic outputs must also reject constant-only reconstruction even when every feeder is constant.
        assert!(!staging_context.all_knowns_are_constants(&PartialEvaluation::<TestArrayTracingContext> {
            program,
            inputs: vec![PartialEvaluationInput::Unknown(0)],
            outputs: vec![PartialEvaluationOutput::Unknown(0), PartialEvaluationOutput::Known(symbolic)],
        }),);
    }

    #[test]
    fn test_partial_evaluation_context_into_evaluation() {
        // A retained binding error wins over ownership errors, including when another context clone is still live.
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let retained = context.clone();
        let expected_error = ProgramError::Type(TypeError::invalid("expected 1 input but got 0"));
        assert_eq!(context.bind(NegOperation::new(), Vec::new(), &[]).unwrap_err(), expected_error);
        assert_eq!(context.into_evaluation(Vec::new()).map(|_| ()), Err(expected_error));
        drop(retained);

        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let retained = context.clone();
        assert_eq!(context.into_evaluation(Vec::new()).map(|_| ()), Err(ProgramError::EscapedProgramBuilder),);
        drop(retained);

        // Detaching configuration keeps the original residual handles, so either configuration still detects the
        // other owner even though their outer state handles are distinct.
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let retained = context.clone().with_allow_effect_folding(false);
        assert!(!Rc::ptr_eq(&context.state, &retained.state));
        assert_eq!(context.into_evaluation(Vec::new()).map(|_| ()), Err(ProgramError::EscapedProgramBuilder),);
        drop(retained);

        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let configured = context.clone().with_allow_effect_folding(false);
        drop(context);
        let input = configured.unknown_input(ArrayType::scalar(DataType::F32), 0);
        let outputs = configured.residualize(NegOperation::new(), Vec::new(), &[input]).unwrap();
        let evaluation = configured.into_evaluation(outputs).unwrap();
        assert_eq!(evaluation.inputs(), &[PartialEvaluationInput::Unknown(0)]);
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = neg %0
                in (%1)"},
        );
    }

    #[test]
    fn test_partial_evaluation_context_prepare_root_inputs_rejects_unguardable_entries() {
        // An operation family without an entry guard cannot preserve an unproven entry relationship, so preparing a
        // mixed signature is rejected instead of dropping its entry check.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![n.dimension().clone()]));
        let mut builder = ProgramBuilder::<Array, TestOrderedStateOperation>::new();
        let first = builder.add_input(vector_type.clone());
        builder.add_input(vector_type.clone());
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![first], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestOrderedStateOperation>::new());
        assert_eq!(
            context
                .prepare_root_inputs(
                    program.entry_region_ref(),
                    &[PartialValue::Known(Array::vector(vec![1f32; 2]).unwrap()), PartialValue::Unknown(vector_type)],
                )
                .map(|_| ()),
            Err(ProgramError::UnsupportedOperation {
                message: "the input types of `partial evaluation` leave identity relationships unproven, but the \
                          operation family cannot represent the guard required to preserve these input checks"
                    .to_string(),
            }),
        );

        // Family validation must precede residual-header allocation, leaving a rejected preparation reusable.
        assert!(context.state.builder.borrow().input_ids().is_empty());
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert!(context.state.inputs.borrow().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_guard_inputs() {
        // The boundary `[dimension<n>, dimension<n>, dimension<m>, dimension<m>]` belongs to no region. A known
        // `dimension<b>` next to an unknown `dimension<a>` leaves `n` unproven, so a residual guard checks them:
        // the known value becomes a residual input of that guard and stays known, and the unknown takes the known
        // representation. A known and an unknown `dimension<c>` share one identity, which needs no guard.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, m, a, b, c] = ["n", "m", "a", "b", "c"].map(|name| DimensionType::new(name, bounds));
        let declared_types = [n.clone(), n, m.clone(), m].map(ArrayIrType::from);
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let known_b = outer.input(b.clone().into());
        let known_c = outer.input(c.clone().into());
        let context = PartialEvaluationContext::new(outer);
        let known_b = context.known_value(known_b);
        let known_c = context.known_value(known_c);
        let unknown_a = context.unknown_input(a.into(), 0);
        let unknown_c = context.unknown_input(c.clone().into(), 1);
        let inputs = vec![known_b.clone(), unknown_a, known_c.clone(), unknown_c.clone()];
        let outputs = context.guard_inputs(&declared_types, inputs, false).unwrap();
        assert_eq!(outputs[0].as_known(), known_b.as_known());
        assert!(outputs[1].is_unknown());
        assert_eq!(outputs[1].r#type().into_owned(), ArrayIrType::from(b));
        assert_eq!(outputs[2].as_known(), known_c.as_known());
        assert!(outputs[3].is_unknown());
        assert_eq!(outputs[3].r#type(), unknown_c.r#type());
        let evaluation = context.into_evaluation(vec![outputs[1].clone(), outputs[3].clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:dimension<a ∈ [1, 8)>, %1:dimension<c ∈ [1, 8)>, %2:dimension<b ∈ [1, 8)> .
                let %3:dimension<b ∈ [1, 8)>, %4:dimension<b ∈ [1, 8)> = guard [
                    boundary="partial evaluation",
                    declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                    retained_identities=[b],
                ] %2 %0
                in (%4, %1)"#},
        );
    }

    #[test]
    fn test_partial_evaluation_context_guard_inputs_preserves_known_inputs_behind_deferred_guards() {
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, a, b] = ["n", "a", "b"].map(|name| DimensionType::new(name, bounds));
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let first = builder.add_input(n.clone().into());
        builder.add_input(n.clone().into());
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![first], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        // With effect folding disabled, the guard over the known `dimension<a>` and `dimension<b>` stays residual. Its
        // output replaces only the member whose type it changes, so the first input stays known.
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let first = outer.input(a.clone().into());
        let second = outer.input(b.clone().into());
        let context = PartialEvaluationContext::new(outer).with_allow_effect_folding(false);
        let first = context.known_value(first);
        let second = context.known_value(second);
        let outputs = context.guard_inputs(&program.input_types(), vec![first.clone(), second], false).unwrap();
        assert_eq!(outputs[0].as_known(), first.as_known());
        assert!(outputs[1].is_unknown());
        assert_eq!(outputs[1].r#type(), first.r#type());
        assert!(context.defer_ordered_effects());
        let evaluation = context.into_evaluation(vec![outputs[0].clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:dimension<a ∈ [1, 8)>, %1:dimension<b ∈ [1, 8)> .
                let %2:dimension<a ∈ [1, 8)>, %3:dimension<a ∈ [1, 8)> = guard [
                    boundary="partial evaluation",
                    declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                    retained_identities=[a],
                ] %0 %1
                in ()"#},
        );

        // A deferral caused by an earlier residual check must preserve the same knownness as disabled folding.
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let first = outer.input(a.clone().into());
        let second = outer.input(b.clone().into());
        let context = PartialEvaluationContext::new(outer);
        let first = context.known_value(first);
        let second = context.known_value(second);
        let unknown = context.unknown_input(a.clone().into(), 0);
        context
            .fold_or_residualize(
                GuardOperation::new("earlier", vec![n.clone().into(), n.clone().into()])
                    .with_retained_identities(vec![a.to_variable()]),
                Vec::new(),
                &[unknown, second.clone()],
                None,
            )
            .unwrap();
        let outputs = context.guard_inputs(&program.input_types(), vec![first.clone(), second], false).unwrap();
        assert_eq!(outputs[0].as_known(), first.as_known());
        assert!(outputs[1].is_unknown());
        assert_eq!(outputs[1].r#type(), first.r#type());
        assert!(context.defer_ordered_effects());
        let evaluation = context.into_evaluation(vec![outputs[0].clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:dimension<a ∈ [1, 8)>, %1:dimension<b ∈ [1, 8)>, %2:dimension<a ∈ [1, 8)> .
                let %3:dimension<a ∈ [1, 8)>, %4:dimension<a ∈ [1, 8)> = guard [
                    boundary="earlier",
                    declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                    retained_identities=[a],
                ] %0 %1
                    %5:dimension<a ∈ [1, 8)>, %6:dimension<a ∈ [1, 8)> = guard [
                        boundary="partial evaluation",
                        declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                        retained_identities=[a],
                    ] %2 %1
                in ()"#},
        );
    }

    #[test]
    fn test_partial_evaluation_context_guard_inputs_rechecks_known_members_of_unknown_classes() {
        // A known `dimension<b>` and a known `dimension<c>` next to an unknown `dimension<a>` enter
        // `[dimension<n>, dimension<n>, dimension<n>]`. The guard over the known pair establishes their relationship,
        // and the guard over the complete entry checks the unknown input against that class. The latter re-checks both
        // known members, because dropping known members of a class is not safe in general (refer to
        // `PartialEvaluationContext::plan_entry_guard`).
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, a, b, c] = ["n", "a", "b", "c"].map(|name| DimensionType::new(name, bounds));
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        builder.add_input(n.clone().into());
        builder.add_input(n.clone().into());
        let output = builder.add_input(n.into());
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![output], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();

        // Disabling effect folding keeps the guard over the known pair in the residual program, next to the entry
        // guard.
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let first = outer.input(b.into());
        let second = outer.input(c.into());
        let context = PartialEvaluationContext::new(outer).with_allow_effect_folding(false);
        let inputs = vec![context.known_value(first), context.known_value(second), context.unknown_input(a.into(), 2)];
        let outputs = context.guard_inputs(&program.input_types(), inputs, false).unwrap();
        let evaluation = context.into_evaluation(vec![outputs[2].clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:dimension<a ∈ [1, 8)>, %1:dimension<b ∈ [1, 8)>, %2:dimension<c ∈ [1, 8)> .
                let %3:dimension<b ∈ [1, 8)>, %4:dimension<b ∈ [1, 8)> = guard [
                    boundary="partial evaluation",
                    declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                    retained_identities=[b],
                ] %1 %2
                    %5:dimension<b ∈ [1, 8)>, %6:dimension<b ∈ [1, 8)>, %7:dimension<b ∈ [1, 8)> = guard [
                        boundary="partial evaluation",
                        declared_types=[dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>, dimension<n ∈ [1, 8)>],
                        retained_identities=[b],
                    ] %1 %4 %0
                in (%7)"#},
        );
    }

    #[test]
    fn test_partial_evaluation_context_guard_inputs_requests_every_guard_before_mutating_state() {
        /// Operation family that represents guards with at most two members, so that it accepts the guard over the
        /// known inputs below and rejects the guard over the complete entry.
        #[derive(Clone, Debug)]
        struct PairGuardOperation(GuardOperation<ArrayIrType>);

        impl Operation for PairGuardOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                self.0.name()
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                self.0.infer_output_types(input_types, region_interfaces)
            }

            fn effects(&self) -> Cow<'_, Effects> {
                self.0.effects()
            }
        }

        impl OperationProvider<ArrayIrType, GuardOperation<ArrayIrType>> for PairGuardOperation {
            type Operation = Self;

            fn provide(
                request: GuardOperation<ArrayIrType>,
                _input_types: &[&ArrayIrType],
            ) -> Result<Self, ProgramError> {
                if request.declared_types().len() > 2 {
                    return Err(request.unsupported_error());
                }
                Ok(Self(request))
            }
        }

        // The known `dimension<b>` and `dimension<c>` need a guard of their own, which a staging parent would fold
        // into its program, and the unknown `dimension<a>` needs a guard over the complete entry, which the family
        // rejects. Both are requested before the first one folds, so the rejection leaves both programs unchanged.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let [n, a, b, c] = ["n", "a", "b", "c"].map(|name| DimensionType::new(name, bounds));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, PairGuardOperation>::new();
        let output = builder.add_input(n.clone().into());
        builder.add_input(n.clone().into());
        builder.add_input(n.into());
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        let outer = TracingContext::<ArrayIrValue<Array>, PairGuardOperation>::new();
        let context = PartialEvaluationContext::new(outer.clone());
        let inputs = vec![
            PartialEvaluationValue::known(outer.input(b.into())),
            PartialEvaluationValue::known(outer.input(c.into())),
            context.unknown_input(a.into(), 2),
        ];
        assert_eq!(
            context.guard_inputs(&program.input_types(), inputs, false).map(|_| ()),
            Err(ProgramError::UnsupportedOperation {
                message: "the input types of `partial evaluation` leave identity relationships unproven, but the \
                          operation family cannot represent the guard required to preserve these input checks"
                    .to_string(),
            }),
        );
        assert!(outer.builder().borrow().instructions().is_empty());
        assert!(context.state.builder.borrow().instructions().is_empty());
        assert_eq!(context.state.inputs.borrow().len(), 1);
    }

    #[test]
    fn test_partial_evaluation_context_lift() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let lifted = context.lift(Array::scalar(2.0).unwrap()).unwrap();
        assert_eq!(
            lifted.value().unwrap().materialization(),
            PartialValueMaterialization::Constant { residual_atom: None },
        );
        assert_eq!(lifted.value().unwrap().as_known(), Some(&Array::scalar(2.0).unwrap()));
        let truth = context.lift(Array::scalar(true).unwrap()).unwrap();
        assert_eq!(truth.concretize(), Ok(true));
    }

    #[test]
    fn test_partial_evaluation_context_bind() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let lifted = context.lift(Array::scalar(2.0).unwrap()).unwrap();
        let folded = context.bind(AddOperation::new(), Vec::new(), &[lifted.clone(), lifted.clone()]).unwrap();
        assert_eq!(folded.len(), 1);
        assert_eq!(folded[0].value().unwrap().as_known(), Some(&Array::scalar(4.0).unwrap()));
        assert_eq!(folded[0].r#type().into_owned(), ArrayType::scalar(DataType::F64));
        // A mixed bind retains the known input as a feeder and stages the multiplication.
        let unknown = PartialTracer::new(context.clone(), context.unknown_input(ArrayType::scalar(DataType::F64), 0));
        let mixed = context.bind(MulOperation::new(), Vec::new(), &[folded[0].clone(), unknown.clone()]).unwrap();
        assert!(mixed[0].value().unwrap().is_unknown());
        let output = mixed[0].value().unwrap().clone();
        drop((lifted, folded, unknown, mixed));
        let evaluation = context.into_evaluation(vec![output]).unwrap();
        assert_eq!(
            evaluation.inputs,
            vec![PartialEvaluationInput::Unknown(0), PartialEvaluationInput::Known(Array::scalar(4.0).unwrap())],
        );
        assert_eq!(evaluation.outputs, vec![PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program.to_string(),
            indoc! {"
            lambda %0:f64[], %1:f64[] .
            let %2:f64[] = mul %1 %0
            in (%2)
        "}
            .trim_end(),
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[Array::scalar(3.0).unwrap()]),
            Ok(vec![Array::scalar(12.0).unwrap()])
        );
    }

    #[test]
    fn test_partial_evaluation_context_bind_retains_materialization_error() {
        // A staged reference incorrectly marked as a literal has no constant payload to materialize. Binding a
        // swap retains that error, so later reads with valid inputs also fail without emitting parent work.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::scalar(DataType::F32)).into();
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let reference = outer.input(reference_type);
        let context = PartialEvaluationContext::new(outer.clone());
        let unknown = PartialTracer::new(context.clone(), context.unknown_input(scalar_type, 0));
        let malformed = PartialTracer::new(context.clone(), PartialEvaluationValue::known_constant(reference.clone()));
        let swap = TestOperation::ReferenceSwap(ReferenceSwapOperation::new());
        let poisoned = context.bind(swap, Vec::new(), &[malformed, unknown]).unwrap();
        assert_eq!(poisoned.len(), 1);
        assert!(matches!(poisoned[0].value(), Err(ProgramError::MalformedProgram(message))
                if message == "residual materialization required a constant payload for a known value \
                               that is not resolvable to a constant in the active known-side context"),);
        let read = TestOperation::ReferenceRead(ReferenceReadOperation::new());
        let known = PartialTracer::new(context.clone(), PartialEvaluationValue::known(reference));
        let later = context.bind(read, Vec::new(), &[known]).unwrap();
        assert!(matches!(later[0].value(), Err(ProgramError::MalformedProgram(message))
                if message == "residual materialization required a constant payload for a known value \
                               that is not resolvable to a constant in the active known-side context"),);
        assert!(outer.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_bind_retains_mismatched_builder_error() {
        // A failed bind (in this case, folding an operation whose known inputs belong to two different traces) does
        // not return an error; it poisons its outputs so the infallible operator sugar driving closures never panics.
        // The poison propagates through later binds, resolves `Opaque`, rejects concretizing extractions with the
        // deferred error, and surfaces that original error at the value boundary.
        let outer_a = TestArrayTracingContext::new();
        let outer_b = TestArrayTracingContext::new();
        let context = PartialEvaluationContext::new(outer_a.clone());
        let known_a = PartialTracer::new(
            context.clone(),
            PartialEvaluationValue::known(outer_a.input(ArrayType::scalar(DataType::F64))),
        );
        let known_b = PartialTracer::new(
            context.clone(),
            PartialEvaluationValue::known(outer_b.input(ArrayType::scalar(DataType::F64))),
        );
        let poisoned = context.bind(AddOperation::new(), Vec::new(), &[known_a.clone(), known_b]).unwrap();
        assert_eq!(poisoned.len(), 1);
        assert_eq!(format!("{}", poisoned[0]), "<poison:f64[]>");
        assert_eq!(poisoned[0].r#type().into_owned(), ArrayType::scalar(DataType::F64));
        assert!(matches!(context.resolve(&poisoned[0]), ValueResolution::Opaque));
        assert!(matches!(poisoned[0].concretize(), Err(ProgramError::MismatchedProgramBuilders)));

        // Poison propagates from inputs to outputs of later binds, and unwrapping at a boundary reports the original
        // deferred error rather than a generic poison error.
        let propagated = context.bind(MulOperation::new(), Vec::new(), &[known_a, poisoned[0].clone()]).unwrap();
        assert!(matches!(propagated[0].value(), Err(ProgramError::MismatchedProgramBuilders)));
        assert!(matches!(propagated[0].clone().into_value(), Err(ProgramError::MismatchedProgramBuilders)));
    }

    #[test]
    fn test_partial_evaluation_context_bind_retains_zero_output_failure() {
        let frozen = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        assert_eq!(frozen.freeze(), Ok(Array::scalar(1.0_f32).unwrap()));
        let live = ArrayReference::new(Array::scalar(2.0_f32).unwrap());
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let failed_reference = context.lift(TestValue::Reference(frozen)).unwrap();
        let later_reference = context.lift(TestValue::Reference(live.clone())).unwrap();
        let update = context.lift(TestValue::Array(Array::scalar(3.0_f32).unwrap())).unwrap();
        let failed = context.bind(ReferenceWriteOperation::new(), Vec::new(), &[failed_reference, update.clone()]);
        assert!(failed.unwrap().is_empty());

        // Clones retain the same failure and prevent unrelated later mutations, even without a poisoned input.
        let later = context.clone().bind(ReferenceWriteOperation::new(), Vec::new(), &[later_reference, update]);
        assert!(later.unwrap().is_empty());
        assert_eq!(live.read(), Ok(Array::scalar(2.0_f32).unwrap()));
        let error = context.into_evaluation(Vec::new()).unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
    }

    #[test]
    fn test_partial_evaluation_context_bind_retains_discarded_output_failure() {
        let frozen = ArrayReference::new(Array::scalar(1.0_f32).unwrap());
        assert_eq!(frozen.freeze(), Ok(Array::scalar(1.0_f32).unwrap()));
        let live = ArrayReference::new(Array::scalar(2.0_f32).unwrap());
        let context = PartialEvaluationContext::new(EagerContext::<TestValue, TestOperation>::new());
        let failed_reference = context.lift(TestValue::Reference(frozen)).unwrap();
        let poisoned = context.bind(ReferenceReadOperation::new(), Vec::new(), &[failed_reference]).unwrap();
        assert_eq!(poisoned.len(), 1);
        assert_eq!(poisoned[0].value().unwrap_err().downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen),);
        drop(poisoned);

        let later_reference = PartialEvaluationValue::known(TestValue::Reference(live.clone()));
        let update = PartialEvaluationValue::known(TestValue::Array(Array::scalar(3.0_f32).unwrap()));
        let error = context
            .fold_or_residualize(ReferenceWriteOperation::new(), Vec::new(), &[later_reference, update], None)
            .unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
        assert_eq!(live.read(), Ok(Array::scalar(2.0_f32).unwrap()));
        let output = PartialEvaluationValue::known(TestValue::Array(Array::scalar(4.0_f32).unwrap()));
        let error = context.into_evaluation(vec![output]).unwrap_err();
        assert_eq!(error.downcast_custom::<ReferenceError>(), Some(&ReferenceError::Frozen));
    }

    #[test]
    fn test_partial_evaluation_context_is_eager() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        assert!(context.is_eager());
        assert!(!PartialEvaluationContext::new(TestArrayTracingContext::new()).is_eager());
    }

    #[test]
    fn test_partial_evaluation_context_provenance() {
        let parent = TestArrayTracingContext::new();
        let (context, initial) = parent.invoke_with_provenance_scope(ProvenanceScope::new("parent"), || {
            (PartialEvaluationContext::new(parent.clone()), parent.provenance())
        });
        let cloned = context.clone();
        assert_eq!(context.provenance(), initial);
        assert_eq!(cloned.provenance(), initial);
        assert_eq!(parent.provenance(), Provenance::unknown());

        // The residual context snapshots its parent's provenance at construction, then shares its own active state
        // across clones. A local scope changes neither the parent nor the state restored after the scope exits.
        context.invoke_with_provenance_scope(ProvenanceScope::new("residual"), || {
            assert_eq!(context.provenance(), Provenance::scope(ProvenanceScope::new("residual"), initial.clone()));
            assert_eq!(cloned.provenance(), context.provenance());
            assert_eq!(parent.provenance(), Provenance::unknown());
        });
        assert_eq!(context.provenance(), initial);
        assert_eq!(cloned.provenance(), initial);
    }

    #[test]
    fn test_partial_evaluation_context_resolve() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let lifted = context.lift(Array::scalar(2.0).unwrap()).unwrap();
        assert!(
            matches!(context.resolve(&lifted), ValueResolution::Constant(value) if value == Array::scalar(2.0).unwrap())
        );
        let unknown = PartialTracer::new(context.clone(), context.unknown_input(ArrayType::scalar(DataType::F64), 0));
        assert!(matches!(context.resolve(&unknown), ValueResolution::Opaque));
        assert!(matches!(unknown.concretize(), Err(ProgramError::Concretization { message })
                if message == "cannot extract a concrete boolean from an unknown partial-evaluation value"),);
    }

    #[test]
    fn test_partial_evaluation_context_reference_identity() {
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::new_static(DataType::F32, [2])).into();
        let outer = TracingContext::<TestValue, TestOperation>::new();
        let parent_reference = outer.input(reference_type.clone());
        let expected = outer.reference_identity(&parent_reference).unwrap();
        let context = PartialEvaluationContext::new(outer);
        let known = PartialEvaluationValue::known(parent_reference);
        let original = PartialTracer::new(context.clone(), known.clone());
        assert_eq!(context.reference_identity(&original), Ok(expected));

        // A folded access keeps the known root's parent identity. An unknown reference input belongs to the
        // residual builder's separate namespace.
        let operation = TestOperation::ReferenceRead(ReferenceReadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
        ]));
        let read = context.residualize(operation, Vec::new(), &[known]).unwrap();
        assert_eq!(read[0].r#type().as_ref(), &ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        assert_eq!(context.reference_identity(&original), Ok(expected));
        let unknown = PartialTracer::new(context.clone(), context.unknown_input(reference_type, 0));
        assert!(matches!(context.reference_identity(&unknown), Ok(Some(ReferenceIdentity::Staged { .. }))));
        assert_ne!(context.reference_identity(&unknown).unwrap(), expected);

        let value =
            PartialTracer::new(context.clone(), context.unknown_input(ArrayType::scalar(DataType::F32).into(), 1));
        assert_eq!(context.reference_identity(&value), Ok(None));
    }

    #[test]
    fn test_partial_evaluation_context_reference_identity_for_captured_accesses() {
        let outer = TracingContext::<TestCapture, TestCaptureOperation>::new();
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::new_static(DataType::F32, [2])).into();
        let capture = outer.constant(CaptureReference::new(0, reference_type.clone()));
        let expected = outer.reference_identity(&capture).unwrap();
        let context = PartialEvaluationContext::new(outer.clone());
        let captured = PartialEvaluationValue::known_constant(capture);
        let view = context
            .residualize(
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
                    axis: 0,
                    index: ArrayReferenceTransformIndex::Static(0),
                }]),
                Vec::new(),
                std::slice::from_ref(&captured),
            )
            .unwrap()
            .remove(0);
        let original = PartialTracer::new(context.clone(), captured);
        let view = PartialTracer::new(context.clone(), view);
        let parent_atom_count = outer.builder().borrow().atoms().len();
        assert_eq!(context.reference_identity(&original), Ok(expected));
        assert_eq!(context.reference_identity(&view), Ok(None));
        assert_eq!(outer.builder().borrow().atoms().len(), parent_atom_count);

        // The residualized access materialized the capture as a residual constant and recorded its parent identity
        // in state that clones share, so a residual variable naming that constant resolves through a clone.
        let PartialValueMaterialization::Constant { residual_atom: Some(residual_atom) } =
            original.value().unwrap().materialization()
        else {
            panic!("residualizing the access must materialize the captured reference as a residual constant");
        };
        let residual = PartialTracer::new(
            context.clone(),
            PartialEvaluationValue::variable(reference_type.clone(), residual_atom),
        );
        assert_eq!(context.clone().reference_identity(&residual), Ok(expected));

        let other = context.lift(CaptureReference::new(1, reference_type)).unwrap();
        assert_ne!(context.reference_identity(&other).unwrap(), expected);
        assert_eq!(
            context.reference_identity(&other),
            outer.reference_identity(other.value().unwrap().as_known().unwrap()),
        );
    }

    #[test]
    fn test_partial_evaluation_context_reference_identity_for_unresolved_inherited_capture() {
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::scalar(DataType::F32)).into();
        let outer = TracingContext::<TestCapture, TestCaptureOperation>::new();
        let context = PartialEvaluationContext::new(outer.clone());

        // Inherited constants enter the residual builder without being materialized through the parent context.
        // Seed that state directly: no parent identity has been recorded for this symbolic capture.
        let captured =
            context.state.builder.borrow_mut().add_constant(CaptureReference::new(0, reference_type.clone()));
        let captured = PartialTracer::new(context.clone(), PartialEvaluationValue::variable(reference_type, captured));
        assert_eq!(context.reference_identity(&captured), Ok(None));
        assert!(outer.builder().borrow().atoms().is_empty());
    }

    #[test]
    fn test_partial_evaluation_context_zero() {
        let context = PartialEvaluationContext::new(TestArrayContext::new());
        let zero = context.zero(&ArrayType::scalar(DataType::Boolean)).unwrap();
        assert_eq!(zero.value().unwrap().as_known(), Some(&Array::scalar(false).unwrap()));
        assert_eq!(zero.concretize(), Ok(false));
    }
}
