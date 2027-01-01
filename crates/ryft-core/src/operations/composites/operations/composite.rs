use std::borrow::Cow;
use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;

use serde::Serialize;

use crate::arrays::{ArrayIrType, ArrayReferenceTransform, ShardingDimension};
use crate::axes::Axis;
use crate::batching::{
    BatchAxis, BatchableOperation, BatchedProgram, BatchingContext, BatchingDriver, BatchingError, BatchingLevelExtent,
    ProgramBatchingOutputAxesPolicy,
};
use crate::contexts::{Context, Domain, StagingContext};
use crate::differentiation::{
    CotangentAccumulator, CotangentBatchingPolicy, CotangentDestinationKind, DifferentiableOperation,
    DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual, DifferentiationError,
    DifferentiationPolicy, ResidualZeroProvider, TransposableOperation, TranspositionContext, TranspositionDriver,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, check_types};
use crate::operations::arithmetic::AddOperation;
use crate::operations::collectives::{CollectiveAxes, CollectiveOperation, HiddenAxes};
use crate::operations::composites::operations::composite_transpose::{
    CompositeTransposeOperation, CompositeTransposeRules,
};
use crate::operations::composites::operations::{
    CompositeConversion, NamedCompositeOperation, transpose_carrier_batching,
};
use crate::operations::composites::rules::definitions::CompositeKey;
use crate::operations::composites::rules::specializations::CustomRuleSpecializer;
use crate::operations::composites::rules::{
    CustomRuleBatching, CustomRuleBatchingLevel, CustomRuleBatchingSpecializationKey, CustomRuleDerivationKind,
    CustomRuleDerivedDefinitionKey, CustomRuleForwardSpecializationKey, CustomRuleReference, CustomRuleSource,
    CustomRuleTracer,
};
use crate::operations::composites::{derive_bijective_identity_renaming, describe_composite};
use crate::operations::constants::zero::Zero;
use crate::operations::sharding::{LockstepDomain, LockstepOperation, LockstepValue};
use crate::parameters::{Parameter, Placeholder};
use crate::partial::{
    PartialEvaluationContext, PartialEvaluationDriver, PartialEvaluationValue, PartialValue,
    PartiallyEvaluatableOperation,
};
use crate::programs::serialization::{SerializationEncoder, SerializationError};
use crate::programs::{
    AttachedRegions, EffectsSummary, InputRegionProvenance, MaybeZero, Operation, OperationBoundaryPruning,
    OperationFormatter, OperationProvider, OutputRegionProvenance, ProgramBuilder, ProgramError,
    ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceBoundary, ReferenceDischargeContext,
    ReferenceDischargeDriver, ReferenceDischargePolicy, ReferenceDischargeValue, ReferenceDischargeableOperation,
    RegionDataFlow, RegionInterface, RegionLiveness, RegionRef, RegionSlot, SemanticKeyEncoder, Type, TypeError,
    TypeIdentityRenaming, Typed, TypedProgram, Value,
};
use crate::tracing::{TracingContext, TracingScope};

/// Forward mode differentiation (i.e., Jacobian-Vector Product or JVP) rule of a [`CompositeOperation`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize)]
pub enum CompositeJvpRule {
    /// No forward mode rule. Forward mode differentiation is rejected, and reverse mode requires a reverse mode rule.
    #[default]
    Absent,

    /// Explicit forward mode differentiation rule `(p, x, ẋ) → (y, ẏ)`, which is a `"jvp"` rule region of a call with
    /// attached rules and a retained callback of a call with retained rules.
    Explicit,

    /// Forward mode differentiation rule derived by differentiating the primal region, which is an explicit
    /// registration choice rather than a fallback for a missing rule.
    Derived,
}

/// Canonical operation name for [`CompositeOperation`].
pub const COMPOSITE_OPERATION_NAME: &str = "composite";

/// Higher-order [`Operation`] that calls a primal program with custom derivative rules. It is the operation that
/// [`Composite`](crate::Composite) functions stage, and it is the one boundary through which every transform treats
/// a function whose derivative is not the derivative of its implementation (e.g., a fused or foreign kernel, or a
/// numerically stabilized derivative). The primal program is attached as the computation region `"primal"`, and
/// ordinary execution, lowering, and partial evaluation use it exclusively. A call has any of the following rules:
///
///   - a forward mode differentiation rule, which is either an explicit Jacobian-Vector Product (JVP) rule or the
///     derivative of the primal region (refer to [`CompositeJvpRule`] for more information), and
///   - reverse mode differentiation forward and backward (i.e., Vector-Jacobian Product or VJP) rules.
///
/// # Representations
///
/// The rules have one of two representations, which differ only in where the rule programs come from and in how those
/// programs follow batching and reference discharge:
///
///   - **Attached Rules:** Constructed using [`Self::from_rule_regions`], these are programs supplied as the
///     operation's attached rule regions (i.e., via the [`RegionDriver`](crate::RegionDriver) passed to
///     [`Context::bind`]), in the region order `["primal", "jvp", "forward", "backward"]`, where the rule regions that
///     a call does not have are omitted. They are used for pre-traced rule programs (e.g., by kernel staging), and they
///     follow their call through every program transform and family conversion like any other region.
///   - **Retained Rules:** Constructed using [`Self::new`], these are callbacks of a [`CustomRuleSource`] (e.g., a
///     registered [`CustomRuleDefinition`](crate::CustomRuleDefinition)), so an ordinary call traces only its primal
///     and never declares the effects of its rules. Each rule is traced on the first request of each static
///     specialization and cached by the definition's [`CustomRuleRegistration`](crate::CustomRuleRegistration).
///
/// # Interfaces
///
/// Writing the leading [`non_differentiated_count`](Self::non_differentiated_count) inputs as `p`, the remaining
/// _differentiated_ inputs as `x`, the primal outputs as `y`, the forward residuals as `r`, and tangents and
/// cotangents using a dot and an overbar, respectively, the rule interfaces are:
///
///   - **Primal:**   `(p, x) → y`,
///   - **JVP:**      `(p, x, ẋ) → (y, ẏ)`, with one tangent per differentiated input and one tangent per primal output,
///   - **Forward:**  `(p, x) → (y, r)`, with arbitrarily many residuals following the primal outputs, and
///   - **Backward:** `(p, r, ȳ) → x̄`, with one cotangent per primal output and one cotangent per differentiated input.
///
/// [`Operation::infer_output_types`] validates that attached rule regions realize exactly these interfaces, that only
/// `p` contains references, and that no output is a reference. Retained rules are validated when they are first traced.
/// A reference-typed residual must additionally have the type of a distinct plumbing input in `p`, because the forward
/// rule may hand a plumbing reference to the backward rule only by forwarding that input by identity (which
/// [`Composite::call`](crate::Composite::call) checks on the traced forward program). Keeping `p` explicit while
/// omitting its tangent and cotangent from the rules distinguishes an input that parameterizes the rules from an
/// ordinary input whose derivative merely happens to be zero. This is the same input split that
/// [`LinearCallOperation`](crate::LinearCallOperation) draws with its residual count. Batching is a canonical producer
/// of such inputs: a batching policy that threads batching state through a structurally batched region's boundary
/// (e.g., the array IR universe's first-class mapped extent) reintroduces that state as additional leading
/// non-differentiated inputs of the batched call.
///
/// # Rule Selection
///
/// The rules that a call has determine how each transform differentiates it:
///
/// | Rules                           | Forward Mode (`jvp`)           | Reverse Mode (`jvp_for_transpose`)   |
/// | ------------------------------- | ------------------------------ | ------------------------------------ |
/// | None                            | Rejected                       | Rejected                             |
/// | JVP rule (explicit or primal)   | Replays or derives the JVP     | Transposes the linearized JVP        |
/// | VJP rules                       | Rejected                       | Replays forward and stages backward  |
/// | JVP rule and VJP rules          | Replays or derives the JVP     | Replays forward and stages backward  |
///
/// A missing rule never silently falls back to differentiating the primal region, because that would replace a
/// deliberately custom derivative with the derivative of the primal implementation. Differentiating the primal region
/// is instead an explicit registration choice (i.e., [`CompositeJvpRule::Derived`]). Reverse mode replays the forward
/// rule and stages a [`CompositeTransposeOperation`] carrier for the backward rule, in the same representation as the
/// call. Retained rules may instead defer their forward rule to the backward pass, in which case reverse mode replays
/// the primal region and stages a carrier over the call's inputs, whose transposition replays the forward rule to
/// recover the residuals before it applies the backward rule.
///
/// # Batching
///
/// Batching a call with attached rules batches every attached region contract while retaining the call and its rules,
/// reconciling the batch axes of the logical outputs across the primal and rule regions. Batching a call with retained
/// rules batches its primal region and records the batching level, but traces no derivative rule. Its batched outputs
/// use the definition's declared layout, which maps every output at axis `0` by default. A definition's custom batching
/// rule takes precedence over structurally batching the primal region: its traced program becomes the batched call's
/// primal region, and it declares the batch axes of the outputs. Differentiating a batched call with retained rules
/// traces the rule at the unbatched types, sharing that specialization with unbatched calls, and batches the traced
/// program once per recorded level. A derivative whose natural layout is incompatible with the declared layout is
/// therefore rejected when it is first requested, not when the call is batched. In both representations, any boundary
/// inputs of the batching policy (e.g., a first-class batch extent) become leading non-differentiated inputs. A
/// definition that batches its calls sequentially without a custom batching rule is the exception: batching replaces
/// the call with a scan over the batch items whose body applies the unbatched call, so the batched call's derivatives
/// are those of the scan.
///
/// A custom batching rule also stays on the path of forward mode derivatives that are batched after they are taken.
/// Forward mode differentiation of an unbatched call with retained rules whose forward mode rule is derived from its
/// primal stages a derived call instead of inlining the derivative of the primal region, and batching that call applies
/// the derivative of the batching rule. The derived call's primal region is that derivative. In fused contexts, it
/// computes the outputs and their tangents, while partitioned contexts compute the outputs with the call itself and
/// stage a pushforward that computes only the tangents (for a pure primal region, since the pushforward recomputes the
/// primal; other primals are linearized inline, so that their effects run once). A pushforward is linear in its tangent
/// inputs, so it transposes by transposing its primal region inline (e.g., when a linearization is transposed). Reverse
/// mode inlines the derivative instead of staging a derived call, because that transposition would drop the batching
/// rule anyway.
///
/// # Dead Code Elimination
///
/// Pruning the unused outputs of a call removes them from its primal region while keeping every input, because the
/// rules may use inputs that the pruned primal does not, which is how JAX's dead code elimination treats its custom
/// derivative calls. A call with retained rules records which outputs of its rules it keeps, because its rules are
/// traced for the complete output structure: its forward mode differentiation and batching rules are projected onto
/// the kept outputs, and its reverse mode differentiation carrier keeps every output of the forward rule, whose pruned
/// outputs receive structural zero seeds. A call with attached rule regions, whose boundaries mirror the complete
/// primal boundary, stays whole, and so does a call whose forward mode rule is derived from its primal while its rules
/// have a custom batching rule, because the derived calls that its derivatives stage apply that rule to every output.
///
/// # Named Composite Calls
///
/// A call of a [`NamedComposite`](crate::NamedComposite) attaches the definition's cached body for its input types as
/// its primal region, shared through [`AttachedRegions::Callees`], so a program imports each body once however many
/// calls attach it, and every transform treats the call like any other call with retained rules. Refer to the
/// documentation of [`Self::key`] for more information.
///
/// Equality and hashing of calls with retained rules use the identity of the shared definition (i.e.,
/// [`Arc::ptr_eq`](std::sync::Arc::ptr_eq)), while rendering prints the complete key of a named definition, or the
/// human-readable name of any other definition.
pub struct CompositeOperation<V: Typed + Parameter, O, S = CustomRuleReference<V, O>> {
    /// Number of leading inputs that parameterize the call without being differentiated, including the boundary inputs
    /// that the batching levels of a call with retained rules prepended to its inputs.
    non_differentiated_count: usize,

    /// Derivative rules of this [`CompositeOperation`].
    rules: CompositeRules<V::Type, S>,

    /// [`PhantomData`] marker tying this [`Operation`] to the operation family `O` in which it is valid.
    marker: PhantomData<fn() -> O>,
}

impl<V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>>
    CompositeOperation<V, O, S>
{
    /// Creates a new [`CompositeOperation`] of the retained rules of `rules`, whose inputs are all differentiated.
    #[inline]
    pub fn new(rules: S) -> Self {
        Self {
            non_differentiated_count: 0,
            rules: CompositeRules::Retained { rules, batching: None, discharged: false, kept_outputs: None },
            marker: PhantomData,
        }
    }

    /// Creates a new call with attached rule programs, whose inputs are all differentiated. An explicit forward mode
    /// differentiation rule (i.e., an [`CompositeJvpRule::Explicit`] rule) is a `"jvp"` rule region that follows the
    /// primal region, and reverse mode differentiation rules are `"forward"` and `"backward"` rule regions that follow
    /// the primal region and the optional `"jvp"` rule region.
    #[inline]
    pub fn from_rule_regions(jvp_rule: CompositeJvpRule, has_vjp_rule: bool) -> Self {
        Self {
            non_differentiated_count: 0,
            rules: CompositeRules::Attached { jvp_rule, has_vjp_rule },
            marker: PhantomData,
        }
    }

    /// Returns this call with the provided number of leading non-differentiated inputs. Refer to the documentation of
    /// [`CompositeOperation`] for the impact of this property on the rule interfaces. For a batched call with retained
    /// rules, this count includes the boundary inputs that its batching levels prepended to its inputs.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when the call is a batched call with retained rules and `non_differentiated_count`
    /// is smaller than the number of those boundary inputs, which are always non-differentiated.
    pub fn with_non_differentiated_count(mut self, non_differentiated_count: usize) -> Result<Self, TypeError> {
        if let CompositeRules::Retained { rules, batching: Some(batching), .. } = &self.rules {
            let boundary_input_count = batching.boundary_input_count();
            if non_differentiated_count < boundary_input_count {
                return Err(TypeError::invalid(format!(
                    "batched {} must have at least {} non-differentiated inputs, which are the boundary inputs \
                     that its batching levels prepended to its inputs, but got {}",
                    describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                    boundary_input_count,
                    non_differentiated_count,
                )));
            }
        }
        self.non_differentiated_count = non_differentiated_count;
        Ok(self)
    }

    /// Returns the number of leading inputs that parameterize this call without being differentiated.
    #[inline]
    pub fn non_differentiated_count(&self) -> usize {
        self.non_differentiated_count
    }

    /// Returns the source of the retained rules of this call, or [`None`] when its rules are attached.
    #[inline]
    pub fn rules(&self) -> Option<&S> {
        match &self.rules {
            CompositeRules::Attached { .. } => None,
            CompositeRules::Retained { rules, .. } => Some(rules),
        }
    }

    /// Returns the semantic identity of this call if it is a call of a [`NamedComposite`](crate::NamedComposite) whose
    /// boundary and semantics are still those of the definition, and [`None`] otherwise. Batching and pruning rewrite
    /// the computation or boundary of a call, so such calls keep the rules of their definition but no longer call the
    /// definition itself, and backends must not replace them by its key. Reference discharge only eliminates strictly
    /// local reference state (external reference inputs and captured caller allocations are rejected) and preserves
    /// both the boundary and semantics of the definition, so discharged calls retain their key.
    #[inline]
    pub fn key(&self) -> Option<&CompositeKey> {
        match &self.rules {
            CompositeRules::Retained { rules, batching: None, kept_outputs: None, .. } => rules.key(),
            _ => None,
        }
    }

    /// Returns the forward mode differentiation rule of this [`CompositeOperation`].
    #[inline]
    pub fn jvp_rule(&self) -> CompositeJvpRule {
        match &self.rules {
            CompositeRules::Attached { jvp_rule, .. } => *jvp_rule,
            CompositeRules::Retained { rules, .. } if rules.has_jvp() => CompositeJvpRule::Explicit,
            CompositeRules::Retained { rules, .. } if rules.derives_jvp_from_primal() => CompositeJvpRule::Derived,
            CompositeRules::Retained { .. } => CompositeJvpRule::Absent,
        }
    }

    /// Returns whether this [`CompositeOperation`] has reverse mode differentiation forward and backward rules.
    #[inline]
    pub fn has_vjp_rule(&self) -> bool {
        match &self.rules {
            CompositeRules::Attached { has_vjp_rule, .. } => *has_vjp_rule,
            CompositeRules::Retained { rules, .. } => rules.has_vjp(),
        }
    }

    /// Converts this call into the family `(V2, O2)`, which is how a call follows its program into another family.
    /// Attached rules are regions that follow their call, so a call with attached rules converts with any source type
    /// `S2` (e.g., the native source of the family). A call with retained rules converts with the source that
    /// `rules_fn` derives from its current source (e.g., with
    /// [`LiftedCustomRules::Member`](crate::LiftedCustomRules::Member) when an array program is converted into an
    /// array IR program), and `rules_fn` is only invoked for such calls.
    pub fn into_family<V2, O2, S2, R, F>(
        self,
        rules_fn: F,
    ) -> CompositeConversion<CompositeOperation<V2, O2, S2>, CompositeOperation<V2, O2, R>>
    where
        V2: Typed<Type: DifferentiableType + Eq + Hash + From<V::Type>> + Parameter,
        F: FnOnce(S) -> R,
    {
        let non_differentiated_count = self.non_differentiated_count;
        match self.rules {
            CompositeRules::Attached { jvp_rule, has_vjp_rule } => CompositeConversion::Attached(CompositeOperation {
                non_differentiated_count,
                rules: CompositeRules::Attached { jvp_rule, has_vjp_rule },
                marker: PhantomData,
            }),
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                CompositeConversion::Retained(CompositeOperation {
                    non_differentiated_count,
                    rules: CompositeRules::Retained {
                        rules: rules_fn(rules),
                        batching: batching.map(CustomRuleBatching::map_types),
                        discharged,
                        kept_outputs,
                    },
                    marker: PhantomData,
                })
            }
        }
    }

    /// Encodes this [`CompositeOperation`] into its [`CompositeOperationKey`] using `encoder`, encoding the types that
    /// the pending batching of retained rules records with `encode_type`. Retained rules of a definition that is not
    /// named are rejected, because the identity of such a definition is local to the process. Refer to
    /// [`CompositeOperationKey`] for what each variant records and why.
    pub(crate) fn encode_key<W>(
        &self,
        encode_type: fn(&V::Type, &mut SerializationEncoder) -> Result<W, SerializationError>,
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<CompositeOperationKey<W>, SerializationError> {
        let CompositeRules::Retained { rules, batching, discharged, kept_outputs } = &self.rules else {
            return Ok(CompositeOperationKey::Attached {
                non_differentiated_count: self.non_differentiated_count,
                jvp_rule: self.jvp_rule(),
                has_vjp_rule: self.has_vjp_rule(),
            });
        };

        let Some(key) = rules.key() else {
            return Err(TypeError::invalid(format!(
                "`{COMPOSITE_OPERATION_NAME}` operations with retained rules have no semantic key encoding, \
                 because the identity of their rules is local to the process",
            ))
            .into());
        };

        let encoder = encoder.encoder();

        let mut encode_types = |types: &[V::Type]| {
            types
                .iter()
                .map(|r#type| encode_type(r#type, encoder))
                .collect::<Result<Vec<_>, SerializationError>>()
        };

        let batching = match batching {
            None => None,
            Some(batching) => Some(Box::new(CompositeBatchingKey {
                input_types: encode_types(batching.input_types.as_slice())?,
                output_types: encode_types(batching.output_types.as_slice())?,
                levels: batching
                    .levels
                    .iter()
                    .map(|level| {
                        Ok(CompositeBatchingLevelKey {
                            extent: match level.level.extent() {
                                BatchingLevelExtent::Static(extent) => BatchingLevelExtent::Static(*extent),
                                BatchingLevelExtent::Dynamic(r#type) => {
                                    BatchingLevelExtent::Dynamic(encode_type(r#type, encoder)?)
                                }
                            },
                            axis_name: level.level.axis_name().map(str::to_owned),
                            axis_sharding: level.level.axis_sharding().clone(),
                            scope: level.level.scope().clone(),
                            boundary_input_count: level.boundary_input_count,
                            input_axes: level.input_axes.clone(),
                            output_axes: level.output_axes.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>, SerializationError>>()?,
            })),
        };

        Ok(CompositeOperationKey::Retained {
            key: key.clone(),
            scope: rules.scope().clone(),
            non_differentiated_count: self.non_differentiated_count,
            batching,
            discharged: *discharged,
            kept_outputs: kept_outputs.clone(),
        })
    }

    /// Returns a description of this call for diagnostics, which names the definition of retained rules unless it has
    /// the default name of [`Composite`](crate::Composite) functions.
    #[inline]
    fn description(&self) -> String {
        match &self.rules {
            CompositeRules::Retained { rules, .. } if rules.name() != COMPOSITE_OPERATION_NAME => {
                format!("a `{}` call of `{}`", COMPOSITE_OPERATION_NAME, rules.name())
            }
            _ => format!("a `{COMPOSITE_OPERATION_NAME}` call"),
        }
    }

    /// Returns the index of the `"jvp"` rule region, if this call has attached rules with one.
    #[inline]
    fn jvp_region_index(&self) -> Option<usize> {
        matches!(self.rules, CompositeRules::Attached { jvp_rule: CompositeJvpRule::Explicit, .. }).then_some(1)
    }

    /// Returns the indices of the `"forward"` and `"backward"` rule regions, if this call has attached rules with them.
    #[inline]
    fn vjp_region_indices(&self) -> Option<(usize, usize)> {
        let CompositeRules::Attached { has_vjp_rule: true, .. } = self.rules else {
            return None;
        };
        let forward_region_index = 1 + usize::from(self.jvp_region_index().is_some());
        Some((forward_region_index, forward_region_index + 1))
    }

    /// Splits the provided input `values` into the leading non-differentiated group and the trailing differentiated
    /// group, based on the value of [`Self::non_differentiated_count`].
    #[inline]
    fn split_inputs<'o, T>(&self, values: &'o [T]) -> Result<(&'o [T], &'o [T]), TypeError> {
        let non_differentiated_count = self.non_differentiated_count;
        let input_count = values.len();
        if non_differentiated_count > input_count {
            return Err(TypeError::invalid(format!(
                "`{COMPOSITE_OPERATION_NAME}` non-differentiated input count {non_differentiated_count} \
                 exceeds input count {input_count}",
            )));
        }
        Ok(values.split_at(non_differentiated_count))
    }

    /// Returns the specialization key of this [`CompositeOperation`] with retained rules, given the current types
    /// of its inputs and outputs and which outputs of its rules it keeps.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when a batched call has fewer non-differentiated inputs than its batching levels
    /// recorded boundary inputs, which type inference rejects before the call is staged.
    fn specialization_key(
        &self,
        rules: &S,
        batching: &Option<CustomRuleBatching<V::Type>>,
        discharged: bool,
        kept_outputs: &Option<Vec<bool>>,
        input_types: Vec<V::Type>,
        output_types: Vec<V::Type>,
    ) -> Result<CustomRuleForwardSpecializationKey<V::Type>, ProgramError> {
        Ok(match batching {
            None => CustomRuleForwardSpecializationKey {
                input_types,
                output_types,
                kept_outputs: kept_outputs.clone(),
                non_differentiated_count: self.non_differentiated_count,
                tangent_activity: Vec::new(),
                levels: Vec::new(),
                discharged,
            },
            Some(batching) => CustomRuleForwardSpecializationKey {
                input_types: batching.input_types.clone(),
                output_types: batching.output_types.clone(),
                kept_outputs: kept_outputs.clone(),
                non_differentiated_count: self
                    .non_differentiated_count
                    .checked_sub(batching.boundary_input_count())
                    .ok_or_else(|| {
                        ProgramError::MalformedProgram(format!(
                            "batched {} has fewer non-differentiated inputs than boundary inputs",
                            describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                        ))
                    })?,
                tangent_activity: Vec::new(),
                levels: batching.levels.clone(),
                discharged,
            },
        })
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Clone for CompositeOperation<V, O, S> {
    #[inline]
    fn clone(&self) -> Self {
        Self { non_differentiated_count: self.non_differentiated_count, rules: self.rules.clone(), marker: PhantomData }
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Debug for CompositeOperation<V, O, S> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Retained rules are identified by the name of their definition, whose own rendering would include its rules.
        // The deferral of a forward rule is a property of the rules that is shown only where it applies.
        let mut debug = formatter.debug_struct("CompositeOperation");
        match &self.rules {
            CompositeRules::Attached { jvp_rule, has_vjp_rule } => debug
                .field("non_differentiated_count", &self.non_differentiated_count)
                .field("jvp_rule", jvp_rule)
                .field("has_vjp_rule", has_vjp_rule),
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                debug
                    .field("name", &rules.name())
                    .field("non_differentiated_count", &self.non_differentiated_count)
                    .field("batching", batching)
                    .field("discharged", discharged)
                    .field("kept_outputs", kept_outputs);
                if rules.defers_forward() {
                    debug.field("deferred_forward", &true);
                }
                &mut debug
            }
        }
        .finish()
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> PartialEq for CompositeOperation<V, O, S> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.non_differentiated_count == other.non_differentiated_count && self.rules == other.rules
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Eq for CompositeOperation<V, O, S> {}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Hash for CompositeOperation<V, O, S> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.non_differentiated_count.hash(state);
        self.rules.hash(state);
    }
}

impl<V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Display
    for CompositeOperation<V, O, S>
{
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl<V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> Operation
    for CompositeOperation<V, O, S>
{
    type Type = V::Type;

    #[inline]
    fn name(&self) -> &'static str {
        COMPOSITE_OPERATION_NAME
    }

    #[inline]
    fn region_slots(&self) -> &'static [RegionSlot] {
        const PRIMAL: RegionSlot = RegionSlot::computation("primal");
        const JVP: RegionSlot = RegionSlot::rule("jvp");
        const FORWARD: RegionSlot = RegionSlot::rule("forward");
        const BACKWARD: RegionSlot = RegionSlot::rule("backward");
        match (self.jvp_region_index().is_some(), self.vjp_region_indices().is_some()) {
            (false, false) => &[PRIMAL],
            (true, false) => &[PRIMAL, JVP],
            (false, true) => &[PRIMAL, FORWARD, BACKWARD],
            (true, true) => &[PRIMAL, JVP, FORWARD, BACKWARD],
        }
    }

    fn infer_region_input_types(
        &self,
        input_types: &[V::Type],
        region_interfaces: &[RegionInterface<V::Type>],
    ) -> Result<Vec<Option<Vec<V::Type>>>, TypeError> {
        // The primal region receives every input of the call at its own position.
        check_count!("region", region_interfaces, self.region_slots().len(), TypeError);
        let (non_differentiated_types, differentiated_types) = self.split_inputs(input_types)?;
        let mut region_input_types = vec![Some(input_types.to_vec())];
        if self.jvp_region_index().is_some() {
            let mut jvp_input_types = input_types.to_vec();
            jvp_input_types.extend(
                differentiated_types
                    .iter()
                    .map(DifferentiableType::tangent)
                    .collect::<Result<Vec<_>, DifferentiationError>>()?,
            );
            region_input_types.push(Some(jvp_input_types));
        }
        if let Some((forward_region_index, _)) = self.vjp_region_indices() {
            // The primal and forward regions were traced independently, so each boundary owns its own formal
            // identities. Derive each region's caller-specific renaming from its input boundary before using
            // its outputs to construct the backward region's input signature.
            let primal_interface = &region_interfaces[0];
            let forward_interface = &region_interfaces[forward_region_index];
            let primal_renaming = V::Type::derive_identity_renaming(primal_interface.input_types(), input_types)?;
            let primal_output_types = primal_interface
                .output_types()
                .iter()
                .map(|r#type| r#type.rename_identities(&primal_renaming))
                .collect::<Result<Vec<_>, _>>()?;
            let forward_renaming = V::Type::derive_identity_renaming(forward_interface.input_types(), input_types)?;
            let forward_output_types = forward_interface
                .output_types()
                .iter()
                .map(|r#type| r#type.rename_identities(&forward_renaming))
                .collect::<Result<Vec<_>, _>>()?;
            if forward_output_types.len() < primal_output_types.len() {
                return Err(TypeError::invalid(format!(
                    "`{}` forward rule must produce at least the {} primal output(s) but produced {} value(s)",
                    COMPOSITE_OPERATION_NAME,
                    primal_output_types.len(),
                    forward_output_types.len(),
                )));
            }
            let mut backward_input_types = non_differentiated_types.to_vec();
            backward_input_types.extend_from_slice(&forward_output_types[primal_output_types.len()..]);
            backward_input_types.extend(
                primal_output_types
                    .iter()
                    .map(DifferentiableType::cotangent)
                    .collect::<Result<Vec<_>, DifferentiationError>>()?,
            );
            region_input_types.push(Some(input_types.to_vec()));
            region_input_types.push(Some(backward_input_types));
        }
        Ok(region_input_types)
    }

    fn infer_output_types(
        &self,
        input_types: &[V::Type],
        region_interfaces: &[RegionInterface<V::Type>],
    ) -> Result<Vec<V::Type>, TypeError> {
        match &self.rules {
            // Output inference is a standalone validation entry point, so it must validate the complete
            // post-instantiation region contract even when `infer_region_input_types` was not called first.
            CompositeRules::Attached { .. } => {
                check_count!("region", region_interfaces, self.region_slots().len(), TypeError);
                let primal_interface = &region_interfaces[0];
                let primal_input_types = primal_interface.input_types();
                let primal_output_types = primal_interface.output_types();
                let (non_differentiated_types, differentiated_types) = self.split_inputs(primal_input_types)?;
                validate_composite_reference_boundary(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    primal_input_types,
                    primal_output_types,
                )?;

                if let Some(jvp_region_index) = self.jvp_region_index() {
                    let jvp_interface = &region_interfaces[jvp_region_index];
                    let mut expected_jvp_input_types = primal_input_types.to_vec();
                    expected_jvp_input_types.extend(
                        differentiated_types
                            .iter()
                            .map(DifferentiableType::tangent)
                            .collect::<Result<Vec<_>, DifferentiationError>>()?,
                    );
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` JVP rule input"), [
                        &expected_jvp_input_types,
                        jvp_interface.input_types(),
                    ]);
                    let mut expected_jvp_output_types = primal_output_types.to_vec();
                    expected_jvp_output_types.extend(
                        primal_output_types
                            .iter()
                            .map(DifferentiableType::tangent)
                            .collect::<Result<Vec<_>, DifferentiationError>>()?,
                    );
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` JVP rule output"), [
                        &expected_jvp_output_types,
                        jvp_interface.output_types(),
                    ]);
                }

                if let Some((forward_region_index, backward_region_index)) = self.vjp_region_indices() {
                    let forward_interface = &region_interfaces[forward_region_index];
                    let backward_interface = &region_interfaces[backward_region_index];
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` forward rule input"), [
                        primal_input_types,
                        forward_interface.input_types(),
                    ]);
                    let forward_output_types = forward_interface.output_types();
                    if forward_output_types.len() < primal_output_types.len() {
                        return Err(TypeError::invalid(format!(
                            "`{}` forward rule must produce at least the {} primal output(s) but produced {} value(s)",
                            COMPOSITE_OPERATION_NAME,
                            primal_output_types.len(),
                            forward_output_types.len(),
                        )));
                    }
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` forward rule output"), [
                        primal_output_types,
                        &forward_output_types[..primal_output_types.len()],
                    ]);

                    // Reference residuals must have types compatible with distinct leading non-differentiated inputs.
                    // This is only a necessary interface constraint because two inputs can share a reference type.
                    // Tracing the forward rule of a `Composite` checks the actual forwarded input identities. Raw
                    // program producers must ensure that same contract when attaching their forward regions.
                    let residual_types = &forward_output_types[primal_output_types.len()..];
                    let mut forwarded = vec![false; non_differentiated_types.len()];
                    for (index, residual_type) in
                        residual_types.iter().enumerate().filter(|(_, r#type)| r#type.is_reference())
                    {
                        let available = non_differentiated_types
                            .iter()
                            .zip(forwarded.iter_mut())
                            .find(|(r#type, forwarded)| *r#type == residual_type && !**forwarded);
                        match available {
                            Some((_, forwarded)) => *forwarded = true,
                            None if non_differentiated_types.contains(residual_type) => {
                                return Err(TypeError::invalid(format!(
                                    "`{COMPOSITE_OPERATION_NAME}` forward rule returns residual {index} of reference \
                                     type `{residual_type}`, but every leading non-differentiated input of that type \
                                     is already forwarded by an earlier residual",
                                )));
                            }
                            None => {
                                return Err(TypeError::invalid(format!(
                                    "`{COMPOSITE_OPERATION_NAME}` forward rule returns residual {index} of reference \
                                     type `{residual_type}`, which matches none of its leading non-differentiated \
                                     inputs",
                                )));
                            }
                        }
                    }

                    let output_cotangent_types = primal_output_types
                        .iter()
                        .map(DifferentiableType::cotangent)
                        .collect::<Result<Vec<_>, DifferentiationError>>()?;
                    let expected_backward_input_types: Vec<V::Type> = non_differentiated_types
                        .iter()
                        .chain(residual_types)
                        .cloned()
                        .chain(output_cotangent_types)
                        .collect();
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` backward rule input"), [
                        &expected_backward_input_types,
                        backward_interface.input_types(),
                    ]);
                    let expected_backward_output_types = differentiated_types
                        .iter()
                        .map(DifferentiableType::cotangent)
                        .collect::<Result<Vec<_>, DifferentiationError>>()?;
                    check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` backward rule output"), [
                        &expected_backward_output_types,
                        backward_interface.output_types(),
                    ]);
                }
                check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` input"), [
                    primal_interface.input_types(),
                    input_types,
                ]);
                Ok(primal_interface.output_types().to_vec())
            }
            CompositeRules::Retained { rules, batching, .. } => {
                check_count!("region", region_interfaces, 1, TypeError);
                let input_count = input_types.len();
                if self.non_differentiated_count > input_count {
                    return Err(TypeError::invalid(format!(
                        "`{}` non-differentiated input count {} exceeds input count {}",
                        COMPOSITE_OPERATION_NAME, self.non_differentiated_count, input_count,
                    )));
                }

                // A batched call's inputs start with the boundary inputs of its batching levels, followed by the
                // inputs of the unbatched call (and `with_non_differentiated_count` keeps those boundary inputs
                // non-differentiated).
                if let Some(batching) = batching {
                    let boundary_input_count = batching.boundary_input_count();
                    if input_types.len() != boundary_input_count + batching.input_types.len() {
                        return Err(TypeError::invalid(format!(
                            "batched {} has {} inputs but its batching levels \
                             record {} boundary inputs and {} unbatched inputs",
                            describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                            input_types.len(),
                            boundary_input_count,
                            batching.input_types.len(),
                        )));
                    }
                }

                check_types!(@same, format!("`{COMPOSITE_OPERATION_NAME}` input"), [
                    region_interfaces[0].input_types(),
                    input_types,
                ]);

                validate_composite_reference_boundary(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    input_types,
                    region_interfaces[0].output_types(),
                )?;

                Ok(region_interfaces[0].output_types().to_vec())
            }
        }
    }

    #[inline]
    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        // The primal computation region receives every input at its own position. Attached rule regions are dormant
        // rules that reference analysis does not enter, so they declare no provenance.
        if region_index == 0 {
            InputRegionProvenance::Input { index: input_index }
        } else {
            InputRegionProvenance::None
        }
    }

    #[inline]
    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        // Interpretation replays the primal region, whose outputs are the call's outputs one for one.
        vec![OutputRegionProvenance { region_index: 0, output_index }]
    }

    #[inline]
    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        // The primal region executes once per call, as its provenance declares, but residual policies classify a call
        // as one producer and replay it whole, as JAX's policies treat `custom_jvp_call` and `custom_vjp_call`.
        RegionDataFlow::Atomic
    }

    fn prune_boundary(
        &self,
        input_types: &[V::Type],
        used_outputs: &[bool],
        _regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        // Like JAX's dead code elimination of `custom_jvp_call` and `custom_vjp_call`, the unused outputs of a call are
        // pruned from its primal region while every input is kept, because its rules may use inputs that the pruned
        // primal does not. A call whose outputs are all used, or all unused (i.e., one that is kept for its effects),
        // stays whole.
        if used_outputs.iter().all(|used| *used) || !used_outputs.contains(&true) {
            return Ok(None);
        }

        let rules = match &self.rules {
            CompositeRules::Attached { jvp_rule, has_vjp_rule } => {
                // Attached rule regions mirror the complete output boundary of the primal region, which the region
                // provenance of the call cannot prune together with it, so only a call without rule regions is pruned
                // (its forward mode rule, if any, is derived from its pruned primal region).
                if *jvp_rule == CompositeJvpRule::Explicit || *has_vjp_rule {
                    return Ok(None);
                }
                self.rules.clone()
            }
            CompositeRules::Retained { rules, .. } if rules.derives_jvp_from_primal() && rules.has_batching_rule() => {
                // The derived calls with which a forward mode rule derived from the primal keeps a custom batching rule
                // on the path of batched derivatives (refer to `CustomRuleSpecializer::derived`) apply that rule to
                // every output, so such calls stay whole.
                return Ok(None);
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                // The rules are traced for the complete output structure, so the call records which of their outputs
                // it keeps, composing this pruning with any earlier one, and its batching record, which describes the
                // call's own outputs, keeps the used ones.
                let mut used = used_outputs.iter().copied();
                let kept_outputs = match kept_outputs {
                    None => used_outputs.to_vec(),
                    Some(kept_outputs) => kept_outputs
                        .iter()
                        .map(|kept| match kept {
                            true => used.next().ok_or_else(|| {
                                ProgramError::MalformedProgram(format!(
                                    "{} keeps more rule outputs than it has outputs",
                                    describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                                ))
                            }),
                            false => Ok(false),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                };
                let batching = match batching {
                    None => None,
                    Some(batching) => Some(CustomRuleBatching {
                        input_types: batching.input_types.clone(),
                        output_types: {
                            check_count!("output", batching.output_types, used_outputs.len(), ProgramError);
                            batching
                                .output_types
                                .iter()
                                .zip(used_outputs)
                                .filter(|&(_, used)| *used)
                                .map(|(r#type, _)| r#type.clone())
                                .collect()
                        },
                        levels: batching
                            .levels
                            .iter()
                            .map(|level| {
                                check_count!("output", level.output_axes, used_outputs.len(), ProgramError);
                                let output_axes = level
                                    .output_axes
                                    .iter()
                                    .zip(used_outputs)
                                    .filter(|&(_, used)| *used)
                                    .map(|(axis, _)| *axis)
                                    .collect();
                                Ok(CustomRuleBatchingLevel { output_axes, ..level.clone() })
                            })
                            .collect::<Result<Vec<_>, ProgramError>>()?,
                    }),
                };
                CompositeRules::Retained {
                    rules: rules.clone(),
                    batching,
                    discharged: *discharged,
                    kept_outputs: Some(kept_outputs),
                }
            }
        };

        let operation = Self { non_differentiated_count: self.non_differentiated_count, rules, marker: PhantomData };

        Ok(Some(OperationBoundaryPruning {
            operation,
            kept_inputs: vec![true; input_types.len()],
            kept_outputs: used_outputs.to_vec(),
        }))
    }

    #[inline]
    fn defers_reference_discharge(&self) -> bool {
        // Retained rules are traced on demand, so only discharging the call can record that the rule programs traced
        // for it later must be discharged as well. Attached rule regions are visible to discharge directly.
        matches!(self.rules, CompositeRules::Retained { discharged: false, .. })
    }

    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
    ) -> Result<Self, TypeError> {
        // Attached rules store no types, while retained rules store the types of their batching levels.
        let rules = match &self.rules {
            CompositeRules::Attached { jvp_rule, has_vjp_rule } => {
                CompositeRules::Attached { jvp_rule: *jvp_rule, has_vjp_rule: *has_vjp_rule }
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => CompositeRules::Retained {
                rules: rules.clone(),
                batching: batching.as_ref().map(|batching| batching.rename_identities(renaming)).transpose()?,
                discharged: *discharged,
                kept_outputs: kept_outputs.clone(),
            },
        };
        Ok(Self { non_differentiated_count: self.non_differentiated_count, rules, marker: PhantomData })
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // Attached rule regions render under their slot names, so their fields appear only for the non-differentiated
        // split and for a forward mode rule derived from the primal region, both exactly where they exist. Retained
        // rules render the complete key of a named definition (i.e., including its version and attributes), so that
        // renderings, and the structural deduplication of the regions that contain such calls, distinguish calls of
        // different named computations, or the name of any other definition, followed by the state of the call that
        // their specializations depend on.
        let operation = OperationFormatter::new(formatter, indentation, COMPOSITE_OPERATION_NAME)?;
        match &self.rules {
            CompositeRules::Attached { jvp_rule, .. } => {
                if self.non_differentiated_count == 0 && *jvp_rule != CompositeJvpRule::Derived {
                    return Ok(());
                }
                operation.bracketed(|operation| {
                    if self.non_differentiated_count > 0 {
                        operation.field("non_differentiated_count", self.non_differentiated_count)?;
                    }
                    if *jvp_rule == CompositeJvpRule::Derived {
                        operation.field("jvp_from_primal", true)?;
                    }
                    Ok(())
                })
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                operation.bracketed(|operation| {
                    match rules.key() {
                        Some(key) => operation.field("key", format_args!("{:?}", key.to_string()))?,
                        None => operation.field("name", format_args!("{:?}", rules.name()))?,
                    }
                    if self.non_differentiated_count > 0 {
                        operation.field("non_differentiated_count", self.non_differentiated_count)?;
                    }
                    if let Some(batching) = batching {
                        operation.field("batching", batching)?;
                    }
                    if *discharged {
                        operation.field("discharged", true)?;
                    }
                    if let Some(kept_outputs) = kept_outputs {
                        operation.field("kept_outputs", format_args!("{kept_outputs:?}"))?;
                    }
                    if rules.defers_forward() {
                        operation.field("deferred_forward", true)?;
                    }
                    Ok(())
                })
            }
        }
    }
}

impl<V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> NamedCompositeOperation
    for CompositeOperation<V, O, S>
{
    #[inline]
    fn composite_key(&self) -> Option<&CompositeKey> {
        self.key()
    }
}

impl<V: Value<Type = ArrayIrType>, O, S> ReferenceAccessOperation for CompositeOperation<V, O, S>
where
    CompositeOperation<V, O, S>: Operation<Type = ArrayIrType>,
{
    // Composites only access references inside their regions, as `ArrayIrOperation`
    // reports for its own composite variants.

    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        0
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        _input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        None
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        _transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        Err(ProgramError::UnsupportedOperation {
            message: format!("`{}` cannot replace the reference transforms at input {}", self.name(), input_index),
        })
    }
}

impl<V, O, S, C, P> ReferenceDischargeableOperation<C, P> for CompositeOperation<V, O, S>
where
    V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter,
    S: CustomRuleSource<V, O>,
    C: Context<Operation: From<CompositeOperation<V, O, S>>>,
    P: ReferenceDischargePolicy<C>,
    CompositeOperation<V, O, S>: Operation<Type = C::Type>,
{
    fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        // Local reference lifecycles discharge inside each region while all user-declared numeric boundaries stay
        // intact. External reference inputs still require explicit state threading that these derivative interfaces
        // do not supply. Attached rule regions discharge with the primal region now, while a call with retained
        // rules records that its lazily traced rule programs must be discharged as well once they are traced.
        let name = match &self.rules {
            CompositeRules::Attached { .. } => COMPOSITE_OPERATION_NAME,
            CompositeRules::Retained { rules, .. } => rules.name(),
        };
        if let Some(index) = inputs.iter().position(|input| matches!(input, ReferenceDischargeValue::Reference(_))) {
            let description = describe_composite(COMPOSITE_OPERATION_NAME, name);
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "{description} cannot discharge the reference state of its input {index}, because its rules \
                     receive non-differentiated reference inputs by identity and cannot thread their state explicitly; \
                     pass reference-free inputs or discharge external references first",
                ),
            });
        }
        match &self.rules {
            CompositeRules::Attached { .. } => context.discharge_local_reference_operation(self, driver, inputs),
            CompositeRules::Retained { rules, batching, kept_outputs, .. } => {
                let discharged = Self {
                    non_differentiated_count: self.non_differentiated_count,
                    rules: CompositeRules::Retained {
                        rules: rules.clone(),
                        batching: batching.clone(),
                        discharged: true,
                        kept_outputs: kept_outputs.clone(),
                    },
                    marker: PhantomData,
                };
                context.discharge_local_reference_operation(&discharged, driver, inputs)
            }
        }
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O, S: CustomRuleSource<V, O>> CollectiveOperation
    for CompositeOperation<V, O, S>
{
    #[inline]
    fn axes(&self) -> Cow<'_, CollectiveAxes> {
        // A composite call is not a collective, and its primal and attached rule regions reveal their own axes.
        Cow::Owned(CollectiveAxes::default())
    }

    #[inline]
    fn hidden_axes(&self) -> HiddenAxes {
        // Retained custom differentiation and batching rules are traced only when a transform requests them, in the
        // scope of that request, so their axes are hidden, and only the declaration of their definition names them.
        // A forward mode rule derived from the primal region and the sequential batching of calls without a custom
        // batching rule use only the axes of the primal region.
        match &self.rules {
            CompositeRules::Retained { rules, .. }
                if rules.has_jvp() || rules.has_vjp() || rules.has_batching_rule() =>
            {
                rules.rule_axes().map_or(HiddenAxes::Unknown, |axis_names| HiddenAxes::Named(axis_names.to_vec()))
            }
            CompositeRules::Attached { .. } | CompositeRules::Retained { .. } => HiddenAxes::None,
        }
    }
}

// Interpretation replays only the primal region, so it applies in every context, including contexts of families that
// embed this call's family (e.g., kernel bodies).
impl<
    V: Typed<Type: DifferentiableType + Eq + Hash> + Parameter,
    O,
    S: CustomRuleSource<V, O>,
    C: Domain<Type = V::Type>,
> InterpretableOperation<C> for CompositeOperation<V, O, S>
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        // An ordinary call computes only `f(p, x) = y`. Replaying a rule here would also compute derivative work (e.g.,
        // `ẏ` or the residuals `r`) and would charge every non-differentiated execution for it, so interpretation
        // delegates solely to the primal region at slot `0`.
        driver.interpret_region(context, 0, inputs.to_vec())
    }
}

// The reference backend emulation of a `shard_map` runs this call once for all devices when its primal region
// communicates across them. Like interpretation, the call executes only its primal region, once, on its inputs,
// and none of its rules.
impl<V: Typed + Parameter, P, S, O: Operation<Type = ArrayIrType>> LockstepOperation<O>
    for CompositeOperation<V, P, S>
{
    #[inline]
    fn interpret_in_lockstep<D: InterpretationDriver<LockstepDomain<O>>>(
        &self,
        context: &LockstepDomain<O>,
        driver: &D,
        inputs: &[LockstepValue<O>],
    ) -> Option<Result<Vec<LockstepValue<O>>, ProgramError>> {
        Some(driver.interpret_region(context, 0, inputs.to_vec()))
    }
}

// The default partial-evaluation semantics are the desired ones here, as they fold the call when every input is known
// and otherwise residualize the complete call, so that its rules remain available to later differentiation. The call
// folds or residualizes with the shared program of each of its regions (refer to `RegionRef::to_shared_program`)
// instead of a materialized copy, so that calls that share a region (e.g., named composite calls, whose primal
// region is an interned shared callee) keep sharing it rather than copying it per call.
impl<C: Context<Type: DifferentiableType + Eq + Hash>, S: CustomRuleSource<C::Constant, C::Operation>>
    PartiallyEvaluatableOperation<C> for CompositeOperation<C::Constant, C::Operation, S>
where
    C::Operation: From<CompositeOperation<C::Constant, C::Operation, S>>,
{
    #[inline]
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        let callees = driver.regions().map(RegionRef::to_shared_program).collect::<Vec<_>>();
        context.fold_or_residualize(self.clone(), AttachedRegions::Callees(&callees), inputs, None)
    }
}

impl<C, P, S> BatchableOperation<C, P> for CompositeOperation<C::Constant, C::Operation, S>
where
    C: Context<Type: DifferentiableType + Eq + Hash, Operation: From<CompositeOperation<C::Constant, C::Operation, S>>>,
    P: CotangentBatchingPolicy<C>,
    S: CustomRuleSpecializer<C::Constant, C::Operation>,
{
    fn batch<D: BatchingDriver<C, P>>(
        &self,
        context: &BatchingContext<C, P>,
        driver: &D,
        inputs: &[P::Batch],
    ) -> Result<Vec<P::Batch>, BatchingError> {
        // A call whose rules batch it sequentially, without a custom batching rule, becomes a scan over its batch
        // items. The body keeps the unbatched call and its rules, so enclosing batching levels process those calls
        // sequentially too. Calls whose inputs are all replicated run once. Named axes are rejected because the scan
        // does not bind the axis that the primal and derivative rules may observe.
        if let CompositeRules::Retained { rules, .. } = &self.rules
            && !rules.has_batching_rule()
            && rules.has_sequential_batching()
        {
            let primal_region = driver.region(0)?;
            let level = driver.batching_level(context)?;
            if let Some(axis_name) = context.axis_name() {
                return Err(BatchingError::UnsupportedOperation {
                    message: format!(
                        "{} cannot batch sequentially over the named axis `{}`, because its scan does not bind that \
                         axis for its primal and derivative rules; use an unnamed batch axis or a custom batching rule",
                        self.description(),
                        axis_name,
                    ),
                });
            }

            let length = match level.extent() {
                BatchingLevelExtent::Static(length) => Some(*length),
                BatchingLevelExtent::Dynamic(_) => driver.static_batch_axis_extent(context),
            };
            let Some(length) = length else {
                return Err(BatchingError::UnsupportedOperation {
                    message: format!(
                        "{} batches its calls sequentially, which requires a static batch extent",
                        describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                    ),
                });
            };

            if inputs.iter().all(|input| P::batch_axis(input).is_replicated()) {
                let values = inputs.iter().map(P::value).cloned().collect::<Vec<_>>();
                let outputs =
                    context.parent().bind(self.clone(), vec![primal_region.to_program()], values.as_slice())?;
                return Ok(outputs.into_iter().map(P::replicated).collect());
            }

            // The body receives the slice index first, then the carries, then the slices, and applies the call in its
            // own input order. It returns the carries unchanged, followed by the call's outputs, which the scan stacks
            // along the batch axis. Body inputs omit the batch axis, while the packed scan inputs retain it.
            let (carry_indices, stacked_indices): (Vec<_>, Vec<_>) =
                (0..inputs.len()).partition(|&index| P::batch_axis(&inputs[index]).is_replicated());
            let output_count = primal_region.output_types().len();
            let (scan, index_type) = rules
                .sequential_batching_scan(length, carry_indices.len(), context.axis_sharding(), output_count)
                .map_err(ProgramError::from)?;
            let mut builder = ProgramBuilder::<C::Constant, C::Operation>::new();
            let primal = builder.import_program(primal_region.to_program());
            builder.add_input(index_type);
            let mut call_inputs = vec![None; inputs.len()];
            let mut packed_inputs = Vec::with_capacity(inputs.len());
            for &index in carry_indices.iter().chain(&stacked_indices) {
                let input = match P::batch_axis(&inputs[index]).is_replicated() {
                    true => inputs[index].clone(),
                    false => driver.align_batch_axis(context, inputs[index].clone(), Axis::from(0))?,
                };
                call_inputs[index] = Some(builder.add_input(P::unbatched_type(&input).into_owned()));
                packed_inputs.push(P::value(&input).clone());
            }

            // The partition visits every input exactly once, so every input slot is populated.
            let carries = carry_indices.iter().map(|&index| call_inputs[index].unwrap()).collect::<Vec<_>>();
            let call_inputs = call_inputs.into_iter().map(Option::unwrap).collect::<Vec<_>>();
            let outputs = builder.add_instruction(self.clone(), vec![primal], call_inputs, None)?.to_vec();
            let body = builder.build::<Vec<C::Constant>, Vec<C::Constant>>(
                carries.iter().copied().chain(outputs).collect(),
                vec![Placeholder; 1 + inputs.len()],
                vec![Placeholder; carries.len() + output_count],
            )?;
            let mut outputs = context.parent().bind(scan, vec![body], packed_inputs.as_slice())?;
            check_count!("output", outputs, carries.len() + output_count, ProgramError);
            outputs.drain(..carries.len());
            return outputs.into_iter().map(|output| P::batch(output, BatchAxis::new(0))).collect();
        }

        // Structurally batch the attached regions and rule programs over the packed inputs and their batch axes.
        let input_axes = inputs.iter().map(P::batch_axis).collect::<Vec<_>>();
        let primal_region = driver.region(0)?;
        let boundary_inputs = P::boundary_inputs(context.axis_extent());
        let (operation, regions, output_axes) = match &self.rules {
            CompositeRules::Attached { .. } => {
                // Batch every attached region contract while retaining the call and its rules:
                //
                //   - Primal:   (p, x)    → y
                //   - JVP:      (p, x, ẋ) → (y_jvp, ẏ)
                //   - Forward:  (p, x)    → (y_fwd, r)
                //   - Backward: (p, r, ȳ) → x̄.
                //
                // Each `ẋ` follows the batch axis of its corresponding `x`, while `p` has no tangent counterpart. The
                // ordinary primal, the JVP primal and tangent halves, and the primal prefix of the forward rule may
                // independently choose replicated or mapped representations for the same logical output. Reconcile
                // them to one wrapper axis per output, preferring the first mapped axis so that reconciliation never
                // discards batch variation, and align every batched region to it. Residuals are internal edges between
                // the forward and backward rules, so they keep the axes that the forward rule naturally produces.
                // The backward rule is batched on those exact axes and each `x̄` is aligned with its corresponding
                // differentiated input `x`: when a replicated `x` receives a mapped cotangent, the batching policy sums
                // that mapped axis, which is the transpose of broadcasting `x` across the batch. A forward mode rule
                // derived from the primal region has no region of its own, so batching the primal region also batches
                // it.
                let (non_differentiated_axes, differentiated_axes) = self.split_inputs(input_axes.as_slice())?;
                let naturally_batched_primal = driver.batch_program(
                    context,
                    primal_region,
                    input_axes.as_slice(),
                    ProgramBatchingOutputAxesPolicy::Natural,
                )?;
                let primal_output_axes = naturally_batched_primal.output_axes().to_vec();
                let output_count = primal_output_axes.len();
                let mut candidate_output_axes = primal_output_axes.iter().map(|axis| vec![*axis]).collect::<Vec<_>>();

                // The JVP region consumes `(primals..., differentiated_tangents...)`, and a tangent has the same
                // packed batch axis as its corresponding primal input.
                let jvp_input_axes = input_axes.iter().chain(differentiated_axes).copied().collect::<Vec<_>>();
                let naturally_batched_jvp = match self.jvp_region_index() {
                    Some(jvp_region_index) => {
                        let batched = driver.batch_program(
                            context,
                            driver.region(jvp_region_index)?,
                            jvp_input_axes.as_slice(),
                            ProgramBatchingOutputAxesPolicy::Natural,
                        )?;
                        let jvp_output_axes = batched.output_axes();
                        check_count!("output", jvp_output_axes, 2 * output_count, ProgramError);
                        for (index, candidates) in candidate_output_axes.iter_mut().enumerate() {
                            candidates.push(jvp_output_axes[index]);
                            candidates.push(jvp_output_axes[output_count + index]);
                        }
                        Some(batched)
                    }
                    None => None,
                };

                let naturally_batched_forward = match self.vjp_region_indices() {
                    Some((forward_region_index, _)) => {
                        let batched = driver.batch_program(
                            context,
                            driver.region(forward_region_index)?,
                            input_axes.as_slice(),
                            ProgramBatchingOutputAxesPolicy::Natural,
                        )?;
                        if batched.output_axes().len() < output_count {
                            return Err(ProgramError::MalformedProgram(format!(
                                "batched `{}` forward rule produced {} outputs \
                                 which is fewer than its {} primal outputs",
                                COMPOSITE_OPERATION_NAME,
                                batched.output_axes().len(),
                                output_count,
                            ))
                            .into());
                        }
                        for (candidates, axis) in candidate_output_axes.iter_mut().zip(batched.output_axes()) {
                            candidates.push(*axis);
                        }
                        Some(batched)
                    }
                    None => None,
                };

                let output_axes = candidate_output_axes
                    .into_iter()
                    .map(|candidates| candidates.into_iter().find(|axis| !axis.is_replicated()).unwrap_or_default())
                    .collect::<Vec<_>>();
                let mut regions = vec![context.align_and_adapt_batched_program_outputs(
                    driver,
                    primal_region,
                    input_axes.as_slice(),
                    naturally_batched_primal,
                    output_axes.as_slice(),
                )?];

                if let (Some(jvp_region_index), Some(naturally_batched_jvp)) =
                    (self.jvp_region_index(), naturally_batched_jvp)
                {
                    let jvp_required_output_axes = output_axes.iter().chain(&output_axes).copied().collect::<Vec<_>>();
                    regions.push(context.align_and_adapt_batched_program_outputs(
                        driver,
                        driver.region(jvp_region_index)?,
                        jvp_input_axes.as_slice(),
                        naturally_batched_jvp,
                        jvp_required_output_axes.as_slice(),
                    )?);
                }

                if let (Some((forward_region_index, backward_region_index)), Some(naturally_batched_forward)) =
                    (self.vjp_region_indices(), naturally_batched_forward)
                {
                    let residual_axes = naturally_batched_forward.output_axes()[output_count..].to_vec();
                    let forward_required_output_axes =
                        output_axes.iter().chain(&residual_axes).copied().collect::<Vec<_>>();
                    regions.push(context.align_and_adapt_batched_program_outputs(
                        driver,
                        driver.region(forward_region_index)?,
                        input_axes.as_slice(),
                        naturally_batched_forward,
                        forward_required_output_axes.as_slice(),
                    )?);

                    // The backward rule maps `(non_differentiated..., residuals..., output_cotangents...)` to the
                    // differentiated inputs' cotangents. Align mapped results to their primal input positions while
                    // they are live; adaptation then sums the only non-structural mismatch, namely a mapped cotangent
                    // corresponding to a replicated primal input.
                    let backward_input_axes = non_differentiated_axes
                        .iter()
                        .chain(&residual_axes)
                        .chain(&output_axes)
                        .copied()
                        .collect::<Vec<_>>();
                    let batched_backward = driver.batch_program(
                        context,
                        driver.region(backward_region_index)?,
                        backward_input_axes.as_slice(),
                        ProgramBatchingOutputAxesPolicy::AlignEachTo(differentiated_axes.to_vec()),
                    )?;
                    let (backward, backward_output_axes) = P::adapt_batched_program(
                        batched_backward,
                        Some(differentiated_axes),
                        P::sum_mapped_cotangents,
                    )?
                    .into_parts();
                    if backward_output_axes.as_slice() != differentiated_axes {
                        return Err(BatchingError::MisalignedBatchAxes {
                            message: format!(
                                "batched `{COMPOSITE_OPERATION_NAME}` backward rule output axes \
                                 {backward_output_axes:?} do not match its differentiated input axes \
                                 {differentiated_axes:?}",
                            ),
                        });
                    }
                    regions.push(backward);
                }

                let operation = Self {
                    non_differentiated_count: self.non_differentiated_count + boundary_inputs.len(),
                    ..self.clone()
                };

                (operation, regions, output_axes)
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                // Batch the primal now and record the level, so that the derivative rules are batched only when they
                // are first traced. A custom batching rule takes precedence over structurally batching the primal
                // region, and it declares the batch axes of the outputs. Otherwise, the declared layout is required
                // exactly, so an incompatible primal is rejected here. Boundary inputs reach the primal and every
                // batched rule program as leading non-differentiated inputs. A call that keeps only some outputs
                // of its rules keeps only those of the batching rule and of the declared layout.
                let level = driver.batching_level(context)?;
                let output_count = primal_region.output_types().len();
                let rule_output_count = kept_outputs.as_ref().map_or(output_count, Vec::len);
                let (primal, output_axes) = if rules.has_batching_rule() {
                    let key = CustomRuleBatchingSpecializationKey {
                        level: level.clone(),
                        boundary_input_types: boundary_inputs.iter().map(|value| value.r#type().into_owned()).collect(),
                        input_types: inputs.iter().map(|input| P::value(input).r#type().into_owned()).collect(),
                        unbatched_input_types: primal_region.input_types(),
                        input_axes: input_axes.clone(),
                        discharged: *discharged,
                    };
                    let specialization = rules.batching_rule_specialization(key).map_err(ProgramError::from)?;
                    check_count!("output", specialization.output_axes, rule_output_count, ProgramError);
                    match kept_outputs {
                        None => (specialization.program.clone(), specialization.output_axes.clone()),
                        Some(kept_outputs) => {
                            let kept_indices =
                                (0..rule_output_count).filter(|&index| kept_outputs[index]).collect::<Vec<_>>();
                            let output_axes =
                                kept_indices.iter().map(|&index| specialization.output_axes[index]).collect();
                            (specialization.program.clone().with_outputs(&kept_indices)?, output_axes)
                        }
                    }
                } else {
                    let output_axes = match rules.batched_output_axes() {
                        Some(output_axes) => {
                            check_count!("batched output axis", output_axes, rule_output_count, TypeError);
                            output_axes.to_vec()
                        }
                        None => vec![BatchAxis::new(0); rule_output_count],
                    };
                    let output_axes = output_axes
                        .into_iter()
                        .enumerate()
                        .filter_map(|(index, axis)| {
                            kept_outputs.as_ref().is_none_or(|kept_outputs| kept_outputs[index]).then_some(axis)
                        })
                        .collect::<Vec<_>>();
                    let batched_primal = driver.batch_program(
                        context,
                        primal_region,
                        input_axes.as_slice(),
                        ProgramBatchingOutputAxesPolicy::AlignEachTo(output_axes.clone()),
                    )?;
                    let primal = context.align_and_adapt_batched_program_outputs(
                        driver,
                        primal_region,
                        input_axes.as_slice(),
                        batched_primal,
                        output_axes.as_slice(),
                    )?;
                    (primal, output_axes)
                };

                let mut batching = batching.clone().unwrap_or_else(|| CustomRuleBatching {
                    input_types: primal_region.input_types(),
                    output_types: primal_region.output_types(),
                    levels: Vec::new(),
                });
                batching.levels.push(CustomRuleBatchingLevel {
                    level,
                    boundary_input_count: boundary_inputs.len(),
                    input_axes,
                    output_axes: output_axes.clone(),
                });

                let operation = Self {
                    non_differentiated_count: self.non_differentiated_count + boundary_inputs.len(),
                    rules: CompositeRules::Retained {
                        rules: rules.clone(),
                        batching: Some(batching),
                        discharged: *discharged,
                        kept_outputs: kept_outputs.clone(),
                    },
                    marker: PhantomData,
                };

                (operation, vec![primal], output_axes)
            }
        };

        let mut packed_inputs = boundary_inputs;
        packed_inputs.extend(inputs.iter().map(P::value).cloned());
        let outputs = context.parent().bind(operation, regions, packed_inputs.as_slice())?;
        check_count!("output", outputs, output_axes.len(), ProgramError);
        let outputs = outputs
            .into_iter()
            .zip(output_axes)
            .map(|(output, axis)| P::batch(output, axis))
            .collect::<Result<Vec<_>, _>>()?;

        // A custom batching rule declares its output batch axes itself, so each output unbatched along its axis must
        // have the type of the corresponding primal output, up to a bijective renaming of the type identities across
        // the call's boundary (e.g., of an extent that the rule computes in its own trace).
        if let CompositeRules::Retained { rules, .. } = &self.rules
            && rules.has_batching_rule()
        {
            let boundary = |inputs: Vec<C::Type>, outputs: Vec<C::Type>| -> Vec<C::Type> {
                inputs.into_iter().chain(outputs).collect()
            };
            let expected_output_types = primal_region.output_types();
            let output_types = outputs.iter().map(|output| P::unbatched_type(output).into_owned()).collect::<Vec<_>>();
            let expected = boundary(primal_region.input_types(), expected_output_types.clone());
            let actual = boundary(
                inputs.iter().map(|input| P::unbatched_type(input).into_owned()).collect(),
                output_types.clone(),
            );
            if derive_bijective_identity_renaming(&actual, &expected).is_none() {
                let expected = expected_output_types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
                let actual = output_types.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
                let reason = if expected == actual { " with different type identities" } else { "" };
                return Err(TypeError::invalid(format!(
                    "{} batching rule output type signature mismatch: \
                     expected per-item output types [{}] but got [{}]{}",
                    describe_composite(COMPOSITE_OPERATION_NAME, rules.name()),
                    expected,
                    actual,
                    reason,
                ))
                .into());
            }
        }

        Ok(outputs)
    }
}

impl<C, S> DifferentiableOperation<C> for CompositeOperation<C::Constant, C::Operation, S>
where
    C: Context<
            Type: DifferentiableType + Eq + Hash,
            Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>
                           + From<CompositeOperation<C::Constant, C::Operation, S>>
                           + From<CompositeTransposeOperation<C::Constant, C::Operation, S>>,
        > + Zero<C::Value>,
    S: CustomRuleSpecializer<C::Constant, C::Operation>,
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        let input_count = inputs.len();
        if self.non_differentiated_count > input_count {
            return Err(TypeError::invalid(format!(
                "`{}` non-differentiated input count {} exceeds input count {}",
                COMPOSITE_OPERATION_NAME, self.non_differentiated_count, input_count,
            ))
            .into());
        }

        match (self.jvp_rule(), &self.rules) {
            (CompositeJvpRule::Explicit, CompositeRules::Attached { .. }) => {
                // Apply the explicit pushforward directly instead of differentiating the primal region.
                replay_custom_jvp_rule(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    context,
                    driver,
                    driver.region(1)?,
                    inputs,
                    None,
                )
            }
            (CompositeJvpRule::Explicit, CompositeRules::Retained { rules, batching, discharged, kept_outputs }) => {
                // A retained rule is specialized for the tangent activity of the differentiated inputs, so structural
                // zero tangents stay symbolic inside the specialization.
                let input_types = inputs.iter().map(|input| input.primal().r#type().into_owned()).collect::<Vec<_>>();
                let tangent_activity = inputs[self.non_differentiated_count..]
                    .iter()
                    .map(|input| !input.tangent().is_zero())
                    .collect::<Vec<_>>();
                let key = CustomRuleForwardSpecializationKey {
                    tangent_activity: tangent_activity.clone(),
                    ..self.specialization_key(
                        rules,
                        batching,
                        *discharged,
                        kept_outputs,
                        input_types,
                        driver.region(0)?.output_types(),
                    )?
                };
                let specialization = rules.jvp_specialization(key)?;
                replay_custom_jvp_rule(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    context,
                    driver,
                    specialization.program.entry_region_ref(),
                    inputs,
                    Some(tangent_activity.as_slice()),
                )
            }
            (CompositeJvpRule::Derived, CompositeRules::Retained { rules, batching: None, .. })
                if rules.has_batching_rule() || rules.has_sequential_batching() =>
            {
                // An unbatched call whose rules have a custom batching rule or batch it sequentially stages a derived
                // call, which keeps that rule, or the sequential batching, on the path of derivatives that are batched
                // after they are taken (refer to `CustomRuleSpecializer::derived`). A batched call already computes its
                // primal with its batching rule, whose derivative is inlined.
                differentiate_primal_region(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    context,
                    driver,
                    inputs,
                    Some(self),
                )
            }
            (CompositeJvpRule::Derived, _) => differentiate_primal_region(
                COMPOSITE_OPERATION_NAME,
                self.non_differentiated_count,
                context,
                driver,
                inputs,
                None,
            ),
            (CompositeJvpRule::Absent, _) => {
                let call = self.description();
                Err(ProgramError::UnsupportedOperation {
                    message: if self.has_vjp_rule() {
                        format!(
                            "cannot apply forward mode differentiation to {call} that has only reverse mode rules; \
                             it supports only reverse mode differentiation (e.g., `vjp`, `value_and_gradient`, or \
                             `jacobian_reverse`)",
                        )
                    } else {
                        format!("cannot differentiate {call} that has no derivative rule")
                    },
                }
                .into())
            }
        }
    }

    fn jvp_for_transpose<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        // Without reverse mode rules, reverse mode transposes the linearized forward mode rule. A forward mode rule
        // derived from the primal is inlined, because transposing the derived calls that forward mode stages transposes
        // their primal regions inline, which would drop the batching rule that they exist to keep.
        if !self.has_vjp_rule() {
            if self.jvp_rule() == CompositeJvpRule::Derived {
                return differentiate_primal_region(
                    COMPOSITE_OPERATION_NAME,
                    self.non_differentiated_count,
                    context,
                    driver,
                    inputs,
                    None,
                );
            }
            return self.jvp(context, driver, inputs);
        }

        // Reverse mode rules specify the pullback `ȳ ↦ x̄`, not the pushforward `ẋ ↦ ẏ`. Replay:
        //
        //   forward(p, x) = (y, r)
        //
        // to recover the primal outputs and residuals, then stage an opaque carrier representing the unknown map:
        //
        //   L_(p,r): ẋ ↦ ẏ.
        //
        // The carrier knows only how to transpose that map: its transpose applies `backward(p, r, ȳ) = x̄`. Passing `p`
        // and `r` as the carrier's leading known inputs keeps the path capture-free and exposes every dependency as an
        // ordinary Single Static Assignment (SSA) edge. The forward and backward rules bypass ordinary differentiation
        // dispatch: the forward rule is replayed directly and the backward rule is retained for later transposition,
        // so the replayed inputs are validated as defense in depth (refer to the documentation of
        // `validate_composite_replay`).
        let (non_differentiated_inputs, differentiated_inputs) = self.split_inputs(inputs)?;
        let primal_region = driver.region(0)?;
        let primal_output_types = primal_region.output_types();
        let output_count = primal_output_types.len();
        validate_composite_replay(
            COMPOSITE_OPERATION_NAME,
            self.non_differentiated_count,
            context.primal(),
            inputs,
            primal_output_types.as_slice(),
        )?;
        check_count!("input", inputs, primal_region.input_types().len(), ProgramError);
        let primal_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        let mut leading_values =
            non_differentiated_inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();

        // Structural zero seeds are materialized from the known leading inputs, which need not carry the runtime
        // extents of the output tangent types (e.g., the extents of a dynamically shaped output that the residuals do
        // not mention), so those extents are read from the primal outputs and appended to the leading inputs as hidden
        // seed extents, which the backward rule never receives. Equal extent types name the same runtime quantity, so
        // each one is passed once.
        let capture_seed_extents = |outputs: &[C::Value],
                                    extent_types: &[C::Type],
                                    leading_values: &mut Vec<C::Value>|
         -> Result<Vec<C::Type>, ProgramError> {
            let mut seed_extent_types = Vec::new();
            for (output, r#type) in outputs.iter().zip(extent_types) {
                for extent_type in C::Operation::zero_residual_types(r#type) {
                    if seed_extent_types.contains(&extent_type) {
                        continue;
                    }
                    let value = C::Operation::capture_zero_residual_value(context.primal(), output, &extent_type)?
                        .ok_or_else(|| {
                            ProgramError::MalformedProgram(format!(
                                "seed extent of type `{}` cannot be captured from output of type `{}`",
                                extent_type,
                                output.r#type().as_ref(),
                            ))
                        })?;
                    leading_values.push(value);
                    seed_extent_types.push(extent_type);
                }
            }
            Ok(seed_extent_types)
        };
        let (outputs, seed_extent_count, carrier_rules, carrier_regions, kept_outputs) = match &self.rules {
            CompositeRules::Attached { .. } => {
                // Replay the forward region on the dual primals, recovering the primal outputs followed by the
                // residuals. The carrier transposes by replaying the backward region, whose own inputs are exactly
                // the leading known inputs followed by the output cotangents.
                let (forward_region_index, backward_region_index) = self.vjp_region_indices().unwrap();
                let mut outputs =
                    driver.region(forward_region_index)?.interpret_in_context(context.primal(), primal_inputs)?;
                if outputs.len() < output_count {
                    return Err(ProgramError::MalformedProgram(format!(
                        "`{}` forward rule produced {} outputs which is fewer than its {} primal output(s)",
                        COMPOSITE_OPERATION_NAME,
                        outputs.len(),
                        output_count,
                    ))
                    .into());
                }
                leading_values.extend(outputs.split_off(output_count));
                let extent_types =
                    outputs.iter().map(|output| output.r#type().tangent()).collect::<Result<Vec<_>, _>>()?;
                let seed_extent_types = capture_seed_extents(&outputs, &extent_types, &mut leading_values)?;
                (
                    outputs,
                    seed_extent_types.len(),
                    CompositeTransposeRules::Attached,
                    vec![driver.region(backward_region_index)?.to_program()],
                    None,
                )
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs: None } if rules.defers_forward() => {
                // A call that defers its forward rule replays its primal region instead (i.e., its batched primal
                // region when it is batched), and its carrier receives the call's inputs in place of the residuals,
                // from which it replays the forward rule when it is transposed. The seed extents are read from the
                // primal outputs as usual.
                let input_types = inputs.iter().map(|input| input.primal().r#type().into_owned()).collect::<Vec<_>>();
                let key =
                    self.specialization_key(rules, batching, *discharged, &None, input_types, primal_output_types)?;

                // The forward rule is traced here, on its first request, to reject an effectful forward rule before
                // anything is staged, and the carrier's transposition replays the cached specialization.
                let specialization = rules.forward_specialization(key.clone())?;
                if !specialization.program.effects().is_pure() {
                    let description = describe_composite(COMPOSITE_OPERATION_NAME, rules.name());
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "{description} defers its forward rule to the backward pass (refer to \
                             `with_deferred_forward`), which requires a pure forward rule, but its forward rule has \
                             effects, which would run out of order in the backward pass",
                        ),
                    }
                    .into());
                }
                let outputs = primal_region.interpret_in_context(context.primal(), primal_inputs)?;
                leading_values.extend(differentiated_inputs.iter().map(|input| input.primal().clone()));
                let extent_types = match batching {
                    None => outputs.iter().map(|output| output.r#type().tangent()).collect::<Result<Vec<_>, _>>()?,
                    Some(batching) => {
                        batching.output_types.iter().map(DifferentiableType::tangent).collect::<Result<Vec<_>, _>>()?
                    }
                };
                let seed_extent_types = capture_seed_extents(&outputs, &extent_types, &mut leading_values)?;
                (
                    outputs,
                    seed_extent_types.len(),
                    CompositeTransposeRules::Retained {
                        rules: rules.clone(),
                        batching: None,
                        invokes_rule_directly: false,
                        discharged: *discharged,
                        deferred_forward: Some(Box::new(key)),
                    },
                    Vec::new(),
                    None,
                )
            }
            CompositeRules::Retained { rules, batching, discharged, kept_outputs } => {
                // A call that keeps only some outputs of its rules is differentiated without deferral, because only the
                // forward rule computes the outputs that it does not keep, whose seeds and runtime extents the backward
                // rule needs.
                //
                // Replay the forward rule specialization on the dual primals, returning every output of the rule
                // followed by the residuals. A call that keeps only some of the rule's outputs still replays them all,
                // and its carrier receives every output, so that the backward rule receives a seed for each of them
                // (i.e., a structural zero for each output that the call does not keep).
                let input_types = inputs.iter().map(|input| input.primal().r#type().into_owned()).collect::<Vec<_>>();
                let key = self.specialization_key(
                    rules,
                    batching,
                    *discharged,
                    kept_outputs,
                    input_types,
                    primal_output_types,
                )?;
                let rule_output_count = key.rule_output_count()?;
                let specialization = rules.forward_specialization(key.clone())?;
                let mut outputs = specialization.program.interpret_in_context(context.primal(), primal_inputs)?;
                leading_values.extend(outputs.split_off(rule_output_count));

                // A batched call stages a batched carrier, whose types are those of the unbatched forward rule.
                let unbatched = match batching {
                    None => None,
                    Some(_) => Some(rules.forward_specialization(CustomRuleForwardSpecializationKey {
                        levels: Vec::new(),
                        ..key.clone()
                    })?),
                };

                // The seed extents of a batched call are those of its unbatched output tangent types, read by identity
                // from its outputs. The outputs that a batched call does not keep have no recorded unbatched types, so
                // those of its unbatched forward rule are used instead.
                let rule_output_types = match (batching, &unbatched, kept_outputs) {
                    (Some(batching), _, None) => batching.output_types.clone(),
                    (Some(_), Some(unbatched), Some(_)) => {
                        unbatched.program.output_types()[..rule_output_count].to_vec()
                    }
                    _ => outputs.iter().map(|output| output.r#type().into_owned()).collect(),
                };
                let extent_types =
                    rule_output_types.iter().map(DifferentiableType::tangent).collect::<Result<Vec<_>, _>>()?;
                let seed_extent_types = capture_seed_extents(&outputs, &extent_types, &mut leading_values)?;
                let seed_extent_count = seed_extent_types.len();

                let carrier_batching = match batching {
                    None => None,
                    Some(_) => Some(transpose_carrier_batching(
                        rules,
                        &key,
                        rule_output_count,
                        &seed_extent_types,
                        extent_types,
                    )?),
                };
                (
                    outputs,
                    seed_extent_count,
                    CompositeTransposeRules::Retained {
                        rules: rules.clone(),
                        batching: carrier_batching,
                        invokes_rule_directly: false,
                        discharged: *discharged,
                        deferred_forward: None,
                    },
                    Vec::new(),
                    kept_outputs.clone(),
                )
            }
        };

        // Stage the carrier over `[leading_values..., differentiated_tangents...]`, producing the output tangents.
        // The carrier takes every differentiated input tangent as a real input, so structural zeros are materialized
        // against their own primal, which names every runtime quantity that a reference-bearing tangent type omits.
        let leading_input_count = leading_values.len();
        let mut carrier_inputs = leading_values
            .into_iter()
            .map(|value| context.primal_to_tangent(value))
            .collect::<Result<Vec<_>, _>>()?;
        let mut input_tangent_types = Vec::with_capacity(differentiated_inputs.len());
        for input in differentiated_inputs {
            input_tangent_types.push(input.primal().r#type().tangent()?);
            let source = context.primal_to_tangent(input.primal().clone())?;
            carrier_inputs.push(C::Operation::materialize_zero_from_residual_sources(
                context.tangent(),
                input.tangent().clone(),
                std::iter::once(&source),
            )?);
        }
        let carrier = CompositeTransposeOperation::from_parts(
            carrier_rules,
            leading_input_count,
            seed_extent_count,
            input_tangent_types,
            outputs.iter().map(|output| output.r#type().tangent()).collect::<Result<Vec<_>, _>>()?,
        );
        let output_tangents = context.tangent().bind(carrier, carrier_regions, &carrier_inputs)?;
        check_count!("output", output_tangents, outputs.len(), ProgramError);

        // Only the outputs that the call keeps are returned, while the tangents of the others are left unused,
        // so that transposing the carrier seeds them with structural zeros.
        outputs
            .into_iter()
            .zip(output_tangents)
            .enumerate()
            .filter(|(index, _)| kept_outputs.as_ref().is_none_or(|kept_outputs| kept_outputs[*index]))
            .map(|(_, (primal, tangent))| DifferentiationDual::new(primal, tangent))
            .collect::<Result<Vec<_>, _>>()
    }
}

impl<V, O, S> TransposableOperation<V, O> for CompositeOperation<V, O, S>
where
    V: Value<Type: DifferentiableType + Eq + Hash>,
    O: Operation<Type = V::Type> + OperationProvider<V::Type, AddOperation<V::Type>, Operation = O>,
    S: CustomRuleSource<V, O>,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    fn transpose<D: TranspositionDriver<V, O>>(
        &self,
        context: &mut TranspositionContext<V, O>,
        driver: &D,
        inputs: &[PartialValue<CustomRuleTracer<V, O>>],
        outputs: &[MaybeZero<CustomRuleTracer<V, O>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        // Reverse mode differentiation linearizes a call before transposing it: a forward mode rule replaces `f(p, x)`
        // with the ordinary primitive program computing the linear map `ẋ ↦ (∂f/∂x)(p, x) · ẋ`, and reverse mode rules
        // replace it with a `CompositeTransposeOperation` carrier, whose transpose evaluates `backward(p, r, ȳ) = x̄`.
        // A call that reaches transposition is therefore one that is linear in its unknown inputs, such as the
        // pushforward call that a partitioned differentiation context stages for a call whose forward mode rule is
        // derived from its primal (refer to `differentiate_primal_region`). Like JAX's transposition of a
        // `custom_jvp_call` through its call jaxpr, the primal region is transposed with respect to the unknown inputs
        // and replayed inline, so a call whose primal is not linear in them is rejected by the transpose rules of the
        // primal's own operations.
        let primal = driver.region(0)?;
        check_count!("input", inputs, primal.input_types().len(), ProgramError);
        check_count!("output", outputs, primal.output_types().len(), ProgramError);
        check_count!("accumulator", accumulators, inputs.len(), DifferentiationError);

        // Without live seeds or requested cotangents, the call is a zero linear map unless its primal region carries
        // deferred work or has observable effects, which must run even with structurally zero cotangents.
        if (outputs.iter().all(MaybeZero::is_zero) || !accumulators.iter().any(CotangentAccumulator::is_needed))
            && !primal.must_transpose()
        {
            return Ok(());
        }

        // The unknown inputs are differentiated inputs, which are never references, so the cotangent of each one is
        // either ignored or returned to its accumulator, which adds it to its destination. Structural zero seeds stay
        // symbolic: the transposed primal receives only the live seeds, followed by the known inputs.
        let (linear_input_indices, destination_kinds): (Vec<_>, Vec<_>) = inputs
            .iter()
            .zip(accumulators)
            .enumerate()
            .filter(|(_, (input, _))| input.is_unknown())
            .map(|(index, (_, accumulator))| match accumulator.is_needed() {
                true => (index, CotangentDestinationKind::Return),
                false => (index, CotangentDestinationKind::Ignore),
            })
            .unzip();
        let zero_seeds = outputs.iter().map(MaybeZero::is_zero).collect::<Vec<_>>();
        let transposed = driver.transpose_program_with_zero_seeds(
            primal,
            &linear_input_indices,
            &[],
            &zero_seeds,
            &destination_kinds,
        )?;
        let mut transposed_inputs = outputs.iter().filter_map(MaybeZero::as_value).cloned().collect::<Vec<_>>();
        transposed_inputs.extend(inputs.iter().filter_map(PartialValue::as_known).cloned());
        let cotangents = transposed.program().interpret_in_context(&**context, transposed_inputs)?;
        let cotangent_types = linear_input_indices
            .iter()
            .map(|&index| inputs[index].r#type().cotangent())
            .collect::<Result<Vec<_>, _>>()?;
        let cotangents = transposed.assemble_cotangents(&cotangent_types, cotangents)?;
        for (&index, cotangent) in linear_input_indices.iter().zip(cotangents) {
            if let Some(cotangent) = cotangent {
                accumulators[index].accumulate(context, cotangent)?;
            }
        }

        Ok(())
    }
}

/// Semantic key record of a [`CompositeOperation`], which has no wire record, over the wire representation `T` of the
/// types of its family (e.g., [`SerializedArrayType`](crate::SerializedArrayType) for array programs). Its variants
/// mirror the two representations of the rules of a call, which differ in what a key must record:
///
///   - **Attached Rules:** The rules are regions of the call. The key of the enclosing program covers them, and
///     batching, reference discharge, and output pruning were already applied to them. The key therefore records
///     only which rule regions the call has.
///   - **Retained Rules:** The rules are traced on demand, so the enclosing program contains nothing of them. The key
///     therefore records the identity of their definition and the pending call state that tracing them depends on.
///     That identity is the [`CompositeKey`] and the [`TracingScope`] of the definition, because
///     [`NamedComposite`](crate::NamedComposite) requires definitions with equal keys and equal scopes in one
///     operation family to have bodies and rules that implement one contract. The key relies on that contract
///     rather than on any property of its consumers, and so it records neither the rule closures nor which rules
///     the definition has. The operation family is given by the variant of the family key that holds this record.
///     A definition that is not named has no identity outside its process, so its calls have no key.
///
/// Every [`TracingScope`] that tracing a retained rule depends on is recorded, which are the scope of the definition
/// and the scope of each pending batching level.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum CompositeOperationKey<T> {
    /// [`CompositeOperation`] with attached rules.
    Attached {
        /// Number of leading non-differentiated inputs.
        non_differentiated_count: usize,

        /// Forward mode differentiation rule.
        jvp_rule: CompositeJvpRule,

        /// Whether reverse mode differentiation rules are attached.
        has_vjp_rule: bool,
    },

    /// [`CompositeOperation`] with the retained rules of a named definition.
    Retained {
        /// Semantic key of the named definition.
        key: CompositeKey,

        /// [`TracingScope`] in which the rules of the definition are traced.
        scope: TracingScope,

        /// Number of leading non-differentiated inputs, which includes the boundary inputs of the batching levels.
        non_differentiated_count: usize,

        /// Batching applied to the call after it was staged, or [`None`] for an unbatched call.
        batching: Option<Box<CompositeBatchingKey<T>>>,

        /// Whether the reference state of the call was discharged.
        discharged: bool,

        /// Whether each output of the rules is an output of the call, or [`None`] when the call returns all of them.
        kept_outputs: Option<Vec<bool>>,
    },
}

/// Semantic key record of the batching applied to a [`CompositeOperation`] with retained rules, over the wire
/// representation `T` of the types of its family. Its types reference the enclosing identity table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompositeBatchingKey<T> {
    /// Unbatched types of the inputs of the call, excluding all boundary inputs.
    input_types: Vec<T>,

    /// Unbatched types of the outputs of the call.
    output_types: Vec<T>,

    /// Batching levels, from the innermost (i.e., the first one applied) to the outermost.
    levels: Vec<CompositeBatchingLevelKey<T>>,
}

/// Semantic key record of one batching level applied to a [`CompositeOperation`] with retained rules, over the wire
/// representation `T` of the types of its family.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompositeBatchingLevelKey<T> {
    /// Extent of the batch axis introduced at this level.
    extent: BatchingLevelExtent<T>,

    /// Name that operations can use to refer to the batch axis, or [`None`] for an anonymous axis.
    axis_name: Option<String>,

    /// Sharding placement assigned to every newly materialized batch axis.
    axis_sharding: ShardingDimension,

    /// Enclosing [`TracingScope`] in which this level was introduced, in which the rules are batched at this level.
    scope: TracingScope,

    /// Number of policy boundary inputs that batching at this level prepended to the inputs of the call.
    boundary_input_count: usize,

    /// Batch axes of the inputs of the call at this level, excluding the boundary inputs prepended at this level.
    input_axes: Vec<BatchAxis>,

    /// Batch axes of the outputs of the call at this level.
    output_axes: Vec<BatchAxis>,
}

/// Derivative rules of a [`CompositeOperation`], in one of the two representations that its documentation describes.
/// Attached rules are regions of the call, so the call records only which rule regions it has. Retained rules are
/// traced on demand by their source `S`, so the call also records the state that tracing them depends on (i.e., how
/// the call was batched over types `T`, whether it was discharged, and which outputs it keeps).
#[derive(Clone, PartialEq, Eq, Hash)]
enum CompositeRules<T, S> {
    /// Rule programs attached as rule regions that follow the primal region.
    Attached {
        /// Forward mode differentiation rule, whose explicit form is a `"jvp"` rule region.
        jvp_rule: CompositeJvpRule,

        /// Whether the call has `"forward"` and `"backward"` reverse mode rule regions.
        has_vjp_rule: bool,
    },

    /// Rules retained by a source and traced lazily, together with the call state that their specializations depend on.
    Retained {
        /// Source of the retained rules.
        rules: S,

        /// Batching applied to the call after it was staged, or [`None`] for an unbatched call.
        batching: Option<CustomRuleBatching<T>>,

        /// Whether the call's reference state was discharged, which discharges its rule programs as well.
        discharged: bool,

        /// Whether each output of the rules is an output of the call, or [`None`] when the call returns every output
        /// of its rules. Pruning the unused outputs of a call prunes them from its primal region and records them here,
        /// because its rules are traced for the complete output structure: the rule specializations of the call project
        /// the kept outputs, and its reverse mode carrier keeps every output of the forward rule, whose pruned outputs
        /// then receive structural zero seeds.
        kept_outputs: Option<Vec<bool>>,
    },
}

/// Validates the reference contract of [`CompositeOperation`] over one primal boundary. A reference-typed input
/// is accepted only in the leading `non_differentiated_count` positions, which correspond to _plumbing_ that every
/// attached rule region receives unchanged (the rule interfaces define no tangent or cotangent slot for a reference,
/// so an active reference input would have a derivative that no user-supplied rule can express). No output may be a
/// reference, because a rule region would then have to produce that output's tangent reference or consume its cotangent
/// reference, and a user-supplied rule can neither allocate nor receive one. The call applies this contract during type
/// inference, so it holds for every constructed call, and its derivative rules apply it again to the replayed inputs as
/// defense in depth.
///
/// # Parameters
///
///   - `name`: Operation name used in diagnostics.
///   - `non_differentiated_count`: Number of leading inputs that parameterize the call without being differentiated.
///   - `input_types`: Primal input types in input order.
///   - `output_types`: Primal output types in output order.
///
/// # Errors
///
/// Returns a [`TypeError`] naming the first reference-typed input in the differentiated segment, or otherwise the
/// first reference-typed output.
fn validate_composite_reference_boundary<T: Type>(
    name: &str,
    non_differentiated_count: usize,
    input_types: &[T],
    output_types: &[T],
) -> Result<(), TypeError> {
    if let Some((index, r#type)) = input_types
        .iter()
        .enumerate()
        .skip(non_differentiated_count)
        .find(|(_, r#type)| r#type.is_reference())
    {
        return Err(TypeError::invalid(format!(
            "`{name}` accepts reference inputs only in its leading non-differentiated segment; \
             move input {index} of type `{type}` before the differentiated inputs",
        )));
    }
    if let Some((index, r#type)) = output_types.iter().enumerate().find(|(_, r#type)| r#type.is_reference()) {
        return Err(TypeError::invalid(format!(
            "`{name}` cannot return a reference, but output {index} has type `{type}`",
        )));
    }
    Ok(())
}

/// Validates the inputs before replaying a custom derivative rule. Rule regions bypass ordinary differentiation
/// dispatch, so replay checks the reference contract of [`validate_composite_reference_boundary`] that type inference
/// already enforces and uses [`ReferenceBoundary`] to reject aliased concrete or staged references. Non-differentiated
/// numeric inputs must have zero tangents, while non-differentiated references carry state whose tangent the rule
/// leaves untouched.
///
/// # Parameters
///
///   - `name`: Operation name used in diagnostics.
///   - `non_differentiated_count`: Number of leading inputs that parameterize the call without being differentiated.
///   - `context`: Context in which the rule is replayed, which resolves the inputs.
///   - `inputs`: Dual inputs of the replayed call, in input order.
///   - `output_types`: Primal output types in output order.
///
/// # Errors
///
/// Returns the [`ProgramError`] of the first violated contract: the [`TypeError`] of
/// [`validate_composite_reference_boundary`], a reference boundary error, or an unsupported non-zero tangent.
fn validate_composite_replay<C: Context<Type: DifferentiableType>>(
    name: &str,
    non_differentiated_count: usize,
    context: &C,
    inputs: &[DifferentiationDual<C::Value>],
    output_types: &[C::Type],
) -> Result<(), ProgramError> {
    let primal_types = inputs.iter().map(|input| input.primal().r#type().into_owned()).collect::<Vec<_>>();
    validate_composite_reference_boundary(name, non_differentiated_count, primal_types.as_slice(), output_types)?;
    ReferenceBoundary::new_for_differentiation(context, inputs.iter().map(DifferentiationDual::primal), [], [])?;
    if let Some(input) = inputs.iter().take(non_differentiated_count).find(|input| {
        !input.primal().r#type().is_reference()
            && !input.tangent().is_zero()
            && !input.tangent().r#type().is_zero_space()
    }) {
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "`{}` cannot propagate the non-zero tangent of type `{}` supplied for one of its \
                 {} leading non-differentiated inputs, because its rule has no tangent slot for them",
                name,
                input.tangent().r#type(),
                non_differentiated_count,
            ),
        });
    }
    Ok(())
}

/// Replays the flat custom Jacobian-Vector Product (JVP) rule `jvp_region`, which computes `(p, x, ẋ) ↦ (y, ẏ)`, for an
/// operation whose leading `non_differentiated_count` inputs `p` are not differentiated. This is the forward mode rule
/// for both attached JVP regions and retained JVP specializations of [`CompositeOperation`]. A fused
/// [`DifferentiationContext`] replays the rule directly, while a partitioned one replays its known and tangent parts
/// in their own contexts. Structural zero output tangents are recovered from literal zeros and zero-producing
/// instructions of the rule.
///
/// # Parameters
///
///   - `operation_name`: Name of the operation applying the rule, used in diagnostics.
///   - `non_differentiated_count`: Number of leading inputs that parameterize the rule without being differentiated.
///   - `context`: [`DifferentiationContext`] in which the rule is applied.
///   - `driver`: Instruction-scoped [`DifferentiationDriver`] used to partition the rule.
///   - `jvp_region`: Rule program over every primal input followed by the differentiated inputs' tangents, returning
///     the primal outputs followed by their tangents.
///   - `inputs`: Input [`DifferentiationDual`]s aligned with the operation's inputs.
///   - `tangent_activity`: Whether `jvp_region` takes the tangent of each differentiated input, or [`None`] when it
///     takes every one of them. A region that takes only the active tangents materializes the structural zeros itself.
fn replay_custom_jvp_rule<
    C: Context<Type: DifferentiableType, Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>>
        + Zero<C::Value>,
    P: DifferentiationPolicy<C>,
    D: DifferentiationDriver<C>,
>(
    operation_name: &str,
    non_differentiated_count: usize,
    context: &DifferentiationContext<C, P>,
    driver: &D,
    jvp_region: RegionRef<'_, C::Constant, C::Operation>,
    inputs: &[DifferentiationDual<C::Value>],
    tangent_activity: Option<&[bool]>,
) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError>
where
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    // Apply the user-supplied pushforward directly. For `f(p, x) = y`, the rule implements:
    //
    //   j(p, x, ẋ) = (f(p, x), (∂f/∂x)(p, x) · ẋ) = (y, ẏ).
    //
    // Feed every primal value, followed only by the differentiated inputs' tangents; `p` has no tangent slot in the
    // rule, so a non-zero tangent for a numeric `p` is rejected below. Replay stages the rule's ordinary primitive
    // operations directly in the active context, so it introduces no symbolic capture. Consequently, reverse mode
    // differentiation can transpose the resulting linear map in `ẋ` exactly like any other tangent program, and
    // no nested differentiation request or special reverse rule is needed here.
    let output_types = jvp_region.output_types();
    let output_count = output_types.len() / 2;
    let input_count = inputs.len();
    if non_differentiated_count > input_count {
        return Err(TypeError::invalid(format!(
            "`{operation_name}` non-differentiated input count {non_differentiated_count} \
             exceeds input count {input_count}",
        ))
        .into());
    }
    let differentiated_inputs = &inputs[non_differentiated_count..];

    // The rule region is replayed directly rather than differentiated, so the replayed inputs are validated
    // as defense in depth.
    validate_composite_replay(
        operation_name,
        non_differentiated_count,
        context.primal(),
        inputs,
        &output_types[..output_count],
    )?;
    let tangent_activity = match tangent_activity {
        Some(tangent_activity) => {
            if tangent_activity.len() != differentiated_inputs.len() {
                return Err(ProgramError::MalformedProgram(format!(
                    "`{}` has {} differentiated inputs but {} tangent activity flags",
                    operation_name,
                    differentiated_inputs.len(),
                    tangent_activity.len(),
                ))
                .into());
            }
            tangent_activity.to_vec()
        }
        None => vec![true; differentiated_inputs.len()],
    };
    let active_count = tangent_activity.iter().filter(|active| **active).count();
    check_count!("input", jvp_region.input_types(), inputs.len() + active_count, ProgramError);

    // The JVP region consumes `(primals..., active_differentiated_input_tangents...)`, so feed every dual primal
    // followed by the active differentiated duals' tangents.
    let mut jvp_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();

    // The JVP region takes every active tangent as a real region input, so materialize structural zeros against their
    // own primal, which names every runtime quantity a reference-bearing tangent type omits; static inputs keep the
    // nullary zero.
    for (input, _) in differentiated_inputs.iter().zip(&tangent_activity).filter(|(_, active)| **active) {
        let source = context.primal_to_tangent(input.primal().clone())?;
        jvp_inputs.push(C::Operation::materialize_zero_from_residual_sources(
            context.tangent(),
            input.tangent().clone(),
            std::iter::once(&source),
        )?);
    }

    // A fused differentiation context stages primal and tangent work in the same context, so the rule replays
    // there directly. Otherwise, partition the rule into its known part, which depends only on the primal inputs
    // and computes the primal outputs, and its tangent part, and replay each part in its own context.
    let shares_context = std::ptr::eq(context.primal(), context.tangent());
    let mut outputs = if shares_context {
        jvp_region.interpret_in_context(context.primal(), jvp_inputs)?
    } else {
        let mut known = vec![true; inputs.len()];
        known.resize(jvp_inputs.len(), false);
        let partition = driver.partition_jvp_program(jvp_region, &known, &(0..output_count).collect::<Vec<_>>())?;
        partition.interpret_in_context(context, &jvp_inputs, output_count)?
    };
    check_count!("output", outputs, 2 * output_count, ProgramError);
    let tangents = outputs.split_off(output_count);
    outputs
        .into_iter()
        .zip(tangents)
        .enumerate()
        .map(|(index, (primal, tangent))| {
            // Replaying a stored rule loses the structural zero representation. Recover it from a literal zero
            // or a zero-producing instruction, without treating every known tangent as zero: a non-zero constant
            // tangent is affine and must still be rejected by linearization. Replay has already preserved effects.
            let output = jvp_region.output_ids()[output_count + index];
            let is_zero = jvp_region.atoms()[output.index()].as_constant().is_some_and(Value::is_zero)
                || jvp_region.instructions().iter().any(|instruction| {
                    instruction
                        .outputs()
                        .iter()
                        .position(|candidate| *candidate == output)
                        .is_some_and(|index| instruction.operation().is_zero(index))
                })
                // Only partitioning needs to recover zeros produced by constant folding. Inspecting arbitrary
                // eager tangent results would otherwise add a full array scan to each ordinary JVP call.
                || (!shares_context
                    && context.tangent().resolve(&tangent).into_constant().is_some_and(|value| value.is_zero()));

            // Keep a materialized dynamic zero when its reconstruction requires runtime dimension values.
            if is_zero && C::Operation::zero_residual_types(tangent.r#type().as_ref()).is_empty() {
                DifferentiationDual::new_with_zero_tangent(primal)
            } else {
                DifferentiationDual::new(primal, tangent)
            }
        })
        .collect::<Result<Vec<_>, _>>()
}

/// Differentiates the primal region at slot `0` of a composite call in forward mode, which is the forward mode rule
/// of a call whose Jacobian-Vector Product (JVP) is derived from its primal (i.e., [`CompositeJvpRule::Derived`]).
/// The derivative is taken with respect to the differentiated inputs with active tangents, while the leading
/// `non_differentiated_count` inputs, which must have zero tangents, parameterize the derivative.
///
/// The derivative is inlined unless `call` is provided, in which case it is staged as a derived call of the rules that
/// [`CustomRuleSpecializer::derived`] derives from the call's rules: a fused context stages one call that computes the
/// outputs and their tangents, while a partitioned context computes the outputs with the call itself and stages a
/// pushforward call on its tangent side.
///
/// # Parameters
///
///   - `name`: Operation name used in diagnostics.
///   - `non_differentiated_count`: Number of leading inputs that parameterize the call without being differentiated.
///   - `context`: Differentiation context in which the call is differentiated.
///   - `driver`: Driver of the call's regions.
///   - `inputs`: Dual inputs of the call.
///   - `call`: Unbatched call with retained rules whose derivative is staged as a derived call, or [`None`] to
///     inline the derivative.
fn differentiate_primal_region<C, P, D, S>(
    name: &str,
    non_differentiated_count: usize,
    context: &DifferentiationContext<C, P>,
    driver: &D,
    inputs: &[DifferentiationDual<C::Value>],
    call: Option<&CompositeOperation<C::Constant, C::Operation, S>>,
) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError>
where
    C: Context<
            Type: DifferentiableType + Eq + Hash,
            Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>
                           + From<CompositeOperation<C::Constant, C::Operation, S>>,
        > + Zero<C::Value>,
    P: DifferentiationPolicy<C>,
    D: DifferentiationDriver<C>,
    S: CustomRuleSpecializer<C::Constant, C::Operation>,
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    let primal_region = driver.region(0)?;
    let output_types = primal_region.output_types();
    let output_count = output_types.len();
    validate_composite_replay(name, non_differentiated_count, context.primal(), inputs, output_types.as_slice())?;
    check_count!("input", inputs, primal_region.input_types().len(), ProgramError);

    // Differentiate with respect to the differentiated inputs whose tangents are live. Inactive inputs (e.g.,
    // structural zeros and zero-space inputs) receive no tangent input. The derivative has a tangent for every output
    // in `output_activity`, which also keys the derived rules, but only the outputs whose derivative depends on a live
    // tangent input carry a live tangent. The others are structural zeros, so linearization never sees a tangent that
    // depends on no tangent input. Their liveness comes from the derivative program that produces the tangents, so
    // that a custom JVP rule may give an output a tangent that the derivative of the primal would not.
    let input_indices = inputs
        .iter()
        .enumerate()
        .skip(non_differentiated_count)
        .filter_map(|(index, input)| (input.is_tangent_active() && !input.tangent().is_zero()).then_some(index))
        .collect::<Vec<_>>();
    let output_activity = primal_region.tangent_output_mask(&input_indices)?;
    let jvp_program = driver.jvp_program(primal_region, &input_indices)?;
    let tangent_inputs = (inputs.len()..jvp_program.input_count()).collect::<Vec<_>>();
    let mut output_depends = jvp_program.output_dependence(&tangent_inputs)?.into_iter().skip(output_count);
    let output_liveness = output_activity
        .iter()
        .map(|&has_slot| has_slot && output_depends.next().unwrap())
        .collect::<Vec<_>>();
    let primals = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
    let mut tangents = Vec::with_capacity(input_indices.len());
    for &index in &input_indices {
        let source = context.primal_to_tangent(inputs[index].primal().clone())?;
        tangents.push(C::Operation::materialize_zero_from_residual_sources(
            context.tangent(),
            inputs[index].tangent().clone(),
            std::iter::once(&source),
        )?);
    }

    // A derived call has the rules derived from the call's rules for this activity pattern, and the derivative of
    // the call's primal region (or its tangent half) as its own primal region. Without active tangents, there is no
    // derivative to batch, so it is inlined.
    let call = call.filter(|_| !input_indices.is_empty());
    let derived_call = |kind: CustomRuleDerivationKind| match call {
        Some(CompositeOperation { rules: CompositeRules::Retained { rules, discharged, .. }, .. }) => {
            let rules = rules.derived(CustomRuleDerivedDefinitionKey {
                kind,
                input_count: inputs.len(),
                active_input_indices: input_indices.clone(),
                output_tangent_mask: output_activity.clone(),
            })?;
            Ok::<_, DifferentiationError>(Some(CompositeOperation {
                non_differentiated_count,
                rules: CompositeRules::Retained { rules, batching: None, discharged: *discharged, kept_outputs: None },
                marker: PhantomData,
            }))
        }
        _ => Ok(None),
    };

    // Pairs the tangents of one derivative path with the outputs that `slots` flags, in output order,
    // leaving the other outputs without a tangent.
    let distribute = |tangents: Vec<C::Value>, slots: &[bool]| {
        check_count!("output", tangents, slots.iter().filter(|&&has_slot| has_slot).count(), ProgramError);
        let mut tangents = tangents.into_iter();
        Ok::<_, ProgramError>(slots.iter().map(|&has_slot| has_slot.then(|| tangents.next().unwrap())).collect())
    };

    // A fused differentiation context stages primal and tangent work in the same context, so the fused JVP program
    // replays there directly. Otherwise, the linearized primal replays in the primal context and its tangent map
    // replays in the tangent context over the residuals. Each path pairs its tangents with the outputs that it gives
    // a tangent slot. The derivative program's slots follow `output_activity`, and the linearization reports its own.
    let (outputs, output_tangents): (Vec<_>, Vec<Option<C::Value>>) =
        if std::ptr::eq(context.primal(), context.tangent()) {
            let program = jvp_program;
            let mut values = primals;
            values.extend(tangents);
            let mut outputs = match derived_call(CustomRuleDerivationKind::Jvp)? {
                Some(operation) => context.primal().bind(operation, vec![(*program).clone()], values.as_slice())?,
                None => program.interpret_in_context(context.primal(), values)?,
            };
            let output_tangents = outputs.split_off(output_count);
            (outputs, distribute(output_tangents, &output_activity)?)
        } else if let Some(call) = call.filter(|_| primal_region.effects() == EffectsSummary::PURE) {
            // The known side computes the outputs with the call itself, and the tangent side stages a pushforward call
            // that recomputes the primal internally, because the call is opaque to partial evaluation. Recomputing is
            // only valid for a pure primal, because the effects of any other primal (e.g., reference updates, or
            // reference reads that later effects would change) must run once, when the known side runs, so it is
            // linearized inline instead.
            let tangent_outputs = (output_count..jvp_program.output_count()).collect::<Vec<_>>();
            let pushforward = Arc::unwrap_or_clone(jvp_program).with_outputs(&tangent_outputs)?;
            let outputs = context.primal().bind(call.clone(), vec![primal_region.to_program()], primals.as_slice())?;
            let mut tangent_inputs =
                primals.into_iter().map(|primal| context.primal_to_tangent(primal)).collect::<Result<Vec<_>, _>>()?;
            tangent_inputs.extend(tangents);
            let operation = derived_call(CustomRuleDerivationKind::Pushforward)?.unwrap();
            let output_tangents = context.tangent().bind(operation, vec![pushforward], tangent_inputs.as_slice())?;
            (outputs, distribute(output_tangents, &output_activity)?)
        } else {
            // A structural zero output tangent depends on no input tangent, so no live output loses its slot.
            // The position check rejects a linearization that would silently turn a live tangent into a zero.
            let linearization = driver.linearize_program(primal_region, &input_indices, Some(&[]))?;
            linearization.tangent_output_positions(&output_liveness)?;
            let mut outputs = linearization.primal().interpret_in_context(context.primal(), primals)?;
            let residuals = outputs.split_off(output_count);
            let mut tangent_inputs = tangents;
            for residual in residuals {
                tangent_inputs.push(context.primal_to_tangent(residual)?);
            }
            let output_tangents = linearization.tangent().interpret_in_context(context.tangent(), tangent_inputs)?;
            (outputs, distribute(output_tangents, linearization.tangent_output_slots())?)
        };
    check_count!("output", outputs, output_count, ProgramError);

    // The tangents of outputs that are not live are unused zeros, which dead code elimination removes.
    outputs
        .into_iter()
        .zip(output_tangents)
        .zip(output_liveness)
        .map(|((primal, tangent), live)| match tangent.filter(|_| live) {
            Some(tangent) => DifferentiationDual::new(primal, MaybeZero::Value(tangent)),
            None => DifferentiationDual::new_with_zero_tangent(primal),
        })
        .collect::<Result<Vec<_>, _>>()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayBatch, ArrayBatchingPolicy, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType,
        ArrayIrValue, ArrayOperation, ArrayReference, ArrayReferenceTransform, ArrayReferenceTransformIndex, ArrayType,
        DataType, Dimension, DimensionBounds, DimensionType, DimensionValue, DimensionVariable, Shape,
        ShardingDimension,
    };
    use crate::axes::NamedAxis;
    use crate::batching::{
        BatchAxis, BatchingContext, BatchingLevel, BatchingLevelExtent, ProgramBatchingOutputAxesPolicy,
        RecursiveBatchingDriver, batch,
    };
    use crate::contexts::{Context, EagerContext};
    use crate::differentiation::forward::JvpPartitionTransform;
    use crate::differentiation::{
        CotangentDestination, CotangentSeed, DifferentiationContext, DifferentiationDriver, DifferentiationDual,
        DifferentiationError, DifferentiationPolicy, DifferentiationRule, EverythingSavable, ForwardModeDifferentiate,
        Linearization, ReverseModeDifferentiate, TransposedProgramCotangent, differentiate_at, rematerialize,
    };
    use crate::macros::check_operation_batching;
    use crate::operations::arithmetic::{AddOperation, MulOperation};
    use crate::operations::assertions::{AssertOperation, AssertionError};
    use crate::operations::collectives::axis_index::AxisIndexOperation;
    use crate::operations::comparisons::{CompareOperation, ComparisonDirection};
    use crate::operations::composites::builders::composite;
    use crate::operations::composites::operations::tests::{
        ArrayContext, ConvertedProgram, IrDefinition, IrTracer, ir_custom_rule_program,
    };
    use crate::operations::composites::rules::{CustomRuleRegistration, LiftedCustomRules, NamedComposite};
    use crate::operations::composites::tests::{
        MemberDefinition, RuleCounters, TestContext, TestDefinition, TestRegistration, call_jvp, cube_definition,
        cube_program, custom_rule_program, member_cube_definition, named_cube_definition, ownership_probe,
    };
    use crate::operations::control_flow::condition::ConditionOperation;
    use crate::operations::control_flow::scan::ScanOperation;
    use crate::operations::debugging::Print;
    use crate::operations::differentiation::linear_call::tests::scalar_multiply_program;
    use crate::operations::dimensions::dimension_from_scalar::DimensionFromScalarOperation;
    use crate::operations::reductions::{Reduce, ReduceOperation, ReductionKind};
    use crate::operations::references::{
        ReferenceAddUpdate, ReferenceAddUpdateOperation, ReferenceFreezeOperation, ReferenceNew, ReferenceNewOperation,
        ReferenceRead, ReferenceReadOperation,
    };
    use crate::operations::trigonometric::{Cos, CosOperation, Sin, SinOperation};
    use crate::parameters::Placeholder;
    use crate::partial::{PartialEvaluationOutput, PartialValue, PartitionedProgram};
    use crate::programs::{
        AttachedRegions, EffectClass, EffectClasses, FlatProgram, InputRegionProvenance, MaybeZero,
        OutputRegionProvenance, Program, ProgramBuilder, ReferenceType, RegionDriver, RegionInterface, RegionRef,
        RegionRole, RegionSlot,
    };
    use crate::tests::hash_of;
    use crate::tracing::{DomainTracer, Trace};

    use super::*;

    /// Composite call in the array operation family.
    type ArrayComposite = CompositeOperation<Array, ArrayOperation<Array>>;

    /// Composite call in the array IR operation family.
    type ArrayIrComposite = CompositeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Eager array IR context whose values may be arrays or references.
    type EagerArrayIrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Builds one flat program that binds the composite call `operation` with `regions` to inputs of `input_types` and
    /// returns all of its outputs.
    fn composite_call_program<V: Value, O: Operation<Type = V::Type>>(
        operation: impl Into<O>,
        regions: Vec<Program<V, O, Vec<V>, Vec<V>>>,
        input_types: Vec<V::Type>,
    ) -> Program<V, O, Vec<V>, Vec<V>> {
        let mut builder = ProgramBuilder::<V, O>::new();
        let regions = regions.into_iter().map(|region| builder.import_program(region)).collect::<Vec<_>>();
        let input_count = input_types.len();
        let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let outputs = builder.add_instruction(operation, regions, inputs, None).unwrap().to_vec();
        let output_count = outputs.len();
        builder
            .build::<Vec<V>, Vec<V>>(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])
            .unwrap()
    }

    /// [`RegionLiveness`] for direct [`Operation::prune_boundary`] calls of composite calls, which keep every input and
    /// so never query the liveness of their regions.
    struct UnqueriedRegionLiveness;

    impl RegionLiveness for UnqueriedRegionLiveness {
        fn used_region_inputs(
            &mut self,
            _region_index: usize,
            _used_outputs: &[bool],
        ) -> Result<Vec<bool>, ProgramError> {
            unreachable!("composite calls keep every input without querying the liveness of their regions")
        }
    }

    /// Supplies the regions of composite calls and makes recursive differentiation an assertion failure, because the
    /// custom derivative rules replay their rule regions directly and must never differentiate them recursively.
    struct ReferenceRuleDifferentiationDriver {
        programs: Vec<FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>,
    }

    impl RegionDriver<ArrayIrValue<Array>, ArrayIrOperation<Array>> for ReferenceRuleDifferentiationDriver {
        fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, ArrayIrOperation<Array>>>
        where
            ArrayIrValue<Array>: 'r,
            ArrayIrOperation<Array>: 'r,
        {
            self.programs.iter().map(Program::entry_region_ref)
        }
    }

    impl DifferentiationDriver<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>
        for ReferenceRuleDifferentiationDriver
    {
        fn jvp_program(
            &self,
            _region: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>,
            _input_indices: &[usize],
        ) -> Result<Arc<FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>, DifferentiationError>
        {
            unreachable!("custom derivative rules replay their rule regions instead of differentiating them")
        }

        fn linearize_program(
            &self,
            _region: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>,
            _input_indices: &[usize],
            _instantiated_outputs: Option<&[bool]>,
        ) -> Result<Linearization<ArrayIrValue<Array>, ArrayIrOperation<Array>>, DifferentiationError> {
            unreachable!("custom derivative rules replay their rule regions instead of linearizing them")
        }

        fn partition_jvp_program(
            &self,
            region: RegionRef<'_, ArrayIrValue<Array>, ArrayIrOperation<Array>>,
            input_known: &[bool],
            required_known_outputs: &[usize],
        ) -> Result<PartitionedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>>, DifferentiationError> {
            Ok(region
                .partition_with_configuration(input_known, true, true, true, Some(required_known_outputs), None)?
                .0)
        }

        fn bind_jvp_operation<P: DifferentiationPolicy<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>(
            &self,
            _context: &DifferentiationContext<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>, P>,
            _operation: &ArrayIrOperation<Array>,
            _programs: Vec<FlatProgram<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>,
            _inputs: &[DifferentiationDual<ArrayIrValue<Array>>],
        ) -> Result<Vec<DifferentiationDual<ArrayIrValue<Array>>>, DifferentiationError> {
            unreachable!("custom derivative rules replay their rule regions instead of differentiating them")
        }
    }

    /// Builds a reference-free program representing the identity function over `r#type`.
    fn array_ir_identity_program(r#type: &ArrayIrType) -> FlatProgram<EagerArrayIrContext> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(r#type.clone());
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap()
    }

    /// Pairs an identity primal program with a custom JVP program that allocates and reads local reference state.
    fn custom_jvp_regions_with_reference_state(r#type: &ArrayIrType) -> Vec<FlatProgram<EagerArrayIrContext>> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(r#type.clone());
        let tangent = builder.add_input(r#type.clone());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let jvp_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output, tangent],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        vec![array_ir_identity_program(r#type), jvp_program]
    }

    /// Builds a custom derivative rule program whose nested composite call has a JVP rule region with local reference
    /// state. When `include_tangent_output` is `true`, the program also receives a tangent input and returns it as its
    /// second output.
    fn nested_composite_state_program(
        scalar_type: &ArrayIrType,
        include_tangent_output: bool,
    ) -> FlatProgram<EagerArrayIrContext> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let regions = custom_jvp_regions_with_reference_state(scalar_type)
            .iter()
            .map(|region| builder.import_region(region.entry_region_ref()))
            .collect::<Vec<_>>();
        let input = builder.add_input(scalar_type.clone());
        let tangent = include_tangent_output.then(|| builder.add_input(scalar_type.clone()));
        let output = builder
            .add_instruction(
                ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false),
                regions,
                vec![input],
                None,
            )
            .unwrap()[0];
        let mut outputs = vec![output];
        if let Some(tangent) = tangent {
            outputs.push(tangent);
        }
        let input_count = usize::from(include_tangent_output) + 1;
        let output_count = outputs.len();
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs,
                vec![Placeholder; input_count],
                vec![Placeholder; output_count],
            )
            .unwrap()
    }

    /// Builds `f(x) = sin(x)` over one input of the provided type.
    fn sin_program(r#type: &ArrayType) -> FlatProgram<ArrayContext> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(r#type.clone());
        let output = builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Builds the custom rule `jvp(x, ẋ) = (sin(x), 2 * cos(x) * ẋ)`, whose tangent deliberately differs from the
    /// mathematical derivative so that tests can prove that the custom rule is used.
    fn doubled_sin_jvp_program(r#type: &ArrayType) -> FlatProgram<ArrayContext> {
        let mut builder = ProgramBuilder::new();
        let x = builder.add_input(r#type.clone());
        let tangent = builder.add_input(r#type.clone());
        let y = builder.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let cosine = builder.add_instruction(CosOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let two = builder.add_constant(Array::scalar(2.0).unwrap());
        let scaled = builder.add_instruction(MulOperation::new(), Vec::new(), vec![two, cosine], None).unwrap()[0];
        let output_tangent =
            builder.add_instruction(MulOperation::new(), Vec::new(), vec![scaled, tangent], None).unwrap()[0];
        builder.build(vec![y, output_tangent], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap()
    }

    /// Builds the square function and its fused rule, with a tangent accumulator allocated before the required primal
    /// output. The coefficient is pure known work even though the accumulator must be fresh for every pushforward
    /// call. The rule reads the accumulator through [`ReferenceFreezeOperation`] when `consume` is `true` and through
    /// [`ReferenceReadOperation`] otherwise.
    fn stateful_square_regions(consume: bool) -> Vec<FlatProgram<EagerArrayIrContext>> {
        let scalar: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let mut primal = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = primal.add_input(scalar.clone());
        let output = primal
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![input, input], None)
            .unwrap()[0];
        let primal = primal.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut rule = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = rule.add_input(scalar.clone());
        let tangent = rule.add_input(scalar);
        let coefficient = rule.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let zero = rule.add_constant(ArrayIrValue::Array(Array::scalar(0.0f32).unwrap()));
        let accumulator = rule.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![zero], None).unwrap()[0];
        let update = rule
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![coefficient, tangent], None)
            .unwrap()[0];
        rule.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![accumulator, update], None)
            .unwrap();
        let read = if consume {
            ArrayIrOperation::from(ReferenceFreezeOperation::new())
        } else {
            ArrayIrOperation::from(ReferenceReadOperation::new())
        };
        let derivative = rule.add_instruction(read, Vec::new(), vec![accumulator], None).unwrap()[0];
        let output = rule
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![input, input], None)
            .unwrap()[0];
        let rule = rule.build(vec![output, derivative], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        vec![primal, rule]
    }

    /// Error message of the forward mode rejection of calls that have only reverse mode rules.
    const FORWARD_MODE_REJECTION: &str = "cannot apply forward mode differentiation to a `composite` call that has \
                                          only reverse mode rules; it supports only reverse mode differentiation \
                                          (e.g., `vjp`, `value_and_gradient`, or `jacobian_reverse`)";

    /// Builds the forward rule `forward(x) = (sin(x), cos(x))`, with the cosine as the residual.
    fn sin_forward_program(r#type: &ArrayType) -> FlatProgram<ArrayContext> {
        let mut builder = ProgramBuilder::new();
        let x = builder.add_input(r#type.clone());
        let y = builder.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let residual = builder.add_instruction(CosOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        builder.build(vec![y, residual], vec![Placeholder], vec![Placeholder; 2]).unwrap()
    }

    /// Builds the custom rule `backward(residual, cotangent) = 3 * residual * cotangent`, whose result deliberately
    /// differs from the mathematical gradient so that tests can prove that the custom rule is used.
    fn tripled_sin_backward_program(r#type: &ArrayType) -> FlatProgram<ArrayContext> {
        let mut builder = ProgramBuilder::new();
        let residual = builder.add_input(r#type.clone());
        let cotangent = builder.add_input(r#type.clone());
        let three = builder.add_constant(Array::scalar(3.0).unwrap());
        let scaled = builder.add_instruction(MulOperation::new(), Vec::new(), vec![three, residual], None).unwrap()[0];
        let gradient =
            builder.add_instruction(MulOperation::new(), Vec::new(), vec![scaled, cotangent], None).unwrap()[0];
        builder.build(vec![gradient], vec![Placeholder; 2], vec![Placeholder]).unwrap()
    }

    /// Returns the attached regions of a call of `operation` over `f(x) = sin(x)` on `f64[]` values, in its region
    /// order. The rule regions deliberately differ from the true derivative `cos(x)`, because the JVP rule doubles it
    /// and the reverse mode rules triple it, so tests can prove which rule each transform selects.
    fn sin_regions(operation: &ArrayComposite) -> Vec<FlatProgram<ArrayContext>> {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut regions = vec![sin_program(&scalar_type)];
        if operation.jvp_rule() == CompositeJvpRule::Explicit {
            regions.push(doubled_sin_jvp_program(&scalar_type));
        }
        if operation.has_vjp_rule() {
            regions.push(sin_forward_program(&scalar_type));
            regions.push(tripled_sin_backward_program(&scalar_type));
        }
        regions
    }

    /// Builds a region over inputs of `input_types`, which may be references, that returns the inputs at
    /// `output_positions` unchanged and in that order.
    fn forwarded_inputs_program(
        input_types: Vec<ArrayIrType>,
        output_positions: Vec<usize>,
    ) -> FlatProgram<EagerArrayIrContext> {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        let outputs = output_positions.iter().map(|position| inputs[*position]).collect::<Vec<_>>();
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs,
                vec![Placeholder; input_types.len()],
                vec![Placeholder; output_positions.len()],
            )
            .unwrap()
    }

    // Fixtures of the tests of calls and carriers with retained rules.

    /// Multiplies two array IR tracers, whose values have no operator sugar.
    fn ir_multiply(left: &IrTracer, right: &IrTracer) -> Result<IrTracer, ProgramError> {
        let operation = ArrayIrOperation::from(ArrayOperation::<Array>::Mul(MulOperation::new()));
        Ok(left.context().bind(operation, Vec::new(), &[left.clone(), right.clone()])?.remove(0))
    }

    /// Builds the array IR primal `f(counter, x) = x²` over a leading `ref<f32[]>` counter, which it ignores.
    fn ir_counter_square_program() -> ConvertedProgram {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder.add_input(ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))));
        let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let operation = ArrayIrOperation::from(ArrayOperation::<Array>::Mul(MulOperation::new()));
        let square = builder.add_instruction(operation, Vec::new(), vec![x, x], None).unwrap()[0];
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![square],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap()
    }

    /// Stages a call of the array IR definition `identity`, which supports differentiating batched calls, over an
    /// `f64[]` input and batches it with a threaded batch extent, so that the batched call receives the boundary input
    /// of its batching level ahead of its own input.
    fn batched_ir_identity_program() -> ConvertedProgram {
        let definition = CustomRuleRegistration::new(
            IrDefinition::new("identity")
                .with_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec())))
                .with_batching_support(),
        );
        let mut primal = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = primal.add_input(ArrayType::scalar(DataType::F64).into());
        let primal = primal
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let extent = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5)).unwrap());
        ir_custom_rule_program(&definition, 0, primal)
            .batched_with_threaded_extent(
                DimensionType::from(extent),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts()
            .0
    }

    /// Returns the outputs of one call of `definition` at `x` and the input cotangent for the output seed `seed`.
    fn call_vjp(
        definition: &TestRegistration,
        x: Array,
        seed: Array,
    ) -> Result<(Vec<Array>, Array), DifferentiationError> {
        let r#type = x.r#type().into_owned();
        let (outputs, pullback) = TestContext::new().vjp(
            |x, ()| {
                let operation = CompositeOperation::new(definition.reference());
                x.context().bind(operation, vec![cube_program(&r#type)], std::slice::from_ref(&x))
            },
            x,
            (),
        )?;
        Ok((outputs, pullback.apply_materialized(vec![seed])?))
    }

    #[test]
    fn test_composite_jvp_rule_serialization() {
        for (rule, expected) in [
            (CompositeJvpRule::Absent, serde_json::json!("Absent")),
            (CompositeJvpRule::Explicit, serde_json::json!("Explicit")),
            (CompositeJvpRule::Derived, serde_json::json!("Derived")),
        ] {
            assert_eq!(serde_json::to_value(rule).unwrap(), expected);
        }
    }

    #[test]
    fn test_composite() {
        // A call with attached rules records only which rule regions it has. The rule regions follow the primal
        // computation region in the order `["jvp", "forward", "backward"]`, omitting the ones that the call does not
        // have, and they render under their slot names rather than as fields of the call.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, false);
        assert_eq!(operation.name(), COMPOSITE_OPERATION_NAME);
        assert_eq!(operation.non_differentiated_count(), 0);
        assert_eq!(operation.rules(), None);
        assert_eq!(operation.jvp_rule(), CompositeJvpRule::Absent);
        assert!(!operation.has_vjp_rule());
        assert_eq!(operation.region_slots(), &[RegionSlot::computation("primal")]);
        assert_eq!(operation.to_string(), "composite");
        assert_eq!(
            format!("{operation:?}"),
            "CompositeOperation { non_differentiated_count: 0, jvp_rule: Absent, has_vjp_rule: false }",
        );

        let jvp = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        assert_eq!(jvp.jvp_rule(), CompositeJvpRule::Explicit);
        assert!(!jvp.has_vjp_rule());
        assert_eq!(jvp.region_slots(), &[RegionSlot::computation("primal"), RegionSlot::rule("jvp")]);
        assert_eq!(jvp.to_string(), "composite");
        assert_eq!(
            format!("{jvp:?}"),
            "CompositeOperation { non_differentiated_count: 0, jvp_rule: Explicit, has_vjp_rule: false }",
        );

        let vjp = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        assert_eq!(vjp.jvp_rule(), CompositeJvpRule::Absent);
        assert!(vjp.has_vjp_rule());
        assert_eq!(
            vjp.region_slots(),
            &[RegionSlot::computation("primal"), RegionSlot::rule("forward"), RegionSlot::rule("backward")],
        );
        assert_eq!(vjp.to_string(), "composite");
        assert_eq!(
            format!("{vjp:?}"),
            "CompositeOperation { non_differentiated_count: 0, jvp_rule: Absent, has_vjp_rule: true }",
        );

        let combined = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true);
        assert_eq!(combined.jvp_rule(), CompositeJvpRule::Explicit);
        assert!(combined.has_vjp_rule());
        assert_eq!(
            combined.region_slots(),
            &[
                RegionSlot::computation("primal"),
                RegionSlot::rule("jvp"),
                RegionSlot::rule("forward"),
                RegionSlot::rule("backward"),
            ],
        );
        assert_eq!(combined.region_role(0), Some(RegionRole::Computation));
        assert_eq!(combined.region_role(1), Some(RegionRole::Rule));
        assert_eq!(combined.region_role(2), Some(RegionRole::Rule));
        assert_eq!(combined.region_role(3), Some(RegionRole::Rule));
        assert_eq!(combined.to_string(), "composite");

        // A forward mode rule derived from the primal region adds no region, so the call renders it as a field.
        let derived = ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, false);
        assert_eq!(derived.jvp_rule(), CompositeJvpRule::Derived);
        assert_eq!(derived.region_slots(), &[RegionSlot::computation("primal")]);
        assert_eq!(derived.to_string(), "composite [jvp_from_primal=true]");
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, true).region_slots(),
            &[RegionSlot::computation("primal"), RegionSlot::rule("forward"), RegionSlot::rule("backward")],
        );

        // Calls with attached rules are equal, and hash equally, exactly when they have the same rules.
        assert_eq!(jvp, ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false));
        assert_eq!(hash_of(&jvp), hash_of(&ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false)));
        assert_ne!(jvp, combined);
        assert_ne!(operation, derived);
        // Composite operations hash and compare by their rule definitions' immutable IDs, not their mutable caches.
        #[allow(clippy::mutable_key_type)]
        let map = HashMap::from([(jvp.clone(), "jvp"), (vjp.clone(), "vjp")]);
        assert_eq!(map.get(&ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false)), Some(&"jvp"));
        assert_eq!(map.get(&combined), None);
    }

    #[test]
    fn test_composite_retained_rules() {
        // A call with retained rules reports the rules of its definition, which it renders by name.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let operation = ArrayComposite::new(definition.reference());
        assert_eq!(operation.name(), COMPOSITE_OPERATION_NAME);
        assert_eq!(operation.non_differentiated_count(), 0);
        assert_eq!(operation.rules(), Some(&definition.reference()));
        assert_eq!(operation.jvp_rule(), CompositeJvpRule::Explicit);
        assert!(operation.has_vjp_rule());
        assert_eq!(operation.region_slots(), &[RegionSlot::computation("primal")]);
        assert_eq!(operation.to_string(), "composite [name=\"cube\"]");
        assert_eq!(
            format!("{operation:?}"),
            "CompositeOperation { name: \"cube\", non_differentiated_count: 0, batching: None, discharged: false, \
             kept_outputs: None }",
        );

        // A definition without a forward mode rule, or with one derived from the primal region, reports it, and a
        // definition that defers its forward rule to the backward pass shows that deferral.
        let deferred_definition =
            CustomRuleRegistration::new(cube_definition(&counters, false, true).with_deferred_forward_rule());
        let deferred = ArrayComposite::new(deferred_definition.reference());
        assert_eq!(deferred.jvp_rule(), CompositeJvpRule::Absent);
        assert!(deferred.has_vjp_rule());
        assert_eq!(deferred.to_string(), "composite [name=\"cube\", deferred_forward=true]");
        assert_eq!(
            format!("{deferred:?}"),
            "CompositeOperation { name: \"cube\", non_differentiated_count: 0, batching: None, discharged: false, \
             kept_outputs: None, deferred_forward: true }",
        );
        let derived_definition = CustomRuleRegistration::new(TestDefinition::new("cube").with_jvp_from_primal());
        let derived = ArrayComposite::new(derived_definition.reference());
        assert_eq!(derived.jvp_rule(), CompositeJvpRule::Derived);
        assert!(!derived.has_vjp_rule());

        // Equality and hashing use the identity of the definition allocation, so an equally named definition built
        // from the same closure types is a different rule set, even though it renders identically.
        assert_eq!(operation, ArrayComposite::new(definition.reference()));
        assert_eq!(hash_of(&operation), hash_of(&ArrayComposite::new(definition.reference())));
        let twin_definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let twin = ArrayComposite::new(twin_definition.reference());
        assert_ne!(operation, twin);
        assert_eq!(operation.to_string(), twin.to_string());
        // Composite operations hash and compare by their rule definitions' immutable IDs, not their mutable caches.
        #[allow(clippy::mutable_key_type)]
        let map = HashMap::from([(operation.clone(), "original")]);
        assert_eq!(map.get(&operation.clone()), Some(&"original"));
        assert_eq!(map.get(&twin), None);
    }

    #[test]
    fn test_composite_with_non_differentiated_count() {
        // The number of leading non-differentiated inputs is part of the identity of a call in both representations,
        // and it renders only when it is not zero.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        let parameterized = operation.clone().with_non_differentiated_count(1).unwrap();
        assert_eq!(parameterized.non_differentiated_count(), 1);
        assert_ne!(parameterized, operation);
        assert_eq!(parameterized.to_string(), "composite [non_differentiated_count=1]");
        assert_eq!(
            format!("{parameterized:?}"),
            "CompositeOperation { non_differentiated_count: 1, jvp_rule: Explicit, has_vjp_rule: false }",
        );
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true)
                .with_non_differentiated_count(1)
                .unwrap()
                .to_string(),
            "composite [non_differentiated_count=1]",
        );
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, true)
                .with_non_differentiated_count(1)
                .unwrap()
                .to_string(),
            "composite [non_differentiated_count=1, jvp_from_primal=true]",
        );

        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let operation = ArrayComposite::new(definition.reference());
        let parameterized = operation.clone().with_non_differentiated_count(1).unwrap();
        assert_eq!(parameterized.non_differentiated_count(), 1);
        assert_ne!(parameterized, operation);
        assert_eq!(parameterized.to_string(), "composite [name=\"cube\", non_differentiated_count=1]");
    }

    #[test]
    fn test_composite_with_non_differentiated_count_retained_rules() {
        // The leading inputs of a batched call are the boundary inputs of its batching levels, which a call that is
        // reconfigured after it was batched must still declare as non-differentiated.
        let program = batched_ir_identity_program();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 5)>, %1:f64[batch] .
                let %2:f64[batch] = composite [
                    name=\"identity\",
                    non_differentiated_count=1,
                    batching=[(extent=dimension<batch ∈ [1, 5)>, input_axes=[axis 0], output_axes=[axis 0])],
                ] %0 %1 [
                    primal={
                        lambda %0:dimension<batch ∈ [1, 5)>, %1:f64[batch] .
                        in (%1)
                    },
                ]
                in (%0, %2)
            "}
            .trim_end(),
        );
        let ArrayIrOperation::Composite(operation) = program.instructions()[0].operation().clone() else {
            panic!("batching should stage a custom rule call");
        };
        assert_eq!(
            operation
                .clone()
                .with_non_differentiated_count(2)
                .map(|operation| operation.non_differentiated_count()),
            Ok(2),
        );
        assert_eq!(
            operation.with_non_differentiated_count(0).map(|operation| operation.non_differentiated_count()),
            Err(TypeError::invalid(
                "batched `composite` `identity` must have at least 1 non-differentiated inputs, which are the \
                 boundary inputs that its batching levels prepended to its inputs, but got 0",
            )),
        );
    }

    #[test]
    fn test_composite_operation_encode_key() {
        // Calls with attached rules key on the rule regions they have and on their non-differentiated input count.
        let attached = ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, true)
            .with_non_differentiated_count(1)
            .unwrap();
        let attached_key = attached.encode_key(ArrayType::encode, &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            attached_key,
            CompositeOperationKey::Attached {
                non_differentiated_count: 1,
                jvp_rule: CompositeJvpRule::Derived,
                has_vjp_rule: true,
            },
        );
        assert_eq!(
            serde_json::to_value(&attached_key).unwrap(),
            serde_json::json!({
                "Attached": {
                    "non_differentiated_count": 1,
                    "jvp_rule": "Derived",
                    "has_vjp_rule": true,
                }
            }),
        );

        // Calls with retained rules key on the identity of their named definition (i.e., its key and its scope) and
        // on the pending call state that tracing the rules depends on.
        let traces = Arc::new(AtomicUsize::new(0));
        let key = CompositeKey::new("ryft.cube", 1);
        let named_registration = CustomRuleRegistration::new(named_cube_definition(key.clone(), &traces));
        let named: ArrayComposite = CompositeOperation::new(named_registration.reference());
        let named_key = named.encode_key(ArrayType::encode, &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            named_key,
            CompositeOperationKey::Retained {
                key: key.clone(),
                scope: TracingScope::default(),
                non_differentiated_count: 0,
                batching: None,
                discharged: false,
                kept_outputs: None,
            },
        );
        let serialized_key = serde_json::json!({ "name": "ryft.cube", "version": 1, "attributes": [] });
        let serialized_scope = serde_json::json!({
            "named_axes": [],
            "default_mesh": null,
            "manual_axes": [],
            "capture_placement": "Preserve",
        });
        assert_eq!(
            serde_json::to_value(&named_key).unwrap(),
            serde_json::json!({
                "Retained": {
                    "key": serialized_key,
                    "scope": serialized_scope,
                    "non_differentiated_count": 0,
                    "batching": null,
                    "discharged": false,
                    "kept_outputs": null,
                }
            }),
        );

        // Definitions with equal keys and different scopes are different computations, so their calls key apart.
        let scope = TracingScope::new(vec![("batch".to_string(), NamedAxis::Batched { size: Some(3) })], None);
        let scoped_registration =
            CustomRuleRegistration::new(named_cube_definition(key.clone(), &traces).with_scope(scope.clone()));
        let scoped: ArrayComposite = CompositeOperation::new(scoped_registration.reference());
        assert_eq!(
            scoped.encode_key(ArrayType::encode, &mut SemanticKeyEncoder::new()),
            Ok(CompositeOperationKey::Retained {
                key: key.clone(),
                scope,
                non_differentiated_count: 0,
                batching: None,
                discharged: false,
                kept_outputs: None,
            }),
        );

        // Batched calls also key on their batching levels, whose types reference the identity table of the encoder.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let extent_type = ArrayType::scalar(DataType::I64);
        let batched = ArrayComposite {
            non_differentiated_count: 1,
            rules: CompositeRules::Retained {
                rules: named_registration.reference(),
                batching: Some(CustomRuleBatching {
                    input_types: vec![scalar_type.clone()],
                    output_types: vec![scalar_type.clone()],
                    levels: vec![
                        CustomRuleBatchingLevel {
                            level: BatchingLevel::new(
                                BatchingLevelExtent::Static(3),
                                Some("batch".to_string()),
                                ShardingDimension::Replicated,
                            ),
                            boundary_input_count: 0,
                            input_axes: vec![BatchAxis::new(0)],
                            output_axes: vec![BatchAxis::replicated()],
                        },
                        CustomRuleBatchingLevel {
                            level: BatchingLevel::new(
                                BatchingLevelExtent::Dynamic(extent_type),
                                None,
                                ShardingDimension::Replicated,
                            ),
                            boundary_input_count: 1,
                            input_axes: vec![BatchAxis::replicated()],
                            output_axes: vec![BatchAxis::new(0)],
                        },
                    ],
                }),
                discharged: true,
                kept_outputs: Some(vec![true]),
            },
            marker: PhantomData,
        };
        let batched_key = batched.encode_key(ArrayType::encode, &mut SemanticKeyEncoder::new()).unwrap();
        let serialized_type = |data_type: &str| {
            serde_json::json!({
                "data_type": data_type,
                "shape": [],
                "sharding": null,
                "layout": null,
                "memory": "Device",
            })
        };
        assert_eq!(
            serde_json::to_value(&batched_key).unwrap(),
            serde_json::json!({
                "Retained": {
                    "key": serialized_key,
                    "scope": serialized_scope,
                    "non_differentiated_count": 1,
                    "batching": {
                        "input_types": [serialized_type("F64")],
                        "output_types": [serialized_type("F64")],
                        "levels": [
                            {
                                "extent": { "Static": 3 },
                                "axis_name": "batch",
                                "axis_sharding": "Replicated",
                                "scope": serialized_scope,
                                "boundary_input_count": 0,
                                "input_axes": [0],
                                "output_axes": [null],
                            },
                            {
                                "extent": { "Dynamic": serialized_type("I64") },
                                "axis_name": null,
                                "axis_sharding": "Replicated",
                                "scope": serialized_scope,
                                "boundary_input_count": 1,
                                "input_axes": [null],
                                "output_axes": [0],
                            },
                        ],
                    },
                    "discharged": true,
                    "kept_outputs": [true],
                }
            }),
        );

        // Unnamed retained rules are local to the process, so their calls have no semantic key.
        let unnamed_registration = TestRegistration::new(TestDefinition::new("unnamed"));
        let unnamed: ArrayComposite = CompositeOperation::new(unnamed_registration.reference());
        assert_eq!(
            unnamed.encode_key(ArrayType::encode, &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::invalid(
                "`composite` operations with retained rules have no semantic key encoding, because the identity of \
                 their rules is local to the process",
            ))),
        );
    }

    #[test]
    fn test_composite_into_family() {
        // Composite call in the array operation family converted into the array IR operation family, whose retained
        // rules become the lifted rules of their definition.
        type Conversion = CompositeConversion<
            ArrayIrComposite,
            CompositeOperation<
                ArrayIrValue<Array>,
                ArrayIrOperation<Array>,
                LiftedCustomRules<Array, ArrayOperation<Array>>,
            >,
        >;

        // A call with retained rules follows its program into a containing family with the source that the conversion
        // derives from its rules, and it keeps its other state.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(member_cube_definition(&counters));
        let operation = ArrayComposite::new(definition.reference()).with_non_differentiated_count(1).unwrap();
        let converted: Conversion = operation.clone().into_family(LiftedCustomRules::Member);
        let CompositeConversion::Retained(converted) = converted else {
            panic!("a call with retained rules should keep them");
        };
        assert_eq!(converted.non_differentiated_count(), 1);
        assert_eq!(converted.rules(), Some(&LiftedCustomRules::Member(definition.reference())));
        assert_eq!(converted.jvp_rule(), CompositeJvpRule::Explicit);
        assert!(converted.has_vjp_rule());
        assert_eq!(converted.to_string(), operation.to_string());
        assert_eq!(
            format!("{converted:?}"),
            "CompositeOperation { name: \"cube\", non_differentiated_count: 1, batching: None, discharged: false, \
             kept_outputs: None }",
        );

        // A call with attached rules carries no source, so the conversion never derives one and the call converts with
        // the source type of the family's native calls instead.
        let attached = || {
            ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true)
                .with_non_differentiated_count(1)
                .unwrap()
        };
        let converted: Conversion = attached().into_family(|_| unreachable!("attached rules carry no source"));
        let CompositeConversion::Attached(converted) = converted else {
            panic!("a call with attached rules should keep them");
        };
        assert_eq!(
            converted,
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, true)
                .with_non_differentiated_count(1)
                .unwrap(),
        );
        assert_eq!(converted.to_string(), attached().to_string());
    }

    #[test]
    fn test_composite_into_family_program_conversion() {
        // A definition written against the member family reaches array IR programs by converting a member program. The
        // converted call keeps the member definition, which specializes its rules at the projected member types, so
        // every family that the call reaches shares the member definition's traces.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(member_cube_definition(&counters));
        let member = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let converted: ConvertedProgram = member.clone().into_unprojected().unwrap();
        assert_eq!(
            converted.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"cube\"] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // The rendering does not show that the call is lifted, which only its operation variant records.
        assert!(matches!(converted.instructions()[0].operation(), ArrayIrOperation::LiftedComposite(_)));
        assert_eq!(counters.counts(), (0, 0, 0));

        // Forward mode uses the converted JVP rule, whose program contains only array IR operations.
        let x = ArrayIrValue::Array(Array::scalar(2f64).unwrap());
        let one = ArrayIrValue::Array(Array::scalar(1f64).unwrap());
        let linearization = converted.linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            converted.jvp().unwrap().interpret(vec![x.clone(), one.clone()]),
            Ok(vec![
                ArrayIrValue::Array(Array::scalar(8f64).unwrap()),
                ArrayIrValue::Array(Array::scalar(4f64).unwrap())
            ]),
        );
        assert_eq!(counters.counts(), (1, 0, 0));

        // Reverse mode uses the converted reverse mode rules.
        let reverse = converted
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        let primals = reverse.primal().interpret(vec![x.clone()]).unwrap();
        let mut pullback_inputs = vec![one.clone()];
        pullback_inputs.extend_from_slice(&primals[1..]);
        assert_eq!(pullback.interpret(pullback_inputs), Ok(vec![ArrayIrValue::Array(Array::scalar(8f64).unwrap())]));
        assert_eq!(counters.counts(), (1, 1, 1));

        // Converting the same member program again yields an equal call that reuses the member definition's traces.
        let again: ConvertedProgram = member.clone().into_unprojected().unwrap();
        let (
            ArrayIrOperation::LiftedComposite(again_operation),
            ArrayIrOperation::LiftedComposite(converted_operation),
        ) = (again.instructions()[0].operation(), converted.instructions()[0].operation())
        else {
            unreachable!()
        };
        assert_eq!(again_operation, converted_operation);
        assert_eq!(again.linearize().unwrap().tangent().to_string(), linearization.tangent().to_string());
        assert_eq!(counters.counts(), (1, 1, 1));

        // A member call batched at a static level before the conversion is differentiated at that level.
        let batched: ConvertedProgram = member
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0
            .into_unprojected()
            .unwrap();
        assert_eq!(
            batched.jvp().unwrap().interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1f64, 2f64, 3f64]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![1f64; 3]).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![1f64, 8f64, 27f64]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![1f64, 4f64, 9f64]).unwrap()),
            ]),
        );
        assert_eq!(counters.counts(), (1, 1, 1));

        // Converted calls follow the ownership of their member definition. The handle owns the caches, and the programs
        // keep the definition alive.
        let ownership = ownership_probe(&definition);
        drop(definition);
        assert_eq!(ownership(), (true, false));
        drop((member, converted, again, batched, linearization, reverse, pullback));
        assert_eq!(ownership(), (false, false));
    }

    #[test]
    fn test_composite_type_inference() {
        // A call with both a JVP rule region and reverse mode rule regions validates every rule interface against the
        // primal interface.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = RegionInterface::new(vec![scalar_type.clone()], vec![scalar_type.clone()], EffectClasses::NONE);
        let jvp = RegionInterface::new(
            vec![scalar_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone(), scalar_type.clone()],
            EffectClasses::NONE,
        );
        let forward = RegionInterface::new(
            vec![scalar_type.clone()],
            vec![scalar_type.clone(), scalar_type.clone()],
            EffectClasses::NONE,
        );
        let backward = RegionInterface::new(
            vec![scalar_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone()],
            EffectClasses::NONE,
        );
        let combined = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true);
        let interfaces = vec![primal.clone(), jvp.clone(), forward.clone(), backward];
        assert_eq!(
            combined.infer_region_input_types(std::slice::from_ref(&scalar_type), &interfaces),
            Ok(vec![
                Some(vec![scalar_type.clone()]),
                Some(vec![scalar_type.clone(), scalar_type.clone()]),
                Some(vec![scalar_type.clone()]),
                Some(vec![scalar_type.clone(), scalar_type.clone()]),
            ]),
        );
        assert_eq!(
            combined.infer_output_types(std::slice::from_ref(&scalar_type), &interfaces),
            Ok(vec![scalar_type.clone()])
        );
        assert_eq!(
            combined.infer_output_types(std::slice::from_ref(&scalar_type), &[primal.clone(), jvp, forward]),
            Err(TypeError::invalid("expected 4 regions but got 3")),
        );

        // A forward mode rule derived from the primal region has no region to validate.
        let derived = ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, false);
        assert_eq!(derived.infer_output_types(std::slice::from_ref(&scalar_type), &[primal]), Ok(vec![scalar_type]));
    }

    #[test]
    fn test_composite_type_inference_jvp_rule() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let vector_type = ArrayType::new_static(DataType::F64, [2]);
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        let primal_interface = sin_program(&scalar_type).interface().clone();
        let jvp_interface = doubled_sin_jvp_program(&scalar_type).interface().clone();

        // The primal region receives the call inputs, the JVP region receives `(inputs..., input_tangents...)`, and a
        // rule that satisfies the interface contract makes the call produce the primal outputs.
        assert_eq!(
            operation.infer_region_input_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), jvp_interface.clone()],
            ),
            Ok(vec![Some(vec![scalar_type.clone()]), Some(vec![scalar_type.clone(), scalar_type.clone()])]),
        );
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), jvp_interface.clone()],
            ),
            Ok(vec![scalar_type.clone()]),
        );

        // A leading non-differentiated input reaches both regions at its own position, but the JVP region receives a
        // tangent only for the differentiated input.
        let parameterized = operation.clone().with_non_differentiated_count(1).unwrap();
        let parameterized_input_types = vec![vector_type.clone(), scalar_type.clone()];
        let parameterized_jvp_input_types = vec![vector_type.clone(), scalar_type.clone(), scalar_type.clone()];
        let parameterized_interfaces = [
            RegionInterface::new(parameterized_input_types.clone(), vec![scalar_type.clone()], EffectClasses::NONE),
            RegionInterface::new(
                parameterized_jvp_input_types.clone(),
                vec![scalar_type.clone(), scalar_type.clone()],
                EffectClasses::NONE,
            ),
        ];
        assert_eq!(
            parameterized.infer_region_input_types(&parameterized_input_types, &parameterized_interfaces),
            Ok(vec![Some(parameterized_input_types.clone()), Some(parameterized_jvp_input_types)]),
        );
        assert_eq!(
            parameterized.infer_output_types(&parameterized_input_types, &parameterized_interfaces),
            Ok(vec![scalar_type.clone()]),
        );

        // Inference maps the primal boundary through _differential_ types rather than requiring the tangents to reuse
        // the primal storage type, so an `f8e8m0fnu` primal pairs with an `f32` tangent.
        let primal_type = ArrayType::scalar(DataType::F8E8M0FNU);
        let tangent_type = ArrayType::scalar(DataType::F32);
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&primal_type),
                &[
                    RegionInterface::new(vec![primal_type.clone()], vec![primal_type.clone()], EffectClasses::NONE),
                    RegionInterface::new(
                        vec![primal_type.clone(), tangent_type.clone()],
                        vec![primal_type.clone(), tangent_type],
                        EffectClasses::NONE,
                    ),
                ],
            ),
            Ok(vec![primal_type]),
        );

        // The JVP interface must be `(inputs..., input_tangents...) → (outputs..., output_tangents...)`, so a rule
        // signature shaped like the primal is rejected.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), primal_interface.clone()],
            ),
            Err(TypeError::invalid(
                "`composite` JVP rule input type signature mismatch: expected [f64[], f64[]] but got [f64[]]",
            )),
        );
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[
                    primal_interface.clone(),
                    RegionInterface::new(
                        vec![scalar_type.clone(), scalar_type.clone()],
                        vec![scalar_type.clone()],
                        EffectClasses::NONE,
                    ),
                ],
            ),
            Err(TypeError::invalid(
                "`composite` JVP rule output type signature mismatch: expected [f64[], f64[]] but got [f64[]]",
            )),
        );

        // The call inputs must match the primal region inputs.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&vector_type),
                &[primal_interface.clone(), jvp_interface.clone()],
            ),
            Err(TypeError::invalid("`composite` input type signature mismatch: expected [f64[]] but got [f64[2]]")),
        );

        // The call carries exactly two regions.
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar_type), std::slice::from_ref(&primal_interface)),
            Err(TypeError::invalid("expected 2 regions but got 1")),
        );

        // Region input inference and output inference each reject more non-differentiated inputs than the call has
        // inputs, because output inference is also a standalone validation entry point.
        let invalid = operation.with_non_differentiated_count(2).unwrap();
        assert_eq!(
            invalid.infer_region_input_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), jvp_interface.clone()],
            ),
            Err(TypeError::invalid("`composite` non-differentiated input count 2 exceeds input count 1")),
        );
        assert_eq!(
            invalid.infer_output_types(std::slice::from_ref(&scalar_type), &[primal_interface, jvp_interface]),
            Err(TypeError::invalid("`composite` non-differentiated input count 2 exceeds input count 1")),
        );
    }

    #[test]
    fn test_composite_type_inference_jvp_rule_references() {
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let input_types = vec![reference_type.clone(), scalar_type.clone()];
        let primal_interface =
            RegionInterface::new(input_types.clone(), vec![scalar_type.clone()], EffectClasses::NONE);

        // A reference input in the leading non-differentiated segment is plumbing that both regions receive at its own
        // position, so the rule interface carries a tangent only for the differentiated input.
        let jvp_interface = RegionInterface::new(
            vec![reference_type.clone(), scalar_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone(), scalar_type.clone()],
            EffectClasses::NONE,
        );
        assert_eq!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                .with_non_differentiated_count(1)
                .unwrap()
                .infer_output_types(&input_types, &[primal_interface.clone(), jvp_interface]),
            Ok(vec![scalar_type.clone()]),
        );

        // The same input in the differentiated segment would need a tangent reference that the rule cannot define, so
        // it is rejected even when the rule interface declares one.
        let active_jvp_interface = RegionInterface::new(
            vec![reference_type.clone(), scalar_type.clone(), reference_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone(), scalar_type.clone()],
            EffectClasses::NONE,
        );
        assert_eq!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                .infer_output_types(&input_types, &[primal_interface, active_jvp_interface]),
            Err(TypeError::invalid(
                "`composite` accepts reference inputs only in its leading non-differentiated segment; move \
                 input 0 of type `ref<f32[]>` before the differentiated inputs",
            )),
        );

        // No output may be a reference, not even a forwarded plumbing input, because the rule would then have to
        // produce its tangent reference.
        let forwarding_primal_interface =
            RegionInterface::new(input_types.clone(), vec![reference_type.clone()], EffectClasses::NONE);
        let forwarding_jvp_interface = RegionInterface::new(
            vec![reference_type.clone(), scalar_type.clone(), scalar_type],
            vec![reference_type.clone(), reference_type],
            EffectClasses::NONE,
        );
        assert_eq!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                .with_non_differentiated_count(1)
                .unwrap()
                .infer_output_types(&input_types, &[forwarding_primal_interface, forwarding_jvp_interface]),
            Err(TypeError::invalid("`composite` cannot return a reference, but output 0 has type `ref<f32[]>`")),
        );
    }

    #[test]
    fn test_composite_type_inference_vjp_rule() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let vector_type = ArrayType::new_static(DataType::F64, [2]);
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        let primal_interface = sin_program(&scalar_type).interface().clone();
        let forward_interface = sin_forward_program(&scalar_type).interface().clone();
        let backward_interface = tripled_sin_backward_program(&scalar_type).interface().clone();

        // The primal and forward regions receive the call inputs, the backward region receives the trailing forward
        // residuals followed by one cotangent per primal output, and rules that satisfy the interface contract make the
        // call produce the primal outputs.
        assert_eq!(
            operation.infer_region_input_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), forward_interface.clone(), backward_interface.clone()],
            ),
            Ok(vec![
                Some(vec![scalar_type.clone()]),
                Some(vec![scalar_type.clone()]),
                Some(vec![scalar_type.clone(), scalar_type.clone()]),
            ]),
        );
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), forward_interface.clone(), backward_interface.clone()],
            ),
            Ok(vec![scalar_type.clone()]),
        );

        // A leading non-differentiated input reaches the primal and forward regions at its own position, and the
        // backward region receives it ahead of the residuals but produces no cotangent for it.
        let parameterized = operation.clone().with_non_differentiated_count(1).unwrap();
        let parameterized_input_types = vec![vector_type.clone(), scalar_type.clone()];
        let parameterized_backward_input_types = vec![vector_type.clone(), scalar_type.clone(), scalar_type.clone()];
        let parameterized_interfaces = [
            RegionInterface::new(parameterized_input_types.clone(), vec![scalar_type.clone()], EffectClasses::NONE),
            RegionInterface::new(
                parameterized_input_types.clone(),
                vec![scalar_type.clone(), scalar_type.clone()],
                EffectClasses::NONE,
            ),
            RegionInterface::new(
                parameterized_backward_input_types.clone(),
                vec![scalar_type.clone()],
                EffectClasses::NONE,
            ),
        ];
        assert_eq!(
            parameterized.infer_region_input_types(&parameterized_input_types, &parameterized_interfaces),
            Ok(vec![
                Some(parameterized_input_types.clone()),
                Some(parameterized_input_types.clone()),
                Some(parameterized_backward_input_types),
            ]),
        );
        assert_eq!(
            parameterized.infer_output_types(&parameterized_input_types, &parameterized_interfaces),
            Ok(vec![scalar_type.clone()]),
        );

        // Inference maps the primal boundary through _differential_ types, so the cotangent boundary of an
        // `f8e8m0fnu` primal is `f32` while the residual keeps its own storage type.
        let primal_type = ArrayType::scalar(DataType::F8E8M0FNU);
        let cotangent_type = ArrayType::scalar(DataType::F32);
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&primal_type),
                &[
                    RegionInterface::new(vec![primal_type.clone()], vec![primal_type.clone()], EffectClasses::NONE),
                    RegionInterface::new(
                        vec![primal_type.clone()],
                        vec![primal_type.clone(), scalar_type.clone()],
                        EffectClasses::NONE,
                    ),
                    RegionInterface::new(
                        vec![scalar_type.clone(), cotangent_type.clone()],
                        vec![cotangent_type],
                        EffectClasses::NONE,
                    ),
                ],
            ),
            Ok(vec![primal_type]),
        );

        // The forward interface must be `inputs... → (outputs..., residuals...)`.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[
                    primal_interface.clone(),
                    RegionInterface::new(vec![vector_type.clone()], vec![scalar_type.clone()], EffectClasses::NONE),
                    backward_interface.clone(),
                ],
            ),
            Err(TypeError::invalid(
                "`composite` forward rule input type signature mismatch: expected [f64[]] but got [f64[2]]",
            )),
        );
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[
                    primal_interface.clone(),
                    RegionInterface::new(vec![scalar_type.clone()], Vec::new(), EffectClasses::NONE),
                    backward_interface.clone(),
                ],
            ),
            Err(TypeError::invalid(
                "`composite` forward rule must produce at least the 1 primal output(s) but produced 0 value(s)",
            )),
        );

        // A forward rule with enough outputs must still match the types of the leading primal outputs.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[
                    primal_interface.clone(),
                    RegionInterface::new(
                        vec![scalar_type.clone()],
                        vec![vector_type.clone(), scalar_type.clone()],
                        EffectClasses::NONE,
                    ),
                    backward_interface.clone(),
                ],
            ),
            Err(TypeError::invalid(
                "`composite` forward rule output type signature mismatch: expected [f64[]] but got [f64[2]]",
            )),
        );

        // The backward interface must be `(residuals..., output_cotangents...) → input_cotangents...`, so a rule
        // signature shaped like the primal is rejected.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), forward_interface.clone(), primal_interface.clone()],
            ),
            Err(TypeError::invalid(
                "`composite` backward rule input type signature mismatch: expected [f64[], f64[]] but got [f64[]]",
            )),
        );
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[
                    primal_interface.clone(),
                    forward_interface.clone(),
                    RegionInterface::new(
                        vec![scalar_type.clone(), scalar_type.clone()],
                        Vec::new(),
                        EffectClasses::NONE,
                    ),
                ],
            ),
            Err(TypeError::invalid(
                "`composite` backward rule output type signature mismatch: expected [f64[]] but got []",
            )),
        );

        // The call inputs must match the primal region inputs.
        assert_eq!(
            operation.infer_output_types(
                std::slice::from_ref(&vector_type),
                &[primal_interface.clone(), forward_interface.clone(), backward_interface.clone()],
            ),
            Err(TypeError::invalid("`composite` input type signature mismatch: expected [f64[]] but got [f64[2]]")),
        );

        // The call carries exactly three regions.
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar_type), std::slice::from_ref(&primal_interface)),
            Err(TypeError::invalid("expected 3 regions but got 1")),
        );

        // Region input inference and output inference each reject more non-differentiated inputs than the call has
        // inputs, because output inference is also a standalone validation entry point.
        let invalid = operation.with_non_differentiated_count(2).unwrap();
        assert_eq!(
            invalid.infer_region_input_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface.clone(), forward_interface.clone(), backward_interface.clone()],
            ),
            Err(TypeError::invalid("`composite` non-differentiated input count 2 exceeds input count 1")),
        );
        assert_eq!(
            invalid.infer_output_types(
                std::slice::from_ref(&scalar_type),
                &[primal_interface, forward_interface, backward_interface],
            ),
            Err(TypeError::invalid("`composite` non-differentiated input count 2 exceeds input count 1")),
        );
    }

    #[test]
    fn test_composite_type_inference_vjp_rule_references() {
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let input_types = vec![reference_type.clone(), scalar_type.clone()];
        let primal_interface =
            RegionInterface::new(input_types.clone(), vec![scalar_type.clone()], EffectClasses::NONE);
        let forward_interface = RegionInterface::new(
            input_types.clone(),
            vec![scalar_type.clone(), reference_type.clone()],
            EffectClasses::NONE,
        );
        let backward_interface = RegionInterface::new(
            vec![reference_type.clone(), reference_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone()],
            EffectClasses::NONE,
        );
        let interfaces = [primal_interface.clone(), forward_interface.clone(), backward_interface.clone()];

        // The forward rule of the stash-gradients pattern hands a leading plumbing reference to the backward rule as a
        // residual of the same reference type, which is accepted.
        let operation = ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true)
            .with_non_differentiated_count(1)
            .unwrap();
        assert_eq!(operation.infer_output_types(&input_types, &interfaces), Ok(vec![scalar_type.clone()]));
        assert_eq!(
            operation.infer_region_input_types(&input_types, &interfaces),
            Ok(vec![
                Some(input_types.clone()),
                Some(input_types.clone()),
                Some(vec![reference_type.clone(), reference_type.clone(), scalar_type.clone()]),
            ]),
        );

        // A reference-typed residual that matches no plumbing input cannot be a forwarded plumbing reference.
        let other_reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F64)));
        let allocating_forward_interface = RegionInterface::new(
            input_types.clone(),
            vec![scalar_type.clone(), other_reference_type.clone()],
            EffectClasses::NONE,
        );
        let allocating_backward_interface = RegionInterface::new(
            vec![reference_type.clone(), other_reference_type, scalar_type.clone()],
            vec![scalar_type.clone()],
            EffectClasses::NONE,
        );
        assert_eq!(
            operation.infer_output_types(
                &input_types,
                &[primal_interface.clone(), allocating_forward_interface, allocating_backward_interface],
            ),
            Err(TypeError::invalid(
                "`composite` forward rule returns residual 0 of reference type `ref<f64[]>`, which matches \
                 none of its leading non-differentiated inputs",
            )),
        );

        // Each leading non-differentiated reference input may supply at most one residual. A second residual of
        // the same reference type exceeds that input's allowance, even though its type matches.
        let duplicating_forward_interface = RegionInterface::new(
            input_types.clone(),
            vec![scalar_type.clone(), reference_type.clone(), reference_type.clone()],
            EffectClasses::NONE,
        );
        let duplicating_backward_interface = RegionInterface::new(
            vec![reference_type.clone(), reference_type.clone(), reference_type.clone(), scalar_type.clone()],
            vec![scalar_type.clone()],
            EffectClasses::NONE,
        );
        assert_eq!(
            operation.infer_output_types(
                &input_types,
                &[primal_interface.clone(), duplicating_forward_interface, duplicating_backward_interface],
            ),
            Err(TypeError::invalid(
                "`composite` forward rule returns residual 1 of reference type `ref<f32[]>`, but every leading \
                 non-differentiated input of that type is already forwarded by an earlier residual",
            )),
        );

        // A reference input in the differentiated segment would need tangent and cotangent references that the rules
        // cannot define, so it is rejected even when the rule interfaces declare them.
        let active_backward_interface = RegionInterface::new(
            vec![reference_type.clone(), scalar_type.clone()],
            vec![reference_type.clone(), scalar_type.clone()],
            EffectClasses::NONE,
        );
        assert_eq!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true)
                .infer_output_types(&input_types, &[primal_interface, forward_interface, active_backward_interface]),
            Err(TypeError::invalid(
                "`composite` accepts reference inputs only in its leading non-differentiated segment; move \
                 input 0 of type `ref<f32[]>` before the differentiated inputs",
            )),
        );

        // No output may be a reference, not even a forwarded plumbing input, because the backward rule would then have
        // to consume its cotangent reference.
        let forwarding_primal_interface =
            RegionInterface::new(input_types.clone(), vec![reference_type.clone()], EffectClasses::NONE);
        let forwarding_forward_interface =
            RegionInterface::new(input_types.clone(), vec![reference_type.clone()], EffectClasses::NONE);
        let forwarding_backward_interface =
            RegionInterface::new(vec![reference_type.clone(), reference_type], vec![scalar_type], EffectClasses::NONE);
        assert_eq!(
            operation.infer_output_types(
                &input_types,
                &[forwarding_primal_interface, forwarding_forward_interface, forwarding_backward_interface],
            ),
            Err(TypeError::invalid("`composite` cannot return a reference, but output 0 has type `ref<f32[]>`")),
        );
    }

    #[test]
    fn test_composite_type_inference_retained_rules() {
        // A call returns the outputs of its primal region, whose inputs are the call's inputs.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let region = RegionInterface::new(vec![scalar_type.clone()], vec![scalar_type.clone()], EffectClasses::NONE);
        let operation = ArrayComposite::new(definition.reference());
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar_type), std::slice::from_ref(&region)),
            Ok(vec![scalar_type.clone()]),
        );
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar_type), &[]),
            Err(TypeError::invalid("expected 1 region but got 0")),
        );
        assert_eq!(
            operation.infer_output_types(&[ArrayType::scalar(DataType::F32)], std::slice::from_ref(&region)),
            Err(TypeError::invalid("`composite` input type signature mismatch: expected [f64[]] but got [f32[]]")),
        );
        assert_eq!(
            operation
                .with_non_differentiated_count(2)
                .unwrap()
                .infer_output_types(&[scalar_type], std::slice::from_ref(&region)),
            Err(TypeError::invalid("`composite` non-differentiated input count 2 exceeds input count 1")),
        );

        // A batched call cannot be staged without the boundary input of its batching level, which precedes the inputs
        // of the unbatched call.
        let batched = batched_ir_identity_program();
        let ArrayIrOperation::Composite(batched_operation) = batched.instructions()[0].operation().clone() else {
            panic!("batching should stage a custom rule call");
        };
        let batched_type: ArrayIrType = batched.input_types()[1].clone();
        let batched_region =
            RegionInterface::new(vec![batched_type.clone()], vec![batched_type.clone()], EffectClasses::NONE);
        assert_eq!(
            batched_operation.infer_output_types(&[batched_type], std::slice::from_ref(&batched_region)),
            Err(TypeError::invalid(
                "batched `composite` `identity` has 1 inputs but its batching levels record 1 boundary \
                 inputs and 1 unbatched inputs",
            )),
        );
    }

    #[test]
    fn test_composite_type_inference_retained_rules_references() {
        // The reference contract is validated when a call is staged, so references are accepted only in the leading
        // non-differentiated segment.
        let definition = CustomRuleRegistration::new(IrDefinition::new("counter"));
        let program = ir_counter_square_program();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let primal = builder.import_program(program.clone());
        let inputs = program
            .input_types()
            .into_owned()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        assert!(matches!(
            builder.add_instruction(
                ArrayIrOperation::Composite(CompositeOperation::new(definition.reference())),
                vec![primal],
                inputs,
                None,
            ),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "`composite` accepts reference inputs only in its leading non-differentiated segment; \
                               move input 0 of type `ref<f32[]>` before the differentiated inputs",
        ));
        let staged = ir_custom_rule_program(&definition, 1, program);
        assert_eq!(
            staged.to_string(),
            indoc! {"
                lambda %0:ref<f32[]>, %1:f32[] .
                let %2:f32[] = composite [name=\"counter\", non_differentiated_count=1] %0 %1 [
                    primal={
                        lambda %0:ref<f32[]>, %1:f32[] .
                        let %2:f32[] = mul %1 %1
                        in (%2)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_region_data_flow() {
        // The primal computation region receives every input at its own position and its outputs are the call's
        // outputs one for one, while the dormant rule regions, which reference analysis does not enter, declare no
        // input provenance. Residual policies nevertheless see the call itself as the producer of its outputs.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true);
        assert!(matches!(operation.region_data_flow(), RegionDataFlow::Atomic));
        assert_eq!(operation.input_region_provenance(0, 0), InputRegionProvenance::Input { index: 0 });
        assert_eq!(operation.input_region_provenance(0, 1), InputRegionProvenance::Input { index: 1 });
        assert_eq!(operation.input_region_provenance(1, 1), InputRegionProvenance::None);
        assert_eq!(operation.input_region_provenance(2, 1), InputRegionProvenance::None);
        assert_eq!(operation.input_region_provenance(3, 0), InputRegionProvenance::None);
        assert_eq!(operation.input_region_provenance(3, 1), InputRegionProvenance::None);
        assert_eq!(
            operation.output_region_provenance(0),
            vec![OutputRegionProvenance { region_index: 0, output_index: 0 }],
        );
        assert_eq!(
            operation.output_region_provenance(1),
            vec![OutputRegionProvenance { region_index: 0, output_index: 1 }],
        );
    }

    #[test]
    fn test_composite_prune_boundary() {
        // A call whose outputs are all used, or all unused (i.e., one that is kept for its effects), stays whole. A
        // call without rule regions drops its unused outputs while keeping every input and its other state. Attached
        // rule regions mirror the complete output boundary of the primal region, so a call with a JVP rule region or
        // with reverse mode rule regions stays whole.
        let input_types = [ArrayType::new_static(DataType::F64, [2]), ArrayType::scalar(DataType::F64)];
        let mut regions = UnqueriedRegionLiveness;
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, false);
        assert_eq!(operation.prune_boundary(&input_types, &[true, true], &mut regions), Ok(None));
        assert_eq!(operation.prune_boundary(&input_types, &[false, false], &mut regions), Ok(None));
        assert_eq!(
            operation.prune_boundary(&input_types, &[true, false], &mut regions),
            Ok(Some(OperationBoundaryPruning {
                operation: operation.clone(),
                kept_inputs: vec![true, true],
                kept_outputs: vec![true, false],
            })),
        );
        let derived = ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, false)
            .with_non_differentiated_count(1)
            .unwrap();
        assert_eq!(
            derived.prune_boundary(&input_types, &[true, false], &mut regions),
            Ok(Some(OperationBoundaryPruning {
                operation: derived.clone(),
                kept_inputs: vec![true, true],
                kept_outputs: vec![true, false],
            })),
        );
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false).prune_boundary(
                &input_types,
                &[true, false],
                &mut regions,
            ),
            Ok(None),
        );
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true).prune_boundary(
                &input_types,
                &[true, false],
                &mut regions,
            ),
            Ok(None),
        );
        assert_eq!(
            ArrayComposite::from_rule_regions(CompositeJvpRule::Derived, true).prune_boundary(
                &input_types,
                &[true, false],
                &mut regions,
            ),
            Ok(None),
        );

        // Pruning a program removes the unused outputs from the primal region of a call without rule regions, whose
        // forward mode rule, if any, is derived from the pruned primal region, and leaves a call with a JVP rule
        // region unchanged.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let attached_program = |jvp_rule: CompositeJvpRule| -> FlatProgram<ArrayContext> {
            let mut primal = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let x = primal.add_input(scalar_type.clone());
            let sine = primal.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
            let primal = primal.build::<Vec<Array>, Vec<Array>>(vec![sine, x], vec![Placeholder], vec![Placeholder; 2]);
            let mut regions = vec![primal.unwrap()];
            if jvp_rule == CompositeJvpRule::Explicit {
                let mut jvp = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
                let x = jvp.add_input(scalar_type.clone());
                let tangent = jvp.add_input(scalar_type.clone());
                let sine = jvp.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
                let cosine = jvp.add_instruction(CosOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
                let sine_tangent =
                    jvp.add_instruction(MulOperation::new(), Vec::new(), vec![cosine, tangent], None).unwrap()[0];
                let jvp = jvp.build::<Vec<Array>, Vec<Array>>(
                    vec![sine, x, sine_tangent, tangent],
                    vec![Placeholder; 2],
                    vec![Placeholder; 4],
                );
                regions.push(jvp.unwrap());
            }
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let regions = regions.into_iter().map(|region| builder.import_program(region)).collect::<Vec<_>>();
            let x = builder.add_input(scalar_type.clone());
            let operation = ArrayComposite::from_rule_regions(jvp_rule, false);
            let output = builder.add_instruction(operation, regions, vec![x], None).unwrap()[0];
            builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let program = attached_program(CompositeJvpRule::Explicit);
        assert_eq!(program.clone().into_pruned().unwrap().to_string(), program.to_string());
        assert_eq!(
            attached_program(CompositeJvpRule::Derived).into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [jvp_from_primal=true] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_prune_boundary_retained_rules() {
        // A call of `x ↦ (sin(x), cos(x))` with explicit forward and reverse mode rules whose second output is
        // unused drops that output from its primal region while keeping every input, and it records which outputs of
        // its rules it keeps, so its rules keep their complete output structure and its derivatives match those of the
        // unpruned call, whether it is batched before or after it is pruned.
        type Tracer = DomainTracer<ArrayContext>;
        let function = composite(|x: Tracer| Ok((x.sin()?, x.cos()?)))
            .with_jvp(|x: Tracer, tangent: Tracer| {
                let tangents = (x.cos()? * tangent.clone(), -(x.sin()? * tangent));
                Ok(((x.sin()?, x.cos()?), tangents))
            })
            .with_vjp(
                |x: Tracer| Ok(((x.sin()?, x.cos()?), x)),
                |x: Tracer, (sine_seed, cosine_seed): (Tracer, Tracer)| {
                    Ok(x.cos()? * sine_seed - x.sin()? * cosine_seed)
                },
            )
            .with_name("sine_cosine");
        let (_, program) = ArrayContext::trace(|x| Ok(function.call(x)?.0), ArrayType::scalar(DataType::F64)).unwrap();
        let program = program.into_flat_program();
        let pruned = program.clone().into_pruned().unwrap();
        assert_eq!(
            pruned.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"sine_cosine\", kept_outputs=[true, false]] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // Forward mode projects the kept outputs of the JVP rule, and reverse mode keeps every output of the forward
        // rule, seeding the pruned one with a structural zero.
        let reverse = |program: &FlatProgram<ArrayContext>, x: Array, seed: Array| {
            let linearization = program
                .entry_region_ref()
                .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
                .unwrap();
            let pullback = linearization.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
            let mut pullback_inputs = vec![seed];
            pullback_inputs.extend(linearization.primal().interpret(vec![x]).unwrap().into_iter().skip(1));
            pullback.interpret(pullback_inputs).unwrap()
        };
        let (x, one) = (Array::scalar(0.7).unwrap(), Array::scalar(1.0).unwrap());
        assert_eq!(
            pruned.jvp().unwrap().interpret(vec![x.clone(), one.clone()]),
            Ok(vec![Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(0.7f64.cos()).unwrap()]),
        );
        assert_eq!(
            pruned.jvp().unwrap().interpret(vec![x.clone(), one.clone()]),
            program.jvp().unwrap().interpret(vec![x.clone(), one.clone()]),
        );
        assert_eq!(reverse(&pruned, x.clone(), one.clone()), vec![Array::scalar(0.7f64.cos()).unwrap()]);
        assert_eq!(reverse(&pruned, x.clone(), one.clone()), reverse(&program, x, one));

        // The batching record of a call pruned after it was batched keeps the used outputs, and a call batched after
        // it was pruned projects its rules' outputs at every level.
        let batch_program = |program: &FlatProgram<ArrayContext>| {
            program
                .batched(
                    3,
                    ShardingDimension::Replicated,
                    &[BatchAxis::new(0)],
                    ProgramBatchingOutputAxesPolicy::Natural,
                )
                .unwrap()
                .into_parts()
                .0
        };
        let x = Array::vector(vec![0.5, 1.0, 1.5]).unwrap();
        let ones = Array::vector(vec![1.0; 3]).unwrap();
        let expected_jvp = batch_program(&program).jvp().unwrap().interpret(vec![x.clone(), ones.clone()]).unwrap();
        let expected_reverse = reverse(&batch_program(&program), x.clone(), ones.clone());
        assert_eq!(expected_reverse, vec![Array::vector(vec![0.5f64.cos(), 1.0f64.cos(), 1.5f64.cos()]).unwrap()]);
        for batched in [batch_program(&pruned), batch_program(&program).into_pruned().unwrap()] {
            assert_eq!(
                batched.to_string(),
                indoc! {"
                    lambda %0:f64[3] .
                    let %1:f64[3] = composite [
                        name=\"sine_cosine\",
                        batching=[(extent=3, input_axes=[axis 0], output_axes=[axis 0])],
                        kept_outputs=[true, false],
                    ] %0 [
                        primal={
                            lambda %0:f64[3] .
                            let %1:f64[3] = sin %0
                            in (%1)
                        },
                    ]
                    in (%1)
                "}
                .trim_end(),
            );
            assert_eq!(batched.jvp().unwrap().interpret(vec![x.clone(), ones.clone()]), Ok(expected_jvp.clone()));
            assert_eq!(reverse(&batched, x.clone(), ones.clone()), expected_reverse);
        }
    }

    #[test]
    fn test_composite_prune_boundary_retained_rules_repeated() {
        // The kept outputs of a call index the complete output structure of its rules, so pruning a call that an
        // earlier pruning already narrowed composes the two prunings.
        type Tracer = DomainTracer<ArrayContext>;
        let function =
            composite(|x: Tracer| Ok((x.sin()?, x.cos()?, x.sin()? * x.cos()?))).with_name("sine_cosine_product");
        let (_, program) = ArrayContext::trace(|x| function.call(x), ArrayType::scalar(DataType::F64)).unwrap();
        let program = program.into_flat_program();
        let ArrayOperation::Composite(operation) = program.instructions()[0].operation().clone() else {
            panic!("tracing should stage a custom rule call");
        };
        let input_types = [ArrayType::scalar(DataType::F64)];
        let mut regions = UnqueriedRegionLiveness;
        let pruning = operation.prune_boundary(&input_types, &[true, false, true], &mut regions).unwrap().unwrap();
        assert_eq!(
            pruning.operation.to_string(),
            "composite [name=\"sine_cosine_product\", kept_outputs=[true, false, true]]",
        );
        assert_eq!(pruning.kept_inputs, vec![true]);
        assert_eq!(pruning.kept_outputs, vec![true, false, true]);
        let pruning = pruning.operation.prune_boundary(&input_types, &[false, true], &mut regions).unwrap().unwrap();
        assert_eq!(
            pruning.operation.to_string(),
            "composite [name=\"sine_cosine_product\", kept_outputs=[false, false, true]]",
        );
        assert_eq!(pruning.kept_inputs, vec![true]);
        assert_eq!(pruning.kept_outputs, vec![false, true]);
    }

    #[test]
    fn test_composite_prune_boundary_retained_rules_batching_rule() {
        // The derived calls that differentiation stages for a forward mode rule derived from the primal region apply a
        // custom batching rule to every output, so a call with both stays whole.
        type Tracer = DomainTracer<ArrayContext>;
        let function = composite(|x: Tracer| Ok((x.sin()?, x.cos()?))).with_batching(
            |x: Tracer, axis: BatchAxis, _: BatchingLevelExtent<Tracer>| Ok(((x.sin()?, x.cos()?), (axis, axis))),
        );
        let (_, program) = ArrayContext::trace(|x| Ok(function.call(x)?.0), ArrayType::scalar(DataType::F64)).unwrap();
        let program = program.into_flat_program();
        assert_eq!(program.clone().into_pruned().unwrap().to_string(), program.to_string());
    }

    #[test]
    fn test_composite_rename_type_identities() {
        // Renaming a batched call renames its recorded unbatched types, so specializations use the renamed boundary.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        let original = DimensionVariable::new("original", DimensionBounds::new(2, Some(6)).unwrap());
        let relocated = DimensionVariable::new("relocated", DimensionBounds::new(2, Some(6)).unwrap());
        let original_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(original.clone())]));
        let batched = custom_rule_program(&definition, original_type)
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(original, relocated).unwrap();
        let renamed = batched.rename_type_identities(&renaming).unwrap();
        assert_eq!(
            renamed.jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[3, relocated], %1:f64[3, relocated] .
                let %2:f64[3, relocated] = mul %0 %0
                    %3:f64[3, relocated] = mul %2 %0
                    %4:f64[3, relocated] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (1, 0, 0));
    }

    #[test]
    fn test_composite_key() {
        // Returns the key of the composite call that is the only instruction of each program below.
        let key = |program: &ConvertedProgram| match program.instructions()[0].operation() {
            ArrayIrOperation::Composite(operation) => operation.key().cloned(),
            operation => panic!("expected a composite call but found `{operation}`"),
        };

        // The primal `f(x) = 2x` keeps local reference state.
        let primal = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let state = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![state, x], None)
                .unwrap();
            let output =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };

        // A call of a definition with a named composite has the key of that named composite.
        let composite_key = CompositeKey::new("ryft.tests.composite_key", 1);
        let named = CustomRuleRegistration::new(
            IrDefinition::new("doubled").with_reference_discharge().with_named_composite(NamedComposite::new(
                composite_key.clone(),
                |input_types: &[ArrayIrType]| Ok(input_types.to_vec()),
                |inputs: &[IrTracer]| {
                    let state = inputs[0].reference_new()?;
                    state.add_update(&inputs[0])?;
                    Ok(vec![state.read()?])
                },
            )),
        );
        let program = ir_custom_rule_program(&named, 0, primal.clone());
        assert_eq!(key(&program), Some(composite_key.clone()));

        // Reference discharge removes only the local reference state of the call and keeps its boundary and semantics,
        // so the discharged call keeps its key and a backend may still replace it by that key.
        let discharged = program.discharge_references(0).unwrap().into_program_without_external_references().unwrap();
        assert_eq!(
            discharged.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite [key=\"ryft.tests.composite_key.v1\", discharged=true] %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(key(&discharged), Some(composite_key));

        // A call of a definition without a named composite has no key.
        let unnamed = CustomRuleRegistration::new(IrDefinition::new("doubled").with_reference_discharge());
        assert_eq!(key(&ir_custom_rule_program(&unnamed, 0, primal)), None);
    }

    #[test]
    fn test_composite_reference_access() {
        let operation = CompositeOperation::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::from_rule_regions(
            CompositeJvpRule::Absent,
            false,
        );
        assert_eq!(operation.base_input_count(), 0);
        assert_eq!(operation.reference_access_descriptor(0), None);
        assert!(matches!(
            operation.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`composite` cannot replace the reference transforms at input 0",
        ));
    }

    #[test]
    fn test_composite_reference_discharge_jvp_rule() {
        // Discharging local rule state, through either a read of the accumulator or a consuming freeze, removes it
        // inside the rule region while the declared JVP rule remains attached and active. Its tangent is deliberately
        // doubled, so differentiating the primal instead cannot pass.
        for consume in [false, true] {
            let mut regions = stateful_square_regions(consume);
            let mut rule = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let inputs =
                regions[1].input_types().iter().map(|r#type| rule.add_input(r#type.clone())).collect::<Vec<_>>();
            let outputs = rule.splice_program(&regions[1], &inputs).unwrap();
            let doubled =
                rule.add_instruction(AddOperation::new(), Vec::new(), vec![outputs[1], outputs[1]], None).unwrap()[0];
            regions[1] = rule.build(vec![outputs[0], doubled], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
            let program = composite_call_program(
                ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false),
                regions,
                vec![ArrayType::scalar(DataType::F32).into()],
            );

            let discharged =
                program.discharge_references(0).unwrap().into_program_without_external_references().unwrap();
            assert_eq!(
                discharged.to_string(),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = composite %0 [
                        primal={
                            lambda %0:f32[] .
                            let %1:f32[] = mul %0 %0
                            in (%1)
                        },
                        jvp={
                            lambda %0:f32[], %1:f32[] .
                            let %2:f32[] = const 0.0
                                %3:f32[] = add %0 %0
                                %4:f32[] = mul %3 %1
                                %5:f32[] = add %2 %4
                                %6:f32[] = mul %0 %0
                                %7:f32[] = add %5 %5
                            in (%6, %7)
                        },
                    ]
                    in (%1)
                "}
                .trim_end(),
            );
            assert_eq!(
                discharged.interpret(vec![ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(9.0f32).unwrap())]),
            );
            assert_eq!(
                discharged.jvp().unwrap().interpret(vec![
                    ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                ]),
                Ok(vec![
                    ArrayIrValue::Array(Array::scalar(9.0f32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(12.0f32).unwrap()),
                ]),
            );
        }
    }

    #[test]
    fn test_composite_reference_discharge_vjp_rule() {
        // The primal is the identity, but the backward rule deliberately returns three times its cotangent. A local
        // lifecycle inside that dormant rule must disappear during discharge without replacing the custom derivative.
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let identity = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let input = builder.add_input(scalar_type.clone());
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![input],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let mut backward = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let cotangent = backward.add_input(scalar_type.clone());
        let three = backward.add_constant(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        let scaled = backward
            .add_instruction(ArrayOperation::from(MulOperation::new()), Vec::new(), vec![three, cotangent], None)
            .unwrap()[0];
        let reference =
            backward.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scaled], None).unwrap()[0];
        let output = backward
            .add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None)
            .unwrap()[0];
        let backward = backward
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let program = composite_call_program(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true),
            vec![identity.clone(), identity, backward],
            vec![scalar_type],
        )
        .discharge_references(0)
        .unwrap()
        .into_program_without_external_references()
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        in (%0)
                    },
                    forward={
                        lambda %0:f32[] .
                        in (%0)
                    },
                    backward={
                        lambda %0:f32[] .
                        let %1:f32[] = const 3.0
                            %2:f32[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert!(!program.entry_region_ref().contains_references_in_closure());
        let input = ArrayIrValue::Array(Array::scalar(5.0f32).unwrap());
        assert_eq!(program.interpret(vec![input.clone()]), Ok(vec![input.clone()]));
        let linearization = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        let mut primal_outputs = linearization.primal().interpret(vec![input]).unwrap();
        let mut cotangents = vec![ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())];
        cotangents.extend(primal_outputs.split_off(1));
        assert_eq!(
            linearization.pullback().unwrap().program().interpret(cotangents),
            Ok(vec![ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())]),
        );
    }

    #[test]
    fn test_composite_reference_discharge_vjp_rule_rejects_reference_inputs() {
        // A call with reverse mode rules threads a plumbing reference into its dormant forward and backward rules,
        // whose reference-typed inputs are bound by the transform that instantiates them and therefore declare no input
        // provenance. Summarizing a condition branch containing such a call skips those rules exactly as the reference
        // analysis does, so discharging the program reaches the call's own discharge rule, which reports that a caller
        // reference cannot cross the composite boundary, instead of failing on undeclared provenance.
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        let branch = composite_call_program(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true)
                .with_non_differentiated_count(1)
                .unwrap(),
            vec![
                forwarded_inputs_program(vec![reference_type.clone(), scalar_type.clone()], vec![1]),
                forwarded_inputs_program(vec![reference_type.clone(), scalar_type.clone()], vec![1, 0]),
                forwarded_inputs_program(
                    vec![reference_type.clone(), reference_type.clone(), scalar_type.clone()],
                    vec![2],
                ),
            ],
            vec![reference_type.clone(), scalar_type.clone()],
        );
        let program = composite_call_program(
            ConditionOperation::new(),
            vec![branch.clone(), branch],
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)), reference_type, scalar_type],
        );
        assert!(matches!(
            program.discharge_references(0),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`composite` cannot discharge the reference state of its input 0, because its rules \
                    receive non-differentiated reference inputs by identity and cannot thread their state \
                    explicitly; pass reference-free inputs or discharge external references first",
        ));
    }

    #[test]
    fn test_composite_reference_discharge_retained_rules() {
        // The primal `f(x) = 2x` and the JVP rule `(x, ẋ) ↦ (2x, 2ẋ)` both keep local reference state. Discharging the
        // call discharges its primal region and records that its rule programs must be discharged when traced.
        let primal = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let state = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![state, x], None)
                .unwrap();
            let output =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let definition = |discharge: bool| {
            let definition = IrDefinition::new("doubled").with_jvp(|primals, tangents| {
                let output = primals[0].reference_new()?;
                output.add_update(&primals[0])?;
                let tangent = tangents[0].reference_new()?;
                tangent.add_update(&tangents[0])?;
                Ok((vec![output.read()?], vec![tangent.read()?]))
            });
            CustomRuleRegistration::new(if discharge { definition.with_reference_discharge() } else { definition })
        };
        let x = ArrayIrValue::Array(Array::scalar(3.0f32).unwrap());
        let one = ArrayIrValue::Array(Array::scalar(1.0f32).unwrap());
        let supported = definition(true);
        let discharged = ir_custom_rule_program(&supported, 0, primal.clone())
            .discharge_references(0)
            .unwrap()
            .into_program_without_external_references()
            .unwrap();
        assert_eq!(
            discharged.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite [name=\"doubled\", discharged=true] %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let jvp = discharged.jvp().unwrap();
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = add %0 %0
                    %3:f32[] = add %1 %1
                in (%2, %3)
            "}
            .trim_end(),
        );
        assert_eq!(
            jvp.interpret(vec![x.clone(), one.clone()]),
            Ok(vec![
                ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()),
                ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()),
            ]),
        );

        // Without discharge support, a discharged call whose rule programs keep reference state is not differentiable.
        let unsupported = definition(false);
        let discharged = ir_custom_rule_program(&unsupported, 0, primal)
            .discharge_references(0)
            .unwrap()
            .into_program_without_external_references()
            .unwrap();
        assert!(matches!(
            discharged.jvp(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `doubled` cannot differentiate a call whose reference state was \
                               discharged, because its rule programs contain reference state and its definition has \
                               no reference discharge support",
        ));

        // A call in a program that touches no reference defers its discharge, because only its discharge rule can
        // record that the rule programs traced for it later must be discharged as well, so the program is discharged
        // anyway.
        let pure_primal = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let reference_free = ir_custom_rule_program(&supported, 0, pure_primal);
        assert!(reference_free.instructions()[0].operation().defers_reference_discharge());
        let discharged =
            reference_free.discharge_references(0).unwrap().into_program_without_external_references().unwrap();
        assert!(!discharged.instructions()[0].operation().defers_reference_discharge());
        assert_eq!(
            discharged.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite [name=\"doubled\", discharged=true] %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(discharged.jvp().unwrap().to_string(), jvp.to_string());
    }

    #[test]
    fn test_composite_reference_discharge_retained_rules_rejects_reference_inputs() {
        // A call's rules receive its non-differentiated reference inputs by identity and cannot thread their state
        // explicitly, so discharge rejects a call with a reference input and names that limitation.
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let definition = CustomRuleRegistration::new(IrDefinition::new("plumbing"));
        let program = ir_custom_rule_program(
            &definition,
            1,
            forwarded_inputs_program(vec![reference_type, scalar_type], vec![1]),
        );
        assert!(matches!(
            program.discharge_references(0),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`composite` `plumbing` cannot discharge the reference state of its input 0, because \
                    its rules receive non-differentiated reference inputs by identity and cannot thread their state \
                    explicitly; pass reference-free inputs or discharge external references first",
        ));
    }

    #[test]
    fn test_composite_interpretation() {
        // Interpretation replays only the primal region, both eagerly and in staged programs, so an ordinary call never
        // pays for the derivative work of its rule regions. Every rule region starts with a failing assertion, which
        // makes any accidental execution of it observable.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true);
        let mut regions = sin_regions(&operation);
        for region in &mut regions[1..] {
            let mut builder = ProgramBuilder::new();
            let inputs =
                region.input_types().iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
            let predicate = builder.add_constant(Array::scalar(false).unwrap());
            builder
                .add_instruction(
                    AssertOperation::new("dormant derivative rule executed"),
                    Vec::new(),
                    vec![predicate],
                    None,
                )
                .unwrap();
            let outputs = builder.splice_program(region, &inputs).unwrap();
            let output_count = outputs.len();
            *region = builder.build(outputs, vec![Placeholder; inputs.len()], vec![Placeholder; output_count]).unwrap();
        }
        let operation = ArrayOperation::Composite(operation);
        assert_eq!(
            ArrayContext::new().bind(operation.clone(), regions.clone(), &[Array::scalar(2.0).unwrap()]),
            Ok(vec![Array::scalar(2.0f64.sin()).unwrap()]),
        );
        let program = composite_call_program(operation, regions, vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(
            program.interpret(vec![Array::scalar(2.0).unwrap()]),
            Ok(vec![Array::scalar(2.0f64.sin()).unwrap()]),
        );
    }

    #[test]
    fn test_composite_interpretation_retained_rules() {
        // An ordinary call computes the primal without invoking any retained rule.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"cube\"] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![Array::scalar(2f64).unwrap()]), Ok(vec![Array::scalar(8f64).unwrap()]));
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_composite_partial_evaluation() {
        // A call folds by interpreting its primal region when its inputs are known, and it is residualized unchanged,
        // together with all of its rule regions, when an input is unknown.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, true);
        let regions = sin_regions(&operation);
        let program = composite_call_program(ArrayOperation::Composite(operation), regions, vec![scalar_type.clone()]);
        let evaluation = program.partially_evaluate(&[PartialValue::Known(Array::scalar(2.0).unwrap())]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Known(Array::scalar(2.0f64.sin()).unwrap())]);
        let evaluation = program.partially_evaluate(&[PartialValue::Unknown(scalar_type)]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                    jvp={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = sin %0
                            %3:f64[] = cos %0
                            %4:f64[] = const 2.0
                            %5:f64[] = mul %4 %3
                            %6:f64[] = mul %5 %1
                        in (%2, %6)
                    },
                    forward={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                            %2:f64[] = cos %0
                        in (%1, %2)
                    },
                    backward={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = const 3.0
                            %3:f64[] = mul %2 %0
                            %4:f64[] = mul %3 %1
                        in (%4)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // Because the residual call keeps its rules instead of inlining its primal region, forward mode still uses the
        // doubled JVP rule and reverse mode still uses the tripled reverse mode rules.
        assert_eq!(
            evaluation
                .program()
                .jvp()
                .unwrap()
                .interpret(vec![Array::scalar(2.0).unwrap(), Array::scalar(1.0).unwrap()]),
            Ok(vec![Array::scalar(2.0f64.sin()).unwrap(), Array::scalar(2.0 * 2.0f64.cos()).unwrap()]),
        );
        let linearization = evaluation
            .program()
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        let mut outputs = linearization.primal().interpret(vec![Array::scalar(2.0).unwrap()]).unwrap();
        assert_eq!(outputs.remove(0), Array::scalar(2.0f64.sin()).unwrap());
        let mut cotangents = vec![Array::scalar(1.0).unwrap()];
        cotangents.extend(outputs);
        assert_eq!(
            linearization.pullback().unwrap().program().interpret(cotangents),
            Ok(vec![Array::scalar(3.0 * 2.0f64.cos()).unwrap()]),
        );
    }

    #[test]
    fn test_composite_partial_evaluation_specializes_known_reference_input() {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(extent)]),
        )));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let mut primal_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let reference = primal_builder.add_input(reference_type.clone());
        let input = primal_builder.add_input(scalar_type.clone());
        let value = primal_builder
            .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)
            .unwrap()[0];
        primal_builder
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, value], None)
            .unwrap();
        let primal = primal_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let operation = ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, false)
            .with_non_differentiated_count(1)
            .unwrap();
        let program = composite_call_program(operation, vec![primal], vec![reference_type, scalar_type.clone()]);

        // A concrete leading reference refines the primal region without executing its effect during preparation.
        let live = ArrayReference::new(Array::vector(vec![1f32, 2., 3.]).unwrap());
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Reference(live.clone())),
                PartialValue::Unknown(scalar_type),
            ])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:ref<f32[3]> .
                let %2:f32[] = composite [non_differentiated_count=1] %1 %0 [
                    primal={
                        lambda %0:ref<f32[3]>, %1:f32[] .
                        let %2:f32[3] = reference_read %0
                            () = reference_add_update %0 %2
                        in (%1)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(live.read(), Ok(Array::vector(vec![1f32, 2., 3.]).unwrap()));
        assert_eq!(evaluation.known_reference_inputs().collect::<Vec<_>>(), vec![1]);

        // Interpreting the residual program binds the known reference and executes the effect on it.
        assert_eq!(
            evaluation.interpret(&EagerArrayIrContext::new(), &[ArrayIrValue::Array(Array::scalar(7f32).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(7f32).unwrap())]),
        );
        assert_eq!(live.read(), Ok(Array::vector(vec![2f32, 4., 6.]).unwrap()));
    }

    #[test]
    fn test_composite_partial_evaluation_retained_rules() {
        // A call with retained rules folds and residualizes like a call with attached rules, without tracing any rule,
        // and the residual call still differentiates through its retained JVP rule.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let program = custom_rule_program(&definition, scalar_type.clone());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(Array::scalar(2f64).unwrap())]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Known(Array::scalar(8f64).unwrap())]);
        let evaluation = program.partially_evaluate(&[PartialValue::Unknown(scalar_type)]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"cube\"] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (0, 0, 0));
        assert_eq!(
            evaluation
                .program()
                .jvp()
                .unwrap()
                .interpret(vec![Array::scalar(2f64).unwrap(), Array::scalar(1f64).unwrap()]),
            Ok(vec![Array::scalar(8f64).unwrap(), Array::scalar(4f64).unwrap()]),
        );
        assert_eq!(counters.counts(), (1, 0, 0));
    }

    #[test]
    fn test_composite_partial_evaluation_shared_body() {
        // Residualizing named calls that share one interned body keeps sharing it, rather than copying it per call.
        let traces = Arc::new(AtomicUsize::new(0));
        let key = CompositeKey::new("ryft.tests.partial_evaluation_shared_body", 1);
        let registration = CustomRuleRegistration::new(named_cube_definition(key, &traces));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let body = registration.reference().body(std::slice::from_ref(&scalar_type)).unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let mut value = builder.add_input(scalar_type.clone());
        let mut outputs = Vec::new();
        for _ in 0..2 {
            let region = builder.intern_callee(&body, None).unwrap();
            let operation = CompositeOperation::new(registration.reference());
            value = builder.add_instruction(operation, vec![region], vec![value], None).unwrap()[0];
            outputs.push(value);
        }
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder], vec![Placeholder; 2]).unwrap();
        let evaluation = program.partially_evaluate(&[PartialValue::Unknown(scalar_type)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [key=\"ryft.tests.partial_evaluation_shared_body.v1\"] %0 [
                    primal=^0={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                    %2:f64[] = composite [key=\"ryft.tests.partial_evaluation_shared_body.v1\"] %1 [
                        primal=^0,
                    ]
                in (%1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(traces.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_composite_partial_evaluation_shared_imported_body() {
        // Calls that share one region that was not interned from a shared program keep sharing it when they are
        // residualized, because each of them binds the one shared program that the region retains.
        let traces = Arc::new(AtomicUsize::new(0));
        let key = CompositeKey::new("ryft.tests.partial_evaluation_shared_imported_body", 1);
        let registration = CustomRuleRegistration::new(named_cube_definition(key, &traces));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let body = registration.reference().body(std::slice::from_ref(&scalar_type)).unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let region = builder.import_program(body.as_ref().clone());
        let mut value = builder.add_input(scalar_type.clone());
        let mut outputs = Vec::new();
        for _ in 0..2 {
            let operation = CompositeOperation::new(registration.reference());
            value = builder.add_instruction(operation, vec![region], vec![value], None).unwrap()[0];
            outputs.push(value);
        }
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder], vec![Placeholder; 2]).unwrap();
        let evaluation = program.partially_evaluate(&[PartialValue::Unknown(scalar_type)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [key=\"ryft.tests.partial_evaluation_shared_imported_body.v1\"] %0 [
                    primal=^0={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                    %2:f64[] = composite [key=\"ryft.tests.partial_evaluation_shared_imported_body.v1\"] %1 [
                        primal=^0,
                    ]
                in (%1, %2)"},
        );
    }

    #[test]
    fn test_composite_batching() {
        // Batching a call that has every kind of rule batches all of its regions and preserves both rules, so forward
        // mode through the batched call still uses the doubled JVP rule and reverse mode still uses the tripled
        // reverse mode rules.
        let operation = CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, true);
        let regions = sin_regions(&operation);
        let (value, tangent) = differentiate_at(Array::vector(vec![0.5, 1.0]).unwrap())
            .jvp(Array::vector(vec![1.0, 1.0]).unwrap(), |x| {
                batch(
                    |item| {
                        let operation = ArrayOperation::Composite(operation.clone());
                        Ok(item.context().bind(operation, regions.clone(), std::slice::from_ref(&item))?.remove(0))
                    },
                    x,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    None,
                )
                .map_err(ProgramError::from)
            })
            .unwrap();
        assert_eq!(value, Array::vector(vec![0.5f64.sin(), 1.0f64.sin()]).unwrap());
        assert_eq!(tangent, Array::vector(vec![2.0 * 0.5f64.cos(), 2.0 * 1.0f64.cos()]).unwrap());
        let (value, gradient) = differentiate_at(Array::vector(vec![0.5, 1.0]).unwrap())
            .value_and_gradient(|x| {
                let mapped = batch(
                    |item| {
                        let operation = ArrayOperation::Composite(operation.clone());
                        Ok(item.context().bind(operation, regions.clone(), std::slice::from_ref(&item))?.remove(0))
                    },
                    x,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    None,
                )
                .unwrap();
                mapped.reduce(&[0], ReductionKind::Sum).unwrap()
            })
            .unwrap();
        assert_eq!(value, Array::scalar(0.5f64.sin() + 1.0f64.sin()).unwrap());
        assert_eq!(gradient, Array::vector(vec![3.0 * 0.5f64.cos(), 3.0 * 1.0f64.cos()]).unwrap());
    }

    #[test]
    fn test_composite_batching_jvp_rule() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        let regions = vec![sin_program(&scalar_type), doubled_sin_jvp_program(&scalar_type)];
        let output: Array = batch(
            |x| {
                let operation = ArrayOperation::Composite(operation.clone());
                Ok(x.context().bind(operation, regions.clone(), std::slice::from_ref(&x))?.remove(0))
            },
            Array::vector(vec![0.5, 1.0, 1.5]).unwrap(),
            BatchAxis::new(0),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(output, Array::vector(vec![0.5f64.sin(), 1.0f64.sin(), 1.5f64.sin()]).unwrap());

        // Batching preserves the call around its batched regions instead of inlining its primal region, so reverse
        // mode through the batched call still transposes the doubled JVP rule.
        let (value, gradient) = differentiate_at(Array::vector(vec![0.5, 1.0]).unwrap())
            .value_and_gradient(|x| {
                let mapped = batch(
                    |item| {
                        let operation = ArrayOperation::Composite(operation.clone());
                        Ok(item.context().bind(operation, regions.clone(), std::slice::from_ref(&item))?.remove(0))
                    },
                    x,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    None,
                )
                .unwrap();
                mapped.reduce(&[0], ReductionKind::Sum).unwrap()
            })
            .unwrap();
        assert_eq!(value, Array::scalar(0.5f64.sin() + 1.0f64.sin()).unwrap());
        assert_eq!(gradient, Array::vector(vec![2.0 * 0.5f64.cos(), 2.0 * 1.0f64.cos()]).unwrap());
    }

    #[test]
    fn test_composite_batching_jvp_rule_natural_output_axes() {
        let vector_type = ArrayType::new_static(DataType::F64, [3]);

        // The primal has one mapped identity output, one naturally replicated constant output, and one replicated
        // constant whose JVP tangent is mapped. The third pair forces reconciliation to mapped without forcing the
        // independently replicated second pair to acquire a batch axis.
        let primal = {
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(vector_type.clone());
            let replicated = builder.add_constant(Array::vector(vec![4.0, 5.0, 6.0]).unwrap());
            let reconciled = builder.add_constant(Array::vector(vec![7.0, 8.0, 9.0]).unwrap());
            builder.build(vec![input, replicated, reconciled], vec![Placeholder], vec![Placeholder; 3]).unwrap()
        };
        let jvp = {
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(vector_type.clone());
            let tangent = builder.add_input(vector_type.clone());
            let replicated = builder.add_constant(Array::vector(vec![4.0, 5.0, 6.0]).unwrap());
            let reconciled = builder.add_constant(Array::vector(vec![7.0, 8.0, 9.0]).unwrap());
            let zero = builder.add_constant(Array::vector(vec![0.0, 0.0, 0.0]).unwrap());
            builder
                .build(
                    vec![input, replicated, reconciled, tangent, zero, tangent],
                    vec![Placeholder; 2],
                    vec![Placeholder; 6],
                )
                .unwrap()
        };
        let program: FlatProgram<ArrayContext> = composite_call_program(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            vec![primal, jvp],
            vec![vector_type],
        );

        // Mapping the input at packed axis 1 preserves that position for varying outputs. The independent constant
        // remains replicated, while the third primal constant is broadcast only because its corresponding tangent
        // varies at axis 1. None of the attached regions transposes that natural axis to a wrapper-wide convention.
        let (batched, output_axes) = program
            .batched(2, ShardingDimension::Replicated, &[BatchAxis::new(1)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(1), BatchAxis::replicated(), BatchAxis::new(1)]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[3, 2] .
                let %1:f64[3, 2], %2:f64[3], %3:f64[3, 2] = composite %0 [
                    primal={
                        lambda %0:f64[3, 2] .
                        let %1:f64[3] = const [7.0, 8.0, 9.0]
                            %2:f64[3, 2] = broadcast [output_type=f64[3, 2], output_axes=[0]] %1
                            %3:f64[3] = const [4.0, 5.0, 6.0]
                        in (%0, %3, %2)
                    },
                    jvp={
                        lambda %0:f64[3, 2], %1:f64[3, 2] .
                        let %2:f64[3] = const [7.0, 8.0, 9.0]
                            %3:f64[3, 2] = broadcast [output_type=f64[3, 2], output_axes=[0]] %2
                            %4:f64[3] = const [4.0, 5.0, 6.0]
                            %5:f64[3] = const [0.0, 0.0, 0.0]
                        in (%0, %4, %3, %1, %5, %1)
                    },
                ]
                in (%1, %2, %3)
            "}
            .trim_end(),
        );

        let input = Array::matrix(3, 2, vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0]).unwrap();
        assert_eq!(
            batched.interpret(vec![input.clone()]),
            Ok(vec![
                input,
                Array::vector(vec![4.0, 5.0, 6.0]).unwrap(),
                Array::matrix(3, 2, vec![7.0, 7.0, 8.0, 8.0, 9.0, 9.0]).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_composite_batching_jvp_rule_replicated_input_custom_cotangent_reduction() {
        // The primal `f(c, p) = p` has the JVP rule `ḟ = c ṗ`, and the call is batched over a mapped `c` and a
        // replicated `p`.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::new();
            builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            builder.build(vec![parameter], vec![Placeholder; 2], vec![Placeholder]).unwrap()
        };
        let jvp = {
            let mut builder = ProgramBuilder::new();
            let coefficient = builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            builder.add_input(scalar_type.clone());
            let tangent = builder.add_input(scalar_type.clone());
            let output_tangent =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![coefficient, tangent], None).unwrap()[0];
            builder.build(vec![parameter, output_tangent], vec![Placeholder; 4], vec![Placeholder; 2]).unwrap()
        };
        let regions = vec![primal, jvp];
        let program = composite_call_program(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            regions.clone(),
            vec![scalar_type.clone(), scalar_type],
        );
        let (batched, output_axes) = program
            .batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();

        // The primal ignores its mapped input, so only the custom tangent makes the shared output mapped, which
        // batching discovers only because it batches the JVP region too.
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[] .
                let %2:f64[3] = composite %0 %1 [
                    primal={
                        lambda %0:f64[3], %1:f64[] .
                        let %2:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %1
                        in (%2)
                    },
                    jvp={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                        let %4:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %3
                            %5:f64[3] = mul %0 %4
                            %6:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %1
                        in (%6, %5)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            batched.jvp().unwrap().interpret(vec![
                Array::vector(vec![2.0, 3.0, 5.0]).unwrap(),
                Array::scalar(7.0).unwrap(),
                Array::vector(vec![0.0, 0.0, 0.0]).unwrap(),
                Array::scalar(2.0).unwrap(),
            ]),
            Ok(vec![Array::vector(vec![7.0, 7.0, 7.0]).unwrap(), Array::vector(vec![4.0, 6.0, 10.0]).unwrap()]),
        );

        // Batching before reverse differentiation retains the custom rule and sums contributions to the shared
        // scalar input. Differentiating the primal body instead would incorrectly produce a scalar cotangent of 7.
        let (value, pullback) =
            differentiate_at((Array::vector(vec![2.0, 3.0, 5.0]).unwrap(), Array::scalar(7.0).unwrap()))
                .vjp(|inputs| {
                    batch(
                        |(coefficient, parameter)| {
                            Ok(coefficient
                                .context()
                                .bind(
                                    ArrayOperation::Composite(CompositeOperation::from_rule_regions(
                                        CompositeJvpRule::Explicit,
                                        false,
                                    )),
                                    regions.clone(),
                                    &[coefficient.clone(), parameter],
                                )?
                                .remove(0))
                        },
                        inputs,
                        (BatchAxis::new(0), BatchAxis::replicated()),
                        BatchAxis::new(0),
                        None,
                    )
                    .map_err(ProgramError::from)
                })
                .unwrap();
        assert_eq!(value, Array::vector(vec![7.0, 7.0, 7.0]).unwrap());
        assert_eq!(
            pullback.apply(Array::vector(vec![1.0, 2.0, 4.0]).unwrap()),
            Ok((
                MaybeZero::Zero(ArrayType::new_static(DataType::F64, [3])),
                MaybeZero::Value(Array::scalar(28.0).unwrap())
            )),
        );
    }

    #[test]
    fn test_composite_batching_jvp_rule_named_axis_outputs() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::new();
            builder.add_input(scalar_type.clone());
            let index = builder
                .add_instruction(AxisIndexOperation::new("items".to_string()), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            builder.build(vec![index], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let jvp = {
            let mut builder = ProgramBuilder::new();
            builder.add_input(scalar_type.clone());
            builder.add_input(scalar_type);
            let index = builder
                .add_instruction(AxisIndexOperation::new("items".to_string()), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            let tangent = builder.add_constant(Array::new(ArrayType::scalar(DataType::Zero), Vec::new()).unwrap());
            builder.build(vec![index, tangent], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap()
        };
        let regions = AttachedRegions::from(vec![primal, jvp]);
        let driver = RecursiveBatchingDriver::new(&regions);
        let context =
            BatchingContext::<_, ArrayBatchingPolicy>::new(ArrayContext::new(), 3).with_axis_name("items".to_string());

        // No input carries a mapped axis, but `axis_index("items")` observes the active transform inside both regions
        // and naturally produces a mapped output. Batching must therefore inspect the regions rather than assuming
        // that all-replicated call inputs imply all-replicated call outputs.
        assert_eq!(
            CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false).batch(
                &context,
                &driver,
                &[ArrayBatch::replicated(Array::scalar(1.0).unwrap())],
            ),
            Ok(vec![ArrayBatch::new(Array::vector(vec![0u64, 1, 2]).unwrap(), BatchAxis::new(0)).unwrap()]),
        );
    }

    #[test]
    fn test_composite_batching_vjp_rule() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        let regions = vec![
            sin_program(&scalar_type),
            sin_forward_program(&scalar_type),
            tripled_sin_backward_program(&scalar_type),
        ];
        let output: Array = batch(
            |x| {
                let operation = ArrayOperation::Composite(operation.clone());
                Ok(x.context().bind(operation, regions.clone(), std::slice::from_ref(&x))?.remove(0))
            },
            Array::vector(vec![0.5, 1.0, 1.5]).unwrap(),
            BatchAxis::new(0),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(output, Array::vector(vec![0.5f64.sin(), 1.0f64.sin(), 1.5f64.sin()]).unwrap());

        // Batching preserves the call around its batched regions instead of inlining its primal region, so reverse
        // mode through the batched call still uses the tripled backward rule.
        let (value, gradient) = differentiate_at(Array::vector(vec![0.5, 1.0]).unwrap())
            .value_and_gradient(|x| {
                let mapped = batch(
                    |item| {
                        let operation = ArrayOperation::Composite(operation.clone());
                        Ok(item.context().bind(operation, regions.clone(), std::slice::from_ref(&item))?.remove(0))
                    },
                    x,
                    BatchAxis::new(0),
                    BatchAxis::new(0),
                    None,
                )
                .unwrap();
                mapped.reduce(&[0], ReductionKind::Sum).unwrap()
            })
            .unwrap();
        assert_eq!(value, Array::scalar(0.5f64.sin() + 1.0f64.sin()).unwrap());
        assert_eq!(gradient, Array::vector(vec![3.0 * 0.5f64.cos(), 3.0 * 1.0f64.cos()]).unwrap());
    }

    #[test]
    fn test_composite_batching_vjp_rule_residual_axes_and_replicated_cotangents() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::new();
            let x = builder.add_input(scalar_type.clone());
            let y = builder.add_input(scalar_type.clone());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, y], None).unwrap()[0];
            builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap()
        };
        let forward = {
            let mut builder = ProgramBuilder::new();
            let x = builder.add_input(scalar_type.clone());
            let y = builder.add_input(scalar_type.clone());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, y], None).unwrap()[0];
            builder.build(vec![output, x, y], vec![Placeholder; 2], vec![Placeholder; 3]).unwrap()
        };
        let backward = {
            let mut builder = ProgramBuilder::new();
            let x = builder.add_input(scalar_type.clone());
            let y = builder.add_input(scalar_type.clone());
            let cotangent = builder.add_input(scalar_type.clone());
            let x_cotangent =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![y, cotangent], None).unwrap()[0];
            let y_cotangent =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, cotangent], None).unwrap()[0];
            builder.build(vec![x_cotangent, y_cotangent], vec![Placeholder; 3], vec![Placeholder; 2]).unwrap()
        };
        let program: FlatProgram<ArrayContext> = composite_call_program(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true)),
            vec![primal, forward, backward],
            vec![scalar_type.clone(), scalar_type.clone()],
        );

        // `x` varies across the batch while `y` is shared, so the forward residuals carry axes `(0, None)`. The
        // backward rule naturally produces both cotangents mapped, but the cotangent of `y` must be summed back to the
        // replicated position rather than leaking a mapped axis through the call boundary.
        let (batched, output_axes) = program
            .batched(
                2,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:f64[] .
                let %2:f64[2] = composite %0 %1 [
                    primal={
                        lambda %0:f64[2], %1:f64[] .
                        let %2:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %1
                            %3:f64[2] = mul %0 %2
                        in (%3)
                    },
                    forward={
                        lambda %0:f64[2], %1:f64[] .
                        let %2:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %1
                            %3:f64[2] = mul %0 %2
                        in (%3, %0, %1)
                    },
                    backward={
                        lambda %0:f64[2], %1:f64[], %2:f64[2] .
                        let %3:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %1
                            %4:f64[2] = mul %3 %2
                            %5:f64[2] = mul %0 %2
                            %6:f64[] = reduce [kind=sum, axes=[0]] %5
                        in (%4, %6)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            batched.interpret(vec![Array::vector(vec![2.0, 3.0]).unwrap(), Array::scalar(5.0).unwrap()]),
            Ok(vec![Array::vector(vec![10.0, 15.0]).unwrap()]),
        );

        // Unequal output cotangents verify the actual reduction, not just the presence of a reduce instruction.
        let linearization = batched
            .entry_region_ref()
            .linearize_shared_for_rule(&[0, 1], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        let mut outputs = linearization
            .primal()
            .interpret(vec![Array::vector(vec![2.0, 3.0]).unwrap(), Array::scalar(5.0).unwrap()])
            .unwrap();
        assert_eq!(outputs.remove(0), Array::vector(vec![10.0, 15.0]).unwrap());
        let mut cotangents = vec![Array::vector(vec![7.0, 11.0]).unwrap()];
        cotangents.extend(outputs);
        assert_eq!(
            linearization.pullback().unwrap().program().interpret(cotangents),
            Ok(vec![Array::vector(vec![35.0, 55.0]).unwrap(), Array::scalar(47.0).unwrap()]),
        );
    }

    #[test]
    fn test_composite_batching_retained_rules() {
        // Batching a call batches its primal and records the level without invoking any rule.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = composite [name=\"cube\", \
                batching=[(extent=3, input_axes=[axis 0], output_axes=[axis 0])]] %0 [
                    primal={
                        lambda %0:f64[3] .
                        let %1:f64[3] = mul %0 %0
                            %2:f64[3] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let x = Array::vector(vec![1f64, 2f64, 3f64]).unwrap();
        assert_eq!(batched.interpret(vec![x]), Ok(vec![Array::vector(vec![1f64, 8f64, 27f64]).unwrap()]));
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_composite_batching_retained_rules_output_layout() {
        // The primal `f(c, p) = p` has the rule `ḟ = c ṗ`, where `c` is non-differentiated. Batching a mapped `c` and
        // a replicated `p` leaves the primal replicated, while the derivative is mapped.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![parameter], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let definition = TestDefinition::new("scaled_parameter")
            .with_jvp(|primals, tangents| {
                Ok((vec![primals[1].clone()], vec![primals[0].clone() * tangents[0].clone()]))
            })
            .with_batching_support();
        let program = |definition: TestDefinition| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let primal = builder.import_program(primal.clone());
            let coefficient = builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            let operation = CompositeOperation::new(CustomRuleRegistration::new(definition).reference())
                .with_non_differentiated_count(1)
                .unwrap();
            let output =
                builder.add_instruction(operation, vec![primal], vec![coefficient, parameter], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let coefficient = Array::vector(vec![2f64, 3f64, 5f64]).unwrap();
        let parameter = Array::scalar(7f64).unwrap();
        let parameter_tangent = Array::scalar(2f64).unwrap();

        // By default, the output is mapped (broadcasting the replicated primal), so the mapped derivative fits.
        let batched = program(definition)
            .batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts()
            .0;
        let arguments = vec![coefficient.clone(), parameter.clone(), parameter_tangent.clone()];
        assert_eq!(
            batched.jvp_with_respect_to(&[1]).unwrap().interpret(arguments.clone()),
            Ok(vec![Array::vector(vec![7f64; 3]).unwrap(), Array::vector(vec![4f64, 6f64, 10f64]).unwrap()]),
        );

        // A declared replicated output avoids the broadcast, but the mapped derivative violates it, which is reported
        // when the rule is first traced at that level rather than when the call is batched.
        let definition = TestDefinition::new("scaled_parameter")
            .with_jvp(|primals, tangents| {
                Ok((vec![primals[1].clone()], vec![primals[0].clone() * tangents[0].clone()]))
            })
            .with_batching_support()
            .with_batched_output_axes(vec![BatchAxis::replicated()]);
        let batched = program(definition)
            .batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(batched.interpret(vec![coefficient.clone(), parameter.clone()]), Ok(vec![parameter.clone()]));
        assert!(matches!(
            batched.jvp_with_respect_to(&[1]),
            Err(DifferentiationError::Program(error))
                if error.downcast_custom::<BatchingError>() == Some(&BatchingError::InvalidBatchMetadata {
                    message: "a custom rule output is mapped along axis 0 but its batched layout requires it to be \
                              replicated"
                        .to_string(),
                }),
        ));

        // A declared replicated output is valid when the derivative agrees with it. Here, the second output is `p`
        // itself, whose tangent `ṗ` stays replicated, while the first output is mapped.
        let definition = TestDefinition::new("scaled_parameter_pair")
            .with_jvp(|primals, tangents| {
                let outputs = vec![primals[1].clone(), primals[1].clone()];
                Ok((outputs, vec![primals[0].clone() * tangents[0].clone(), tangents[0].clone()]))
            })
            .with_batching_support()
            .with_batched_output_axes(vec![BatchAxis::new(0), BatchAxis::replicated()]);
        let pair_primal = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![parameter, parameter], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let pair_program = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let primal = builder.import_program(pair_primal);
            let coefficient = builder.add_input(scalar_type.clone());
            let parameter = builder.add_input(scalar_type.clone());
            let operation = CompositeOperation::new(CustomRuleRegistration::new(definition).reference())
                .with_non_differentiated_count(1)
                .unwrap();
            let outputs = builder
                .add_instruction(operation, vec![primal], vec![coefficient, parameter], None)
                .unwrap()
                .to_vec();
            builder
                .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let batched = pair_program
            .batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(
            batched.jvp_with_respect_to(&[1]).unwrap().interpret(arguments.clone()),
            Ok(vec![
                Array::vector(vec![7f64; 3]).unwrap(),
                parameter.clone(),
                Array::vector(vec![4f64, 6f64, 10f64]).unwrap(),
                Array::scalar(2f64).unwrap(),
            ]),
        );

        // A declared replicated output whose primal is mapped is rejected when the call is batched.
        let definition = TestDefinition::new("scaled_parameter")
            .with_batching_support()
            .with_batched_output_axes(vec![BatchAxis::replicated()]);
        assert!(matches!(
            program(definition).batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::replicated(), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            ),
            Err(BatchingError::MisalignedBatchAxes { message })
                if message == "batched region output axes [axis 0] do not match the target output axes [replicated]",
        ));

        // The declared layout must describe every rule output before batching the primal.
        let definition = TestDefinition::new("scaled_parameter")
            .with_batching_support()
            .with_batched_output_axes(vec![BatchAxis::new(0), BatchAxis::replicated()]);
        assert!(matches!(
            program(definition).batched(
                3,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            ),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == "expected 1 batched output axis but got 2",
        ));
    }

    #[test]
    fn test_composite_batching_retained_rules_custom_batching_rule() {
        // A custom batching rule takes precedence over structurally batching the primal region. This rule computes
        // `x · (x · x)` rather than the primal's `(x · x) · x`, which shows that it batched the call, and it declares
        // the batch axes of its outputs. It is traced once per level and input signature.
        let invocations = Arc::new(AtomicUsize::new(0));
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false).with_batching_rule({
            let invocations = invocations.clone();
            move |inputs, input_axes, _, _| {
                invocations.fetch_add(1, Ordering::SeqCst);
                let x = inputs[0].clone();
                Ok((vec![x.clone() * (x.clone() * x)], input_axes.to_vec()))
            }
        }));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = composite [name=\"cube\", \
                batching=[(extent=3, input_axes=[axis 0], output_axes=[axis 0])]] %0 [
                    primal={
                        lambda %0:f64[3] .
                        let %1:f64[3] = mul %0 %0
                            %2:f64[3] = mul %0 %1
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let x = Array::vector(vec![1f64, 2f64, 3f64]).unwrap();
        assert_eq!(batched.interpret(vec![x.clone()]), Ok(vec![Array::vector(vec![1f64, 8f64, 27f64]).unwrap()]));
        program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap();
        assert_eq!(invocations.load(Ordering::SeqCst), 1);

        // Differentiating the batched call traces the JVP rule at the unbatched types and batches it structurally,
        // aligned to the batch axes that the rule declared (the rule computes `ẏ = x² ẋ`).
        let jvp = batched.jvp().unwrap();
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %0 %0
                    %3:f64[3] = mul %2 %0
                    %4:f64[3] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(
            jvp.interpret(vec![x, Array::vector(vec![1f64; 3]).unwrap()]),
            Ok(vec![Array::vector(vec![1f64, 8f64, 27f64]).unwrap(), Array::vector(vec![1f64, 4f64, 9f64]).unwrap()]),
        );
        assert_eq!(counters.counts(), (1, 0, 0));
    }

    #[test]
    fn test_composite_batching_retained_rules_custom_batching_rule_output_types() {
        // Unbatching each output of a custom batching rule along its declared batch axis must give the primal's output
        // type. This rule returns its mapped input as an output that it declares replicated, whose per-item type is
        // therefore `f64[3]` rather than the primal's `f64[]`.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(
            cube_definition(&counters, true, false)
                .with_batching_rule(|inputs, _, _, _| Ok((vec![inputs[0].clone()], vec![BatchAxis::replicated()]))),
        );
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let output_axes_policy = ProgramBatchingOutputAxesPolicy::Natural;
        assert!(matches!(
            program.batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], output_axes_policy),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == "`composite` `cube` batching rule output type signature mismatch: expected per-item \
                    output types [f64[]] but got [f64[3]]",
        ));
    }

    #[test]
    fn test_composite_batching_retained_rules_custom_batching_rule_reference_discharge() {
        // Batching a discharged call with a custom batching rule makes the rule's program the batched call's primal
        // region, so a rule program that allocates local reference state is discharged as well. The primal and the
        // rule both compute `2x` through local reference state, which discharging the program discharges in the call.
        let primal = {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let state = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
            builder
                .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![state, x], None)
                .unwrap();
            let output =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let definition = CustomRuleRegistration::new(
            IrDefinition::new("stateful")
                .with_batching_support()
                .with_batching_rule(|inputs, input_axes, _, _| {
                    let state = inputs[0].reference_new()?;
                    state.add_update(&inputs[0])?;
                    Ok((vec![state.read()?], input_axes.to_vec()))
                })
                .with_reference_discharge(),
        );
        let program = ir_custom_rule_program(&definition, 0, primal)
            .discharge_references(0)
            .unwrap()
            .into_program_without_external_references()
            .unwrap();
        let (batched, output_axes) = program
            .batched_with_threaded_extent(
                DimensionType::new("n", DimensionBounds::new(1, Some(8)).unwrap()),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert!(!batched.entry_region_ref().contains_references_in_closure());
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:dimension<n ∈ [1, 8)>, %1:f32[n] .
                let %2:f32[n] = composite [
                    name=\"stateful\",
                    non_differentiated_count=1,
                    batching=[(extent=dimension<n ∈ [1, 8)>, input_axes=[axis 0], output_axes=[axis 0])],
                    discharged=true,
                ] %0 %1 [
                    primal={
                        lambda %0:dimension<n ∈ [1, 8)>, %1:f32[n] .
                        let %2:f32[n] = add %1 %1
                        in (%2)
                    },
                ]
                in (%0, %2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_batching_retained_rules_differentiation() {
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        let x = Array::vector(vec![1f64, 2f64, 3f64]).unwrap();
        let ones = Array::vector(vec![1f64; 3]).unwrap();

        // Forward mode traces the rule once at the unbatched types and batches that trace, so the unbatched and batched
        // specializations share one rule invocation.
        let jvp = batched.jvp().unwrap();
        assert_eq!(counters.counts(), (1, 0, 0));
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %0 %0
                    %3:f64[3] = mul %2 %0
                    %4:f64[3] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(
            jvp.interpret(vec![x.clone(), ones.clone()]),
            Ok(vec![Array::vector(vec![1f64, 8f64, 27f64]).unwrap(), Array::vector(vec![1f64, 4f64, 9f64]).unwrap()]),
        );

        // Reverse mode batches the forward rule, stages a batched carrier, and batches the backward specialization.
        let reverse = batched
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(
            reverse.tangent().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = composite_transpose [
                    name=\"cube\",
                    leading_input_count=1,
                    batching=[(extent=3, input_axes=[axis 0, axis 0], output_axes=[axis 0])],
                ] %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        let residuals = reverse.primal().interpret(vec![x]).unwrap();
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %1 %0
                    %3:f64[3] = add %2 %2
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.interpret(vec![ones, residuals[1].clone()]),
            Ok(vec![Array::vector(vec![2f64, 8f64, 18f64]).unwrap()]),
        );
        assert_eq!(counters.counts(), (1, 1, 1));
    }

    #[test]
    fn test_composite_batching_retained_rules_deferred_forward() {
        // Reverse mode of a batched call that defers its forward rule replays the batched primal and stages a carrier
        // over the batched input, whose transposition batches the forward rule traced at the unbatched types to recover
        // the batched residual `x²`, from which the batched backward rule computes `2 x² ȳ`.
        let counters = Arc::new(RuleCounters::default());
        let definition =
            CustomRuleRegistration::new(cube_definition(&counters, false, true).with_deferred_forward_rule());
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        let x = Array::vector(vec![1f64, 2f64, 3f64]).unwrap();
        let ones = Array::vector(vec![1f64; 3]).unwrap();
        let reverse = batched
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(
            reverse.primal().to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = mul %0 %0
                    %2:f64[3] = mul %1 %0
                in (%2, %0)
            "}
            .trim_end(),
        );
        assert_eq!(
            reverse.tangent().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = composite_transpose [name=\"cube\", leading_input_count=1, deferred_forward=true] %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        let residuals = reverse.primal().interpret(vec![x.clone()]).unwrap();
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %1 %1
                    %3:f64[3] = mul %2 %0
                    %4:f64[3] = add %3 %3
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.interpret(vec![ones, residuals[1].clone()]),
            Ok(vec![Array::vector(vec![2f64, 8f64, 18f64]).unwrap()]),
        );
        assert_eq!(counters.counts(), (0, 1, 1));
    }

    #[test]
    fn test_composite_batching_retained_rules_nested() {
        // Two batching levels reuse one trace of the rule, and each level has its own specialization.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0
            .batched(2, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[2, 3] .
                let %1:f64[2, 3] = composite [
                    name=\"cube\",
                    batching=[(extent=3, input_axes=[axis 0], output_axes=[axis 0]), (extent=2, input_axes=[axis \
                0], output_axes=[axis 0])],
                ] %0 [
                    primal={
                        lambda %0:f64[2, 3] .
                        let %1:f64[2, 3] = mul %0 %0
                            %2:f64[2, 3] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let jvp = batched.jvp().unwrap();
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[2, 3] .
                let %2:f64[2, 3] = mul %0 %0
                    %3:f64[2, 3] = mul %2 %0
                    %4:f64[2, 3] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        let x = Array::matrix(2, 3, vec![1f64, 2f64, 3f64, 4f64, 5f64, 6f64]).unwrap();
        let ones = Array::matrix(2, 3, vec![1f64; 6]).unwrap();
        assert_eq!(
            jvp.interpret(vec![x, ones]),
            Ok(vec![
                Array::matrix(2, 3, vec![1f64, 8f64, 27f64, 64f64, 125f64, 216f64]).unwrap(),
                Array::matrix(2, 3, vec![1f64, 4f64, 9f64, 16f64, 25f64, 36f64]).unwrap(),
            ]),
        );
        assert_eq!(counters.counts(), (1, 0, 0));
    }

    #[test]
    fn test_composite_batching_retained_rules_without_batching_support() {
        // Without batching support, a batched call still executes its primal, but cannot be differentiated.
        let definition = TestDefinition::new("cube").with_jvp(|primals, tangents| {
            let square = primals[0].clone() * primals[0].clone();
            Ok((vec![square.clone() * primals[0].clone()], vec![square * tangents[0].clone()]))
        });
        let definition = CustomRuleRegistration::new(definition);
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let batched = program
            .batched(3, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts()
            .0;
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = composite [name=\"cube\", batching=[(extent=3, input_axes=[axis 0], \
                output_axes=[axis 0])]] %0 [
                    primal={
                        lambda %0:f64[3] .
                        let %1:f64[3] = mul %0 %0
                            %2:f64[3] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            batched.interpret(vec![Array::vector(vec![1f64, 2f64, 3f64]).unwrap()]),
            Ok(vec![Array::vector(vec![1f64, 8f64, 27f64]).unwrap()]),
        );
        assert!(matches!(
            batched.jvp(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` cannot differentiate a batched call because its definition has no \
                               batching support (refer to `CustomRuleDefinition::with_batching_support`)",
        ));
    }

    #[test]
    fn test_composite_batching_retained_rules_sequential() {
        // A call whose definition batches its calls sequentially becomes a scan that applies the unbatched call to each
        // batch item, while a call whose inputs are all replicated runs once and keeps its outputs replicated.
        let definition = CustomRuleRegistration::new(TestDefinition::new("cube").with_sequential_batching());
        let regions = AttachedRegions::from(vec![cube_program(&ArrayType::scalar(DataType::F64))]);
        let driver = RecursiveBatchingDriver::new(&regions);
        check_operation_batching!(
            @exact,
            context = ArrayContext::new(),
            driver = &driver,
            operation = ArrayComposite::new(definition.reference()),
            axis_size = 3,
            axis_sharding = ShardingDimension::Replicated,
            cases = [
                {
                    inputs = [(@mapped(axis = 0), Array::vector(vec![1f64, 2f64, 3f64]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![1f64, 8f64, 27f64]).unwrap())],
                },
                {
                    inputs = [(@replicated, Array::scalar(2f64).unwrap())],
                    outputs = [(@replicated, Array::scalar(8f64).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_composite_batching_retained_rules_sequential_first_class_extent() {
        let definition = CustomRuleRegistration::new(
            IrDefinition::new("identity").with_jvp_from_primal().with_sequential_batching(),
        );
        let primal = array_ir_identity_program(&ArrayType::scalar(DataType::F64).into());
        let regions = AttachedRegions::from(vec![primal.clone()]);
        let driver = RecursiveBatchingDriver::new(&regions);

        // A first-class extent whose value is known batches the call over that many items, including none.
        for (extent, values) in [
            (0, Array::vector(Vec::<f64>::new()).unwrap()),
            (1, Array::vector(vec![1.0f64]).unwrap()),
            (2, Array::vector(vec![1.0f64, 2.0]).unwrap()),
        ] {
            let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
                EagerArrayIrContext::new(),
                ArrayIrValue::Dimension(DimensionValue::constant(extent).unwrap()),
            );
            let input = ArrayIrBatch::new(ArrayIrValue::Array(values), BatchAxis::new(0)).unwrap();
            assert_eq!(
                CompositeOperation::new(definition.reference()).batch(&context, &driver, std::slice::from_ref(&input)),
                Ok(vec![input]),
            );
        }

        // A staged first-class extent stages a scan when its value is static, including a variable whose bounds admit
        // a single value, and it is rejected otherwise.
        let program = ir_custom_rule_program(&definition, 0, primal);
        let batched = |extent: DimensionType| {
            program.batched_with_threaded_extent(
                extent,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
        };
        let constant = batched(Dimension::Static(2).into()).unwrap().into_parts().0;
        assert_eq!(
            constant.to_string(),
            indoc! {"
                lambda %0:dimension<2>, %1:f64[2] .
                let %2:f64[2] = scan [carry_count=0, iteration_count=2, reverse=false] %1 [
                    body={
                        lambda %0:i64[], %1:f64[] .
                        let %2:f64[] = composite [name=\"identity\"] %1 [
                            primal={
                                lambda %0:f64[] .
                                in (%0)
                            },
                        ]
                        in (%2)
                    },
                ]
                in (%0, %2)
            "}
            .trim_end(),
        );
        let exact = DimensionVariable::new("exact", DimensionBounds::new(2, Some(3)).unwrap());
        let exact = batched(exact.into()).unwrap().into_parts().0;
        assert_eq!(exact.to_string(), constant.to_string());
        let inputs = vec![
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            Array::vector(vec![1.0f64, 2.0]).unwrap().into(),
        ];
        assert_eq!(constant.interpret(inputs.clone()), Ok(inputs.clone()));
        assert_eq!(exact.interpret(inputs.clone()), Ok(inputs));
        let dynamic = DimensionVariable::new("dynamic", DimensionBounds::new(1, Some(4)).unwrap());
        assert!(matches!(
            batched(dynamic.into()),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "`composite` `identity` batches its calls sequentially, which requires a static batch \
                               extent",
        ));
    }

    #[test]
    fn test_composite_batching_retained_rules_sequential_named_axis() {
        // Sequential batching rejects a named batch axis, whether or not the inputs are mapped, because its scan does
        // not bind the axis that the primal region observes through `axis_index`.
        let definition = CustomRuleRegistration::new(MemberDefinition::new("indices").with_sequential_batching());
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        builder.add_input(ArrayType::scalar(DataType::F64));
        let index = builder
            .add_instruction(AxisIndexOperation::new("items".to_string()), Vec::new(), Vec::new(), None)
            .unwrap()[0];
        let primal =
            builder.build::<Vec<Array>, Vec<Array>>(vec![index], vec![Placeholder], vec![Placeholder]).unwrap();
        let regions = AttachedRegions::from(vec![primal]);
        let driver = RecursiveBatchingDriver::new(&regions);
        let context =
            BatchingContext::<_, ArrayBatchingPolicy>::new(ArrayContext::new(), 2).with_axis_name("items".to_string());
        let call = CompositeOperation::new(definition.reference());
        let expected = "a `composite` call of `indices` cannot batch sequentially over the named axis `items`, \
                        because its scan does not bind that axis for its primal and derivative rules; use an unnamed \
                        batch axis or a custom batching rule"
            .to_string();
        assert_eq!(
            call.batch(&context, &driver, &[ArrayBatch::replicated(Array::scalar(1.0f64).unwrap())]),
            Err(BatchingError::UnsupportedOperation { message: expected.clone() }),
        );
        assert_eq!(
            call.batch(
                &context,
                &driver,
                &[ArrayBatch::new(Array::vector(vec![1.0f64, 2.0]).unwrap(), BatchAxis::new(0)).unwrap()],
            ),
            Err(BatchingError::UnsupportedOperation { message: expected }),
        );
    }

    #[test]
    fn test_composite_differentiation() {
        // Every combination of rules selects exactly the rule that each mode requires, and a missing rule never falls
        // back to differentiating the primal region. The rule regions of the sine fixture double (JVP rule) or triple
        // (reverse mode rules) the true derivative `cos(x)`, which a JVP derived from the primal computes.
        let no_rule = "cannot differentiate a `composite` call that has no derivative rule";
        let (absent, explicit, derived) =
            (CompositeJvpRule::Absent, CompositeJvpRule::Explicit, CompositeJvpRule::Derived);
        let x = 0.5f64;
        for (jvp_rule, has_vjp_rule, tangent, gradient) in [
            (absent, false, Err(no_rule), Err(no_rule)),
            (derived, false, Ok(x.cos()), Ok(x.cos())),
            (explicit, false, Ok(2.0 * x.cos()), Ok(2.0 * x.cos())),
            (absent, true, Err(FORWARD_MODE_REJECTION), Ok(3.0 * x.cos())),
            (explicit, true, Ok(2.0 * x.cos()), Ok(3.0 * x.cos())),
            (derived, true, Ok(x.cos()), Ok(3.0 * x.cos())),
        ] {
            let operation = ArrayComposite::from_rule_regions(jvp_rule, has_vjp_rule);
            let regions = sin_regions(&operation);
            let result = differentiate_at(Array::scalar(x).unwrap()).jvp(Array::scalar(1f64).unwrap(), |x| {
                Ok(x.context()
                    .bind(ArrayOperation::Composite(operation.clone()), regions.clone(), std::slice::from_ref(&x))?
                    .remove(0))
            });
            match tangent {
                Ok(tangent) => assert_eq!(
                    result,
                    Ok((Array::scalar(x.sin()).unwrap(), Array::scalar(tangent).unwrap())),
                    "{jvp_rule:?} {has_vjp_rule}",
                ),
                Err(expected) => assert!(
                    matches!(
                        result,
                        Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                            if message == expected,
                    ),
                    "{jvp_rule:?} {has_vjp_rule}",
                ),
            }
            let result = differentiate_at(Array::scalar(x).unwrap())
                .vjp(|x| {
                    Ok(x.context()
                        .bind(ArrayOperation::Composite(operation.clone()), regions.clone(), std::slice::from_ref(&x))?
                        .remove(0))
                })
                .and_then(|(value, pullback)| Ok((value, pullback.apply_materialized(Array::scalar(1f64).unwrap())?)));
            match gradient {
                Ok(gradient) => assert_eq!(
                    result,
                    Ok((Array::scalar(x.sin()).unwrap(), Array::scalar(gradient).unwrap())),
                    "{jvp_rule:?} {has_vjp_rule}",
                ),
                Err(expected) => assert!(
                    matches!(
                        result,
                        Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                            if message == expected,
                    ),
                    "{jvp_rule:?} {has_vjp_rule}",
                ),
            }
        }

        // Higher order derivatives compose with both a derived JVP, whose second derivative is `-sin(x)`, and with
        // forward differentiation of reverse mode rules, whose tripled backward rule makes it `-3 sin(x)`.
        for (jvp_rule, has_vjp_rule, expected) in [(derived, false, -x.sin()), (explicit, true, -3.0 * x.sin())] {
            let operation = ArrayComposite::from_rule_regions(jvp_rule, has_vjp_rule);
            let regions = sin_regions(&operation);
            let (_, second_derivative) = differentiate_at(Array::scalar(x).unwrap())
                .jvp(Array::scalar(1f64).unwrap(), |x| {
                    Ok(differentiate_at(x)
                        .gradient(|y| {
                            let operation = ArrayOperation::Composite(operation.clone());
                            y.context().bind(operation, regions.clone(), std::slice::from_ref(&y)).unwrap().remove(0)
                        })
                        .unwrap())
                })
                .unwrap();
            assert_eq!(second_derivative, Array::scalar(expected).unwrap(), "{jvp_rule:?} {has_vjp_rule}");
        }
    }

    #[test]
    fn test_composite_differentiation_jvp_rule() {
        // The custom rule doubles the true derivative, which proves that it governs forward mode differentiation.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        let regions = sin_regions(&operation);
        let operation = ArrayOperation::Composite(operation);
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).jvp(Array::scalar(1.0).unwrap(), |x| {
                Ok(x.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&x))?.remove(0))
            }),
            Ok((Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(2.0 * 0.7f64.cos()).unwrap())),
        );

        // Reverse mode transposes the linearized custom rule, so the doubled derivative carries over.
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).value_and_gradient(|x| {
                x.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&x)).unwrap().remove(0)
            }),
            Ok((Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(2.0 * 0.7f64.cos()).unwrap())),
        );

        // The rule replays the user program as plain primitive operations, so every composition of forward and reverse
        // mode differentiates those operations. The first derivative is the doubled `2 cos(x)`, and so the second
        // derivative is `-2 sin(x)`, for reverse over reverse, forward over reverse, reverse over forward, and forward
        // over forward mode.
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).value_and_gradient(|x| {
                differentiate_at(x)
                    .gradient(|y| {
                        y.context()
                            .bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))
                            .unwrap()
                            .remove(0)
                    })
                    .unwrap()
            }),
            Ok((Array::scalar(2.0 * 0.7f64.cos()).unwrap(), Array::scalar(-2.0 * 0.7f64.sin()).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).jvp(Array::scalar(1.0).unwrap(), |x| {
                Ok(differentiate_at(x)
                    .gradient(|y| {
                        y.context()
                            .bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))
                            .unwrap()
                            .remove(0)
                    })
                    .unwrap())
            }),
            Ok((Array::scalar(2.0 * 0.7f64.cos()).unwrap(), Array::scalar(-2.0 * 0.7f64.sin()).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).value_and_gradient(|x| {
                let direction = x.context().lift(Array::scalar(1.0).unwrap()).unwrap();
                differentiate_at(x)
                    .jvp(direction, |y| {
                        Ok(y.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))?.remove(0))
                    })
                    .unwrap()
                    .1
            }),
            Ok((Array::scalar(2.0 * 0.7f64.cos()).unwrap(), Array::scalar(-2.0 * 0.7f64.sin()).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).jvp(Array::scalar(1.0).unwrap(), |x| {
                let direction = x.context().lift(Array::scalar(1.0).unwrap())?;
                Ok(differentiate_at(x)
                    .jvp(direction, |y| {
                        Ok(y.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))?.remove(0))
                    })
                    .unwrap()
                    .1)
            }),
            Ok((Array::scalar(2.0 * 0.7f64.cos()).unwrap(), Array::scalar(-2.0 * 0.7f64.sin()).unwrap())),
        );

        // The pullback is linear in its seed, so its derivative with respect to the seed is the custom coefficient
        // `2 cos(x)`.
        assert_eq!(
            differentiate_at(Array::scalar(3.0).unwrap()).jvp(Array::scalar(1.0).unwrap(), |seed| {
                let input = seed.context().lift(Array::scalar(0.7).unwrap())?;
                let (_, pullback) = differentiate_at(input)
                    .vjp(|y| {
                        Ok(y.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))?.remove(0))
                    })
                    .unwrap();
                pullback.apply_materialized(seed)
            }),
            Ok((Array::scalar(2.0 * 0.7f64.cos() * 3.0).unwrap(), Array::scalar(2.0 * 0.7f64.cos()).unwrap())),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_re_transposition() {
        // The pullback of a JVP rule transposes the ordinary linear operations of the linearized rule, so transposing
        // it again restores the tangent map.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Explicit, false);
        let program = composite_call_program(
            ArrayOperation::Composite(operation.clone()),
            sin_regions(&operation),
            vec![ArrayType::scalar(DataType::F64)],
        );
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = sin %0
                    %2:f64[] = cos %0
                    %3:f64[] = const 2.0
                    %4:f64[] = mul %3 %2
                in (%1, %4)
            "}
            .trim_end(),
        );
        let residuals = linearization.primal().interpret(vec![Array::scalar(0.7).unwrap()]).unwrap();
        let pullback = linearization.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(pullback.to_string(), linearization.tangent().to_string());
        let re_transposed = pullback.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(re_transposed.to_string(), linearization.tangent().to_string());
        assert_eq!(
            re_transposed.interpret(vec![Array::scalar(1.0).unwrap(), residuals[1].clone()]),
            Ok(vec![Array::scalar(2.0 * 0.7f64.cos()).unwrap()]),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_local_reference_state() {
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let regions = custom_jvp_regions_with_reference_state(&scalar_type);

        // A custom derivative rule may allocate and use local reference state. The rule is replayed directly when it
        // consumes the active input, so its state executes like any other primitive operation of the identity rule.
        assert_eq!(
            differentiate_at(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())).jvp(
                ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                |input| {
                    let operation = ArrayIrOperation::Composite(CompositeOperation::from_rule_regions(
                        CompositeJvpRule::Explicit,
                        false,
                    ));
                    Ok(input.context().bind(operation, regions.clone(), std::slice::from_ref(&input))?.remove(0))
                },
            ),
            Ok((
                ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
            )),
        );

        // A lifted input has a structural zero tangent. An assertion in the rule makes replay observable, because
        // returning the primal with a zero tangent without running the rule would incorrectly succeed.
        let mut rule = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = rule.add_input(scalar_type.clone());
        let tangent = rule.add_input(scalar_type);
        let predicate = rule.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        rule.add_instruction(AssertOperation::new("zero-tangent rule was replayed"), Vec::new(), vec![predicate], None)
            .unwrap();
        let outputs = rule.splice_program(&regions[1], &[input, tangent]).unwrap();
        let rule = rule.build(outputs, vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        assert!(matches!(
            differentiate_at(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())).jvp(
                ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                |input| {
                    let lifted = input.context().lift(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()))?;
                    let operation = ArrayIrOperation::Composite(CompositeOperation::from_rule_regions(
                        CompositeJvpRule::Explicit,
                        false,
                    ));
                    Ok(input.context().bind(operation, vec![regions[0].clone(), rule], &[lifted])?.remove(0))
                },
            ),
            Err(DifferentiationError::Program(error))
                if error.downcast_custom::<AssertionError>()
                    == Some(&AssertionError::Failed {
                        message: "zero-tangent rule was replayed".to_owned(),
                        observations: vec![],
                    }),
        ));
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_staged_local_reference_state() {
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let program = composite_call_program(
            ArrayIrOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            custom_jvp_regions_with_reference_state(&scalar_type),
            vec![scalar_type],
        );

        // The entry region is pure because the state lives in the dormant rule region. Forward mode replays that rule
        // when it fires on the live tangent, so the fused program stages the rule's local allocation and read, which
        // execute like any other primitive operations of the identity rule.
        assert!(program.effects().classes().is_empty());
        let jvp = program.jvp().unwrap();
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:ref<f32[]> = reference_new %0
                    %3:f32[] = reference_read %2
                in (%3, %1)
            "}
            .trim_end(),
        );
        assert!(jvp.entry_region_ref().contains_effect_in_closure(EffectClass::OrderedState));
        let inputs = vec![
            ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
            ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()),
        ];
        assert_eq!(jvp.interpret(inputs.clone()), Ok(inputs));
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_nested_local_reference_state() {
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let input = DifferentiationDual::new(
            ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
            ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
        )
        .unwrap();

        // A rule region may allocate and use local reference state inside a dormant nested rule. The rule is replayed
        // directly, because the driver makes recursive differentiation an assertion failure, so its state executes like
        // any other primitive operation and the identity rule yields the identity dual.
        let jvp = nested_composite_state_program(&scalar_type, true);
        assert!(jvp.entry_region_ref().contains_effect_in_closure(EffectClass::OrderedState));
        let driver =
            ReferenceRuleDifferentiationDriver { programs: vec![array_ir_identity_program(&scalar_type), jvp] };
        let outputs = ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
            .jvp(&DifferentiationContext::fused(EagerArrayIrContext::new()), &driver, std::slice::from_ref(&input))
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        assert!(matches!(
            outputs[0].tangent(),
            MaybeZero::Value(ArrayIrValue::Array(tangent)) if tangent == &Array::scalar(1.0f32).unwrap(),
        ));
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_plumbing_references() {
        // The primal `f(counters..., x) = { counters += x; x }` and the JVP rule
        // `jvp(counters..., x, ẋ) = { counters += x; (x, ẋ) }` take `counter_count` leading `ref<f32[]>` counters, so
        // that replaying either region is observable through the counters.
        let regions = |counter_count: usize| {
            let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
            let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
            let mut primal = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let counters = (0..counter_count).map(|_| primal.add_input(reference_type.clone())).collect::<Vec<_>>();
            let x = primal.add_input(scalar_type.clone());
            for counter in counters {
                primal
                    .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![counter, x], None)
                    .unwrap();
            }
            let primal = primal
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![x],
                    vec![Placeholder; counter_count + 1],
                    vec![Placeholder],
                )
                .unwrap();
            let mut jvp = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let counters = (0..counter_count).map(|_| jvp.add_input(reference_type.clone())).collect::<Vec<_>>();
            let x = jvp.add_input(scalar_type.clone());
            let tangent = jvp.add_input(scalar_type);
            for counter in counters {
                jvp.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![counter, x], None).unwrap();
            }
            let jvp = jvp
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![x, tangent],
                    vec![Placeholder; counter_count + 2],
                    vec![Placeholder; 2],
                )
                .unwrap();
            vec![primal, jvp]
        };
        let context = DifferentiationContext::fused(EagerArrayIrContext::new());
        let driver = ReferenceRuleDifferentiationDriver { programs: regions(1) };

        // The plumbing counter reaches the replayed rule as the same reference and is mutated by it. Its live tangent
        // reference is left untouched, because the rule declares no derivative through the state it denotes.
        let counter = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let counter_tangent = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let inputs = [
            DifferentiationDual::new(
                ArrayIrValue::Reference(counter.clone()),
                ArrayIrValue::Reference(counter_tangent.clone()),
            )
            .unwrap(),
            DifferentiationDual::new(
                ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()),
                ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
            )
            .unwrap(),
        ];
        let outputs = ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
            .with_non_differentiated_count(1)
            .unwrap()
            .jvp(&context, &driver, &inputs)
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        assert!(matches!(
            outputs[0].tangent(),
            MaybeZero::Value(ArrayIrValue::Array(tangent)) if tangent == &Array::scalar(1.0f32).unwrap(),
        ));
        assert_eq!(counter.read(), Ok(Array::scalar(3.0f32).unwrap()));
        assert_eq!(counter_tangent.read(), Ok(Array::scalar(0.0f32).unwrap()));

        // A reference input that is also bound at another input position is rejected before either rule region runs.
        let aliased = [
            inputs[0].clone(),
            DifferentiationDual::new_with_zero_tangent(ArrayIrValue::Reference(counter.clone())).unwrap(),
            inputs[1].clone(),
        ];
        let aliasing_driver = ReferenceRuleDifferentiationDriver { programs: regions(2) };
        assert!(matches!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                .with_non_differentiated_count(2)
                .unwrap()
                .jvp(&context, &aliasing_driver, &aliased),
            Err(DifferentiationError::Program(ProgramError::InvalidArgument { message }))
                if message == "input 1 and input 0 bind the same reference allocation",
        ));
        assert_eq!(counter.read(), Ok(Array::scalar(3.0f32).unwrap()));

        // A reference input in the differentiated segment is rejected before the rule is replayed as well.
        assert!(matches!(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                .jvp(&context, &driver, &inputs),
            Err(DifferentiationError::Program(ProgramError::Type(error)))
                if error == TypeError::invalid(
                    "`composite` accepts reference inputs only in its leading non-differentiated segment; \
                     move input 0 of type `ref<f32[]>` before the differentiated inputs"
                        .to_string(),
                ),
        ));
        assert_eq!(counter.read(), Ok(Array::scalar(3.0f32).unwrap()));
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_dormant_assertions() {
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut primal = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = primal.add_input(scalar_type.clone());
        let primal = primal.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut rule = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = rule.add_input(scalar_type.clone());
        let tangent = rule.add_input(scalar_type.clone());
        let zero = rule.add_constant(Array::scalar(0.0f32).unwrap());
        let predicate = rule
            .add_instruction(
                CompareOperation::new(ComparisonDirection::GreaterThan),
                Vec::new(),
                vec![input, zero],
                None,
            )
            .unwrap()[0];
        rule.add_instruction(
            AssertOperation::new("custom derivative requires positive input").with_labels(vec!["input".to_owned()]),
            Vec::new(),
            vec![predicate, input],
            None,
        )
        .unwrap();
        let rule = rule
            .build::<Vec<Array>, Vec<Array>>(vec![input, tangent], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let program = composite_call_program(
            CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false),
            vec![primal, rule],
            vec![scalar_type],
        );

        // Dormant derivative rules contribute no execution effects to the primal call and do not run when it is
        // interpreted.
        assert_eq!(program.effects().classes(), EffectClasses::NONE);
        assert_eq!(program.interpret(vec![Array::scalar(-1.0f32).unwrap()]), Ok(vec![Array::scalar(-1.0f32).unwrap()]));

        // Differentiation replays the rule, which stages its assertion into the differentiated program.
        let differentiated = program.jvp().unwrap();
        assert_eq!(differentiated.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(
            differentiated.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = const 0.0
                    %3:bool[] = compare [direction=GreaterThan] %0 %2
                    () = assert [message=\"custom derivative requires positive input\", labels=[\"input\"]] %3 %0
                in (%0, %1)
            "}
            .trim_end(),
        );
        assert_eq!(
            differentiated.interpret(vec![Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()]),
            Ok(vec![Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()]),
        );
        let error = differentiated
            .interpret(vec![Array::scalar(-1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()])
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<AssertionError>(),
            Some(&AssertionError::Failed {
                message: "custom derivative requires positive input".to_owned(),
                observations: vec![("input".to_owned(), "-1".to_owned())],
            }),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_linearization_fresh_tangent_state() {
        // Linearization hoists the pure coefficient of the rule into the primal program as a residual, while the
        // tangent program allocates a fresh accumulator on every application. Repeated applications therefore neither
        // reuse accumulated state nor access an accumulator that an earlier application consumed, whether the rule
        // reads the accumulator or consumes it with a freeze. Reverse mode rules do not change this, because forward
        // mode linearization never consults them.
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        for (consume, has_vjp_rule) in [(false, false), (true, false), (false, true), (true, true)] {
            let endpoint = if consume { "reference_freeze" } else { "reference_read" };
            let mut regions = stateful_square_regions(consume);
            if has_vjp_rule {
                let mut forward = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let x = forward.add_input(scalar_type.clone());
                let square = forward
                    .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![x, x], None)
                    .unwrap()[0];
                regions.push(forward.build(vec![square], vec![Placeholder], vec![Placeholder]).unwrap());
                let mut backward = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let seed = backward.add_input(scalar_type.clone());
                regions.push(backward.build(vec![seed], vec![Placeholder], vec![Placeholder]).unwrap());
            }
            let program = composite_call_program(
                ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, has_vjp_rule),
                regions,
                vec![scalar_type.clone()],
            );
            let linearization = program.linearize().unwrap();
            assert_eq!(linearization.residual_count(), 1);
            assert_eq!(
                linearization.primal().to_string(),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = add %0 %0
                        %2:f32[] = mul %0 %0
                    in (%2, %1)
                "}
                .trim_end(),
            );
            assert_eq!(
                linearization.tangent().to_string(),
                indoc! {"
                    lambda %0:f32[], %1:f32[] .
                    let %2:f32[] = const 0.0
                        %3:ref<f32[]> = reference_new %2
                        %4:f32[] = mul %1 %0
                        () = reference_add_update %3 %4
                        %5:f32[] = reference_read %3
                    in (%5)
                "}
                .trim_end()
                .replace("reference_read", endpoint),
            );
            let primals =
                linearization.primal().interpret(vec![ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())]).unwrap();
            assert_eq!(
                primals,
                vec![
                    ArrayIrValue::Array(Array::scalar(9.0f32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()),
                ],
            );
            assert_eq!(
                linearization
                    .tangent()
                    .interpret(vec![ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()), primals[1].clone()]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(12.0f32).unwrap())]),
            );
            assert_eq!(
                linearization
                    .tangent()
                    .interpret(vec![ArrayIrValue::Array(Array::scalar(5.0f32).unwrap()), primals[1].clone()]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(30.0f32).unwrap())]),
            );
            assert_eq!(
                linearization
                    .tangent()
                    .interpret(vec![ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()), primals[1].clone()]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(12.0f32).unwrap())]),
            );
        }
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_linearization_stateful_scan() {
        let vector: ArrayIrType = ArrayType::new_static(DataType::F32, [3]).into();
        let regions = stateful_square_regions(false)
            .into_iter()
            .map(|body| {
                // Inline the existing rule into the explicit scan body, retaining its instructions and effects.
                let mut indexed_body = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                indexed_body.add_input(ArrayType::scalar(DataType::I64).into());
                let body_inputs =
                    body.input_types().iter().map(|r#type| indexed_body.add_input(r#type.clone())).collect::<Vec<_>>();
                let outputs = indexed_body.splice_program(&body, &body_inputs).unwrap();
                let output_count = outputs.len();
                let body = indexed_body
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        outputs,
                        vec![Placeholder; 1 + body_inputs.len()],
                        vec![Placeholder; output_count],
                    )
                    .unwrap();
                composite_call_program(ScanOperation::new(0, 3), vec![body], vec![vector.clone(); body_inputs.len()])
            })
            .collect::<Vec<_>>();
        let program = composite_call_program(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false),
            regions,
            vec![vector],
        );

        // The fused rule is partitioned inside the scan. The known coefficient becomes a stacked residual, while the
        // tangent scan keeps the accumulator lifecycle.
        let linearization = program.linearize().unwrap();
        assert_eq!(linearization.residual_count(), 1);
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f32[3] .
                let %1:f32[3], %2:f32[3] = scan [carry_count=0, iteration_count=3, reverse=false] %0 [
                    body={
                        lambda %0:i64[], %1:f32[] .
                        let %2:f32[] = add %1 %1
                            %3:f32[] = mul %1 %1
                        in (%3, %2)
                    },
                ]
                in (%1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f32[3], %1:f32[3] .
                let %2:f32[3] = scan [carry_count=0, iteration_count=3, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f32[], %2:f32[] .
                        let %3:f32[] = const 0.0
                            %4:ref<f32[]> = reference_new %3
                            %5:f32[] = mul %2 %1
                            () = reference_add_update %4 %5
                            %6:f32[] = reference_read %4
                        in (%6)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        let primals = linearization
            .primal()
            .interpret(vec![ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap())])
            .unwrap();
        assert_eq!(
            primals,
            vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 4.0, 9.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![2.0f32, 4.0, 6.0]).unwrap()),
            ],
        );
        assert_eq!(
            linearization
                .tangent()
                .interpret(vec![ArrayIrValue::Array(Array::vector(vec![2.0f32; 3]).unwrap()), primals[1].clone()]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4.0f32, 8.0, 12.0]).unwrap())]),
        );
        assert_eq!(
            linearization
                .tangent()
                .interpret(vec![ArrayIrValue::Array(Array::vector(vec![5.0f32; 3]).unwrap()), primals[1].clone()]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![10.0f32, 20.0, 30.0]).unwrap())]),
        );
        assert_eq!(
            linearization
                .tangent()
                .interpret(vec![ArrayIrValue::Array(Array::vector(vec![2.0f32; 3]).unwrap()), primals[1].clone()]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4.0f32, 8.0, 12.0]).unwrap())]),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_linearization_nested_aliased_reference_carries() {
        // Nested partitioning of the rule must retain the alias between a known reference and an unknown reference
        // that a scan updates, either directly as a whole root carry or through its iteration index as an indexed
        // view of a stacked root.
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        for scanned_view in [false, true] {
            let referent_type =
                if scanned_view { ArrayType::new_static(DataType::F32, [2]) } else { ArrayType::scalar(DataType::F32) };
            let reference_type = ArrayIrType::Reference(ReferenceType::new(referent_type));
            let initial =
                if scanned_view { Array::vector(vec![0.0f32; 2]).unwrap() } else { Array::scalar(0.0f32).unwrap() };
            let expected_state =
                if scanned_view { Array::vector(vec![3.0f32; 2]).unwrap() } else { Array::scalar(6.0f32).unwrap() };
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let reference = branch.add_input(reference_type.clone());
            let branch = branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![reference],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();

            // The body receives the same whole root reference through a known carry and an unknown input. The unknown
            // input is either another carry or a stacked reference indexed by the body's iteration input. Each
            // iteration updates through the unknown input, then reads the root through the known carry.
            let mut body = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let index = body.add_input(ArrayType::scalar(DataType::I64).into());
            let known_reference = body.add_input(reference_type.clone());
            let increment = body.add_input(scalar_type.clone());
            let unknown_root = body.add_input(reference_type.clone());
            let (transforms, inputs) = if scanned_view {
                (
                    vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }],
                    vec![unknown_root, increment, index],
                )
            } else {
                (Vec::new(), vec![unknown_root, increment])
            };
            body.add_instruction(
                ReferenceAddUpdateOperation::new().with_transforms(transforms),
                Vec::new(),
                inputs,
                None,
            )
            .unwrap();
            let read = body
                .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![known_reference], None)
                .unwrap()[0];
            let read = if scanned_view {
                body.add_instruction(
                    ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                    Vec::new(),
                    vec![read],
                    None,
                )
                .unwrap()[0]
            } else {
                read
            };
            let body_outputs =
                if scanned_view { vec![known_reference, read] } else { vec![known_reference, read, unknown_root] };
            let carry_count = body_outputs.len();
            let body = body
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    body_outputs,
                    vec![Placeholder; 4],
                    vec![Placeholder; carry_count],
                )
                .unwrap();

            let mut rule = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let reference = rule.add_input(reference_type.clone());
            let primal = rule.add_input(scalar_type.clone());
            let tangent = rule.add_input(scalar_type.clone());
            let zero = rule.add_constant(ArrayIrValue::Array(Array::scalar(0.0f32).unwrap()));
            let predicate = rule
                .add_instruction(
                    ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::GreaterThan)),
                    Vec::new(),
                    vec![tangent, zero],
                    None,
                )
                .unwrap()[0];
            let branch = rule.import_program(branch);
            let alias = rule
                .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate, reference], None)
                .unwrap()[0];
            let body = rule.import_program(body);
            let outputs = rule
                .add_instruction(ScanOperation::new(carry_count, 2), vec![body], vec![reference, tangent, alias], None)
                .unwrap()
                .to_vec();
            let rule = rule
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![primal, outputs[1]],
                    vec![Placeholder; 3],
                    vec![Placeholder; 2],
                )
                .unwrap();
            let reference = ArrayReference::new(initial.clone());
            assert_eq!(
                rule.interpret(vec![
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()),
                ]),
                Ok(vec![
                    ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                    ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()),
                ]),
            );
            assert_eq!(reference.read(), Ok(expected_state.clone()));

            // The condition's predicate depends on the tangent, which makes its forwarded reference unknown even
            // though canonical provenance still ties it to the known reference.
            let mut primal = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            primal.add_input(reference_type.clone());
            let input = primal.add_input(scalar_type.clone());
            let primal = primal
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![input],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap();
            let program = composite_call_program(
                ArrayIrComposite::from_rule_regions(CompositeJvpRule::Explicit, false)
                    .with_non_differentiated_count(1)
                    .unwrap(),
                vec![primal, rule],
                vec![reference_type, scalar_type.clone()],
            );
            let linearization = program.entry_region_ref().linearize(&[1]).unwrap();
            let reference = ArrayReference::new(initial);
            let mut primals = linearization
                .primal()
                .interpret(vec![
                    ArrayIrValue::Reference(reference.clone()),
                    ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
                ])
                .unwrap();
            assert_eq!(primals.remove(0), ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
            let mut tangents = vec![ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())];
            tangents.extend(primals);
            assert_eq!(
                linearization.tangent().interpret(tangents),
                Ok(vec![ArrayIrValue::Array(Array::scalar(6.0f32).unwrap())]),
            );
            assert_eq!(reference.read(), Ok(expected_state));
        }
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_zero_tangent_outputs() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(scalar_type.clone());
        builder.add_input(scalar_type.clone());
        let zero = builder.add_constant(Array::scalar(0.0).unwrap());
        let rule = builder.build(vec![input, zero], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        let mut primal = ProgramBuilder::new();
        let input = primal.add_input(scalar_type.clone());
        let primal = primal.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let operation =
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false));
        let regions = vec![primal, rule];
        let program = composite_call_program(operation.clone(), regions.clone(), vec![scalar_type]);

        // A constant zero is a valid linear tangent map. Program linearization must preserve its output arity even
        // though it needs neither the primal input nor any tangent input to produce the result.
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = zero [type=f64[]]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                in (%0)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 0);
        assert_eq!(
            linearization.tangent().interpret(vec![Array::scalar(7.0).unwrap()]),
            Ok(vec![Array::scalar(0.0).unwrap()]),
        );

        // Value linearization and reverse mode use the same custom rule boundary.
        let (_, pushforward) = differentiate_at(Array::scalar(2.0).unwrap())
            .linearize(|input| {
                Ok(input.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&input))?.remove(0))
            })
            .unwrap();
        assert_eq!(pushforward.apply(Array::scalar(7.0).unwrap()), Ok(Array::scalar(0.0).unwrap()));
        let gradient = differentiate_at(Array::scalar(2.0).unwrap()).gradient(|input| {
            input.context().bind(operation, regions, std::slice::from_ref(&input)).unwrap().remove(0)
        });
        assert_eq!(gradient, Ok(Array::scalar(0.0).unwrap()));
    }

    #[test]
    fn test_composite_differentiation_jvp_rule_rejects_known_tangent_outputs() {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation =
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false));

        // A constant non-zero tangent ignores the input tangent and is not a linear map.
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(scalar_type.clone());
        builder.add_input(scalar_type.clone());
        let output = builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let tangent = builder.add_constant(Array::scalar(1.0).unwrap());
        let rule = builder.build(vec![output, tangent], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        let regions = vec![sin_program(&scalar_type), rule];
        let expected = "linearization produced a known tangent output; differentiation rules must represent \
                        input-independent zero tangents structurally";

        // Program linearization rejects the malformed rule rather than silently replacing its constant tangent with
        // zero.
        let program = composite_call_program(operation.clone(), regions.clone(), vec![scalar_type.clone()]);
        assert!(matches!(
            program.linearize(),
            Err(DifferentiationError::Program(ProgramError::MalformedProgram(message))) if message == expected,
        ));

        // Value linearization enforces the same rule contract before exposing a reusable pushforward.
        assert!(matches!(
            differentiate_at(Array::scalar(2.0).unwrap())
                .linearize(|input| Ok(input.context().bind(operation, regions, std::slice::from_ref(&input))?.remove(0))),
            Err(DifferentiationError::Program(ProgramError::MalformedProgram(message))) if message == expected,
        ));
    }

    #[test]
    fn test_composite_differentiation_jvp_from_primal_linearization() {
        // Reusable linearization partitions a derived JVP like the primal region's own derivative. The primal program
        // saves `cos(x)` and the tangent program applies it.
        let operation = CompositeOperation::from_rule_regions(CompositeJvpRule::Derived, false);
        let program = composite_call_program(
            ArrayOperation::Composite(operation.clone()),
            sin_regions(&operation),
            vec![ArrayType::scalar(DataType::F64)],
        );
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = sin %0
                    %2:f64[] = cos %0
                in (%1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 1);
        let primals = linearization.primal().interpret(vec![Array::scalar(0.7f64).unwrap()]).unwrap();
        assert_eq!(primals, vec![Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(0.7f64.cos()).unwrap()]);
        assert_eq!(
            linearization.tangent().interpret(vec![Array::scalar(2f64).unwrap(), primals[1].clone()]),
            Ok(vec![Array::scalar(2.0 * 0.7f64.cos()).unwrap()]),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_from_primal_structural_zero_tangents() {
        // The primal maps `(x, y)` to `(sin(x), sin(y))` and only `x` has a live tangent, so the second output depends
        // on no live tangent and keeps a structural zero tangent, which lets linearization succeed.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let inputs = (0..2).map(|_| builder.add_input(scalar_type.clone())).collect::<Vec<_>>();
            let outputs = inputs
                .iter()
                .map(|&input| builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None).unwrap()[0])
                .collect::<Vec<_>>();
            builder
                .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let operation = CompositeOperation::from_rule_regions(CompositeJvpRule::Derived, false);
        let program = composite_call_program(
            ArrayOperation::Composite(operation),
            vec![primal],
            vec![scalar_type.clone(), scalar_type],
        );
        let linearization = program.linearize_with_respect_to(&[0]).unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                    %3:f64[] = zero [type=f64[]]
                in (%2, %3)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = sin %0
                    %3:f64[] = cos %0
                    %4:f64[] = sin %1
                in (%2, %4, %3)
            "}
            .trim_end(),
        );
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![Array::scalar(0.7f64).unwrap(), Array::scalar(1.1f64).unwrap()])
            .unwrap();
        let residuals = primal_outputs.split_off(2);
        assert_eq!(primal_outputs, vec![Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(1.1f64.sin()).unwrap()]);
        let mut tangent_inputs = vec![Array::scalar(2f64).unwrap()];
        tangent_inputs.extend(residuals);
        assert_eq!(
            linearization.tangent().interpret(tangent_inputs),
            Ok(vec![Array::scalar(2.0 * 0.7f64.cos()).unwrap(), Array::scalar(0f64).unwrap()]),
        );
    }

    #[test]
    fn test_composite_differentiation_jvp_from_primal_non_differentiated_inputs() {
        // A derived JVP differentiates only with respect to the differentiated inputs, while the leading
        // non-differentiated input `p` of `f(p, x) = p * sin(x)` parameterizes the derivative `p * cos(x)`.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::new();
            let parameter = builder.add_input(scalar_type.clone());
            let x = builder.add_input(scalar_type.clone());
            let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
            let output =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![parameter, sine], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let operation = ArrayOperation::Composite(
            CompositeOperation::from_rule_regions(CompositeJvpRule::Derived, false)
                .with_non_differentiated_count(1)
                .unwrap(),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.5f64).unwrap()).jvp(Array::scalar(1f64).unwrap(), |x| {
                let parameter = x.context().lift(Array::scalar(3f64).unwrap())?;
                Ok(x.context().bind(operation.clone(), vec![primal.clone()], &[parameter, x.clone()])?.remove(0))
            }),
            Ok((Array::scalar(3.0 * 0.5f64.sin()).unwrap(), Array::scalar(3.0 * 0.5f64.cos()).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.5f64).unwrap()).value_and_gradient(|x| {
                let parameter = x.context().lift(Array::scalar(3f64).unwrap()).unwrap();
                x.context()
                    .bind(operation.clone(), vec![primal.clone()], &[parameter, x.clone()])
                    .unwrap()
                    .remove(0)
            }),
            Ok((Array::scalar(3.0 * 0.5f64.sin()).unwrap(), Array::scalar(3.0 * 0.5f64.cos()).unwrap())),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule() {
        // The custom backward rule triples the true gradient, which proves that it governs reverse mode
        // differentiation.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        let regions = sin_regions(&operation);
        let operation = ArrayOperation::Composite(operation);
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).value_and_gradient(|x| {
                x.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&x)).unwrap().remove(0)
            }),
            Ok((Array::scalar(0.7f64.sin()).unwrap(), Array::scalar(3.0 * 0.7f64.cos()).unwrap())),
        );

        // The backward rule is inlined into the pullback as ordinary operations. Its tripled cosine is differentiable
        // with respect to the primal through the saved residual, so both reverse over reverse and forward over reverse
        // mode give `-3 sin(x)` while preserving the custom first derivative, without executing the tangent carrier of
        // the original call.
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).value_and_gradient(|x| {
                differentiate_at(x)
                    .gradient(|y| {
                        y.context()
                            .bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))
                            .unwrap()
                            .remove(0)
                    })
                    .unwrap()
            }),
            Ok((Array::scalar(3.0 * 0.7f64.cos()).unwrap(), Array::scalar(-3.0 * 0.7f64.sin()).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::scalar(0.7).unwrap()).jvp(Array::scalar(1.0).unwrap(), |x| {
                Ok(differentiate_at(x)
                    .gradient(|y| {
                        y.context()
                            .bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))
                            .unwrap()
                            .remove(0)
                    })
                    .unwrap())
            }),
            Ok((Array::scalar(3.0 * 0.7f64.cos()).unwrap(), Array::scalar(-3.0 * 0.7f64.sin()).unwrap())),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_rejects_reverse_over_forward() {
        // Reverse differentiation of a directional derivative first applies forward mode to the call, which has only
        // reverse mode rules, so it is rejected with the same diagnostic as immediate forward mode.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        let regions = sin_regions(&operation);
        let operation = ArrayOperation::Composite(operation);
        assert!(matches!(
            differentiate_at(Array::scalar(2.0).unwrap()).vjp(|x| {
                let direction = x.context().lift(Array::scalar(1.0).unwrap())?;
                Ok(differentiate_at(x)
                    .jvp(direction, |y| {
                        Ok(y.context().bind(operation.clone(), regions.clone(), std::slice::from_ref(&y))?.remove(0))
                    })?
                    .1)
            }),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == FORWARD_MODE_REJECTION,
        ));
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_reverse_jacobian() {
        // `jacobian_reverse` interprets the pullback with batch stacked cotangent bases, which exercises the batched
        // replay of the custom backward program. The Jacobian of elementwise `sin` with the tripled rule is the
        // diagonal matrix `diag(3 * cos(x))`.
        let vector_type = ArrayType::new_static(DataType::F64, [2]);
        let jacobian = differentiate_at(Array::vector(vec![0.5, 1.0]).unwrap())
            .jacobian_reverse(|x| {
                let operation =
                    ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true));
                let regions = vec![
                    sin_program(&vector_type),
                    sin_forward_program(&vector_type),
                    tripled_sin_backward_program(&vector_type),
                ];
                Ok(x.context().bind(operation, regions, std::slice::from_ref(&x))?.remove(0))
            })
            .unwrap();
        let blocks = jacobian.iter_blocks().collect::<Vec<_>>();
        assert_eq!(blocks.len(), 1);
        assert_eq!(
            blocks[0].value(),
            &Array::matrix(2, 2, vec![3.0 * 0.5f64.cos(), 0.0, 0.0, 3.0 * 1.0f64.cos()]).unwrap(),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_dead_output_extents() {
        // The attached identity rules of `(x: f32[n], y: f32[m]) ↦ (x, y)` save no residuals, so when the call's output
        // `x` is dead, only the seed extents that the carrier captures from the primal outputs name the extent `n` of
        // its zero seed. The backward rule never receives those extents.
        type Builder = ProgramBuilder<ArrayIrValue<Array>, ArrayIrOperation<Array>>;
        let types = ["n", "m"].map(|name| {
            let dimension = DimensionVariable::new(name, DimensionBounds::new(1, Some(8)).unwrap());
            ArrayIrType::from(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(dimension)])))
        });

        // The identity rule optionally asserts that `1` is a valid extent, which gives it an effect.
        let identity = |effectful: bool| {
            let mut builder = Builder::new();
            let inputs = types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
            if effectful {
                let extent = builder.add_constant(Array::scalar(1i32).unwrap().into());
                let variable = DimensionVariable::new("extent", DimensionBounds::new(0, None).unwrap());
                builder
                    .add_instruction(DimensionFromScalarOperation::new(variable.into()), Vec::new(), vec![extent], None)
                    .unwrap();
            }
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    inputs,
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };

        // The program returns the call's output `y`, or its own input `x` when every output of the call is dead.
        let program = |uses_call: bool| {
            let mut builder = Builder::new();
            let primal = builder.import_program(identity(false));
            let forward = builder.import_program(identity(false));
            let backward = builder.import_program(identity(!uses_call));
            let inputs = types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
            let outputs = builder
                .add_instruction(
                    ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true),
                    vec![primal, forward, backward],
                    inputs.clone(),
                    None,
                )
                .unwrap()
                .to_vec();
            let output = if uses_call { outputs[1] } else { inputs[0] };
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let linearize = |uses_call: bool| {
            let linearization = program(uses_call)
                .entry_region_ref()
                .linearize_shared_for_rule(&[0, 1], DifferentiationRule::JvpForTranspose, None)
                .unwrap();
            let pullback = linearization.tangent().transpose_with_respect_to(&[0, 1], &[]).unwrap();
            (linearization.tangent().to_string(), pullback)
        };
        let extent = |name: &str, extent: usize| {
            let variable = DimensionVariable::new(name, DimensionBounds::new(1, Some(8)).unwrap());
            ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(variable), extent).unwrap())
        };

        let (tangent, used) = linearize(true);
        assert_eq!(
            tangent,
            indoc! {"
                lambda %0:f32[n], %1:f32[m], %2:dimension<n ∈ [1, 8)>, %3:dimension<m ∈ [1, 8)> .
                let %4:f32[n], %5:f32[m] = composite_transpose [leading_input_count=2, seed_extent_count=2] \
                %2 %3 %0 %1 [
                    backward={
                        lambda %0:f32[n], %1:f32[m] .
                        in (%0, %1)
                    },
                ]
                in (%5)
            "}
            .trim_end(),
        );
        // The carrier materializes the zero seed of `x` for the backward rule, which forwards it. The cotangent of `x`
        // therefore remains a structural zero, which the dense transposition materializes again at its boundary.
        assert_eq!(
            used.to_string(),
            indoc! {"
                lambda %0:f32[m], %1:dimension<n ∈ [1, 8)>, %2:dimension<m ∈ [1, 8)> .
                let %3:f32[n] = zero [type=f32[n]] %1
                    %4:f32[n] = zero [type=f32[n]] %1
                in (%4, %0)
            "}
            .trim_end(),
        );
        assert_eq!(
            used.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap()),
                extent("n", 2),
                extent("m", 3),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![0.0f32; 2]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap()),
            ]),
        );

        // An effectful backward rule runs even when every seed is dead, so both zero seeds need the seed extents. The
        // rule forwards both seeds, so neither contributes a cotangent. The input `x` receives only the cotangent of
        // its direct use, and the dense transposition materializes the structural zero cotangent of `y` from the seed
        // extent `m`.
        let (_, dead) = linearize(false);
        assert_eq!(
            dead.to_string(),
            indoc! {"
                lambda %0:f32[n], %1:dimension<n ∈ [1, 8)>, %2:dimension<m ∈ [1, 8)> .
                let %3:f32[n] = zero [type=f32[n]] %1
                    %4:f32[m] = zero [type=f32[m]] %2
                    %5:i32[] = const 1
                    %6:dimension<extent ∈ [0, ∞)> = dimension_from_scalar [bounds=[0, ∞)] %5
                    %7:f32[m] = zero [type=f32[m]] %2
                in (%0, %7)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_forwarded_zero_seed() {
        // The backward rule of `(x, y) ↦ (x, y)` returns its seeds as the cotangents of `x` and `y`. When the call's
        // output `x` is dead, its seed is a structural zero that the carrier materializes only because the backward
        // rule takes a value. The cotangent of `x` forwards that seed, so it remains a structural zero instead of
        // crossing the pullback boundary as a materialized value.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let identity = || {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let inputs = vec![builder.add_input(scalar_type.clone()), builder.add_input(scalar_type.clone())];
            builder.build::<Vec<Array>, Vec<Array>>(inputs, vec![Placeholder; 2], vec![Placeholder; 2]).unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let primal = builder.import_program(identity());
        let forward = builder.import_program(identity());
        let backward = builder.import_program(identity());
        let inputs = vec![builder.add_input(scalar_type.clone()), builder.add_input(scalar_type.clone())];
        let outputs = builder
            .add_instruction(
                ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true)),
                vec![primal, forward, backward],
                inputs,
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[1]], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let pullback = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0, 1], DifferentiationRule::JvpForTranspose, None)
            .unwrap()
            .pullback()
            .unwrap();

        // The seed that the carrier materializes for the backward rule stays behind as a dead instruction,
        // but no zero crosses the pullback boundary.
        assert_eq!(pullback.cotangents(), &[TransposedProgramCotangent::Zero, TransposedProgramCotangent::Output]);
        assert_eq!(
            pullback.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = zero [type=f32[]]
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_non_linear_backward_seed() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let identity =
            builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let square =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // A custom backward rule may be non-linear in its seed. Transposition replays its body inline, so further
        // differentiation computes d(seed²)/d(seed) = 6 at seed 3 instead of treating the rule as a linear map.
        let program = composite_call_program(
            ArrayOperation::Composite(ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true)),
            vec![identity.clone(), identity, square],
            vec![ArrayType::scalar(DataType::F64)],
        );
        let linearization = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite_transpose [leading_input_count=0] %0 [
                    backward={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                in (%0)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 0);
        let pullback = linearization.tangent().transpose().unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                in (%1)
            "}
            .trim_end(),
        );
        let derivative = pullback.jvp().unwrap();
        assert_eq!(
            derivative.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %0 %0
                    %3:f64[] = mul %0 %1
                    %4:f64[] = mul %0 %1
                    %5:f64[] = add %3 %4
                in (%2, %5)
            "}
            .trim_end(),
        );
        assert_eq!(pullback.interpret(vec![Array::scalar(3.0).unwrap()]), Ok(vec![Array::scalar(9.0).unwrap()]));
        assert_eq!(
            derivative.interpret(vec![Array::scalar(3.0).unwrap(), Array::scalar(1.0).unwrap()]),
            Ok(vec![Array::scalar(9.0).unwrap(), Array::scalar(6.0).unwrap()]),
        );

        // Transposing the pullback again transposes the backward program's ordinary operations, which requires the
        // backward program to be linear in its seed, so this rule is rejected.
        assert!(matches!(
            pullback.transpose(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message
                    == "operation `mul` does not support transposition for input pattern [left = linear, \
                        right = linear]",
        ));
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_re_transposition() {
        // A backward program that is linear in its seed can be transposed again. The pullback contains the backward
        // program's ordinary operations rather than the carrier, so the result is the forward map `ẋ ↦ 3 cos(x) ẋ` of
        // the custom rule.
        let operation = ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, true);
        let program = composite_call_program(
            ArrayOperation::Composite(operation.clone()),
            sin_regions(&operation),
            vec![ArrayType::scalar(DataType::F64)],
        );
        let linearization = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = composite_transpose [leading_input_count=1] %1 %0 [
                    backward={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = const 3.0
                            %3:f64[] = mul %2 %0
                            %4:f64[] = mul %3 %1
                        in (%4)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = sin %0
                    %2:f64[] = cos %0
                in (%1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 1);
        let residuals = linearization.primal().interpret(vec![Array::scalar(0.7).unwrap()]).unwrap();
        let pullback = linearization.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = const 3.0
                    %3:f64[] = mul %2 %1
                    %4:f64[] = mul %3 %0
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.interpret(vec![Array::scalar(1.0).unwrap(), residuals[1].clone()]),
            Ok(vec![Array::scalar(3.0 * 0.7f64.cos()).unwrap()]),
        );
        let re_transposed = pullback.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(re_transposed.to_string(), pullback.to_string());
        assert_eq!(
            re_transposed.interpret(vec![Array::scalar(1.0).unwrap(), residuals[1].clone()]),
            Ok(vec![Array::scalar(3.0 * 0.7f64.cos()).unwrap()]),
        );
    }

    #[test]
    fn test_composite_differentiation_vjp_rule_nested_local_reference_state() {
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        // Reverse mode replays a forward rule region whose dormant nested custom rule has local state. The replay
        // preserves the nested primal semantics without differentiating the forward region itself.
        let forward = nested_composite_state_program(&scalar_type, false);
        assert!(forward.entry_region_ref().contains_effect_in_closure(EffectClass::OrderedState));
        let program = composite_call_program(
            ArrayIrComposite::from_rule_regions(CompositeJvpRule::Absent, true),
            vec![array_ir_identity_program(&scalar_type), forward, array_ir_identity_program(&scalar_type)],
            vec![scalar_type],
        );
        let linearization = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite_transpose [leading_input_count=0] %0 [
                    backward={
                        lambda %0:f32[] .
                        in (%0)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        in (%0)
                    },
                    jvp={
                        lambda %0:f32[], %1:f32[] .
                        let %2:ref<f32[]> = reference_new %0
                            %3:f32[] = reference_read %2
                        in (%3, %1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let pullback = linearization.pullback().unwrap();
        assert_eq!(
            pullback.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                in (%0)
            "}
            .trim_end(),
        );
        let mut outputs =
            linearization.primal().interpret(vec![ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())]).unwrap();
        let mut inputs = vec![ArrayIrValue::Array(Array::scalar(2.0f32).unwrap())];
        inputs.extend(outputs.split_off(1));
        assert_eq!(outputs, vec![ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())]);
        assert_eq!(pullback.program().interpret(inputs), Ok(vec![ArrayIrValue::Array(Array::scalar(2.0f32).unwrap())]));
    }

    #[test]
    fn test_composite_differentiation_combined_rules_repeated_pullback_effects() {
        // A call over a plumbing counter has a pure JVP rule and an effectful backward rule. Forward mode uses only the
        // JVP rule, so it never executes the backward rule, while every application of a pullback executes the
        // backward rule, and with it its effect, exactly once. The reverse mode rules are
        // `forward(counter, x) = (x², 2x)` and `backward(counter, r, ȳ) = r · ȳ`, where the backward rule also adds
        // one to the counter.
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let mut primal = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        primal.add_input(reference_type.clone());
        let x = primal.add_input(scalar_type.clone());
        let square = primal
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![x, x], None)
            .unwrap()[0];
        let primal = primal.build(vec![square], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let mut jvp = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        jvp.add_input(reference_type.clone());
        let x = jvp.add_input(scalar_type.clone());
        let tangent = jvp.add_input(scalar_type.clone());
        let square =
            jvp.add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![x, x], None).unwrap()[0];
        let coefficient = jvp.add_instruction(AddOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
        let output_tangent = jvp
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![coefficient, tangent], None)
            .unwrap()[0];
        let jvp = jvp.build(vec![square, output_tangent], vec![Placeholder; 3], vec![Placeholder; 2]).unwrap();
        let mut forward = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        forward.add_input(reference_type.clone());
        let x = forward.add_input(scalar_type.clone());
        let square = forward
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![x, x], None)
            .unwrap()[0];
        let residual = forward.add_instruction(AddOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
        let forward = forward.build(vec![square, residual], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        let mut backward = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let counter = backward.add_input(reference_type);
        let residual = backward.add_input(scalar_type.clone());
        let seed = backward.add_input(scalar_type);
        let one = backward.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        backward
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![counter, one], None)
            .unwrap();
        let cotangent = backward
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![residual, seed], None)
            .unwrap()[0];
        let backward = backward.build(vec![cotangent], vec![Placeholder; 3], vec![Placeholder]).unwrap();
        let regions = vec![primal, jvp, forward, backward];
        let operation = ArrayIrOperation::Composite(
            CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, true)
                .with_non_differentiated_count(1)
                .unwrap(),
        );
        let counter = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let counter_tangent = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let inputs = (ArrayIrValue::Reference(counter.clone()), ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        let tangents =
            (ArrayIrValue::Reference(counter_tangent.clone()), ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        assert_eq!(
            differentiate_at(inputs.clone()).jvp(tangents, |(counter, x)| {
                Ok(x.context().bind(operation.clone(), regions.clone(), &[counter, x.clone()])?.remove(0))
            }),
            Ok((
                ArrayIrValue::Array(Array::scalar(9.0f32).unwrap()),
                ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()),
            )),
        );
        assert_eq!(counter.read(), Ok(Array::scalar(0.0f32).unwrap()));
        let (value, pullback) = differentiate_at(inputs)
            .vjp(|(counter, x)| {
                Ok(x.context().bind(operation.clone(), regions.clone(), &[counter, x.clone()])?.remove(0))
            })
            .unwrap();
        assert_eq!(value, ArrayIrValue::Array(Array::scalar(9.0f32).unwrap()));
        assert_eq!(counter.read(), Ok(Array::scalar(0.0f32).unwrap()));
        for application in 1..=3 {
            assert_eq!(
                pullback.apply_with_destinations(
                    CotangentSeed::Value(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())),
                    (CotangentDestination::Ignore, CotangentDestination::Return),
                ),
                Ok((None, Some(MaybeZero::Value(ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()))))),
            );
            assert_eq!(counter.read(), Ok(Array::scalar(application as f32).unwrap()));
        }
    }

    #[test]
    fn test_composite_differentiation_retained_rules() {
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let x = Array::scalar(2f64).unwrap();

        // Forward mode traces and replays the JVP rule once per specialization, never the VJP rules.
        for _ in 0..2 {
            assert_eq!(
                call_jvp(&definition, x.clone(), Array::scalar(1f64).unwrap()),
                Ok((vec![Array::scalar(8f64).unwrap()], vec![Array::scalar(4f64).unwrap()])),
            );
        }
        assert_eq!(counters.counts(), (1, 0, 0));

        // Reverse mode traces the forward rule and specializes the backward rule once, never the JVP rule.
        for seed in [1f64, 3f64] {
            assert_eq!(
                call_vjp(&definition, x.clone(), Array::scalar(seed).unwrap()),
                Ok((vec![Array::scalar(8f64).unwrap()], Array::scalar(8f64 * seed).unwrap())),
            );
        }
        assert_eq!(counters.counts(), (1, 1, 1));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_rule_selection() {
        // Each combination of rules selects exactly the rule that each mode requires, and a missing rule never falls
        // back to differentiating the primal. The explicit JVP rule computes the deliberately wrong tangent `x² ẋ` and
        // the VJP rules compute the deliberately wrong gradient `2 x² ȳ`, while the JVP derived from the primal
        // computes the true tangent `3 x² ẋ`.
        let counters = Arc::new(RuleCounters::default());
        let x = Array::scalar(2f64).unwrap();
        let one = Array::scalar(1f64).unwrap();
        let cube = Array::scalar(8f64).unwrap();

        // A call without any rule rejects both modes, while ordinary execution still runs its primal.
        let definition = CustomRuleRegistration::new(cube_definition(&counters, false, false));
        let no_rule = "cannot differentiate a `composite` call of `cube` that has no derivative rule";
        assert!(matches!(
            call_jvp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message })) if message == no_rule,
        ));
        assert!(matches!(
            call_vjp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message })) if message == no_rule,
        ));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        assert_eq!(program.interpret(vec![x.clone()]), Ok(vec![cube.clone()]));

        // A forward mode rule alone serves both modes, because reverse mode transposes its linearization.
        let definition = CustomRuleRegistration::new(cube_definition(&counters, false, false).with_jvp_from_primal());
        assert_eq!(
            call_jvp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], vec![Array::scalar(12f64).unwrap()])),
        );
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], Array::scalar(12f64).unwrap())),
        );
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        assert_eq!(
            call_jvp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], vec![Array::scalar(4f64).unwrap()])),
        );
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], Array::scalar(4f64).unwrap())),
        );

        // VJP rules alone serve only reverse mode, and they take precedence over any forward mode rule in reverse mode.
        let definition = CustomRuleRegistration::new(cube_definition(&counters, false, true));
        assert!(matches!(
            call_jvp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "cannot apply forward mode differentiation to a `composite` call of `cube` that has \
                               only reverse mode rules; it supports only reverse mode differentiation (e.g., `vjp`, \
                               `value_and_gradient`, or `jacobian_reverse`)",
        ));
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], Array::scalar(8f64).unwrap())),
        );
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        assert_eq!(
            call_jvp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], vec![Array::scalar(4f64).unwrap()])),
        );
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], Array::scalar(8f64).unwrap())),
        );
        let definition = CustomRuleRegistration::new(cube_definition(&counters, false, true).with_jvp_from_primal());
        assert_eq!(
            call_jvp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], vec![Array::scalar(12f64).unwrap()])),
        );
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![cube.clone()], Array::scalar(8f64).unwrap())),
        );

        // Higher order differentiation differentiates the selected rule programs rather than the primal. The JVP
        // derived from the primal has the true second derivative `6 x`, while forward over reverse mode through the
        // backward rule `2 x² ȳ` gives `4 x`.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let second_derivative = |definition: &TestRegistration| {
            differentiate_at(x.clone())
                .jvp(one.clone(), |input| {
                    Ok(differentiate_at(input)
                        .gradient(|input| {
                            let operation = ArrayOperation::Composite(CompositeOperation::new(definition.reference()));
                            input
                                .context()
                                .bind(operation, vec![cube_program(&scalar_type)], std::slice::from_ref(&input))
                                .unwrap()
                                .remove(0)
                        })
                        .unwrap())
                })
                .map(|(_, second_derivative)| second_derivative)
        };
        let definition = CustomRuleRegistration::new(cube_definition(&counters, false, false).with_jvp_from_primal());
        assert_eq!(second_derivative(&definition), Ok(Array::scalar(12f64).unwrap()));
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        assert_eq!(second_derivative(&definition), Ok(Array::scalar(8f64).unwrap()));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_error_timing() {
        let counters = Arc::new(RuleCounters::default());
        let x = Array::scalar(2f64).unwrap();
        let one = Array::scalar(1f64).unwrap();
        let failure = || ProgramError::InvalidArgument { message: "rule failure".to_string() };

        // A failing JVP rule surfaces at the first forward mode request, never during ordinary execution or reverse
        // mode.
        let definition =
            CustomRuleRegistration::new(cube_definition(&counters, false, true).with_jvp(move |_, _| Err(failure())));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        assert_eq!(program.interpret(vec![x.clone()]), Ok(vec![Array::scalar(8f64).unwrap()]));
        assert_eq!(
            call_vjp(&definition, x.clone(), one.clone()),
            Ok((vec![Array::scalar(8f64).unwrap()], Array::scalar(8f64).unwrap())),
        );
        assert_eq!(call_jvp(&definition, x.clone(), one.clone()), Err(DifferentiationError::Program(failure())));

        // A failing forward rule surfaces at the first reverse mode request, while a failing backward rule surfaces
        // only when the first pullback application transposes the carrier.
        let definition = CustomRuleRegistration::new(
            cube_definition(&counters, true, false).with_vjp(move |_| Err(failure()), |_, _| unreachable!()),
        );
        let jvp = Ok((vec![Array::scalar(8f64).unwrap()], vec![Array::scalar(4f64).unwrap()]));
        assert_eq!(call_jvp(&definition, x.clone(), one.clone()), jvp);
        assert_eq!(call_vjp(&definition, x.clone(), one.clone()), Err(DifferentiationError::Program(failure())));
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false).with_vjp(
            |primals| Ok((vec![primals[0].clone() * primals[0].clone() * primals[0].clone()], vec![])),
            move |_, _| Err(failure()),
        ));
        assert_eq!(call_jvp(&definition, x.clone(), one.clone()), jvp);
        let r#type = x.r#type().into_owned();
        let (_, pullback) = TestContext::new()
            .vjp(
                |x, ()| {
                    let operation = CompositeOperation::new(definition.reference());
                    x.context().bind(operation, vec![cube_program(&r#type)], std::slice::from_ref(&x))
                },
                x,
                (),
            )
            .unwrap();
        assert!(matches!(
            pullback.apply(vec![one]),
            Err(ProgramError::InvalidArgument { message }) if message == "rule failure",
        ));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_rejects_forward_mode_before_rule_execution() {
        let function =
            composite(|(counter, input): (DomainTracer<EagerArrayIrContext>, DomainTracer<EagerArrayIrContext>)| {
                counter.add_update(&input)?;
                Ok(input)
            })
            .with_vjp(
                |(counter, input)| {
                    counter.add_update(&input)?;
                    Ok((input, counter))
                },
                |counter, cotangent| Ok((counter, cotangent)),
            )
            .with_non_differentiated_count(1);
        let counter = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let counter_tangent = ArrayReference::new(Array::scalar(0.0f32).unwrap());
        let inputs = (ArrayIrValue::Reference(counter.clone()), ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        let tangents =
            (ArrayIrValue::Reference(counter_tangent.clone()), ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));

        // A call with only reverse mode rules rejects forward mode before its forward rule runs, so neither the
        // counter nor its tangent is updated.
        assert!(matches!(
            differentiate_at(inputs.clone()).jvp(tangents, |inputs| function.call(inputs)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == FORWARD_MODE_REJECTION,
        ));
        assert!(matches!(
            differentiate_at(inputs.clone()).linearize(|inputs| function.call(inputs)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == FORWARD_MODE_REJECTION,
        ));
        assert_eq!(counter.read(), Ok(Array::scalar(0.0f32).unwrap()));
        assert_eq!(counter_tangent.read(), Ok(Array::scalar(0.0f32).unwrap()));

        // Forward derivatives of an already staged call are rejected immediately too, so neither request returns an
        // artifact that defers the error until its reverse mode carrier is executed.
        let (_, program) = EagerArrayIrContext::trace(
            |inputs| function.call(inputs),
            (
                ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))),
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
            ),
        )
        .unwrap();
        assert!(matches!(
            program.entry_region_ref().jvp(&[1]),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == FORWARD_MODE_REJECTION,
        ));
        assert!(matches!(
            program.entry_region_ref().linearize(&[1]),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == FORWARD_MODE_REJECTION,
        ));
        assert_eq!(counter.read(), Ok(Array::scalar(0.0f32).unwrap()));

        // Constructing the VJP executes the state update of the forward rule exactly once. Reusing the pullback
        // executes only the identity backward rule and preserves the saved reference that the caller owns.
        let (value, pullback) = differentiate_at(inputs).vjp(|inputs| function.call(inputs)).unwrap();
        assert_eq!(value, ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        assert_eq!(counter.read(), Ok(Array::scalar(3.0f32).unwrap()));
        assert_eq!(
            pullback.apply_with_destinations(
                CotangentSeed::Value(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap())),
                (CotangentDestination::Ignore, CotangentDestination::Return),
            ),
            Ok((None, Some(MaybeZero::Value(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()))))),
        );
        assert_eq!(
            pullback.apply_with_destinations(
                CotangentSeed::Value(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap())),
                (CotangentDestination::Ignore, CotangentDestination::Return),
            ),
            Ok((None, Some(MaybeZero::Value(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap()))))),
        );
        assert_eq!(counter.read(), Ok(Array::scalar(3.0f32).unwrap()));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_rejects_invalid_rule_results() {
        let x = Array::scalar(2f64).unwrap();
        let one = Array::scalar(1f64).unwrap();

        // A JVP rule returns one output and one output tangent per primal output.
        let definition = CustomRuleRegistration::new(
            TestDefinition::new("cube").with_jvp(|primals, _| Ok((primals.to_vec(), vec![]))),
        );
        assert!(matches!(
            call_jvp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `cube` JVP rule returned 1 outputs and 0 output tangents but the primal \
                               has 1 outputs",
        ));

        // Each rule result partition is validated on its own, so a JVP or forward rule that moves a primal output into
        // its other partition is rejected even though the flattened result types match the expected ones exactly.
        let definition = CustomRuleRegistration::new(TestDefinition::new("cube").with_jvp(|primals, tangents| {
            let square = primals[0].clone() * primals[0].clone();
            Ok((vec![], vec![square.clone() * primals[0].clone(), square * tangents[0].clone()]))
        }));
        assert!(matches!(
            call_jvp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `cube` JVP rule returned 0 outputs and 2 output tangents but the primal \
                               has 1 outputs",
        ));
        let definition = CustomRuleRegistration::new(TestDefinition::new("cube").with_vjp(
            |primals| Ok((vec![], vec![primals[0].clone() * primals[0].clone() * primals[0].clone()])),
            |_, _| unreachable!(),
        ));
        assert!(matches!(
            call_vjp(&definition, x.clone(), one.clone()),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `cube` forward rule returned 0 outputs but the primal has 1",
        ));

        // Correctly partitioned results still have their types validated.
        let definition = CustomRuleRegistration::new(TestDefinition::new("cube").with_jvp(|primals, tangents| {
            let tangent = tangents[0].context().lift(Array::scalar(1f32).unwrap())?;
            Ok((primals.to_vec(), vec![tangent]))
        }));
        assert!(matches!(
            call_jvp(&definition, x, one),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `cube` JVP rule output type signature mismatch: expected \
                               [f64[], f64[]] but got [f64[], f32[]]",
        ));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_structural_zero_tangents() {
        // Forward mode specializations receive only the active input tangents, and each activity pattern is a separate
        // specialization. The pair rule forwards each input tangent to the corresponding output.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let pair_program = |definition: &TestRegistration| {
            let mut primal = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let inputs = vec![primal.add_input(scalar_type.clone()), primal.add_input(scalar_type.clone())];
            let primal =
                primal.build::<Vec<Array>, Vec<Array>>(inputs, vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let primal = builder.import_program(primal);
            let inputs = vec![builder.add_input(scalar_type.clone()), builder.add_input(scalar_type.clone())];
            let outputs = builder
                .add_instruction(CompositeOperation::new(definition.reference()), vec![primal], inputs, None)
                .unwrap()
                .to_vec();
            builder
                .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };

        // A rule that receives materialized zeros sees zeros that its specialization stages itself, so an output
        // tangent that forwards an inactive input tangent remains a structural zero.
        let definition = TestRegistration::new(
            TestDefinition::new("pair").with_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec()))),
        );
        let program = pair_program(&definition);
        assert_eq!(
            program.jvp_with_respect_to(&[0]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = zero [type=f64[]]
                    %4:f64[] = zero [type=f64[]]
                in (%0, %1, %2, %4)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                in (%0, %1, %2, %3)
            "}
            .trim_end(),
        );

        // A rule that receives structural zeros sees them as `MaybeZero::Zero` leaves and may return them as the
        // tangents of its outputs, which the specialization materializes at its boundary.
        let observed = Arc::new(Mutex::new(Vec::new()));
        let definition = TestRegistration::new(TestDefinition::new("pair").with_symbolic_zero_jvp({
            let observed = observed.clone();
            move |primals, tangents| {
                observed.lock().unwrap().push(tangents.iter().map(MaybeZero::is_zero).collect::<Vec<_>>());
                Ok((primals.to_vec(), tangents.to_vec()))
            }
        }));
        let program = pair_program(&definition);
        assert_eq!(
            program.jvp_with_respect_to(&[1]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = zero [type=f64[]]
                    %4:f64[] = zero [type=f64[]]
                in (%0, %1, %4, %2)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                in (%0, %1, %2, %3)
            "}
            .trim_end(),
        );

        // Repeating an activity pattern reuses its specialization, so the rule observes each pattern only once.
        assert_eq!(
            program.jvp_with_respect_to(&[1]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = zero [type=f64[]]
                    %4:f64[] = zero [type=f64[]]
                in (%0, %1, %4, %2)
            "}
            .trim_end(),
        );
        assert_eq!(*observed.lock().unwrap(), vec![vec![true, false], vec![false, false]]);
    }

    #[test]
    fn test_composite_differentiation_retained_rules_reused_jvp_partition() {
        // Reverse mode through a transposed JVP rule partitions the rule's specialization into its known and tangent
        // parts. The specialization's region retains that partition, so repeated eager requests partition it once.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        for _ in 0..3 {
            assert_eq!(
                call_vjp(&definition, Array::scalar(2f64).unwrap(), Array::scalar(1f64).unwrap()),
                Ok((vec![Array::scalar(8f64).unwrap()], Array::scalar(4f64).unwrap())),
            );
        }
        let scalar_type = ArrayType::scalar(DataType::F64);
        let specialization = definition
            .reference()
            .jvp_specialization(CustomRuleForwardSpecializationKey {
                input_types: vec![scalar_type.clone()],
                output_types: vec![scalar_type],
                kept_outputs: None,
                non_differentiated_count: 0,
                tangent_activity: vec![true],
                levels: Vec::new(),
                discharged: false,
            })
            .unwrap();
        let statistics =
            specialization.program.entry_region_ref().transform_statistics::<JvpPartitionTransform>().unwrap();
        assert_eq!((statistics.productions, statistics.hits), (1, 2));
        assert_eq!(counters.counts(), (1, 0, 0));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_linearization() {
        // Forward mode linearization replays the traced JVP rule, while reverse mode linearization stages the carrier
        // over the forward rule's residual and the input tangent.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        let forward = program.linearize().unwrap();
        let reverse = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(counters.counts(), (1, 1, 0));
        assert_eq!(
            forward.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            reverse.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = mul %1 %0
                in (%2, %1)
            "}
            .trim_end(),
        );
        assert_eq!(
            reverse.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = composite_transpose [name=\"cube\", leading_input_count=1] %1 %0
                in (%2)
            "}
            .trim_end(),
        );

        // Transposition replaces the carrier with the destination-specialized backward rule.
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(counters.counts(), (1, 1, 1));
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                    %3:f64[] = add %2 %2
                in (%3)
            "}
            .trim_end(),
        );

        // The specialized pullback consists of ordinary operations, so differentiating it again needs no rule and
        // invokes none. Its tangent at the seed `ȳ` and the residual `s` is `2 (ȳ δs + s δȳ)`.
        let pullback_linearization = pullback.linearize().unwrap();
        assert_eq!(counters.counts(), (1, 1, 1));
        assert_eq!(
            pullback_linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                let %4:f64[] = mul %2 %1
                    %5:f64[] = mul %3 %0
                    %6:f64[] = add %4 %5
                    %7:f64[] = add %6 %6
                in (%7)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_composite_differentiation_retained_rules_deferred_forward() {
        // A call whose rules defer their forward rule replays its primal on the known side and stages a carrier over
        // its own input `x`, whose transposition replays the forward rule for the residual `x²` before applying the
        // backward rule. The deliberately wrong gradient `2 x² ȳ` of the backward rule is that of the call without
        // deferral.
        let counters = Arc::new(RuleCounters::default());
        let definition =
            CustomRuleRegistration::new(cube_definition(&counters, false, true).with_deferred_forward_rule());
        let program = custom_rule_program(&definition, ArrayType::scalar(DataType::F64));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"cube\", deferred_forward=true] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // The forward rule is traced while the carrier is staged, which validates that it is pure.
        let reverse = program
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        assert_eq!(counters.counts(), (0, 1, 0));
        assert_eq!(
            reverse.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = mul %1 %0
                in (%2, %0)
            "}
            .trim_end(),
        );
        assert_eq!(
            reverse.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = composite_transpose [name=\"cube\", leading_input_count=1, deferred_forward=true] %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(counters.counts(), (0, 1, 1));
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %1
                    %3:f64[] = mul %2 %0
                    %4:f64[] = add %3 %3
                in (%4)
            "}
            .trim_end(),
        );
        for seed in [1f64, 3f64] {
            assert_eq!(
                call_vjp(&definition, Array::scalar(2f64).unwrap(), Array::scalar(seed).unwrap()),
                Ok((vec![Array::scalar(8f64).unwrap()], Array::scalar(8f64 * seed).unwrap())),
            );
        }
        assert_eq!(counters.counts(), (0, 1, 1));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_deferred_forward_rematerialization() {
        // Saving everything that a rematerialized body computes saves the forward rule's residual `cos(x)` of a call
        // that does not defer its forward rule, but only the call's input `x` of one that does, while the gradient is
        // the same.
        type Tracer = DomainTracer<ArrayContext>;
        let sine = || {
            composite(|x: Tracer| x.sin())
                .with_vjp(|x: Tracer| Ok((x.sin()?, x.cos()?)), |cosine, cotangent| Ok(cosine * cotangent))
        };
        let x = Array::scalar(0.5f64).unwrap();
        let seed = Array::scalar(1f64).unwrap();
        let gradient = Array::scalar(0.5f64.cos()).unwrap();
        let eager = sine();
        let function = rematerialize(move |x: Tracer| eager.call(x)).with_policy(EverythingSavable);
        let (value, pullback) = differentiate_at(x.clone()).vjp(|x| function.call(x)).unwrap();
        assert_eq!(value, Array::scalar(0.5f64.sin()).unwrap());
        assert_eq!(pullback.residuals(), &[Array::scalar(0.5f64.cos()).unwrap()]);
        assert_eq!(pullback.apply_materialized(seed.clone()), Ok(gradient.clone()));
        let deferred = sine().with_deferred_forward();
        let function = rematerialize(move |x: Tracer| deferred.call(x)).with_policy(EverythingSavable);
        let (value, pullback) = differentiate_at(x.clone()).vjp(|x| function.call(x)).unwrap();
        assert_eq!(value, Array::scalar(0.5f64.sin()).unwrap());
        assert_eq!(pullback.residuals(), std::slice::from_ref(&x));
        assert_eq!(pullback.apply_materialized(seed), Ok(gradient));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_deferred_forward_rejects_effectful_forward_rule() {
        // A forward rule that prints would print in the backward pass, out of order, so reverse mode rejects it before
        // staging anything, while ordinary execution of the call, which runs only the primal, is unaffected.
        type Tracer = DomainTracer<ArrayContext>;
        let function = composite(|x: Tracer| x.sin())
            .with_name("sine")
            .with_vjp(|x: Tracer| Ok((x.sin()?, x.print("x")?.cos()?)), |cosine, cotangent| Ok(cosine * cotangent))
            .with_deferred_forward();
        let x = Array::scalar(0.5f64).unwrap();
        assert_eq!(function.call(x.clone()), Ok(Array::scalar(0.5f64.sin()).unwrap()));
        assert!(matches!(
            differentiate_at(x).gradient(|x| function.call(x)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `sine` defers its forward rule to the backward pass (refer to \
                               `with_deferred_forward`), which requires a pure forward rule, but its forward rule has \
                               effects, which would run out of order in the backward pass",
        ));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_deferred_forward_second_order() {
        // The pullback replays the forward and backward rules as ordinary operations, so differentiating the gradient
        // `cos(x) ȳ` again, in reverse or in forward mode, differentiates the recomputed residual `cos(x)`.
        type Tracer = DomainTracer<ArrayContext>;
        let sine = composite(|x: Tracer| x.sin())
            .with_vjp(|x: Tracer| Ok((x.sin()?, x.cos()?)), |cosine, cotangent| Ok(cosine * cotangent))
            .with_deferred_forward();
        let x = Array::scalar(0.7f64).unwrap();
        assert_eq!(
            differentiate_at(x.clone()).value_and_gradient(|x| differentiate_at(x).gradient(|x| sine.call(x)).unwrap()),
            Ok((Array::scalar(0.7f64.cos()).unwrap(), Array::scalar(-0.7f64.sin()).unwrap())),
        );
        assert_eq!(
            differentiate_at(x)
                .jvp(Array::scalar(1f64).unwrap(), |x| Ok(differentiate_at(x).gradient(|x| sine.call(x)).unwrap())),
            Ok((Array::scalar(0.7f64.cos()).unwrap(), Array::scalar(-0.7f64.sin()).unwrap())),
        );
    }

    #[test]
    fn test_composite_differentiation_retained_rules_reference_residuals() {
        // A reference residual forwards a leading non-differentiated input by identity, and the backward rule receives
        // it as plumbing. The rules compute the deliberately wrong gradient `x̄ = 3 x ȳ` of `f(counter, x) = x²`.
        let registration = |forward: fn(&[IrTracer]) -> Result<(Vec<IrTracer>, Vec<IrTracer>), ProgramError>| {
            CustomRuleRegistration::new(IrDefinition::new("scaled").with_vjp(forward, |leading_inputs, seeds| {
                let doubled = ir_multiply(&leading_inputs[2], &seeds[0])?;
                let three = seeds[0].context().lift(ArrayIrValue::Array(Array::scalar(3.0f32)?))?;
                Ok(vec![ir_multiply(&three, &doubled)?])
            }))
        };
        let vjp = |definition: &CustomRuleRegistration<ArrayIrValue<Array>, ArrayIrOperation<Array>>| {
            let counter = ArrayReference::new(Array::scalar(0.0f32).unwrap());
            let (value, pullback) = differentiate_at((
                ArrayIrValue::Reference(counter),
                ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()),
            ))
            .vjp(|(counter, x)| {
                let operation = ArrayIrOperation::Composite(
                    CompositeOperation::new(definition.reference()).with_non_differentiated_count(1).unwrap(),
                );
                Ok(x.context().bind(operation, vec![ir_counter_square_program()], &[counter, x.clone()])?.remove(0))
            })?;
            let (_, cotangent) = pullback.apply_with_destinations(
                CotangentSeed::Value(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())),
                (CotangentDestination::Ignore, CotangentDestination::Return),
            )?;
            Ok::<_, DifferentiationError>((value, cotangent))
        };
        let definition = registration(|primals| {
            Ok((vec![ir_multiply(&primals[1], &primals[1])?], vec![primals[0].clone(), primals[1].clone()]))
        });
        assert_eq!(
            vjp(&definition),
            Ok((
                ArrayIrValue::Array(Array::scalar(4.0f32).unwrap()),
                Some(MaybeZero::Value(ArrayIrValue::Array(Array::scalar(6.0f32).unwrap()))),
            )),
        );

        // A residual reference that does not forward a leading input, or that forwards an input already forwarded by an
        // earlier residual, is rejected when the forward rule is first traced.
        let definition = registration(|primals| {
            Ok((vec![ir_multiply(&primals[1], &primals[1])?], vec![primals[1].reference_new()?, primals[1].clone()]))
        });
        assert!(matches!(
            vjp(&definition),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `scaled` forward rule returns residual 0 of reference type `ref<f32[]>` \
                               that is not a leading non-differentiated input forwarded by identity",
        ));
        let definition = registration(|primals| {
            Ok((vec![ir_multiply(&primals[1], &primals[1])?], vec![primals[0].clone(), primals[0].clone()]))
        });
        assert!(matches!(
            vjp(&definition),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `scaled` forward rule returns residual 1 of reference type `ref<f32[]>` \
                               from an input already forwarded by an earlier residual",
        ));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_specialization_after_boundary_changes() {
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(cube_definition(&counters, true, true));
        let original = DimensionVariable::new("original", DimensionBounds::new(2, Some(6)).unwrap());
        let relocated = DimensionVariable::new("relocated", DimensionBounds::new(2, Some(6)).unwrap());
        let original_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(original.clone())]));
        let static_type = ArrayType::new_static(DataType::F64, [3]);
        let program = custom_rule_program(&definition, original_type);

        // The first specialization happens only after the staged program was renamed, so every rule sees the renamed
        // boundary.
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(original, relocated).unwrap();
        let renamed = program.clone().rename_type_identities(&renaming).unwrap();
        let forward = renamed.linearize().unwrap();
        let reverse = renamed
            .entry_region_ref()
            .linearize_shared_for_rule(&[0], DifferentiationRule::JvpForTranspose, None)
            .unwrap();
        let pullback = reverse.tangent().transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            forward.tangent().to_string(),
            indoc! {"
                lambda %0:f64[relocated], %1:f64[relocated] .
                let %2:f64[relocated] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[relocated], %1:f64[relocated] .
                let %2:f64[relocated] = mul %1 %0
                    %3:f64[relocated] = add %2 %2
                in (%3)
            "}
            .trim_end(),
        );

        // Specializing the boundary to a static extent replays the call at the refined type.
        let specialized = program.specialize(std::slice::from_ref(&static_type)).unwrap().linearize().unwrap();
        assert_eq!(
            specialized.tangent().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (2, 1, 1));
    }

    #[test]
    fn test_composite_differentiation_retained_rules_specialization_output_signature() {
        // Two calls of one definition with identical input types but different primal outputs must not share a
        // specialization. After the caches are warmed by a one-output primal, a two-output primal traces the rules
        // afresh and is rejected, rather than replaying the cached programs against the wrong output boundary, while
        // the one-output primal keeps reusing its cached specializations.
        let counters = Arc::new(RuleCounters::default());
        let definition = CustomRuleRegistration::new(
            TestDefinition::new("forward_input")
                .with_jvp({
                    let counters = counters.clone();
                    move |primals, tangents| {
                        counters.jvp.fetch_add(1, Ordering::SeqCst);
                        Ok((primals.to_vec(), tangents.to_vec()))
                    }
                })
                .with_vjp(
                    {
                        let counters = counters.clone();
                        move |primals| {
                            counters.forward.fetch_add(1, Ordering::SeqCst);
                            Ok((primals.to_vec(), vec![]))
                        }
                    },
                    |_, seeds| Ok(seeds.to_vec()),
                ),
        );
        let r#type = ArrayType::scalar(DataType::F64);
        let primal = |output_count: usize| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(r#type.clone());
            builder
                .build(vec![input; output_count], vec![Placeholder], vec![Placeholder; output_count])
                .unwrap()
        };
        let jvp = |primal: FlatProgram<TestContext>| {
            TestContext::new().jvp(
                |x, ()| {
                    x.context().bind(
                        CompositeOperation::new(definition.reference()),
                        vec![primal.clone()],
                        std::slice::from_ref(&x),
                    )
                },
                Array::scalar(2f64).unwrap(),
                Array::scalar(1f64).unwrap(),
                (),
            )
        };
        let vjp = |primal: FlatProgram<TestContext>| {
            TestContext::new()
                .vjp(
                    |x, ()| {
                        x.context().bind(
                            CompositeOperation::new(definition.reference()),
                            vec![primal.clone()],
                            std::slice::from_ref(&x),
                        )
                    },
                    Array::scalar(2f64).unwrap(),
                    (),
                )
                .map(|(outputs, _)| outputs)
        };
        let expected_jvp = Ok((vec![Array::scalar(2f64).unwrap()], vec![Array::scalar(1f64).unwrap()]));
        let expected_vjp = Ok(vec![Array::scalar(2f64).unwrap()]);
        assert_eq!(jvp(primal(1)), expected_jvp);
        assert_eq!(vjp(primal(1)), expected_vjp);
        assert_eq!(counters.counts(), (1, 1, 0));
        assert!(matches!(
            jvp(primal(2)),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `forward_input` JVP rule returned 1 outputs and 1 output tangents but \
                               the primal has 2 outputs",
        ));
        assert!(matches!(
            vjp(primal(2)),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `forward_input` forward rule returned 1 outputs but the primal has 2",
        ));
        assert_eq!(counters.counts(), (2, 2, 0));
        assert_eq!(jvp(primal(1)), expected_jvp);
        assert_eq!(vjp(primal(1)), expected_vjp);
        assert_eq!(counters.counts(), (2, 2, 0));
    }

    #[test]
    fn test_composite_transposition() {
        // A call that is linear in its unknown inputs transposes its primal region with respect to them, and the
        // transposed region receives the live seeds followed by the known inputs.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation = ArrayOperation::Composite(ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, false));
        let program =
            composite_call_program(operation, vec![scalar_multiply_program()], vec![scalar_type.clone(), scalar_type]);
        let transposed = program.transpose_with_respect_to(&[1], &[]).unwrap();
        assert_eq!(
            transposed.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            transposed.interpret(vec![Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()]),
            Ok(vec![Array::scalar(6.0).unwrap()]),
        );
    }

    #[test]
    fn test_composite_transposition_omits_structural_zero_seeds() {
        // The primal `(p, x) ↦ (p · x, x + x)` is linear in `x`. When only its first output is live, the second
        // output's seed is a structural zero, so the transposed primal receives no input for it and stages none of the
        // work that only that seed reaches. With both outputs live, the second seed contributes `ȳ₁ + ȳ₁`.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let primal = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let scale = builder.add_input(scalar_type.clone());
            let linear = builder.add_input(scalar_type.clone());
            let product =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![linear, scale], None).unwrap()[0];
            let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![linear, linear], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![product, sum], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let operation = ArrayOperation::Composite(ArrayComposite::from_rule_regions(CompositeJvpRule::Absent, false));
        let program = composite_call_program(operation, vec![primal], vec![scalar_type.clone(), scalar_type]);
        let scalar = |value: f64| Array::scalar(value).unwrap();

        // Projecting the program onto the first output keeps the two-output call, so its second output's seed reaches
        // the call's transpose rule as a structural zero rather than being pruned away beforehand.
        let projected = program.clone().with_outputs(&[0]).unwrap();
        assert_eq!(
            projected.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[], %3:f64[] = composite %0 %1 [
                    primal={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = mul %1 %0
                            %3:f64[] = add %1 %1
                        in (%2, %3)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        let transposed = projected.transpose_with_respect_to(&[1], &[]).unwrap();
        assert_eq!(
            transposed.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(transposed.interpret(vec![scalar(2.0), scalar(3.0)]), Ok(vec![scalar(6.0)]));

        let transposed = program.transpose_with_respect_to(&[1], &[]).unwrap();
        assert_eq!(
            transposed.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = add %1 %1
                    %4:f64[] = mul %2 %0
                    %5:f64[] = add %3 %4
                in (%5)
            "}
            .trim_end(),
        );
        assert_eq!(transposed.interpret(vec![scalar(2.0), scalar(5.0), scalar(3.0)]), Ok(vec![scalar(16.0)]));
    }

    #[test]
    fn test_composite_transposition_jvp_rule() {
        // Differentiation replaces the call with its replayed rule before transposition, so directly transposing a call
        // that was not linearized transposes its primal region, whose non-linear `sin` rejects it.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation =
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false));
        let regions = vec![sin_program(&scalar_type), doubled_sin_jvp_program(&scalar_type)];
        let program = composite_call_program(operation, regions, vec![scalar_type]);
        assert!(matches!(
            program.transpose_with_respect_to(&[0], &[]),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `sin` is not transposable",
        ));
    }

    #[test]
    fn test_composite_transposition_vjp_rule() {
        // Differentiation replaces the call with its reverse mode carrier before transposition, so directly transposing
        // a call that was not linearized transposes its primal region, whose non-linear `sin` rejects it.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let operation =
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true));
        let regions = vec![
            sin_program(&scalar_type),
            sin_forward_program(&scalar_type),
            tripled_sin_backward_program(&scalar_type),
        ];
        let program = composite_call_program(operation, regions, vec![scalar_type]);
        assert!(matches!(
            program.transpose_with_respect_to(&[0], &[]),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `sin` is not transposable",
        ));
    }

    #[test]
    fn test_composite_transposition_pushforward() {
        // Linearizing a call whose forward mode rule is derived from its primal and whose rules have a custom batching
        // rule stages a pushforward call on the tangent side, which is linear in its tangent inputs, so transposing the
        // linearization transposes its primal region with respect to them.
        type Tracer = DomainTracer<ArrayContext>;
        let function = composite(|(x, y): (Tracer, Tracer)| Ok(x * y)).with_batching(
            |(x, y): (Tracer, Tracer), (x_axis, y_axis): (BatchAxis, BatchAxis), _: BatchingLevelExtent<Tracer>| {
                Ok((x * y, if x_axis.is_replicated() { y_axis } else { x_axis }))
            },
        );
        let scalar_type = ArrayType::scalar(DataType::F64);
        let (_, program) =
            ArrayContext::trace(|inputs| function.call(inputs), (scalar_type.clone(), scalar_type)).unwrap();
        let linearization = program.into_flat_program().linearize().unwrap();
        let pullback = linearization.tangent().transpose_with_respect_to(&[0, 1], &[]).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = mul %1 %0
                    %4:f64[] = mul %2 %0
                in (%4, %3)
            "}
            .trim_end(),
        );
        let scalar = |value: f64| Array::scalar(value).unwrap();
        assert_eq!(pullback.interpret(vec![scalar(1.0), scalar(2.0), scalar(3.0)]), Ok(vec![scalar(3.0), scalar(2.0)]));
    }

    #[test]
    fn test_validate_composite_reference_boundary() {
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        // References are accepted in the leading non-differentiated input segment.
        assert_eq!(
            validate_composite_reference_boundary(
                "composite",
                1,
                &[reference_type.clone(), scalar_type.clone()],
                std::slice::from_ref(&scalar_type),
            ),
            Ok(()),
        );

        // References are rejected among the differentiated inputs and among the outputs.
        assert_eq!(
            validate_composite_reference_boundary(
                "composite",
                1,
                &[scalar_type.clone(), reference_type.clone()],
                std::slice::from_ref(&scalar_type),
            ),
            Err(TypeError::invalid(
                "`composite` accepts reference inputs only in its leading non-differentiated segment; move input \
                 1 of type `ref<f32[]>` before the differentiated inputs"
                    .to_string(),
            )),
        );
        assert_eq!(
            validate_composite_reference_boundary(
                "composite",
                1,
                &[reference_type.clone(), scalar_type.clone()],
                &[scalar_type, reference_type],
            ),
            Err(TypeError::invalid(
                "`composite` cannot return a reference, but output 1 has type `ref<f32[]>`".to_string(),
            )),
        );
    }

    #[test]
    fn test_validate_composite_replay() {
        // Structural zero tangents and tangents of zero space types need no tangent slot for non-differentiated inputs.
        let input =
            DifferentiationDual::new_with_zero_tangent(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())).unwrap();
        assert_eq!(validate_composite_replay("composite", 1, &EagerArrayIrContext::new(), &[input], &[]), Ok(()));
        let input = DifferentiationDual::new(
            ArrayIrValue::Array(Array::from_logical_bytes(ArrayType::scalar(DataType::Token), &[]).unwrap()),
            ArrayIrValue::Array(Array::from_logical_bytes(ArrayType::scalar(DataType::Zero), &[]).unwrap()),
        )
        .unwrap();
        assert_eq!(validate_composite_replay("composite", 1, &EagerArrayIrContext::new(), &[input], &[]), Ok(()));

        // A non-differentiated numeric input with a non-zero tangent has no tangent slot in the rule.
        let input = DifferentiationDual::new(
            ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()),
            ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()),
        )
        .unwrap();
        assert!(matches!(
            validate_composite_replay("composite", 1, &EagerArrayIrContext::new(), &[input], &[]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`composite` cannot propagate the non-zero tangent of type `f32[]` supplied for one of \
                               its 1 leading non-differentiated inputs, because its rule has no tangent slot for them",
        ));
    }

    #[test]
    fn test_validate_composite_replay_staged_references() {
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        EagerArrayIrContext::trace(
            |inputs: Vec<_>| {
                let context = inputs[0].context();
                let mut duals = inputs
                    .iter()
                    .cloned()
                    .map(DifferentiationDual::new_with_zero_tangent)
                    .collect::<Result<Vec<_>, _>>()?;

                // Staged reference inputs that name distinct allocations are accepted.
                assert_eq!(validate_composite_replay("composite", 2, context, &duals, &[]), Ok(()));

                // Replaying the same valid boundary is allowed, including a fresh root allocated inside the trace.
                let local = context.bind(ReferenceNewOperation::new(), vec![], &inputs[2..])?.remove(0);
                duals[1] = DifferentiationDual::new_with_zero_tangent(local)?;
                assert_eq!(validate_composite_replay("composite", 2, context, &duals, &[]), Ok(()));
                assert_eq!(validate_composite_replay("composite", 2, context, &duals, &[]), Ok(()));

                // An ordinary staged input must not hide two reference inputs naming the same allocation.
                duals[1] = duals[0].clone();
                assert!(matches!(
                    validate_composite_replay("composite", 2, context, &duals, &[]),
                    Err(ProgramError::InvalidArgument { message })
                        if message == "input 1 and input 0 bind the same reference allocation",
                ));
                Ok(vec![inputs[2].clone()])
            },
            vec![reference_type.clone(), reference_type, scalar_type],
        )
        .unwrap();
    }
}
