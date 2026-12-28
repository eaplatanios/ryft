use std::any::TypeId;
use std::fmt::Display;
use std::rc::Rc;

use crate::arrays::{ArrayIrType, ArrayType, DataType};
use crate::batching::{
    BatchableOperation, BatchedProgram, BatchingContext, BatchingDriver, BatchingError, BatchingPolicy,
    ProgramBatchingOutputAxesPolicy,
};
use crate::contexts::{Context, Domain, StagingContext};
use crate::differentiation::{
    CotangentAccumulator, CotangentDestinationKind, DifferentiableOperation, DifferentiableType,
    DifferentiationContext, DifferentiationDriver, DifferentiationDual, DifferentiationError, DifferentiationPolicy,
    NOTHING_SAVABLE_POLICY_NAME, ResidualZeroProvider, TransposableOperation, TranspositionContext,
    TranspositionDriver,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, check_types};
use crate::operations::arithmetic::AddOperation;
use crate::operations::manipulation::conversions::ReducePrecisionOperation;
use crate::operations::references::ReferenceNewOperation;
use crate::operations::sharding::{LockstepDomain, LockstepOperation, LockstepValue};
use crate::partial::residuals::{ResidualPlacement, ResidualRounding, RoundedResidualPlacement};
use crate::partial::{
    PartialEvaluationContext, PartialEvaluationDriver, PartialEvaluationOutput, PartialEvaluationValue, PartialValue,
    PartiallyEvaluatableOperation, PartitionedProgram, ResidualInputSource, ResidualPolicyReference,
};
use crate::programs::{
    AttachedRegions, ErasedOperation, InputRegionProvenance, MaybeZero, Operation, OperationBoundaryPruning,
    OperationFormatter, OperationPayloadProjection, OperationProvider, OutputRegionProvenance, ProgramError,
    ReferenceDischargeContext, ReferenceDischargeDriver, ReferenceDischargePolicy, ReferenceDischargeValue,
    ReferenceDischargeableOperation, ReferenceMemberType, RegionDataFlow, RegionInterface, RegionLiveness, RegionSlot,
    Type, TypeError, Typed, Value,
};
use crate::tracing::{Tracer, TracingContext};

/// Selection of the instruction inputs of a [`RematerializeOperation`] on which backends place an optimization barrier
/// when the call is [differentiated](RematerializeOperation::differentiated). The barrier keeps compilers from merging
/// the recomputation with the original computation (e.g., through common subexpression elimination) and from scheduling
/// it before the selected inputs are available. This is the analogue of the `prevent_cse` parameter of
/// [`jax.checkpoint`](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html), whose per-argument
/// form corresponds to [`RematerializationOptimizationBarrier::Inputs`].
///
/// Transforms keep an [`Inputs`](RematerializationOptimizationBarrier::Inputs) selection aligned with the inputs of the
/// calls that they derive. Inputs that carry derivative values (i.e., saved residuals, tangents, and cotangents) are
/// selected, inputs that only carry bookkeeping state (i.e., the extents that batching prepends and the captured
/// reference state that reference discharge appends) are not, and pruned inputs drop their entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RematerializationOptimizationBarrier {
    /// Every input, which is the default.
    All,

    /// No input, which disables the barrier (e.g., for a call in a loop body, where the loop already keeps the
    /// recomputation from being merged with the original computation).
    None,

    /// The inputs whose positional entries are `true`, with one entry per instruction input of the call.
    Inputs(Vec<bool>),
}

impl RematerializationOptimizationBarrier {
    /// Returns whether this selection includes the instruction input at `index`.
    #[inline]
    pub fn selects(&self, index: usize) -> bool {
        match self {
            Self::All => true,
            Self::None => false,
            Self::Inputs(selected) => selected.get(index).copied().unwrap_or(false),
        }
    }
}

/// Canonical operation name for [`RematerializeOperation`].
pub const REMATERIALIZE_OPERATION_NAME: &str = "rematerialize";

/// [`Operation`] that represents a rematerialized (i.e., checkpointed) call of its attached `body` region, which is the
/// analogue of JAX's [`jax.checkpoint`](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html) primitive.
/// Outside of differentiation, the call computes exactly what its body computes, and its outputs are the body's
/// outputs. Under differentiation, the [`ResidualPolicy`](crate::ResidualPolicy) of the call decides which of the
/// values that the body computes are saved for the derivative computation and which are recomputed from the saved
/// values instead, which trades computation for the memory that the saved values occupy. Values whose producers cannot
/// be replayed safely (e.g., reads of references shared with the caller, or operations with other observable effects)
/// are saved regardless of the policy (refer to [`PartitionedProgram::with_residual_policy`]).
///
/// The instruction inputs of the call map positionally onto the region inputs of its body, and its outputs map
/// positionally onto the outputs of its body. The call carries no stored derivative regions: the transforms derive the
/// body's derivatives when they need them, so rematerialization composes with every transform that applies to its body.
///
/// The call also records whether it is the residual side of a differentiated computation (via
/// [`differentiated`](Self::differentiated)), in which case backends place an optimization barrier on the inputs that
/// its [`optimization_barrier`](Self::optimization_barrier) selects, so that the recomputation is neither merged with
/// the original computation nor scheduled before those inputs are available.
///
/// # Example
///
/// The following call saves nothing, so differentiating it recomputes `sin(x)` from `x`:
///
/// ```text
/// %1:f64[] = rematerialize %0 [
///     body={
///         lambda %0:f64[] .
///         let %1:f64[] = sin %0
///         in (%1)
///     },
/// ]
/// ```
///
/// It renders only the fields that differ from their defaults (e.g.,
/// `rematerialize [policy="dots_savable", optimization_barrier=false, differentiated=true]`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RematerializeOperation<T: Type> {
    /// Residual policy that decides which values the call saves under differentiation.
    policy: ResidualPolicyReference<T>,

    /// Inputs of the call on which backends place an optimization barrier when it is
    /// [differentiated](Self::differentiated).
    optimization_barrier: RematerializationOptimizationBarrier,

    /// Whether the call is the residual side of a differentiated computation.
    differentiated: bool,
}

impl<T: Type> RematerializeOperation<T> {
    /// Creates a new [`RematerializeOperation`] with the provided residual policy, which places an optimization barrier
    /// on all of its inputs when it is differentiated and is not yet differentiated.
    #[inline]
    pub fn new(policy: ResidualPolicyReference<T>) -> Self {
        Self { policy, optimization_barrier: RematerializationOptimizationBarrier::All, differentiated: false }
    }

    /// Sets the inputs of this [`RematerializeOperation`] on which backends place an optimization barrier when it is
    /// differentiated. Refer to [`optimization_barrier`](Self::optimization_barrier) for more information.
    #[inline]
    pub fn with_optimization_barrier(mut self, optimization_barrier: RematerializationOptimizationBarrier) -> Self {
        self.optimization_barrier = optimization_barrier;
        self
    }

    /// Returns this [`RematerializeOperation`] with the provided differentiated flag.
    /// Refer to [`differentiated`](Self::differentiated) for more information.
    #[inline]
    pub fn with_differentiated(mut self, differentiated: bool) -> Self {
        self.differentiated = differentiated;
        self
    }

    /// Returns the residual policy that decides which values this call saves under differentiation.
    #[inline]
    pub fn policy(&self) -> &ResidualPolicyReference<T> {
        &self.policy
    }

    /// Returns the inputs of this call on which backends place an optimization barrier when it is
    /// [differentiated](Self::differentiated). This is the analogue of the `prevent_cse` parameter of
    /// [`jax.checkpoint`](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html).
    #[inline]
    pub fn optimization_barrier(&self) -> &RematerializationOptimizationBarrier {
        &self.optimization_barrier
    }

    /// Returns whether this call is the residual side of a differentiated computation. Splitting a call into the work
    /// that its derivative computation needs up front and the work that it recomputes marks the recomputing call as
    /// differentiated, and every other transform preserves the flag.
    #[inline]
    pub fn differentiated(&self) -> bool {
        self.differentiated
    }

    /// Returns this [`RematerializeOperation`] lifted into a type universe `U` whose types project into `T` (e.g.,
    /// from [`ArrayType`] into [`ArrayIrType`]), with its policy lifted through [`ResidualPolicyReference::lift`],
    /// which keeps the identity of the policy, and with its flags unchanged.
    #[inline]
    pub fn lift<U: 'static + Type>(&self) -> RematerializeOperation<U>
    where
        T: 'static,
        for<'t> &'t T: TryFrom<&'t U>,
    {
        RematerializeOperation {
            policy: self.policy.lift(),
            optimization_barrier: self.optimization_barrier.clone(),
            differentiated: self.differentiated,
        }
    }

    /// Returns this [`RematerializeOperation`] with its [optimization barrier](Self::optimization_barrier) selection
    /// remapped by `map_fn` onto the inputs of a call that a transform derives from this one. A selection of all inputs
    /// or of no inputs applies to every derived call unchanged.
    fn with_remapped_optimization_barrier<F: FnOnce(&[bool]) -> Vec<bool>>(&self, map_fn: F) -> Self {
        let mut operation = self.clone();
        if let RematerializationOptimizationBarrier::Inputs(selected) = &self.optimization_barrier {
            operation.optimization_barrier = RematerializationOptimizationBarrier::Inputs(map_fn(selected));
        }
        operation
    }

    /// Returns this [`RematerializeOperation`] with its [optimization barrier](Self::optimization_barrier) selection
    /// remapped onto the inputs of the residual program of `partition`, whose partitioned program has the inputs of
    /// this call and whose residuals are [forwarded](PartitionedProgram::forward_residuals). An unknown input keeps
    /// its selection, and so does a known input that the residual program receives directly, while every residual
    /// that the known program computes is selected, so that the recomputation stays separate from the computation
    /// of the values that it starts from.
    fn with_residual_optimization_barrier<V: Value<Type = T>, O: Operation<Type = T>>(
        &self,
        partition: &PartitionedProgram<V, O>,
    ) -> Self {
        self.with_remapped_optimization_barrier(|selected| {
            partition
                .residual_inputs()
                .iter()
                .map(|source| match *source {
                    ResidualInputSource::UnknownInput(index) | ResidualInputSource::KnownInput(index) => {
                        selected[index]
                    }
                    ResidualInputSource::KnownOutput(_) | ResidualInputSource::ResidualEdge(_) => true,
                })
                .collect()
        })
    }
}

impl<T: 'static + Type> Display for RematerializeOperation<T> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl<T: 'static + Type> Operation for RematerializeOperation<T> {
    type Type = T;

    #[inline]
    fn name(&self) -> &'static str {
        REMATERIALIZE_OPERATION_NAME
    }

    #[inline]
    fn region_slots(&self) -> &'static [RegionSlot] {
        const { &[RegionSlot::computation("body")] }
    }

    fn infer_region_input_types(
        &self,
        input_types: &[T],
        region_interfaces: &[RegionInterface<T>],
    ) -> Result<Vec<Option<Vec<T>>>, TypeError> {
        // The body is always requested at the instruction input types, whose type identities may differ from the
        // declared ones even when the types compare equal, and staging decides whether that requires instantiating
        // or specializing the body.
        check_count!("region", region_interfaces, 1, TypeError);
        T::derive_identity_renaming(region_interfaces[0].input_types(), input_types)?;
        Ok(vec![Some(input_types.to_vec())])
    }

    fn infer_output_types(
        &self,
        input_types: &[T],
        region_interfaces: &[RegionInterface<T>],
    ) -> Result<Vec<T>, TypeError> {
        check_count!("region", region_interfaces, 1, TypeError);
        let body = &region_interfaces[0];

        // An input may refine the type that the body declares for it, because a body traced at the declaration
        // of a value (refer to `Value::relocatable_type`) receives that value with its concrete type when it runs.
        let declared_types = body.input_types();
        if declared_types.len() != input_types.len()
            || !declared_types.iter().zip(input_types).all(|(declared, input)| declared.is_refined_by(input))
        {
            check_types!(@same, format!("`{REMATERIALIZE_OPERATION_NAME}` body input"), [input_types, declared_types]);
        }

        if let RematerializationOptimizationBarrier::Inputs(selected) = &self.optimization_barrier
            && selected.len() != input_types.len()
        {
            return Err(TypeError::invalid(format!(
                "`{}` optimization barrier has {} entries but the call has {} inputs",
                REMATERIALIZE_OPERATION_NAME,
                selected.len(),
                input_types.len(),
            )));
        }

        Ok(body.output_types().to_vec())
    }

    #[inline]
    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        if region_index == 0 {
            InputRegionProvenance::Input { index: input_index }
        } else {
            InputRegionProvenance::None
        }
    }

    #[inline]
    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        vec![OutputRegionProvenance { region_index: 0, output_index }]
    }

    #[inline]
    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        RegionDataFlow::Provenance
    }

    fn prune_boundary(
        &self,
        input_types: &[Self::Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        // Instruction inputs map onto the body inputs one for one, so the inputs that the body does not use are dropped
        // together with its unused outputs.
        let kept_inputs = regions.used_region_inputs(0, used_outputs)?;
        check_count!("input", kept_inputs, input_types.len(), ProgramError);
        let operation = self.with_remapped_optimization_barrier(|selected| {
            selected.iter().zip(&kept_inputs).filter_map(|(selected, kept)| kept.then_some(*selected)).collect()
        });
        Ok(Some(OperationBoundaryPruning { operation, kept_inputs, kept_outputs: used_outputs.to_vec() }))
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        let operation = OperationFormatter::new(formatter, indentation, REMATERIALIZE_OPERATION_NAME)?;
        let renders_policy = self.policy.name() != NOTHING_SAVABLE_POLICY_NAME;
        let renders_optimization_barrier = self.optimization_barrier != RematerializationOptimizationBarrier::All;
        if !renders_policy && !renders_optimization_barrier && !self.differentiated {
            return Ok(());
        }
        operation.bracketed(|operation| {
            if renders_policy {
                operation.field("policy", format_args!("{:?}", self.policy.name()))?;
            }
            match &self.optimization_barrier {
                RematerializationOptimizationBarrier::All => {}
                RematerializationOptimizationBarrier::None => operation.field("optimization_barrier", false)?,
                RematerializationOptimizationBarrier::Inputs(selected) => {
                    operation.field("optimization_barrier", format_args!("{selected:?}"))?
                }
            }
            if self.differentiated {
                operation.field("differentiated", true)?;
            }
            Ok(())
        })
    }
}

impl<
    T: 'static + Type + From<P::Referent>,
    C: Context<Type = T, Operation: From<RematerializeOperation<T>>>,
    P: ReferenceDischargePolicy<C>,
> ReferenceDischargeableOperation<C, P> for RematerializeOperation<T>
{
    fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        // A rematerialized call forwards its instruction inputs onto its body's inputs one for one and reports the
        // body's outputs as its own, which is the positionally forwarding shape that the shared structured rewrite
        // serves with no leading inputs. The captured reference state that the rewrite appends carries no derivative
        // values, so its inputs are not selected by the optimization barrier.
        context.discharge_positional_region_operation(self, driver, inputs, 0, |appended_input_count, _| {
            Ok(self.with_remapped_optimization_barrier(|selected| {
                selected.iter().copied().chain(std::iter::repeat_n(false, appended_input_count)).collect()
            }))
        })
    }
}

impl<C: Domain<Type: 'static>> InterpretableOperation<C> for RematerializeOperation<C::Type> {
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        driver.interpret_region(context, 0, inputs.to_vec())
    }
}

// The reference backend emulation of a `shard_map` runs this call once for all devices when its body communicates
// across them. Like interpretation, the call executes only its body, once, on its inputs.
impl<T: Type, O: Operation<Type = ArrayIrType>> LockstepOperation<O> for RematerializeOperation<T> {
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

impl<C: Context<Type: 'static, Operation: From<RematerializeOperation<C::Type>> + OperationPayloadProjection>>
    PartiallyEvaluatableOperation<C> for RematerializeOperation<C::Type>
where
    for<'t> &'t ArrayType: TryFrom<&'t C::Type>,
{
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        // Partial evaluation follows JAX's `remat_partial_eval`. A call whose inputs are all known folds whole, which
        // keeps the rematerialization boundary in the known-side context. Otherwise, the body is partitioned by input
        // knownness with this call's residual policy, which decides which known values the residual side receives and
        // which ones it recomputes. The known program is then replayed in the known-side context (i.e., hoisted out of
        // the call), and the residual program becomes a differentiated call. Partitioning a call that is already
        // differentiated (e.g., the residual side of a linearization, whose known inputs are the saved values)
        // therefore re-plans its body with the same policy rather than hoisting its recomputation. A body with effects,
        // deferred work, or references stays whole instead, because replaying its known side outside of the call would
        // bypass the effect ordering and the reference placement of the active partial evaluation, as for `call`.
        let body = driver.region(0)?;
        check_count!("input", inputs, body.input_types().len(), ProgramError);
        let effects = body.effects();
        let has_references = inputs.iter().any(|input| input.r#type().is_reference())
            || body.output_types().iter().any(Type::is_reference)
            || body
                .instructions_in_closure()
                .any(|(_, instruction)| instruction.operation().effects().has_reference_effects());
        if inputs.iter().all(PartialEvaluationValue::is_known)
            || !effects.classes().is_empty()
            || effects.is_retained_when_unused()
            || has_references
        {
            return context.fold_or_residualize(self.clone(), vec![body.to_program()], inputs, None);
        }
        if let Some(error) = context.error() {
            return Err(error);
        }

        // The known program is replayed over concrete payloads, so retain the original boundary's staged result types
        // when a caller supplied staged declarations.
        let output_types = if inputs.iter().any(|input| input.declared_type().is_some()) {
            let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            Some(self.infer_output_types(&input_types, std::slice::from_ref(body.interface()))?)
        } else {
            None
        };
        let input_known = inputs.iter().map(PartialEvaluationValue::is_known).collect::<Vec<_>>();

        // Round each saved value right after its producer and before the storage of the policy, if any, stores it
        // (e.g., before offloading it), so known consumers and derivative consumers use the same rounded value.
        // Rounding its stored representation would leave known consumers using the value computed with excess
        // precision. The placement rounds the values that each partition computes, including the partitions of nested
        // regions (e.g., `condition` branches), whose known work consumes their saved values inside those regions, and
        // the saved known inputs of the body are rounded afterwards. Forwarding comes last, because it feeds the
        // residual call the known inputs and outputs that edges would merely repeat, which rounding and placement must
        // still see as edges.
        let partition_context = context.clone().with_rounded_residual_policy(&self.policy, ExcessPrecisionRounding);
        let partition = driver
            .partition_program(&partition_context, body, &input_known)?
            .with_rounded_residuals(&ExcessPrecisionRounding, true)?
            .forward_residuals()?;
        let residual_operation = self.with_residual_optimization_barrier(&partition).with_differentiated(true);
        let (known_program, residual_program, known_input_indices, residual_inputs, outputs) = partition.into_parts();

        // The known program returns the known outputs of the body followed by the residual edges, which are therefore
        // offset by the number of known outputs. An eager known-side context may be unable to execute some pure
        // operations (e.g., operations that only a backend can execute), which keeps the call whole as for any other
        // operation. Known inputs that the known program returns unchanged as known outputs keep their original
        // values, as do the known inputs that the residual program receives directly, so that they are materialized
        // in the residual program as they would be without the call.
        let known_inputs = known_input_indices.iter().map(|&index| inputs[index].as_known().cloned().unwrap());
        let known_outputs = match known_program.interpret_in_context(context.parent(), known_inputs.collect()) {
            Err(ProgramError::UnsupportedOperation { .. }) => {
                return context.fold_or_residualize(self.clone(), vec![body.to_program()], inputs, None);
            }
            known_outputs => known_outputs?,
        };
        let known_outputs = known_program
            .output_ids()
            .iter()
            .zip(known_outputs)
            .map(|(output, value)| match known_program.input_ids().iter().position(|input| input == output) {
                Some(position) => inputs[known_input_indices[position]].clone(),
                None => context.known_value(value),
            })
            .collect::<Vec<_>>();
        let known_output_count = outputs.iter().filter(|output| output.is_known()).count();
        let residual_inputs = residual_inputs
            .iter()
            .map(|input| match input {
                ResidualInputSource::UnknownInput(index) | ResidualInputSource::KnownInput(index) => {
                    inputs[*index].clone()
                }
                ResidualInputSource::KnownOutput(index) => known_outputs[*index].clone(),
                ResidualInputSource::ResidualEdge(index) => known_outputs[known_output_count + index].clone(),
            })
            .collect::<Vec<_>>();
        let residual_outputs =
            context.residualize(residual_operation, vec![residual_program], residual_inputs.as_slice())?;
        let outputs = outputs
            .iter()
            .map(|output| match output {
                PartialEvaluationOutput::Known(index) => known_outputs[*index].clone(),
                PartialEvaluationOutput::Unknown(index) => residual_outputs[*index].clone(),
            })
            .collect();
        if let Some(output_types) = output_types {
            PartialEvaluationValue::with_declared_output_types(outputs, &output_types)
        } else {
            Ok(outputs)
        }
    }
}

impl<T: 'static + Type, C: Context<Type = T, Operation: From<RematerializeOperation<T>>>, P: BatchingPolicy<C>>
    BatchableOperation<C, P> for RematerializeOperation<T>
{
    fn batch<D: BatchingDriver<C, P>>(
        &self,
        context: &BatchingContext<C, P>,
        driver: &D,
        inputs: &[P::Batch],
    ) -> Result<Vec<P::Batch>, BatchingError> {
        // Batch the body at its natural output axes and bind the call over the resulting packed values. Policy
        // boundary inputs (e.g., a first-class mapped extent) become additional leading call and body inputs with
        // zero-space tangents. A completely replicated call is batched as well, because batching its body can stage
        // work even then (e.g., an operation with a custom batching rule applies that rule whenever it is batched,
        // whatever its inputs), which keeping the original body would drop. Specialize the batched body to the packed
        // input types so that symbolic extents agree with the call's exact interface.
        let input_axes = inputs.iter().map(P::batch_axis).collect::<Vec<_>>();
        let input_values = inputs.iter().map(P::value).cloned().collect::<Vec<_>>();
        let body = driver.region(0)?;
        let batched_body =
            driver.batch_program(context, body, input_axes.as_slice(), ProgramBatchingOutputAxesPolicy::Natural)?;
        let output_axes = batched_body.output_axes().to_vec();
        let batched_body = context.align_and_adapt_batched_program_outputs(
            driver,
            body,
            input_axes.as_slice(),
            batched_body,
            output_axes.as_slice(),
        )?;
        let mut packed_inputs = P::boundary_inputs(context.axis_extent());
        let boundary_input_count = packed_inputs.len();
        packed_inputs.extend(input_values);
        let packed_input_types = packed_inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let batched_body = batched_body.specialize(packed_input_types.as_slice())?;
        let operation = self.with_remapped_optimization_barrier(|selected| {
            std::iter::repeat_n(false, boundary_input_count).chain(selected.iter().copied()).collect()
        });
        let outputs = context.parent().bind(operation, vec![batched_body], packed_inputs.as_slice())?;
        check_count!("output", outputs, output_axes.len(), ProgramError);
        check_count!("output", body.output_ids(), outputs.len(), ProgramError);
        outputs.into_iter().zip(output_axes).map(|(output, axis)| P::batch(output, axis)).collect()
    }
}

impl<
    C: Context<
            Type: 'static + DifferentiableType,
            Operation: From<RematerializeOperation<C::Type>>
                           + OperationPayloadProjection
                           + PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
        >,
> DifferentiableOperation<C> for RematerializeOperation<C::Type>
where
    for<'t> &'t ArrayType: TryFrom<&'t C::Type>,
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = C::Type, Constant = C::Constant, Operation = C::Operation>,
{
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        // Differentiation follows JAX's `remat_jvp`. The body is differentiated with respect to the inputs that have
        // live tangents (structural zeros get no tangent slot, as JAX drops symbolic-zero tangents), and the driver
        // decides whether that uses the `jvp` or the `jvp_for_transpose` rules of the body, so the default
        // `jvp_for_transpose` of this operation delegates here. When the primal and tangent contexts are shared, the
        // call is bound over the fused derivative program with its incoming flags, which interprets it in eager
        // contexts and keeps the rematerialization boundary in staged ones, for later transforms. Otherwise (e.g., for
        // linearization and reverse mode differentiation), the fused program is partitioned with this call's residual
        // policy: its known program computes the primal outputs together with the values that the policy saves in the
        // primal context, and its residual program recomputes everything else in the tangent context as a
        // differentiated call.
        let body = driver.region(0)?;
        let output_count = body.output_types().len();
        check_count!("input", inputs, body.input_types().len(), ProgramError);
        let active_input_indices = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| match input.tangent() {
                MaybeZero::Value(tangent) if !tangent.r#type().is_zero_space() => Some(index),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut fused_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        if active_input_indices.is_empty() {
            let outputs = context.primal().bind(self.clone(), vec![body.to_program()], fused_inputs.as_slice())?;
            return outputs.into_iter().map(DifferentiationDual::new_with_zero_tangent).collect();
        }

        // The fused program maps the primal inputs followed by the live input tangents to the primal outputs followed
        // by the output tangents that are not structurally zero.
        let output_activity = body.tangent_output_mask(active_input_indices.as_slice())?;
        let fused = driver.jvp_program(body, active_input_indices.as_slice())?;
        fused_inputs
            .extend(active_input_indices.iter().map(|&index| inputs[index].tangent().as_value().unwrap().clone()));

        // The optimization barrier of the fused call additionally selects every live input tangent.
        let fused_operation = self.with_remapped_optimization_barrier(|selected| {
            selected.iter().copied().chain(std::iter::repeat_n(true, active_input_indices.len())).collect()
        });

        let mut outputs = if std::ptr::eq(context.primal(), context.tangent()) {
            context.primal().bind(fused_operation, vec![(*fused).clone()], fused_inputs.as_slice())?
        } else {
            let mut input_known = vec![true; inputs.len()];
            input_known.resize(fused_inputs.len(), false);
            let required_known_outputs = (0..output_count).collect::<Vec<_>>();

            // The fused program is partitioned for repeated residual calls with the residual policy of this call, which
            // also places the residuals of the partitions that the split rules of region-carrying operations construct
            // (refer to `PartialEvaluationContext::with_residual_policy`), so its decisions apply per iteration and per
            // branch. The partition is not retained in the transform cache of the region, so the policy never affects
            // other requests. Saved values are rounded as for partial evaluation, so known consumers and derivative
            // consumers use the same rounded value, and forwarding comes last, as for partial evaluation.
            let placement: Rc<dyn ResidualPlacement<C::Constant, C::Operation>> =
                Rc::new(RoundedResidualPlacement::new(self.policy.clone(), ExcessPrecisionRounding));
            let partition = fused.entry_region_ref().partition_with_configuration(
                input_known.as_slice(),
                true,
                true,
                true,
                Some(required_known_outputs.as_slice()),
                Some(placement),
            );

            // An operation can support a fused derivative that this partition cannot split. Its rule rejects the body
            // only when linearizing it directly, so prefer that error, which names the operation's actual limitation.
            // If the body can be linearized directly, then only this boundary prevents its differentiation.
            let (partition, _) = match partition {
                Ok(partition) => partition,
                Err(error) => {
                    driver.linearize_program(body, active_input_indices.as_slice(), Some(&[]))?;
                    return Err(match error {
                        ProgramError::MalformedProgram(_) => ProgramError::UnsupportedOperation {
                            message: "`rematerialize` cannot divide the derivative of its body into a primal and a \
                                      tangent part because an operation computes both together or their effects are \
                                      ordered (differentiate the body without `rematerialize` instead)"
                                .to_owned(),
                        },
                        error => error,
                    }
                    .into());
                }
            };

            let partition = partition.with_rounded_residuals(&ExcessPrecisionRounding, true)?.forward_residuals()?;
            let residual_operation =
                fused_operation.with_residual_optimization_barrier(&partition).with_differentiated(true);
            partition.interpret_in_context_with(context, fused_inputs.as_slice(), output_count, |program, inputs| {
                Ok(context.tangent().bind(residual_operation, vec![program.clone()], inputs.as_slice())?)
            })?
        };

        check_count!(
            "output",
            outputs,
            output_count + output_activity.iter().filter(|active| **active).count(),
            ProgramError,
        );
        let mut tangents = outputs.split_off(output_count).into_iter();
        outputs
            .into_iter()
            .zip(output_activity)
            .map(|(primal, active)| match active {
                true => DifferentiationDual::new(primal, MaybeZero::Value(tangents.next().unwrap())),
                false => DifferentiationDual::new_with_zero_tangent(primal),
            })
            .collect()
    }
}

impl<
    V: Value<Type: 'static + DifferentiableType + ReferenceMemberType>,
    O: Operation<Type = V::Type>
        + OperationProvider<V::Type, AddOperation<V::Type>, Operation = O>
        + From<RematerializeOperation<V::Type>>
        + ResidualZeroProvider<V::Type, Operation = O>
        + OperationProvider<
            V::Type,
            ReferenceNewOperation<<V::Type as ReferenceMemberType>::Referent, V::Type>,
            Operation = O,
        >,
> TransposableOperation<V, O> for RematerializeOperation<V::Type>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    fn transpose<D: TranspositionDriver<V, O>>(
        &self,
        context: &mut TranspositionContext<V, O>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<V, O>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<V, O>>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        // Transposition follows JAX's `remat_transpose`. The body is transposed with respect to the unknown (i.e.,
        // linear) inputs, and the call is bound with its incoming flags and policy over the transposed body,
        // so that the backward computation keeps its rematerialization boundary and higher-order derivatives keep
        // rematerializing. Any work over the known inputs of the body (e.g., values that the residual program
        // recomputes from the saved ones) is replayed inside the transposed body. The transposed call consumes the
        // cotangents of the non-reference outputs that are not structural zeros (as JAX's `remat_transpose` drops its
        // zero output cotangents), the cotangent references of the inputs whose cotangents accumulate in place (i.e.,
        // live reference state and caller-owned buffers), and the known inputs, in that order, and it produces the
        // cotangents of the linear inputs that return one.
        let body = driver.region(0)?;
        check_count!("input", inputs, body.input_types().len(), ProgramError);
        check_count!("output", outputs, body.output_types().len(), ProgramError);
        check_count!("accumulator", accumulators, inputs.len(), DifferentiationError);
        let cotangents = context.cotangent_destinations(driver, inputs, accumulators)?;

        // A call without live output cotangents and without live reference state is a zero linear map, unless its body
        // has deferred work or observable effects that must run with structurally zero cotangents.
        if outputs.iter().all(MaybeZero::is_zero)
            && !cotangents.has_reference_state_destinations()
            && !body.must_transpose()
        {
            return Ok(());
        }

        let (linear_input_indices, destination_kinds): (Vec<_>, Vec<_>) = inputs
            .iter()
            .zip(cotangents.kinds())
            .enumerate()
            .filter_map(|(index, (input, kind))| input.is_unknown().then_some((index, *kind)))
            .unzip();

        // A structural zero output cotangent seeds nothing, so the body is transposed with it flagged and the
        // transposed call has no input for it, rather than materializing a zero whose runtime extents only peer
        // cotangents or known inputs could supply. The flags follow the body's complete output order; flags of
        // reference outputs are normalized away because those outputs never own a cotangent input.
        let zero_output_cotangents = outputs.iter().map(MaybeZero::is_zero).collect::<Vec<_>>();
        let transposed_body = driver.transpose_program_with_zero_seeds(
            body,
            &linear_input_indices,
            &[],
            &zero_output_cotangents,
            &destination_kinds,
        )?;

        // A reference output forwards an input root whose state cotangent lives in the cotangent reference of that
        // input, so it has no cotangent input either.
        let known_inputs = inputs.iter().filter_map(PartialValue::as_known).cloned().collect::<Vec<_>>();
        let mut call_inputs = Vec::with_capacity(outputs.len() + cotangents.references().len() + known_inputs.len());
        call_inputs.extend(
            outputs
                .iter()
                .zip(body.output_types().iter())
                .filter(|(_, output_type)| !output_type.is_reference())
                .filter_map(|(cotangent, _)| cotangent.as_value())
                .cloned(),
        );
        call_inputs.extend(cotangents.references().iter().cloned());
        let cotangent_input_count = call_inputs.len();
        call_inputs.extend(known_inputs);

        // The optimization barrier of the transposed call selects every live cotangent input and cotangent reference,
        // followed by the original selection of each known input.
        let operation = self.with_remapped_optimization_barrier(|selected| {
            std::iter::repeat_n(true, cotangent_input_count)
                .chain(
                    inputs.iter().zip(selected).filter_map(|(input, selected)| input.is_known().then_some(*selected)),
                )
                .collect()
        });
        let input_cotangents = context.bind(
            O::from(operation),
            AttachedRegions::Callees(&[transposed_body.program().clone()]),
            call_inputs.as_slice(),
        )?;
        let cotangent_types = linear_input_indices
            .iter()
            .map(|&index| inputs[index].r#type().cotangent())
            .collect::<Result<Vec<_>, _>>()?;
        let input_cotangents = transposed_body.assemble_cotangents(&cotangent_types, input_cotangents)?;

        // Only returned cotangents contribute values. Disconnected inputs remain structural zeros; reference
        // destinations were accumulated into in place by the transposed body and contribute nothing further.
        for ((&index, cotangent), cotangent_type) in
            linear_input_indices.iter().zip(input_cotangents).zip(cotangent_types)
        {
            let cotangent = if cotangents.kind(index) == CotangentDestinationKind::Return {
                cotangent.unwrap()
            } else {
                MaybeZero::Zero(cotangent_type)
            };
            accumulators[index].accumulate(context, cotangent)?;
        }
        Ok(())
    }
}

impl From<RematerializeOperation<ArrayType>> for RematerializeOperation<ArrayIrType> {
    #[inline]
    fn from(operation: RematerializeOperation<ArrayType>) -> Self {
        // The operation's lift preserves policy identity together with its lowering and differentiation flags.
        operation.lift()
    }
}

/// [`ResidualRounding`] with which the partial evaluation and differentiation rules of [`RematerializeOperation`] round
/// the values that a rematerialized call saves to the precision of their types, so that the known consumers of each
/// such value and its residual consumers observe the same value, as JAX's `remat_partial_eval` does (refer to
/// [`PartitionedProgram::with_rounded_residuals`] for where those roundings are staged). It rounds arrays of IEEE-style
/// floating-point types narrower than `f32` (i.e., `bf16`, `f16`, and the `f8` formats with infinities), which
/// backends may compute at a higher precision (e.g., in `f32`), with a [`ReducePrecisionOperation`] that simulates
/// their formats without changing the array type. A value that the policy saves through a
/// [`ResidualStorage`](crate::ResidualStorage) is rounded before its store operations receive it, whatever those
/// operations are, so the type that this rounding receives is always the type of the saved value rather than that of
/// its stored representation. It leaves `f32` and wider types unchanged. It also excludes finite-only formats (e.g.,
/// `f8e4m3fn`), because an IEEE-style simulation of their bit widths would map their largest finite values to
/// infinities.
struct ExcessPrecisionRounding;

impl ExcessPrecisionRounding {
    /// Returns the numbers of exponent bits and mantissa bits to which values of type `r#type` are rounded, or
    /// [`None`] when they need no rounding.
    fn bits<T: Type>(r#type: &T) -> Option<(u32, u32)>
    where
        for<'t> &'t ArrayType: TryFrom<&'t T>,
    {
        match <&ArrayType>::try_from(r#type).ok()?.data_type() {
            DataType::BF16 => Some((8, 7)),
            DataType::F16 => Some((5, 10)),
            DataType::F8E5M2 => Some((5, 2)),
            DataType::F8E4M3 => Some((4, 3)),
            DataType::F8E3M4 => Some((3, 4)),
            _ => None,
        }
    }
}

impl<T: Type> ResidualRounding<T> for ExcessPrecisionRounding
where
    for<'t> &'t ArrayType: TryFrom<&'t T>,
{
    #[inline]
    fn rounding_operation(&self, r#type: &T) -> Option<ErasedOperation> {
        let (exponent_bits, mantissa_bits) = Self::bits(r#type)?;
        Some(ErasedOperation::new(ReducePrecisionOperation::<ArrayType>::new(exponent_bits, mantissa_bits)))
    }

    #[inline]
    fn is_rounding(&self, r#type: &T, operation: &dyn OperationPayloadProjection) -> bool {
        operation
            .project_payload(TypeId::of::<ReducePrecisionOperation<ArrayType>>())
            .and_then(|payload| payload.downcast_ref::<ReducePrecisionOperation<ArrayType>>())
            .is_some_and(|operation| Self::bits(r#type) == Some((operation.exponent_bits(), operation.mantissa_bits())))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReference, ArrayType, DataType,
        DimensionBounds, DimensionType, DimensionValue, LogicalMesh, Memory, MeshAxis, MeshAxisType, Shape, Sharding,
        ShardingDimension,
    };
    use crate::batching::{BatchAxis, BatchingLevelExtent, ProgramBatchingOutputAxesPolicy};
    use crate::captures::{CaptureReference, ClosedProgram};
    use crate::contexts::{EagerContext, StagingContext};
    use crate::differentiation::{
        CotangentDestination, CotangentSeed, DotsSavable, DotsWithNoBatchDimensionsSavable, EverythingSavable,
        NothingSavable, OffloadDotsWithNoBatchDimensions, SaveAndOffloadOnlyTheseNames, SaveAnyNamesButThese,
        SaveAnythingExceptTheseNames, SaveFromBothPolicies, SaveOnlyTheseNames, TransposedProgram,
        TransposedProgramCotangent, differentiate_at, rematerialize,
    };
    use crate::macros::check_gradient;
    use crate::operations::arithmetic::{AddOperation, MulOperation};
    use crate::operations::collectives::parallel_reduce::ParallelReduceOperation;
    use crate::operations::comparisons::{CompareOperation, ComparisonDirection};
    use crate::operations::composites::{CompositeTransposeOperation, composite};
    use crate::operations::constants::one_like::OneLike;
    use crate::operations::constants::zero_like::ZeroLikeOperation;
    use crate::operations::control_flow::condition::ConditionOperation;
    use crate::operations::control_flow::scan::ScanOperation;
    use crate::operations::control_flow::r#while::{WHILE_OPERATION_NAME, WhileOperation};
    use crate::operations::debugging::{Print, PrintOperation};
    use crate::operations::differentiation::stop_gradient::StopGradientOperation;
    use crate::operations::dimensions::dimension_add::DimensionAddOperation;
    use crate::operations::dot::{Dot, DotDimensionNumbers, DotOperation};
    use crate::operations::manipulation::conversions::ConvertElementTypeOperation;
    use crate::operations::manipulation::memory::TransferToMemory;
    use crate::operations::quantization::ScaledDotOperation;
    use crate::operations::reductions::ReductionKind;
    use crate::operations::references::{
        ReferenceAddUpdateOperation, ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation,
    };
    use crate::operations::tagging::{Tag, TagOperation};
    use crate::operations::trigonometric::{Cos, CosOperation, Sin, SinOperation};
    use crate::parameters::Placeholder;
    use crate::partial::ResidualPolicy;
    use crate::programs::{
        EffectClass, EffectClasses, ExternalReferenceBinding, Program, ProgramBuilder, ReferenceSource, ReferenceType,
        RegionDriver, RegionRef, TypedProgram, ValueProjection,
    };
    use crate::tracing::{Tracer, TracingContext};

    use super::*;

    type TestIrValue = ArrayIrValue<Array>;
    type TestIrOperation = ArrayIrOperation<Array>;
    type TestTracer = Tracer<TracingContext<Array, ArrayOperation<Array>>>;
    type TestProgram = Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>;

    // The transform tests below stage complete programs rather than using the `check_operation_*` macros, because
    // their subject is the transformation of the attached body region, for which those macros recommend explicit
    // setup. Replaying a program in its input's domain also lets `check_gradient!` evaluate the same boundary
    // with both linearization tracers and concrete arrays.

    /// Returns a [`RematerializeOperation`] over [`ArrayType`] with the default [`NothingSavable`] policy.
    fn rematerialize_operation() -> RematerializeOperation<ArrayType> {
        RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))
    }

    /// Builds the body `x ↦ sin(x) * x` over `f64[]` scalars.
    fn sine_product_body() -> Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![sine, x], None).unwrap()[0];
        builder
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    /// Returns the dot product dimensions that contract two vectors.
    fn vector_dot_dimensions() -> DotDimensionNumbers {
        DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![])
    }

    /// Builds the program `(x, y) ↦ rematerialize(sin(dot(x, x)) * y)` over an `f64[3]` vector `x` and an `f64[]`
    /// scalar `y`, whose call uses the provided operation.
    fn sine_of_dot_program(
        operation: RematerializeOperation<ArrayType>,
    ) -> Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> {
        let vector_type = ArrayType::new_static(DataType::F64, [3]);
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(vector_type.clone());
        let y = body.add_input(scalar_type.clone());
        let dot = DotOperation::new(vector_dot_dimensions());
        let dot = body.add_instruction(dot, Vec::new(), vec![x, x], None).unwrap()[0];
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![dot], None).unwrap()[0];
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![sine, y], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(vector_type);
        let y = builder.add_input(scalar_type);
        let output = builder.add_instruction(operation, vec![body], vec![x, y], None).unwrap()[0];
        builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap()
    }

    /// Builds the program `(lhs, rhs, y) ↦ rematerialize(sin(scaled_dot(lhs, rhs)) * y)` over `f8e4m3fn` element arrays
    /// `lhs` and `rhs` with one leading batching dimension of extent `batch` and an `f32` array `y`, whose call uses
    /// `policy`.
    fn scaled_dot_program(batch: usize, policy: ResidualPolicyReference<ArrayType>) -> TestProgram {
        let lhs_type = ArrayType::new_static(DataType::F8E4M3FN, [batch, 2, 4]);
        let rhs_type = ArrayType::new_static(DataType::F8E4M3FN, [batch, 4, 3]);
        let output_type = ArrayType::new_static(DataType::F32, [batch, 2, 3]);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let lhs = body.add_input(lhs_type.clone());
        let rhs = body.add_input(rhs_type.clone());
        let y = body.add_input(output_type.clone());
        let scaled_dot =
            ScaledDotOperation::new(ScaledDotOperation::default_dimensions(3).unwrap(), DataType::F32, false, false);
        let scaled_dot = body.add_instruction(scaled_dot, Vec::new(), vec![lhs, rhs], None).unwrap()[0];
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![scaled_dot], None).unwrap()[0];
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![sine, y], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let inputs = [lhs_type, rhs_type, output_type].into_iter().map(|r#type| builder.add_input(r#type)).collect();
        let output = builder.add_instruction(RematerializeOperation::new(policy), vec![body], inputs, None).unwrap()[0];
        builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 3], vec![Placeholder])
            .unwrap()
    }

    /// Computes `sin(tag(dot(x, x), "dot"))` for a vector `x`.
    fn tagged_sine_of_dot(x: TestTracer) -> Result<TestTracer, ProgramError> {
        x.dot(&x, &vector_dot_dimensions())?.tag("dot")?.sin()
    }

    /// Differentiates [`tagged_sine_of_dot`] rematerialized with `policy` at `[0.1, 0.2, 0.3]` in reverse mode and
    /// returns its value, its gradient, and the residuals that its pullback saved.
    fn tagged_sine_of_dot_vjp<P: Clone + ResidualPolicy<ArrayType>>(policy: P) -> (Array, Array, Vec<Array>) {
        let function = rematerialize(tagged_sine_of_dot).with_policy(policy);
        let x = Array::vector(vec![0.1f64, 0.2, 0.3]).unwrap();
        let (value, pullback) = differentiate_at(x).vjp(|x| function.call(x)).unwrap();
        let gradient = pullback.apply_materialized(Array::scalar(1.0f64).unwrap()).unwrap();
        (value, gradient, pullback.residuals().to_vec())
    }

    /// Builds `(a, b) ↦ c₀²`, where `c` is the result of swapping the two scan carries twice.
    fn swapping_scan_program() -> Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let _index = body.add_input(ArrayType::scalar(DataType::I64));
        let first = body.add_input(scalar_type.clone());
        let second = body.add_input(scalar_type.clone());
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![second, first], vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let first = builder.add_input(scalar_type.clone());
        let second = builder.add_input(scalar_type);
        let output =
            builder.add_instruction(ScanOperation::new(2, 2), vec![body], vec![first, second], None).unwrap()[0];
        let square = builder.add_instruction(MulOperation::new(), Vec::new(), vec![output, output], None).unwrap()[0];
        builder
            .build::<Vec<Array>, Vec<Array>>(vec![square], vec![Placeholder; 2], vec![Placeholder])
            .unwrap()
    }

    /// Wraps `body` in one rematerialization boundary using `policy`, preserving its flat parameter structure.
    fn rematerialized_program(body: &TestProgram, policy: ResidualPolicyReference<ArrayType>) -> TestProgram {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let region = builder.import_program(body.clone());
        let inputs = body.input_types().into_owned().into_iter().map(|r#type| builder.add_input(r#type)).collect();
        let outputs = builder
            .add_instruction(RematerializeOperation::new(policy), vec![region], inputs, None)
            .unwrap()
            .to_vec();
        builder
            .build(outputs, vec![Placeholder; body.input_ids().len()], vec![Placeholder; body.output_ids().len()])
            .unwrap()
    }

    /// Checks that one residual policy preserves the primal, a non-zero tangent direction, and a unit-seeded pullback.
    fn assert_rematerialized_derivatives(
        body: &TestProgram,
        inputs: &[Array],
        policy: ResidualPolicyReference<ArrayType>,
    ) {
        let name = policy.name().to_owned();
        let program = rematerialized_program(body, policy);
        let expected = body.interpret(inputs.to_vec()).unwrap();
        assert_eq!(program.interpret(inputs.to_vec()), Ok(expected.clone()), "policy `{name}`");
        let tangents = inputs.iter().map(|input| input.one_like().unwrap()).collect::<Vec<_>>();
        let plain_jvp = differentiate_at(inputs.to_vec())
            .jvp(tangents.clone(), |inputs| body.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        let rematerialized_jvp = differentiate_at(inputs.to_vec())
            .jvp(tangents, |inputs| program.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        assert_eq!(plain_jvp.0, expected);
        assert_eq!(rematerialized_jvp, plain_jvp, "policy `{name}`");
        let (plain_value, plain_pullback) = differentiate_at(inputs.to_vec())
            .vjp(|inputs| body.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        let (rematerialized_value, rematerialized_pullback) = differentiate_at(inputs.to_vec())
            .vjp(|inputs| program.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        assert_eq!(plain_value, expected);
        assert_eq!(rematerialized_value, expected, "policy `{name}`");
        let cotangents = expected.iter().map(|output| output.one_like().unwrap()).collect::<Vec<_>>();
        let expected_gradient = plain_pullback.apply(cotangents.clone()).unwrap();
        assert_eq!(rematerialized_pullback.apply(cotangents), Ok(expected_gradient), "policy `{name}`",);
    }

    /// Returns a branch or a scan body that computes `d = tag(sin(x), "save")` and `s = d · d` over `bf16` and returns
    /// `f32(s)`, so that the saved value `d` has a known consumer inside the region.
    fn interior_consumer_region(scan: bool) -> TestProgram {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        if scan {
            builder.add_input(ArrayType::scalar(DataType::I64));
        }
        let x = builder.add_input(ArrayType::scalar(DataType::BF16));
        let d = builder.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let d = builder.add_instruction(TagOperation::new("save"), Vec::new(), vec![d], None).unwrap()[0];
        let s = builder.add_instruction(MulOperation::new(), Vec::new(), vec![d, d], None).unwrap()[0];
        let to_f32 = ConvertElementTypeOperation::new(DataType::F32, false);
        let w = builder.add_instruction(to_f32, Vec::new(), vec![s], None).unwrap()[0];
        let input_count = if scan { 2 } else { 1 };
        builder
            .build::<Vec<Array>, Vec<Array>>(vec![w], vec![Placeholder; input_count], vec![Placeholder])
            .unwrap()
    }

    #[test]
    fn test_rematerialization_optimization_barrier_selects() {
        assert!(RematerializationOptimizationBarrier::All.selects(0));
        assert!(RematerializationOptimizationBarrier::All.selects(7));
        assert!(!RematerializationOptimizationBarrier::None.selects(0));
        let barrier = RematerializationOptimizationBarrier::Inputs(vec![true, false]);
        assert!(barrier.selects(0));
        assert!(!barrier.selects(1));

        // Indices beyond the selection are not selected.
        assert!(!barrier.selects(2));
    }

    #[test]
    fn test_rematerialize() {
        let policy = ResidualPolicyReference::<ArrayType>::new(NothingSavable);
        let operation = RematerializeOperation::new(policy.clone());
        assert_eq!(operation.policy(), &policy);
        assert_eq!(operation.optimization_barrier(), &RematerializationOptimizationBarrier::All);
        assert!(!operation.differentiated());
        assert_eq!(operation.name(), REMATERIALIZE_OPERATION_NAME);
        assert_eq!(operation.region_slots(), &[RegionSlot::computation("body")]);
        assert_eq!(operation.input_region_provenance(0, 2), InputRegionProvenance::Input { index: 2 });
        assert_eq!(operation.input_region_provenance(1, 0), InputRegionProvenance::None);
        assert_eq!(
            operation.output_region_provenance(1),
            vec![OutputRegionProvenance { region_index: 0, output_index: 1 }],
        );

        // Only the fields that differ from their defaults render, and the default policy is omitted.
        assert_eq!(operation.to_string(), "rematerialize");
        let configured = RematerializeOperation::new(ResidualPolicyReference::<ArrayType>::new(DotsSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::None)
            .with_differentiated(true);
        assert_eq!(configured.optimization_barrier(), &RematerializationOptimizationBarrier::None);
        assert!(configured.differentiated());
        assert_eq!(
            configured.to_string(),
            "rematerialize [policy=\"dots_savable\", optimization_barrier=false, differentiated=true]",
        );
        assert_eq!(operation.clone().with_differentiated(true).to_string(), "rematerialize [differentiated=true]");
        assert_eq!(
            operation
                .clone()
                .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![true, false]))
                .to_string(),
            "rematerialize [optimization_barrier=[true, false]]",
        );

        // Operations compare and hash by the identity of their policy definition and by their flags.
        assert_eq!(operation.clone(), operation);
        assert_ne!(operation.clone().with_differentiated(true), operation);
        assert_ne!(rematerialize_operation(), operation);
        let operations = HashSet::from([operation.clone(), configured.clone()]);
        assert!(operations.contains(&operation));
        assert!(operations.contains(&configured));
        assert!(!operations.contains(&operation.clone().with_differentiated(true)));
        assert!(!operations.contains(&rematerialize_operation()));
    }

    #[test]
    fn test_rematerialize_lift() {
        // Lifting keeps the identity of the policy and the flags of the operation.
        let operation = RematerializeOperation::new(ResidualPolicyReference::<ArrayType>::new(DotsSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true]))
            .with_differentiated(true);
        let lifted = operation.lift::<ArrayIrType>();
        assert_eq!(lifted.policy().id(), operation.policy().id());
        assert_eq!(lifted.policy().name(), "dots_savable");
        assert_eq!(lifted.optimization_barrier(), &RematerializationOptimizationBarrier::Inputs(vec![false, true]));
        assert!(lifted.differentiated());
    }

    #[test]
    fn test_rematerialize_type_inference() {
        let scalar = ArrayType::scalar(DataType::F64);
        let operation = rematerialize_operation();
        let body =
            RegionInterface::new(vec![scalar.clone()], vec![scalar.clone(), scalar.clone()], EffectClasses::NONE);

        // The outputs are the outputs of the body, whose inputs must match the instruction inputs.
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar), std::slice::from_ref(&body)),
            Ok(vec![scalar.clone(), scalar.clone()]),
        );
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar), &[]),
            Err(TypeError::invalid("expected 1 region but got 0")),
        );
        assert_eq!(
            operation.infer_output_types(&[ArrayType::scalar(DataType::F32)], std::slice::from_ref(&body)),
            Err(TypeError::invalid(
                "`rematerialize` body input type signature mismatch: expected [f32[]] but got [f64[]]",
            )),
        );

        // An input may refine the body input type (e.g., a placed value for a body traced at its declaration without
        // a sharding), but a body input that the input does not refine is still rejected.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let placed = scalar.clone().with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&placed), std::slice::from_ref(&body)),
            Ok(vec![scalar.clone(), scalar.clone()]),
        );
        let placed_body = RegionInterface::new(vec![placed.clone()], vec![placed.clone()], EffectClasses::NONE);
        assert_eq!(
            operation.infer_output_types(std::slice::from_ref(&scalar), std::slice::from_ref(&placed_body)),
            Err(TypeError::invalid(
                "`rematerialize` body input type signature mismatch: expected [f64[]] but got \
                 [f64[][sharding={mesh<['x'=1:auto]>, []}]]",
            )),
        );
        assert_eq!(
            operation
                .clone()
                .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![true, false]))
                .infer_output_types(std::slice::from_ref(&scalar), std::slice::from_ref(&body)),
            Err(TypeError::invalid("`rematerialize` optimization barrier has 2 entries but the call has 1 inputs")),
        );

        // The body is requested at the instruction input types, which staging instantiates when their type identities
        // differ from the declared ones. The output of the body below is a computed dimension, whose identity the
        // instantiation derives from the input's dimension while keeping its diagnostic label.
        assert_eq!(
            operation.infer_region_input_types(std::slice::from_ref(&scalar), std::slice::from_ref(&body)),
            Ok(vec![Some(vec![scalar.clone()])]),
        );
        assert_eq!(
            operation.infer_region_input_types(std::slice::from_ref(&scalar), &[]),
            Err(TypeError::invalid("expected 1 region but got 0")),
        );
        assert_eq!(
            operation.infer_region_input_types(&[scalar.clone(), scalar.clone()], std::slice::from_ref(&body)),
            Err(TypeError::invalid("declared type count 1 does not match actual type count 2")),
        );
        let bounds = DimensionBounds::new(1, Some(5)).unwrap();
        let extent = DimensionType::new("n", bounds);
        let two = DimensionValue::constant(2).unwrap();
        let addition = DimensionAddOperation::new(&extent, two.r#type().as_ref()).unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let input = builder.add_input(extent.into());
        let two = builder.add_constant(TestIrValue::Dimension(two));
        let sum = builder.add_instruction(addition, Vec::new(), vec![input, two], None).unwrap()[0];
        let body = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![sum], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(body.output_types()[0].to_string(), "dimension<n + 2 ∈ [3, 7)>");
        let (_, program) = TracingContext::<TestIrValue, TestIrOperation>::trace(
            |input: Tracer<TracingContext<TestIrValue, TestIrOperation>>| {
                let context = input.context().clone();
                Ok(context.bind(operation.lift::<ArrayIrType>(), vec![body], std::slice::from_ref(&input))?.remove(0))
            },
            ArrayIrType::from(DimensionType::new("m", bounds)),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<m ∈ [1, 5)> .
                let %1:dimension<n + 2 ∈ [3, 7)> = rematerialize %0 [
                    body={
                        lambda %0:dimension<m ∈ [1, 5)> .
                        let %1:dimension<2> = const 2
                            %2:dimension<n + 2 ∈ [3, 7)> = dimension_add %0 %1
                        in (%2)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_rematerialize_region_data_flow() {
        let operation = rematerialize_operation();
        assert!(matches!(operation.region_data_flow(), RegionDataFlow::Provenance));
        assert_eq!(operation.input_region_provenance(0, 1), InputRegionProvenance::Input { index: 1 });
        assert_eq!(operation.input_region_provenance(1, 1), InputRegionProvenance::None);
        assert_eq!(
            operation.output_region_provenance(1),
            vec![OutputRegionProvenance { region_index: 0, output_index: 1 }],
        );
    }

    #[test]
    fn test_rematerialize_boundary_pruning() {
        // The body maps `(x, y)` to `(sin(x), y)`, so using only the first output drops the input `y` and the second
        // output, together with the optimization barrier selection entry of `y`.
        let scalar = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(scalar.clone());
        let y = body.add_input(scalar.clone());
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![sine, y], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar.clone());
        let y = builder.add_input(scalar);
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true]));
        let outputs = builder.add_instruction(operation, vec![body], vec![x, y], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[0]], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [optimization_barrier=[false]] %0 [
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                ]
                in (%2)"},
        );
    }

    #[test]
    fn test_rematerialize_discharge_references() {
        // The body adds `x` into the reference `r` and returns the value that it then holds. Discharging threads the
        // state of the reference through the body positionally and publishes the mutated state.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = body.add_input(reference_type.clone().into());
        let x = body.add_input(scalar_type.clone().into());
        body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, x], None)
            .unwrap();
        let value = body.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![value], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let reference = builder.add_input(reference_type.into());
        let x = builder.add_input(scalar_type.into());
        let output = builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![reference, x], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let discharged = source.discharge_references(0).unwrap();
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[], %3:f32[] = rematerialize %0 %1 [
                    body={
                        lambda %0:f32[], %1:f32[] .
                        let %2:f32[] = add %0 %1
                        in (%2, %2)
                    },
                ]
                in (%2, %3)"},
        );
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
    }

    #[test]
    fn test_rematerialize_discharge_references_captured_reference() {
        // The body `x ↦ (c += x; read(c))` mutates a captured outer reference `c`. Discharging appends the state of `c`
        // as an input of the call, which carries no derivative values and which its optimization barrier therefore does
        // not select, and publishes the mutated state of `c`.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let mut body =
            ProgramBuilder::<CaptureReference<ArrayIrType>, ArrayIrOperation<CaptureReference<ArrayType>>>::new();
        let x = body.add_input(scalar_type.clone().into());
        let reference = body.add_constant(CaptureReference::new(0, reference_type.into()));
        body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, x], None)
            .unwrap();
        let value = body.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let body = body
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![value],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder =
            ProgramBuilder::<CaptureReference<ArrayIrType>, ArrayIrOperation<CaptureReference<ArrayType>>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type.into());
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![true]))
            .lift::<ArrayIrType>();
        let output = builder.add_instruction(operation, vec![body], vec![x], None).unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let reference = ArrayReference::new(Array::scalar(1.0f32).unwrap());
        let closed = ClosedProgram::new(program, vec![TestIrValue::Reference(reference)]).unwrap();
        let discharged = closed.discharge_references().unwrap();
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[], %3:f32[] = rematerialize [optimization_barrier=[true, false]] %1 %0 [
                    body={
                        lambda %0:f32[], %1:f32[] .
                        let %2:f32[] = add %1 %0
                        in (%2, %2)
                    },
                ]
                in (%2, %3)"},
        );
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Capture { index: 0 }, Some(1))],
        );
    }

    #[test]
    fn test_rematerialize_interpretation() {
        // Outside of differentiation, the call computes what its body computes.
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let outputs = context
            .bind(rematerialize_operation(), vec![sine_product_body()], &[Array::scalar(0.5f64).unwrap()])
            .unwrap();
        assert_eq!(outputs, vec![Array::scalar(0.5f64.sin() * 0.5).unwrap()]);
    }

    #[test]
    fn test_rematerialize_partial_evaluation() {
        // With a known `x` and an unknown `y`, the policy decides what the known side computes: saving nothing forwards
        // `x` to a differentiated call that recomputes the dot product, while saving dot products hoists the dot
        // product out of the call and recomputes only the sine.
        let program = sine_of_dot_program(rematerialize_operation());
        assert_eq!(
            program.partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f64[3] .
                    in (%0)
                }
                residual={
                    lambda %0:f64[], %1:f64[3] .
                    let %2:f64[] = rematerialize [differentiated=true] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[3] .
                            let %2:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %1 %1
                                %3:f64[] = sin %2
                                %4:f64[] = mul %3 %0
                            in (%4)
                        },
                    ]
                    in (%2)
                }"},
        );
        let program = sine_of_dot_program(RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable)));
        assert_eq!(
            program.partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f64[3] .
                    let %1:f64[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %0 %0
                    in (%1)
                }
                residual={
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = sin %1
                                %3:f64[] = mul %2 %0
                            in (%3)
                        },
                    ]
                    in (%2)
                }"},
        );

        // A call whose inputs are all known folds whole, which keeps it undifferentiated on the known side.
        assert_eq!(
            program.partition(&[true, true]).unwrap().to_string(),
            indoc! {"
                partition [known_inputs=[0, 1], residual_inputs=[], outputs=[Known(0)]]
                known={
                    lambda %0:f64[3], %1:f64[] .
                    let %2:f64[] = rematerialize [policy=\"dots_savable\"] %0 %1 [
                        body={
                            lambda %0:f64[3], %1:f64[] .
                            let %2:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %0
                                %3:f64[] = sin %2
                                %4:f64[] = mul %3 %1
                            in (%4)
                        },
                    ]
                    in (%2)
                }
                residual={
                    lambda  .
                    in ()
                }"},
        );

        // The residual call keeps the optimization barrier selection of the unknown `y` and of the known `x`, which the
        // known program forwards unchanged, while it selects the dot product that the known program computes.
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true]));
        assert_eq!(
            sine_of_dot_program(operation).partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f64[3] .
                    in (%0)
                }
                residual={
                    lambda %0:f64[], %1:f64[3] .
                    let %2:f64[] = rematerialize [optimization_barrier=[true, false], differentiated=true] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[3] .
                            let %2:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %1 %1
                                %3:f64[] = sin %2
                                %4:f64[] = mul %3 %0
                            in (%4)
                        },
                    ]
                    in (%2)
                }"},
        );
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, false]));
        assert_eq!(
            sine_of_dot_program(operation).partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f64[3] .
                    let %1:f64[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %0 %0
                    in (%1)
                }
                residual={
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = rematerialize [policy=\"dots_savable\", optimization_barrier=[false, true], differentiated=true] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = sin %1
                                %3:f64[] = mul %2 %0
                            in (%3)
                        },
                    ]
                    in (%2)
                }"},
        );

        // A call over a reference input stays whole and undifferentiated on the residual side, because replaying its
        // known side outside of the call would bypass the reference placement of the active partial evaluation.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = body.add_input(reference_type.clone().into());
        let x = body.add_input(scalar_type.clone().into());
        let value = body.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let sine = ArrayOperation::<Array>::from(SinOperation::<ArrayType>::new());
        let sine = body.add_instruction(sine, Vec::new(), vec![value], None).unwrap()[0];
        let product = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let product = body.add_instruction(product, Vec::new(), vec![sine, x], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let reference = builder.add_input(reference_type.into());
        let x = builder.add_input(scalar_type.into());
        let output = builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![reference, x], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:ref<f32[]> .
                    in (%0)
                }
                residual={
                    lambda %0:f32[], %1:ref<f32[]> .
                    let %2:f32[] = rematerialize %1 %0 [
                        body={
                            lambda %0:ref<f32[]>, %1:f32[] .
                            let %2:f32[] = reference_read %0
                                %3:f32[] = sin %2
                                %4:f32[] = mul %3 %1
                            in (%4)
                        },
                    ]
                    in (%2)
                }"},
        );

        // A body with observable effects stays whole and undifferentiated on the residual side as well, because replaying
        // its known side outside of the call would bypass the effect ordering of the active partial evaluation.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(scalar_type.clone());
        let y = body.add_input(scalar_type.clone());
        let printed = body.add_instruction(PrintOperation::new("x"), Vec::new(), vec![x], None).unwrap()[0];
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![printed, y], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type.clone());
        let y = builder.add_input(scalar_type);
        let output = builder.add_instruction(rematerialize_operation(), vec![body], vec![x, y], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.partition(&[true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f64[] .
                    in (%0)
                }
                residual={
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = rematerialize %1 %0 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = print [label=x] %0
                                %3:f64[] = mul %2 %1
                            in (%3)
                        },
                    ]
                    in (%2)
                }"},
        );
    }

    #[test]
    fn test_rematerialize_partial_evaluation_forwarded_known_inputs() {
        // `(a, b) ↦ a · b + rematerialize((a, b) ↦ a · b)` with an eager known side forwards the known `a` into the
        // differentiated call, which receives it as the same residual input that the outer product uses.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = body.add_input(scalar_type.clone());
        let b = body.add_input(scalar_type.clone());
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![a, b], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let a = builder.add_input(scalar_type.clone());
        let b = builder.add_input(scalar_type.clone());
        let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![a, b], None).unwrap()[0];
        let call = builder.add_instruction(rematerialize_operation(), vec![body], vec![a, b], None).unwrap()[0];
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![product, call], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![sum], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Known(Array::scalar(2.0f64).unwrap()),
                PartialValue::Unknown(scalar_type),
            ])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                    %3:f64[] = rematerialize [differentiated=true] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = mul %1 %0
                            in (%2)
                        },
                    ]
                    %4:f64[] = add %2 %3
                in (%4)"},
        );
    }

    #[test]
    fn test_rematerialize_partial_evaluation_forwarded_known_outputs() {
        // The known sin(a) is both an output and the coefficient of the unknown x. Its residual input must use the
        // known output, and its barrier must be selected even though neither original input was selected.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let angle = body.add_input(scalar_type.clone());
        let multiplier = body.add_input(scalar_type.clone());
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![angle], None).unwrap()[0];
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![sine, multiplier], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![sine, product], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let angle = builder.add_input(scalar_type.clone());
        let multiplier = builder.add_input(scalar_type.clone());
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(EverythingSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, false]));
        let outputs = builder.add_instruction(operation, vec![body], vec![angle, multiplier], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let partition = program.partition(&[true, false]).unwrap();
        assert_eq!(
            partition.to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), ResidualEdge(0)],
                    outputs=[Known(0), Unknown(0)],
                ]
                known={
                    lambda %0:f64[] .
                    let %1:f64[] = sin %0
                    in (%1, %1)
                }
                residual={
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = rematerialize [
                        policy=\"everything_savable\",
                        optimization_barrier=[false, true],
                        differentiated=true,
                    ] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = mul %1 %0
                            in (%2)
                        },
                    ]
                    in (%2)
                }"},
        );

        // Forwarding at the enclosing boundary removes the duplicate known output without changing the residual
        // call's input order or barrier selection.
        assert_eq!(
            partition.forward_residuals().unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0],
                    residual_inputs=[UnknownInput(1), KnownOutput(0)],
                    outputs=[Known(0), Unknown(0)],
                ]
                known={
                    lambda %0:f64[] .
                    let %1:f64[] = sin %0
                    in (%1)
                }
                residual={
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = rematerialize [
                        policy=\"everything_savable\",
                        optimization_barrier=[false, true],
                        differentiated=true,
                    ] %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = mul %1 %0
                            in (%2)
                        },
                    ]
                    in (%2)
                }"},
        );

        let angle = Array::scalar(0.5f64).unwrap();
        let multiplier = Array::scalar(2f64).unwrap();
        let expected = vec![Array::scalar(0.5f64.sin()).unwrap(), Array::scalar(2.0 * 0.5f64.sin()).unwrap()];
        let evaluation = program
            .partially_evaluate(&[PartialValue::Known(angle.clone()), PartialValue::Unknown(scalar_type)])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [
                    policy=\"everything_savable\",
                    optimization_barrier=[false, true],
                    differentiated=true,
                ] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%2)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&multiplier)), Ok(expected.clone()));

        // Unequal tangent and cotangent seeds pin both output positions independently. For f(a, x) = (sin(a),
        // x sin(a)), Jf(3, 5) = (3 cos(a), 6 cos(a) + 5 sin(a)) and Jfᵀ(7, 11) = (29 cos(a), 11 sin(a)).
        let inputs = vec![angle, multiplier];
        let tangents = vec![Array::scalar(3f64).unwrap(), Array::scalar(5f64).unwrap()];
        let (value, tangent) = differentiate_at(inputs.clone())
            .jvp(tangents, |inputs| program.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        assert_eq!(value, expected);
        assert_eq!(
            tangent,
            vec![
                Array::scalar(3.0 * 0.5f64.cos()).unwrap(),
                Array::scalar(6.0 * 0.5f64.cos() + 5.0 * 0.5f64.sin()).unwrap(),
            ],
        );
        let (value, pullback) = differentiate_at(inputs)
            .vjp(|inputs| program.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        assert_eq!(value, expected);
        assert_eq!(
            pullback.apply_materialized(vec![Array::scalar(7f64).unwrap(), Array::scalar(11f64).unwrap()]),
            Ok(vec![Array::scalar(29.0 * 0.5f64.cos()).unwrap(), Array::scalar(11.0 * 0.5f64.sin()).unwrap()]),
        );
    }

    #[test]
    fn test_rematerialize_partial_evaluation_preserves_entry_relationships_across_the_split() {
        // The body declares `[f64[n], f64[n]]` and returns `(sin(a), b · b)`. The call's input types must equal the
        // body's, so `a` and `b` share `n` wherever the call is staged, and a known `a: f64[3]` next to an unknown
        // `b: f64[n]` relates them where `n` enters the evaluation rather than at the call. The split hoists `sin(a)`
        // out of the call and keeps `b · b` in the differentiated call, and the residual program must still reject a
        // `b` of any other length, like the source program does.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()]));
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let a = body.add_input(vector_type.clone());
        let b = body.add_input(vector_type.clone());
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![a], None).unwrap()[0];
        let square = body.add_instruction(MulOperation::new(), Vec::new(), vec![b, b], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![sine, square], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let a = builder.add_input(vector_type.clone());
        let b = builder.add_input(vector_type.clone());
        let outputs =
            builder.add_instruction(rematerialize_operation(), vec![body], vec![a, b], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();

        let known = Array::vector(vec![0.5f64; 3]).unwrap();
        let evaluation = program
            .partially_evaluate(&[PartialValue::Known(known.clone()), PartialValue::Unknown(vector_type)])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:f64[n], %1:f64[3] .
                let %2:f64[3], %3:f64[3] = guard [boundary="partial evaluation", declared_types=[f64[n], f64[n]]] %1 %0
                    %4:f64[3] = rematerialize [differentiated=true] %3 [
                        body={
                            lambda %0:f64[3] .
                            let %1:f64[3] = mul %0 %0
                            in (%1)
                        },
                    ]
                in (%4)"#},
        );
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let conforming = Array::vector(vec![2.0f64; 3]).unwrap();
        assert_eq!(
            evaluation.interpret(&context, std::slice::from_ref(&conforming)),
            program.interpret(vec![known.clone(), conforming]),
        );
        let non_conforming = Array::vector(vec![2.0f64; 4]).unwrap();
        assert!(program.interpret(vec![known.clone(), non_conforming.clone()]).is_err());
        assert_eq!(
            evaluation.interpret(&context, std::slice::from_ref(&non_conforming)),
            program.interpret(vec![known, non_conforming]),
        );
    }

    #[test]
    fn test_rematerialize_partial_evaluation_pending_error() {
        // A partial evaluation that already retained a binding error reports that error before it hoists the known side
        // of a call into the known-side context, which would otherwise stage the dot product into the enclosing trace.
        let trace = TracingContext::<Array, ArrayOperation<Array>>::new();
        let context = PartialEvaluationContext::new(trace.clone());
        let left = context.lift(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap()).unwrap();
        let right = context.lift(Array::vector(vec![1.0f64, 2.0]).unwrap()).unwrap();
        let error = context.bind(MulOperation::new(), Vec::new(), &[left, right]).err().unwrap();
        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid(
                "`mul` input types are not broadcast-compatible; failed to broadcast shape `[2]` to shape `[3]`",
            )),
        );
        let program = sine_of_dot_program(RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable)));
        let inputs = vec![
            PartialEvaluationValue::known(trace.input(ArrayType::new_static(DataType::F64, [3]))),
            context.unknown_input(ArrayType::scalar(DataType::F64), 1),
        ];
        assert_eq!(context.inline_program(&program, inputs).err(), Some(error));
        assert!(trace.builder().borrow().instructions().is_empty());

        // Without a pending error, the same call hoists the dot product into the enclosing trace.
        let trace = TracingContext::<Array, ArrayOperation<Array>>::new();
        let context = PartialEvaluationContext::new(trace.clone());
        let inputs = vec![
            PartialEvaluationValue::known(trace.input(ArrayType::new_static(DataType::F64, [3]))),
            context.unknown_input(ArrayType::scalar(DataType::F64), 1),
        ];
        assert!(context.inline_program(&program, inputs).is_ok());
        let instructions = trace
            .builder()
            .borrow()
            .instructions()
            .iter()
            .map(|instruction| instruction.operation().name())
            .collect::<Vec<_>>();
        assert_eq!(instructions, vec!["dot"]);
    }

    #[test]
    fn test_rematerialize_partial_evaluation_unsupported_known_operation() {
        // The body `(x, y) ↦ parallel_reduce(x, sum) · y` reduces `x` over a manual mesh axis, which an eager known
        // side cannot execute. Saving everything would hoist that reduction out of the call, so the call stays whole
        // and undifferentiated on the residual side instead, for an execution backend that owns the mesh.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("m", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 0);
        let invariant_type = ArrayType::scalar(DataType::F32).with_sharding(sharding.clone()).unwrap();
        let varying_type = ArrayType::scalar(DataType::F32)
            .with_sharding(sharding.with_varying_manual_axes(["m"]).unwrap())
            .unwrap();
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(varying_type.clone());
        let y = body.add_input(invariant_type.clone());
        let sum = ParallelReduceOperation::new(ReductionKind::Sum, "m".to_string()).with_mesh(mesh);
        let sum = body.add_instruction(sum, Vec::new(), vec![x], None).unwrap()[0];
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![sum, y], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(varying_type.clone());
        let y = builder.add_input(invariant_type.clone());
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(EverythingSavable));
        let output = builder.add_instruction(operation, vec![body], vec![x, y], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Known(Array::from_elements(varying_type, &[2.0f32]).unwrap()),
                PartialValue::Unknown(invariant_type),
            ])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['m'=4:manual]>, []}], %1:f32[][sharding={mesh<['m'=4:manual]>, [], varying_manual={'m'}}] .
                let %2:f32[][sharding={mesh<['m'=4:manual]>, []}] = rematerialize [policy=\"everything_savable\"] %1 %0 [
                    body={
                        lambda %0:f32[][sharding={mesh<['m'=4:manual]>, [], varying_manual={'m'}}], %1:f32[][sharding={mesh<['m'=4:manual]>, []}] .
                        let %2:f32[][sharding={mesh<['m'=4:manual]>, []}] = parallel_reduce [kind=sum, axis_name=\"m\", mesh=['m'=4:manual]] %0
                            %3:f32[][sharding={mesh<['m'=4:manual]>, []}] = mul %2 %1
                        in (%3)
                    },
                ]
                in (%2)"},
        );
    }

    #[test]
    fn test_rematerialize_partial_evaluation_scaled_dot_policies() {
        // In `(lhs, rhs, y) ↦ rematerialize(sin(scaled_dot(lhs, rhs)) * y)` with known element arrays and an unknown
        // `y`, the scaled dot is a known factor, which the dot policies classify by JAX's rules for the outputs of
        // `scaled_matmul_wrapper`. Saving dot products hoists it out of the call for any batching extent, while saving
        // the dot products without batching dimensions recomputes it for a batching extent of 2 and hoists it for a
        // batching extent of 1. Partial evaluation does not differentiate, so the missing derivative rule of the scaled
        // dot is never needed.
        let dots = ResidualPolicyReference::new(DotsSavable);
        let unbatched_dots = ResidualPolicyReference::new(DotsWithNoBatchDimensionsSavable);
        assert_eq!(
            scaled_dot_program(2, dots).partition(&[true, true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0, 1],
                    residual_inputs=[UnknownInput(2), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f8e4m3fn[2, 2, 4], %1:f8e4m3fn[2, 4, 3] .
                    let %2:f32[2, 2, 3] = scaled_dot [
                        dimensions=(lhs_contracting=[2], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                        accumulation_type=f32,
                        lhs_scale=false,
                        rhs_scale=false,
                    ] %0 %1
                    in (%2)
                }
                residual={
                    lambda %0:f32[2, 2, 3], %1:f32[2, 2, 3] .
                    let %2:f32[2, 2, 3] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 [
                        body={
                            lambda %0:f32[2, 2, 3], %1:f32[2, 2, 3] .
                            let %2:f32[2, 2, 3] = sin %1
                                %3:f32[2, 2, 3] = mul %2 %0
                            in (%3)
                        },
                    ]
                    in (%2)
                }"},
        );
        assert_eq!(
            scaled_dot_program(2, unbatched_dots).partition(&[true, true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0, 1],
                    residual_inputs=[UnknownInput(2), ResidualEdge(0), ResidualEdge(1)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f8e4m3fn[2, 2, 4], %1:f8e4m3fn[2, 4, 3] .
                    in (%0, %1)
                }
                residual={
                    lambda %0:f32[2, 2, 3], %1:f8e4m3fn[2, 2, 4], %2:f8e4m3fn[2, 4, 3] .
                    let %3:f32[2, 2, 3] = rematerialize [policy=\"dots_with_no_batch_dimensions_savable\", differentiated=true] %0 %1 %2 [
                        body={
                            lambda %0:f32[2, 2, 3], %1:f8e4m3fn[2, 2, 4], %2:f8e4m3fn[2, 4, 3] .
                            let %3:f32[2, 2, 3] = scaled_dot [
                                dimensions=(lhs_contracting=[2], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                                accumulation_type=f32,
                                lhs_scale=false,
                                rhs_scale=false,
                            ] %1 %2
                                %4:f32[2, 2, 3] = sin %3
                                %5:f32[2, 2, 3] = mul %4 %0
                            in (%5)
                        },
                    ]
                    in (%3)
                }"},
        );

        // The array IR universe classifies the scaled dot through its projected array member and reads its batching
        // extent from the array type of its left-hand side input.
        let lhs_type = ArrayType::new_static(DataType::F8E4M3FN, [1, 2, 4]);
        let rhs_type = ArrayType::new_static(DataType::F8E4M3FN, [1, 4, 3]);
        let output_type = ArrayType::new_static(DataType::F32, [1, 2, 3]);
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let lhs = body.add_input(lhs_type.clone().into());
        let rhs = body.add_input(rhs_type.clone().into());
        let y = body.add_input(output_type.clone().into());
        let scaled_dot =
            ScaledDotOperation::new(ScaledDotOperation::default_dimensions(3).unwrap(), DataType::F32, false, false);
        let scaled_dot = ArrayOperation::<Array>::from(scaled_dot);
        let scaled_dot = body.add_instruction(scaled_dot, Vec::new(), vec![lhs, rhs], None).unwrap()[0];
        let sine = ArrayOperation::<Array>::from(SinOperation::<ArrayType>::new());
        let sine = body.add_instruction(sine, Vec::new(), vec![scaled_dot], None).unwrap()[0];
        let product = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let product = body.add_instruction(product, Vec::new(), vec![sine, y], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![product], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let inputs = [lhs_type, rhs_type, output_type]
            .into_iter()
            .map(|r#type| builder.add_input(r#type.into()))
            .collect();
        let operation =
            RematerializeOperation::<ArrayIrType>::new(ResidualPolicyReference::new(DotsWithNoBatchDimensionsSavable));
        let output = builder.add_instruction(operation, vec![body], inputs, None).unwrap()[0];
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![output], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.partition(&[true, true, false]).unwrap().to_string(),
            indoc! {"
                partition [
                    known_inputs=[0, 1],
                    residual_inputs=[UnknownInput(2), ResidualEdge(0)],
                    outputs=[Unknown(0)],
                ]
                known={
                    lambda %0:f8e4m3fn[1, 2, 4], %1:f8e4m3fn[1, 4, 3] .
                    let %2:f32[1, 2, 3] = scaled_dot [
                        dimensions=(lhs_contracting=[2], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                        accumulation_type=f32,
                        lhs_scale=false,
                        rhs_scale=false,
                    ] %0 %1
                    in (%2)
                }
                residual={
                    lambda %0:f32[1, 2, 3], %1:f32[1, 2, 3] .
                    let %2:f32[1, 2, 3] = rematerialize [policy=\"dots_with_no_batch_dimensions_savable\", differentiated=true] %0 %1 [
                        body={
                            lambda %0:f32[1, 2, 3], %1:f32[1, 2, 3] .
                            let %2:f32[1, 2, 3] = sin %1
                                %3:f32[1, 2, 3] = mul %2 %0
                            in (%3)
                        },
                    ]
                    in (%2)
                }"},
        );
    }

    #[test]
    fn test_rematerialize_batching() {
        // Batching batches the body with its natural output axes and keeps the rematerialization boundary.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(sine_product_body());
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(rematerialize_operation(), vec![body], vec![x], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let (batched, output_axes) = program
            .batched(2, ShardingDimension::Replicated, &[BatchAxis::new(0)], ProgramBatchingOutputAxesPolicy::Natural)
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[2] .
                let %1:f64[2] = rematerialize %0 [
                    body={
                        lambda %0:f64[2] .
                        let %1:f64[2] = sin %0
                            %2:f64[2] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)"},
        );
        assert_eq!(
            batched.interpret(vec![Array::vector(vec![0.5f64, 1.5]).unwrap()]),
            Ok(vec![Array::vector(vec![0.5f64.sin() * 0.5, 1.5f64.sin() * 1.5]).unwrap()]),
        );

        // A completely replicated call at an unnamed batching level is bound unchanged.
        let (batched, output_axes) = program
            .batched(
                2,
                ShardingDimension::Replicated,
                &[BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::replicated()]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = rematerialize %0 [
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                            %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%1)"},
        );

        // A mapped reference input enters the batched body as a reference to the stacked values, and the body may
        // forward it as an output. The threaded extent becomes a leading input of the batched call, which its
        // optimization barrier does not select.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = body.add_input(reference_type.clone().into());
        let x = body.add_input(scalar_type.clone().into());
        body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, x], None)
            .unwrap();
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![reference, x], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let reference = builder.add_input(reference_type.into());
        let x = builder.add_input(scalar_type.into());
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![true, true]));
        let outputs = builder
            .add_instruction(operation.lift::<ArrayIrType>(), vec![body], vec![reference, x], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let extent = DimensionValue::constant(3).unwrap();
        let (batched, output_axes) = program
            .batched_with_threaded_extent(
                extent.r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0), BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {"
                lambda %0:dimension<3>, %1:ref<f32[3]>, %2:f32[3] .
                let %3:ref<f32[3]>, %4:f32[3] = rematerialize [optimization_barrier=[false, true, true]] %0 %1 %2 [
                    body={
                        lambda %0:dimension<3>, %1:ref<f32[3]>, %2:f32[3] .
                        let () = reference_add_update %1 %2
                        in (%1, %2)
                    },
                ]
                in (%0, %3, %4)"},
        );
        let counter = ArrayReference::new(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap());
        let outputs = batched
            .interpret(vec![
                TestIrValue::Dimension(extent),
                TestIrValue::Reference(counter.clone()),
                TestIrValue::Array(Array::vector(vec![10.0f32, 20.0, 30.0]).unwrap()),
            ])
            .unwrap();
        assert_eq!(outputs.len(), 3);
        assert_eq!(counter.read(), Ok(Array::vector(vec![11.0f32, 22.0, 33.0]).unwrap()));
    }

    #[test]
    fn test_rematerialize_differentiation() {
        // Forward mode in a shared staged context binds the same call over the fused derivative program, keeping its
        // policy and flags.
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::None)
            .with_differentiated(true);
        assert_eq!(
            sine_of_dot_program(operation).jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                let %4:f64[], %5:f64[] = rematerialize [policy=\"dots_savable\", optimization_barrier=false, differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                        let %4:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %0 %0
                            %5:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %6:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %2
                            %7:f64[] = add %5 %6
                            %8:f64[] = sin %4
                            %9:f64[] = cos %4
                            %10:f64[] = mul %9 %7
                            %11:f64[] = mul %8 %1
                            %12:f64[] = mul %1 %10
                            %13:f64[] = mul %8 %3
                            %14:f64[] = add %12 %13
                        in (%11, %14)
                    },
                ]
                in (%4, %5)"},
        );

        // Inputs whose tangents are zero-space (e.g., integer inputs) get no tangent slot in the fused call, and a call
        // without any live input tangent is bound unchanged over its primal inputs, with structurally zero output
        // tangents.
        let body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F64));
            let n = builder.add_input(ArrayType::scalar(DataType::I64));
            let square = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![n, n], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![square, product], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let n = builder.add_input(ArrayType::scalar(DataType::I64));
        let outputs =
            builder.add_instruction(rematerialize_operation(), vec![body], vec![x, n], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:i64[], %2:f64[] .
                let %3:f64[], %4:i64[], %5:f64[] = rematerialize %0 %1 %2 [
                    body={
                        lambda %0:f64[], %1:i64[], %2:f64[] .
                        let %3:f64[] = mul %0 %0
                            %4:f64[] = mul %0 %2
                            %5:f64[] = mul %0 %2
                            %6:f64[] = add %4 %5
                            %7:i64[] = mul %1 %1
                        in (%3, %7, %6)
                    },
                ]
                in (%3, %4, %5)"},
        );
        let body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let n = builder.add_input(ArrayType::scalar(DataType::I64));
            let product = builder.add_instruction(MulOperation::new(), Vec::new(), vec![n, n], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let n = builder.add_input(ArrayType::scalar(DataType::I64));
        let output = builder.add_instruction(rematerialize_operation(), vec![body], vec![n], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            program.jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:i64[] .
                let %1:i64[] = rematerialize %0 [
                    body={
                        lambda %0:i64[] .
                        let %1:i64[] = mul %0 %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );

        // The optimization barrier of the fused call additionally selects the live input tangents, and that of the
        // differentiated call of a linearization keeps the selection of the primal inputs that it receives unchanged.
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true]));
        assert_eq!(
            sine_of_dot_program(operation.clone()).jvp().unwrap().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                let %4:f64[], %5:f64[] = rematerialize [optimization_barrier=[false, true, true, true]] %0 %1 %2 %3 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                        let %4:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %0 %0
                            %5:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %6:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %2
                            %7:f64[] = add %5 %6
                            %8:f64[] = sin %4
                            %9:f64[] = cos %4
                            %10:f64[] = mul %9 %7
                            %11:f64[] = mul %8 %1
                            %12:f64[] = mul %1 %10
                            %13:f64[] = mul %8 %3
                            %14:f64[] = add %12 %13
                        in (%11, %14)
                    },
                ]
                in (%4, %5)"},
        );
        let linearization = sine_of_dot_program(operation).linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                let %4:f64[] = rematerialize [optimization_barrier=[true, true, false, true], differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                        let %4:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %2
                            %5:f64[] = sin %4
                            %6:f64[] = cos %4
                            %7:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %2
                            %8:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %9:f64[] = add %7 %8
                            %10:f64[] = mul %6 %9
                            %11:f64[] = mul %3 %10
                            %12:f64[] = mul %5 %1
                            %13:f64[] = add %11 %12
                        in (%13)
                    },
                ]
                in (%4)"},
        );

        // Linearization partitions the fused program with the policy of the call: its primal program computes the
        // values that the policy saves, and its tangent program recomputes the others in a differentiated call.
        let linearization = sine_of_dot_program(rematerialize_operation()).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[3], %1:f64[] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %0
                    %3:f64[] = sin %2
                    %4:f64[] = mul %3 %1
                in (%4, %0, %1)
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                let %4:f64[] = rematerialize [differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[] .
                        let %4:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %2
                            %5:f64[] = sin %4
                            %6:f64[] = cos %4
                            %7:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %2
                            %8:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %9:f64[] = add %7 %8
                            %10:f64[] = mul %6 %9
                            %11:f64[] = mul %3 %10
                            %12:f64[] = mul %5 %1
                            %13:f64[] = add %11 %12
                        in (%13)
                    },
                ]
                in (%4)"},
        );
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable));
        let linearization = sine_of_dot_program(operation).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[3], %1:f64[] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %0
                    %3:f64[] = sin %2
                    %4:f64[] = mul %3 %1
                in (%4, %0, %1, %2)
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[], %4:f64[] .
                let %5:f64[] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 %2 %3 %4 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[], %4:f64[] .
                        let %5:f64[] = sin %4
                            %6:f64[] = cos %4
                            %7:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %0 %2
                            %8:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %9:f64[] = add %7 %8
                            %10:f64[] = mul %6 %9
                            %11:f64[] = mul %3 %10
                            %12:f64[] = mul %5 %1
                            %13:f64[] = add %11 %12
                        in (%13)
                    },
                ]
                in (%5)"},
        );
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(EverythingSavable));
        let linearization = sine_of_dot_program(operation).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[3], %1:f64[] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %0
                    %3:f64[] = sin %2
                    %4:f64[] = cos %2
                    %5:f64[] = mul %3 %1
                in (%5, %0, %4, %1, %3)
                lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[], %4:f64[], %5:f64[] .
                let %6:f64[] = rematerialize [policy=\"everything_savable\", differentiated=true] %0 %1 %2 %3 %4 %5 [
                    body={
                        lambda %0:f64[3], %1:f64[], %2:f64[3], %3:f64[], %4:f64[], %5:f64[] .
                        let %6:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %0 %2
                            %7:f64[] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %2 %0
                            %8:f64[] = add %6 %7
                            %9:f64[] = mul %3 %8
                            %10:f64[] = mul %4 %9
                            %11:f64[] = mul %5 %1
                            %12:f64[] = add %10 %11
                        in (%12)
                    },
                ]
                in (%6)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_policies() {
        // The policy of the call decides which residuals its pullback saves, while the value and the gradient are the
        // same for every policy: saving nothing saves only `x`, saving everything also saves the cosine, saving dot
        // products also saves the dot product, offloading policies save it in host memory, and name-based policies
        // follow the tags in the body. The classification of every built-in policy is tested where the policies are
        // defined, in `differentiation::rematerialization`.
        // The gradient of `sin(x · x)` is `2 cos(x · x) x`.
        let x = [0.1f64, 0.2, 0.3];
        let dot = 0.14f64;
        let value = Array::scalar(dot.sin()).unwrap();
        let gradient = Array::vector(x.iter().map(|x| 2.0 * dot.cos() * x).collect::<Vec<_>>()).unwrap();
        let vector = Array::vector(x.to_vec()).unwrap();
        let dot = Array::scalar(dot).unwrap();
        let cosine = Array::scalar(0.14f64.cos()).unwrap();
        let host = Memory::Host { pinned: true };
        assert_eq!(tagged_sine_of_dot_vjp(NothingSavable), (value.clone(), gradient.clone(), vec![vector.clone()]));
        assert_eq!(
            tagged_sine_of_dot_vjp(EverythingSavable),
            (value.clone(), gradient.clone(), vec![vector.clone(), cosine]),
        );
        assert_eq!(
            tagged_sine_of_dot_vjp(DotsSavable),
            (value.clone(), gradient.clone(), vec![vector.clone(), dot.clone()]),
        );
        assert_eq!(
            tagged_sine_of_dot_vjp(OffloadDotsWithNoBatchDimensions::new(host)),
            (value.clone(), gradient.clone(), vec![vector.clone(), dot.transfer_to_memory(host).unwrap()]),
        );
        assert_eq!(tagged_sine_of_dot_vjp(SaveOnlyTheseNames::new(["dot"])), (value, gradient, vec![vector, dot]));

        // All built-in policies preserve the complete differentiation contract, including the policies that select
        // names negatively, combine decisions, or move their saved values through host memory.
        let (_, body) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<TestTracer>| Ok(vec![tagged_sine_of_dot(inputs[0].clone())?]),
            vec![ArrayType::new_static(DataType::F64, [3])],
        )
        .unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %0
                    %2:f64[] = tag [key=dot] %1
                    %3:f64[] = sin %2
                in (%3)"},
        );
        let inputs = [Array::vector(vec![0.1f64, 0.2, 0.3]).unwrap()];
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(EverythingSavable));
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(DotsSavable));
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(DotsWithNoBatchDimensionsSavable),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(OffloadDotsWithNoBatchDimensions::new(host)),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(SaveOnlyTheseNames::new(["dot"])),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(SaveAnyNamesButThese::new(["other"])),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(SaveAnythingExceptTheseNames::new(["dot"])),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(SaveAndOffloadOnlyTheseNames::new(["other"], ["dot"], host).unwrap()),
        );
        assert_rematerialized_derivatives(
            &body,
            &inputs,
            ResidualPolicyReference::new(SaveFromBothPolicies::new(DotsSavable, SaveOnlyTheseNames::new(["dot"]))),
        );

        // The same rematerialized program can be replayed with arrays for finite differences and with tracers for AD.
        let program = rematerialized_program(&body, ResidualPolicyReference::new(DotsSavable));
        check_gradient!(
            |input| program.interpret_in_context(&input.domain(), vec![input]).map(|mut outputs| outputs.remove(0)),
            at = inputs[0].clone(),
            step = 1e-6,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_rematerialize_differentiation_entry_points() {
        // Forward mode, linearization, and reverse mode agree, and linearization saves the residuals that the policy
        // selects: `x` and the dot product.
        let function = rematerialize(tagged_sine_of_dot).with_policy(DotsSavable);
        let x = Array::vector(vec![0.1f64, 0.2, 0.3]).unwrap();
        let tangent = Array::vector(vec![1.0f64, 0.0, 0.0]).unwrap();
        let value = Array::scalar(0.14f64.sin()).unwrap();
        let output_tangent = Array::scalar(0.14f64.cos() * 0.2).unwrap();
        assert_eq!(
            differentiate_at(x.clone()).jvp(tangent.clone(), |x| function.call(x)).unwrap(),
            (value.clone(), output_tangent.clone()),
        );
        let (linearized_value, pushforward) = differentiate_at(x.clone()).linearize(|x| function.call(x)).unwrap();
        assert_eq!(linearized_value, value);
        assert_eq!(pushforward.residuals(), &[x.clone(), Array::scalar(0.14f64).unwrap()]);
        assert_eq!(pushforward.apply(tangent), Ok(output_tangent));
        let gradient = Array::vector(vec![0.2 * 0.14f64.cos(), 0.4 * 0.14f64.cos(), 0.6 * 0.14f64.cos()]).unwrap();
        assert_eq!(differentiate_at(x).value_and_gradient(|x| function.call(x)).unwrap(), (value, gradient));
    }

    #[test]
    fn test_rematerialize_differentiation_composite_body() {
        // The body calls a composite whose JVP rule doubles the derivative of `sin` and whose VJP rule triples it.
        // Forward mode through the call uses the JVP rule, while reverse mode uses the VJP rule, because the driver
        // selects the rule with which the body is differentiated.
        let sine = composite(|x: TestTracer| x.sin())
            .with_jvp(|x, tangent| {
                let tangent = x.cos()? * tangent;
                Ok((x.sin()?, tangent.clone() + tangent))
            })
            .with_vjp(
                |x: TestTracer| Ok((x.sin()?, x.cos()?)),
                |cosine, cotangent| {
                    let cotangent = cosine * cotangent;
                    Ok(cotangent.clone() + cotangent.clone() + cotangent)
                },
            );
        let function = rematerialize(move |x: TestTracer| sine.call(x));
        let x = Array::scalar(0.5f64).unwrap();
        assert_eq!(
            differentiate_at(x.clone()).jvp(Array::scalar(1.0f64).unwrap(), |x| function.call(x)).unwrap(),
            (Array::scalar(0.5f64.sin()).unwrap(), Array::scalar(2.0 * 0.5f64.cos()).unwrap()),
        );
        assert_eq!(differentiate_at(x).gradient(|x| function.call(x)), Ok(Array::scalar(3.0 * 0.5f64.cos()).unwrap()));
    }

    #[test]
    fn test_rematerialize_differentiation_indivisible_body() {
        // The JVP rule prints the tangent before the body prints its output. Prints keep their order, so the output
        // cannot be computed ahead of the tangent.
        let sine = composite(|x: TestTracer| x.sin()).with_jvp(|x, tangent| {
            let tangent = tangent.print("tangent")?;
            Ok((x.sin()?, x.cos()? * tangent))
        });
        let function = rematerialize(move |x: TestTracer| sine.call(x)?.print("output"));
        assert_eq!(
            differentiate_at(Array::scalar(0.5f64).unwrap())
                .linearize(|x| function.call(x))
                .map(|_| ())
                .unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "`rematerialize` cannot divide the derivative of its body into a primal and a tangent part \
                          because an operation computes both together or their effects are ordered (differentiate \
                          the body without `rematerialize` instead)"
                    .to_owned(),
            }
            .into(),
        );
    }

    #[test]
    fn test_rematerialize_differentiation_call_body() {
        // A call with derivatives derived from its primal keeps the same values and derivatives inside a checkpoint.
        let sine = composite(|x: TestTracer| x.sin()).with_jvp_from_primal();
        let (_, body) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<TestTracer>| Ok(vec![sine.call(inputs[0].clone())?]),
            vec![ArrayType::scalar(DataType::F64)],
        )
        .unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = composite [name=\"composite\"] %0 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
        let inputs = [Array::scalar(0.5f64).unwrap()];
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(EverythingSavable));
    }

    #[test]
    fn test_rematerialize_differentiation_call_body_offload() {
        // Differentiating only x makes g(w) an all-known call. Its returned scale still follows the enclosing
        // checkpoint's storage decision when it is tagged after the call, even though the callee itself needs no
        // partial-evaluation split.
        let scale = composite(|weight: TestTracer| weight.sin()).with_jvp_from_primal();
        let scalar_type = ArrayType::scalar(DataType::F64);
        let (_, body) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<TestTracer>| Ok(vec![inputs[0].clone() * scale.call(inputs[1].clone())?.tag("scale")?]),
            vec![scalar_type.clone(); 2],
        )
        .unwrap();
        let host = Memory::Host { pinned: true };
        let policy = SaveAndOffloadOnlyTheseNames::new(Vec::<String>::new(), ["scale"], host).unwrap();
        let program = rematerialized_program(&body, ResidualPolicyReference::new(policy));
        let linearization = program.linearize_with_respect_to(&[0]).unwrap();
        assert_eq!(linearization.residual_count(), 1);
        assert_eq!(&linearization.primal().output_types()[1..], &[scalar_type.clone().with_memory(host)]);
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = composite [name=\"composite\"] %1 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                        in (%1)
                    },
                ]
                    %3:f64[] = tag [key=scale] %2
                    %4:f64[]@Host[Pinned] = transfer_to_memory [destination=Host[Pinned]] %3
                    %5:f64[] = mul %0 %3
                in (%5, %4)
                lambda %0:f64[], %1:f64[]@Host[Pinned] .
                let %2:f64[] = rematerialize [policy=\"save_and_offload_only_these_names\", differentiated=true] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[]@Host[Pinned] .
                        let %2:f64[] = transfer_to_memory [destination=Device] %1
                            %3:f64[] = mul %2 %0
                        in (%3)
                    },
                ]
                in (%2)"},
        );
        let primal = linearization
            .primal()
            .interpret(vec![Array::scalar(2f64).unwrap(), Array::scalar(0.5f64).unwrap()])
            .unwrap();
        let sine = Array::scalar(0.5f64.sin()).unwrap();
        assert_eq!(primal, vec![Array::scalar(2.0 * 0.5f64.sin()).unwrap(), sine.transfer_to_memory(host).unwrap()]);
        let inputs = vec![Array::scalar(1f64).unwrap(), primal[1].clone()];
        assert_eq!(linearization.tangent().interpret(inputs.clone()), Ok(vec![sine.clone()]));
        assert_eq!(linearization.pullback().unwrap().program().interpret(inputs), Ok(vec![sine.clone()]));

        // A tag inside the call is invisible to the policy, which classifies the call itself, as JAX's policies
        // classify `custom_jvp_call`. The policy therefore recomputes the scale, and the differentiated call replays
        // the whole call from `w`, which is saved instead.
        let scale = composite(|weight: TestTracer| weight.sin()?.tag("scale")).with_jvp_from_primal();
        let (_, body) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<TestTracer>| Ok(vec![inputs[0].clone() * scale.call(inputs[1].clone())?]),
            vec![scalar_type.clone(); 2],
        )
        .unwrap();
        let policy = SaveAndOffloadOnlyTheseNames::new(Vec::<String>::new(), ["scale"], host).unwrap();
        let program = rematerialized_program(&body, ResidualPolicyReference::new(policy));
        let linearization = program.linearize_with_respect_to(&[0]).unwrap();
        assert_eq!(linearization.residual_count(), 1);
        assert_eq!(&linearization.primal().output_types()[1..], &[scalar_type]);
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = composite [name=\"composite\"] %1 [
                    primal={
                        lambda %0:f64[] .
                        let %1:f64[] = sin %0
                            %2:f64[] = tag [key=scale] %1
                        in (%2)
                    },
                ]
                    %3:f64[] = mul %0 %2
                in (%3, %1)
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [policy=\"save_and_offload_only_these_names\", differentiated=true] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = composite [name=\"composite\"] %1 [
                            primal={
                                lambda %0:f64[] .
                                let %1:f64[] = sin %0
                                    %2:f64[] = tag [key=scale] %1
                                in (%2)
                            },
                        ]
                            %3:f64[] = mul %2 %0
                        in (%3)
                    },
                ]
                in (%2)"},
        );
        let weight = Array::scalar(0.5f64).unwrap();
        let primal = linearization.primal().interpret(vec![Array::scalar(2f64).unwrap(), weight.clone()]).unwrap();
        assert_eq!(primal, vec![Array::scalar(2.0 * 0.5f64.sin()).unwrap(), weight]);
        let inputs = vec![Array::scalar(1f64).unwrap(), primal[1].clone()];
        assert_eq!(linearization.tangent().interpret(inputs.clone()), Ok(vec![sine.clone()]));
        assert_eq!(linearization.pullback().unwrap().program().interpret(inputs), Ok(vec![sine]));
    }

    #[test]
    fn test_rematerialize_differentiation_nested_policies() {
        // The inner checkpoint saves cos(x²), a computed residual that saving nothing would recompute from x.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let inner = rematerialize(|input: TestTracer| (input.clone() * input).sin()).with_policy(EverythingSavable);
        let (_, inner_program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input: TestTracer| inner.call(input),
            scalar_type.clone(),
        )
        .unwrap();
        let inner_linearization = inner_program.into_flat_program().linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", inner_linearization.primal(), inner_linearization.tangent()),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = sin %1
                    %3:f64[] = cos %1
                in (%2, %0, %3)
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = rematerialize [policy=\"everything_savable\", differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:f64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = mul %1 %0
                            %4:f64[] = mul %1 %0
                            %5:f64[] = add %3 %4
                            %6:f64[] = mul %2 %5
                        in (%6)
                    },
                ]
                in (%3)"},
        );

        // The outer body is sin(sin(x²)). Neither outer policy saves its non-linear intermediates, so its derivative
        // recomputes the inner coefficient and passes it to the inner differentiated checkpoint.
        let (_, body) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<TestTracer>| Ok(vec![inner.call(inputs[0].clone())?.sin()?]),
            vec![scalar_type],
        )
        .unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = rematerialize [policy=\"everything_savable\"] %0 [
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                            %2:f64[] = sin %1
                        in (%2)
                    },
                ]
                    %2:f64[] = sin %1
                in (%2)"},
        );
        let linearization =
            rematerialized_program(&body, ResidualPolicyReference::new(NothingSavable)).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = sin %1
                    %3:f64[] = sin %2
                in (%3, %0)
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [differentiated=true] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = mul %1 %1
                            %3:f64[] = sin %2
                            %4:f64[] = cos %2
                            %5:f64[] = cos %3
                            %6:f64[] = rematerialize [policy=\"everything_savable\", differentiated=true] %0 %1 %4 [
                                body={
                                    lambda %0:f64[], %1:f64[], %2:f64[] .
                                    let %3:f64[] = mul %1 %0
                                        %4:f64[] = mul %1 %0
                                        %5:f64[] = add %3 %4
                                        %6:f64[] = mul %2 %5
                                    in (%6)
                                },
                            ]
                            %7:f64[] = mul %5 %6
                        in (%7)
                    },
                ]
                in (%2)"},
        );
        let linearization =
            rematerialized_program(&body, ResidualPolicyReference::new(DotsSavable)).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = sin %1
                    %3:f64[] = sin %2
                in (%3, %0)
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = mul %1 %1
                            %3:f64[] = sin %2
                            %4:f64[] = cos %2
                            %5:f64[] = cos %3
                            %6:f64[] = rematerialize [policy=\"everything_savable\", differentiated=true] %0 %1 %4 [
                                body={
                                    lambda %0:f64[], %1:f64[], %2:f64[] .
                                    let %3:f64[] = mul %1 %0
                                        %4:f64[] = mul %1 %0
                                        %5:f64[] = add %3 %4
                                        %6:f64[] = mul %2 %5
                                    in (%6)
                                },
                            ]
                            %7:f64[] = mul %5 %6
                        in (%7)
                    },
                ]
                in (%2)"},
        );
        let inputs = [Array::scalar(0.5f64).unwrap()];
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(DotsSavable));
    }

    #[test]
    fn test_rematerialize_differentiation_condition_body() {
        // The predicate depends on the primal. Exercise each non-linear branch without crossing its discontinuity.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let (_, square) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |x: TestTracer| Ok(x.clone() * x),
            scalar_type.clone(),
        )
        .unwrap();
        let (_, cube) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |x: TestTracer| Ok(x.clone() * x.clone() * x),
            scalar_type.clone(),
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let square = builder.import_program(square);
        let cube = builder.import_program(cube);
        let input = builder.add_input(scalar_type);
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let predicate = builder
            .add_instruction(
                CompareOperation::new(ComparisonDirection::GreaterThan),
                Vec::new(),
                vec![input, zero],
                None,
            )
            .unwrap()[0];
        let output = builder
            .add_instruction(ConditionOperation::new(), vec![square, cube], vec![predicate, input], None)
            .unwrap()[0];
        let body = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = zero_like %0
                    %2:bool[] = compare [direction=GreaterThan] %0 %1
                    %3:f64[] = condition %2 %0 [
                        true={
                            lambda %0:f64[] .
                            let %1:f64[] = mul %0 %0
                            in (%1)
                        },
                        false={
                            lambda %0:f64[] .
                            let %1:f64[] = mul %0 %0
                                %2:f64[] = mul %1 %0
                            in (%2)
                        },
                    ]
                in (%3)"},
        );
        let positive = [Array::scalar(2f64).unwrap()];
        let negative = [Array::scalar(-2f64).unwrap()];
        assert_rematerialized_derivatives(&body, &positive, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&body, &negative, ResidualPolicyReference::new(EverythingSavable));
    }

    #[test]
    fn test_rematerialize_differentiation_higher_order() {
        // The staged gradient of `sin(x²)` keeps the differentiated call that recomputes `cos(x²)`, and so does
        // differentiating that gradient in forward mode (i.e., forward over reverse Hessian-vector products) and in
        // reverse mode (i.e., the gradient of the gradient), as well as the gradient of its forward mode derivative.
        let function = rematerialize(|x: TestTracer| (x.clone() * x).sin());
        let (_, gradient) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |x: TestTracer| Ok(differentiate_at(x).gradient(|x| function.call(x))?),
            ArrayType::scalar(DataType::F64),
        )
        .unwrap();
        let gradient = gradient.into_flat_program();
        assert_eq!(
            gradient.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = sin %1
                    %3:f64[] = one [type=f64[]]
                    %4:f64[] = rematerialize [differentiated=true] %3 %0 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = mul %1 %1
                                %3:f64[] = cos %2
                                %4:f64[] = mul %3 %0
                                %5:f64[] = mul %1 %4
                                %6:f64[] = mul %1 %4
                                %7:f64[] = add %5 %6
                            in (%7)
                        },
                    ]
                in (%4)"},
        );
        let hessian_vector_product = gradient.jvp().unwrap();
        assert_eq!(
            hessian_vector_product.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %0 %0
                    %3:f64[] = mul %0 %1
                    %4:f64[] = mul %0 %1
                    %5:f64[] = add %3 %4
                    %6:f64[] = sin %2
                    %7:f64[] = cos %2
                    %8:f64[] = mul %7 %5
                    %9:f64[] = one [type=f64[]]
                    %10:f64[], %11:f64[] = rematerialize [differentiated=true] %9 %0 %1 [
                        body={
                            lambda %0:f64[], %1:f64[], %2:f64[] .
                            let %3:f64[] = mul %1 %1
                                %4:f64[] = mul %1 %2
                                %5:f64[] = mul %1 %2
                                %6:f64[] = add %4 %5
                                %7:f64[] = cos %3
                                %8:f64[] = sin %3
                                %9:f64[] = mul %8 %6
                                %10:f64[] = neg %9
                                %11:f64[] = mul %7 %0
                                %12:f64[] = mul %0 %10
                                %13:f64[] = mul %1 %11
                                %14:f64[] = mul %11 %2
                                %15:f64[] = mul %1 %12
                                %16:f64[] = add %14 %15
                                %17:f64[] = mul %1 %11
                                %18:f64[] = mul %11 %2
                                %19:f64[] = mul %1 %12
                                %20:f64[] = add %18 %19
                                %21:f64[] = add %13 %17
                                %22:f64[] = add %16 %20
                            in (%21, %22)
                        },
                    ]
                in (%10, %11)"},
        );
        let gradient_of_gradient = gradient.linearize().unwrap().pullback().unwrap().into_program();
        assert_eq!(
            gradient_of_gradient.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                let %4:f64[] = rematerialize [differentiated=true] %0 %1 %3 [
                    body={
                        lambda %0:f64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = mul %1 %0
                            %4:f64[] = mul %1 %1
                            %5:f64[] = cos %4
                            %6:f64[] = mul %5 %2
                            %7:f64[] = mul %6 %0
                            %8:f64[] = mul %1 %0
                            %9:f64[] = add %3 %8
                            %10:f64[] = mul %6 %0
                            %11:f64[] = add %7 %10
                            %12:f64[] = mul %2 %9
                            %13:f64[] = neg %12
                            %14:f64[] = sin %4
                            %15:f64[] = mul %14 %13
                            %16:f64[] = mul %1 %15
                            %17:f64[] = add %11 %16
                            %18:f64[] = mul %1 %15
                            %19:f64[] = add %17 %18
                        in (%19)
                    },
                ]
                in (%4)"},
        );

        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |x: TestTracer| function.call(x),
            ArrayType::scalar(DataType::F64),
        )
        .unwrap();
        let gradient_of_jvp =
            program.into_flat_program().jvp().unwrap().linearize().unwrap().pullback().unwrap().into_program();
        assert_eq!(
            gradient_of_jvp.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                let %4:f64[], %5:f64[] = rematerialize [differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                        let %4:f64[] = mul %2 %2
                            %5:f64[] = cos %4
                            %6:f64[] = mul %5 %1
                            %7:f64[] = mul %2 %3
                            %8:f64[] = mul %2 %3
                            %9:f64[] = add %7 %8
                            %10:f64[] = mul %9 %1
                            %11:f64[] = neg %10
                            %12:f64[] = sin %4
                            %13:f64[] = mul %12 %11
                            %14:f64[] = cos %4
                            %15:f64[] = mul %14 %0
                            %16:f64[] = add %13 %15
                            %17:f64[] = mul %2 %6
                            %18:f64[] = mul %3 %6
                            %19:f64[] = mul %2 %6
                            %20:f64[] = add %17 %19
                            %21:f64[] = mul %3 %6
                            %22:f64[] = add %18 %21
                            %23:f64[] = mul %2 %16
                            %24:f64[] = add %22 %23
                            %25:f64[] = mul %2 %16
                            %26:f64[] = add %24 %25
                        in (%26, %20)
                    },
                ]
                in (%4, %5)"},
        );

        // The second derivative of `sin(x²)` is `2 cos(x²) - 4 x² sin(x²)`.
        let x = 0.5f64;
        let second_derivative = 2.0 * (x * x).cos() - 4.0 * x * x * (x * x).sin();
        let outputs = hessian_vector_product.interpret(vec![Array::scalar(x).unwrap(), Array::scalar(1.0).unwrap()]);
        assert_eq!(
            outputs,
            Ok(vec![Array::scalar(2.0 * x * (x * x).cos()).unwrap(), Array::scalar(second_derivative).unwrap()]),
        );
    }

    #[test]
    fn test_rematerialize_batching_applies_custom_batching_rules_to_replicated_inputs() {
        // The body calls an identity composite whose custom batching rule prints its input. A custom batching rule is
        // applied whenever its call is batched, whatever its inputs, so batching the rematerialized call at an unnamed
        // level with a replicated input batches its body as well, and the batched body prints.
        type IrContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let function = composite(|x: Tracer<IrContext>| Ok(x)).with_batching(
            |x: Tracer<IrContext>, axis: BatchAxis, _: BatchingLevelExtent<Tracer<IrContext>>| {
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                Ok((x.print_with_effect_class("batched", EffectClass::DeviceOrderedIo)?.into_value(), axis))
            },
        );
        let (_, region) = IrContext::trace(
            |inputs: Vec<Tracer<IrContext>>| Ok(vec![function.call(inputs[0].clone())?]),
            vec![scalar_type.clone()],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(scalar_type.clone());
        let region = builder.import_program(region);
        let operation = RematerializeOperation::<ArrayIrType>::new(ResidualPolicyReference::new(NothingSavable));
        let outputs = builder.add_instruction(operation, vec![region], vec![input], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let batched = program
            .batched_with_threaded_extent(
                DimensionValue::constant(2).unwrap().r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap();
        assert_eq!(batched.output_axes(), &[BatchAxis::replicated()]);
        assert_eq!(
            batched.into_parts().0.to_string(),
            indoc! {r#"
                lambda %0:dimension<2>, %1:f32[] .
                let %2:f32[] = rematerialize %0 %1 [
                    body={
                        lambda %0:dimension<2>, %1:f32[] .
                        let %2:f32[] = composite [
                            name="composite",
                            non_differentiated_count=1,
                            batching=[(extent=dimension<2>, input_axes=[replicated], output_axes=[replicated])],
                        ] %0 %1 [
                            primal={
                                lambda %0:dimension<2>, %1:f32[] .
                                let %2:f32[] = print [label=batched, effect_class=device_ordered_io] %1
                                in (%2)
                            },
                        ]
                        in (%2)
                    },
                ]
                in (%0, %2)"#},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_batching() {
        // Batching a pullback keeps its differentiated call, and so does differentiating a batched program.
        let linearization = sine_of_dot_program(rematerialize_operation()).linearize().unwrap();
        let (batched_pullback, _) = linearization
            .pullback()
            .unwrap()
            .into_program()
            .batched(
                2,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::new(0), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(
            batched_pullback.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:f64[2, 3], %2:f64[2] .
                let %3:f64[2, 3], %4:f64[2] = rematerialize [differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:f64[2], %1:f64[2, 3], %2:f64[2] .
                        let %3:f64[2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                        ] %1 %1
                            %4:f64[2] = sin %3
                            %5:f64[2] = mul %4 %0
                            %6:f64[2] = mul %2 %0
                            %7:f64[2] = cos %3
                            %8:f64[2] = mul %7 %6
                            %9:f64[2, 3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                            ] %1 %8
                            %10:f64[2, 3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                            ] %8 %1
                            %11:f64[2, 3] = add %9 %10
                        in (%11, %5)
                    },
                ]
                in (%3, %4)"},
        );
        let (batched, _) = sine_of_dot_program(rematerialize_operation())
            .batched(
                2,
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        let pullback_of_batched = batched.linearize().unwrap().pullback().unwrap().into_program();
        assert_eq!(
            pullback_of_batched.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:f64[2, 3], %2:f64[2] .
                let %3:f64[2, 3], %4:f64[2] = rematerialize [differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:f64[2], %1:f64[2, 3], %2:f64[2] .
                        let %3:f64[2] = dot [
                            dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                        ] %1 %1
                            %4:f64[2] = sin %3
                            %5:f64[2] = mul %4 %0
                            %6:f64[2] = mul %2 %0
                            %7:f64[2] = cos %3
                            %8:f64[2] = mul %7 %6
                            %9:f64[2, 3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                            ] %1 %8
                            %10:f64[2, 3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                            ] %8 %1
                            %11:f64[2, 3] = add %9 %10
                        in (%11, %5)
                    },
                ]
                in (%3, %4)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_dynamic_batching_combined_policy() {
        // Mapping only x in f(x, w) = x sin(w) introduces a dynamic broadcast of the replicated scale. Its dimension
        // input does not project into ArrayType, so a lifted combined policy must use its children's native policies.
        let function =
            rematerialize(|inputs: Vec<TestTracer>| Ok(vec![inputs[0].clone() * inputs[1].sin()?.tag("scale")?]))
                .with_policy(SaveFromBothPolicies::new(DotsSavable, SaveOnlyTheseNames::new(["scale"])));
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs| function.call(inputs),
            vec![ArrayType::scalar(DataType::F64); 2],
        )
        .unwrap();
        let program = program.into_unprojected::<TestIrValue, TestIrOperation>().unwrap();
        let extent_type = DimensionType::new("batch", DimensionBounds::new(1, Some(4)).unwrap());
        let (program, output_axes) = program
            .batched_with_threaded_extent(
                extent_type.clone(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 4)>, %1:f64[batch], %2:f64[] .
                let %3:f64[batch] = rematerialize [policy=\"save_from_both_policies\"] %0 %1 %2 [
                    body={
                        lambda %0:dimension<batch ∈ [1, 4)>, %1:f64[batch], %2:f64[] .
                        let %3:f64[] = sin %2
                            %4:f64[] = tag [key=scale] %3
                            %5:f64[batch] = broadcast [output_axes=[]] %4 %0
                            %6:f64[batch] = mul %1 %5
                        in (%6)
                    },
                ]
                in (%0, %3)"},
        );
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 4)>, %1:f64[batch], %2:f64[] .
                let %3:f64[] = sin %2
                    %4:f64[] = tag [key=scale] %3
                    %5:f64[batch] = broadcast [output_axes=[]] %4 %0
                    %6:f64[batch] = mul %1 %5
                in (%0, %6, %0, %1, %2, %4)
                lambda %0:f64[batch], %1:f64[], %2:dimension<batch ∈ [1, 4)>, %3:f64[batch], %4:f64[], %5:f64[] .
                let %6:f64[batch] = rematerialize [policy=\"save_from_both_policies\", differentiated=true] %0 %1 %2 %3 %4 %5 [
                    body={
                        lambda %0:f64[batch], %1:f64[], %2:dimension<batch ∈ [1, 4)>, %3:f64[batch], %4:f64[], %5:f64[] .
                        let %6:f64[] = cos %4
                            %7:f64[batch] = broadcast [output_axes=[]] %5 %2
                            %8:f64[] = mul %6 %1
                            %9:f64[batch] = broadcast [output_axes=[]] %8 %2
                            %10:f64[batch] = mul %7 %0
                            %11:f64[batch] = mul %3 %9
                            %12:f64[batch] = add %10 %11
                        in (%12)
                    },
                ]
                in (%6)"},
        );
        let extent = TestIrValue::Dimension(DimensionValue::new(extent_type, 2).unwrap());
        let primal = linearization
            .primal()
            .interpret(vec![
                extent.clone(),
                TestIrValue::Array(Array::vector(vec![2f64, 3.0]).unwrap()),
                TestIrValue::Array(Array::scalar(0.5f64).unwrap()),
            ])
            .unwrap();
        assert_eq!(
            &primal[..2],
            &[extent, TestIrValue::Array(Array::vector(vec![2.0 * 0.5f64.sin(), 3.0 * 0.5f64.sin()]).unwrap())],
        );
        let mut tangents = vec![
            TestIrValue::Array(Array::vector(vec![1f64, 1.0]).unwrap()),
            TestIrValue::Array(Array::scalar(1f64).unwrap()),
        ];
        tangents.extend(primal.into_iter().skip(2));
        assert_eq!(
            linearization.tangent().interpret(tangents),
            Ok(vec![TestIrValue::Array(
                Array::vector(vec![0.5f64.sin() + 2.0 * 0.5f64.cos(), 0.5f64.sin() + 3.0 * 0.5f64.cos(),]).unwrap()
            )]),
        );
    }

    #[test]
    fn test_rematerialize_differentiation_swapping_scan_carries() {
        // A carry's region-input provenance is not its runtime identity after several iterations. After two swaps,
        // the first carry is the original first input, even though the body forwards its second input to that output.
        let program = swapping_scan_program();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[], %3:f64[] = scan [carry_count=2, iteration_count=2, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f64[], %2:f64[] .
                        in (%2, %1)
                    },
                ]
                    %4:f64[] = mul %2 %2
                in (%4)"},
        );
        let inputs = vec![Array::scalar(2f64).unwrap(), Array::scalar(7f64).unwrap()];
        let expected_value = vec![Array::scalar(4f64).unwrap()];
        let expected_gradient = vec![Array::scalar(4f64).unwrap(), Array::scalar(0f64).unwrap()];
        let cotangent = vec![Array::scalar(1f64).unwrap()];
        let (value, pullback) = differentiate_at(inputs.clone())
            .vjp(|inputs| program.interpret_in_context(&inputs[0].domain(), inputs))
            .unwrap();
        assert_eq!(value, expected_value);
        assert_eq!(pullback.apply_materialized(cotangent.clone()), Ok(expected_gradient.clone()));
        let function =
            rematerialize(|inputs: Vec<TestTracer>| program.interpret_in_context(&inputs[0].domain(), inputs))
                .with_policy(EverythingSavable);
        let (value, pullback) = differentiate_at(inputs).vjp(|inputs| function.call(inputs)).unwrap();
        assert_eq!(value, expected_value);
        assert_eq!(pullback.apply_materialized(cotangent), Ok(expected_gradient));
        let inputs = [Array::scalar(2f64).unwrap(), Array::scalar(7f64).unwrap()];
        assert_rematerialized_derivatives(&program, &inputs, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&program, &inputs, ResidualPolicyReference::new(EverythingSavable));
    }

    #[test]
    fn test_rematerialize_differentiation_scan_body() {
        // The body scans `c * cos(dot(x, x))` over the rows `x` of `xs`. Saving dot products applies to every iteration
        // of the scan: the primal scan stacks the dot products, and the differentiated call recomputes their cosines.
        // The differentiated call also recomputes the per-iteration accumulators `c` from the initial one and the
        // saved dot products, instead of the primal scan stacking them, as JAX does.
        let scan_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let c = builder.add_input(ArrayType::scalar(DataType::F64));
            let x = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
            let dot = DotOperation::new(vector_dot_dimensions());
            let dot = builder.add_instruction(dot, Vec::new(), vec![x, x], None).unwrap()[0];
            let cosine = builder.add_instruction(CosOperation::new(), Vec::new(), vec![dot], None).unwrap()[0];
            let next = builder.add_instruction(MulOperation::new(), Vec::new(), vec![c, cosine], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![next], vec![Placeholder; 3], vec![Placeholder])
                .unwrap()
        };
        let body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let scan_body = builder.import_program(scan_body);
            let c = builder.add_input(ArrayType::scalar(DataType::F64));
            let xs = builder.add_input(ArrayType::new_static(DataType::F64, [2, 3]));
            let scan = ScanOperation::new(1, 2);
            let output = builder.add_instruction(scan, vec![scan_body], vec![c, xs], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let c = builder.add_input(ArrayType::scalar(DataType::F64));
        let xs = builder.add_input(ArrayType::new_static(DataType::F64, [2, 3]));
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(DotsSavable));
        let output = builder.add_instruction(operation, vec![body], vec![c, xs], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[], %1:f64[2, 3] .
                let %2:f64[], %3:f64[2] = scan [carry_count=1, iteration_count=2, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f64[], %2:f64[3] .
                        let %3:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %2 %2
                            %4:f64[] = cos %3
                            %5:f64[] = mul %1 %4
                        in (%5, %3)
                    },
                ]
                in (%2, %1, %3, %0)
                lambda %0:f64[], %1:f64[2, 3], %2:f64[2, 3], %3:f64[2], %4:f64[] .
                let %5:f64[] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 %2 %3 %4 [
                    body={
                        lambda %0:f64[], %1:f64[2, 3], %2:f64[2, 3], %3:f64[2], %4:f64[] .
                        let %5:f64[], %6:f64[2] = scan [carry_count=1, iteration_count=2, reverse=false] %4 %3 [
                            body={
                                lambda %0:i64[], %1:f64[], %2:f64[] .
                                let %3:f64[] = cos %2
                                    %4:f64[] = mul %1 %3
                                in (%4, %1)
                            },
                        ]
                            %7:f64[] = scan [carry_count=1, iteration_count=2, reverse=false] %0 %1 %2 %6 %3 [
                                body={
                                    lambda %0:i64[], %1:f64[], %2:f64[3], %3:f64[3], %4:f64[], %5:f64[] .
                                    let %6:f64[] = cos %5
                                        %7:f64[] = sin %5
                                        %8:f64[] = dot [
                                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                                        ] %2 %3
                                        %9:f64[] = dot [
                                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                                        ] %3 %2
                                        %10:f64[] = add %8 %9
                                        %11:f64[] = mul %7 %10
                                        %12:f64[] = neg %11
                                        %13:f64[] = mul %6 %1
                                        %14:f64[] = mul %4 %12
                                        %15:f64[] = add %13 %14
                                    in (%15)
                                },
                            ]
                        in (%7)
                    },
                ]
                in (%5)"},
        );

        // For rows [1, 0, 0] and [2, 0, 0], the result is c cos(1) cos(4). Check both directions against its
        // analytic derivatives while executing the exact residual boundary asserted above.
        let inputs =
            vec![Array::scalar(2f64).unwrap(), Array::matrix(2, 3, vec![1f64, 0.0, 0.0, 2.0, 0.0, 0.0]).unwrap()];
        let primal = linearization.primal().interpret(inputs).unwrap();
        assert_eq!(primal[0], Array::scalar((2.0 * 1f64.cos()) * 4f64.cos()).unwrap());
        let carry_gradient = 1f64.cos() * 4f64.cos();
        let first_row_gradient = -4.0 * 1f64.sin() * 4f64.cos();
        let second_row_gradient = -8.0 * 1f64.cos() * 4f64.sin();
        let mut tangent_inputs = vec![Array::scalar(1f64).unwrap(), Array::matrix(2, 3, vec![1f64; 6]).unwrap()];
        tangent_inputs.extend(primal.iter().skip(1).cloned());
        let tangent = linearization.tangent().interpret(tangent_inputs).unwrap();
        let expected_tangent = carry_gradient + first_row_gradient + second_row_gradient;
        assert!((tangent[0].elements::<f64>().unwrap()[0] - expected_tangent).abs() < 1e-12);
        let mut pullback_inputs = vec![Array::scalar(1f64).unwrap()];
        pullback_inputs.extend(primal.into_iter().skip(1));
        let gradient = linearization.pullback().unwrap().program().interpret(pullback_inputs).unwrap();
        assert_eq!(gradient.len(), 2);
        assert!((gradient[0].elements::<f64>().unwrap()[0] - carry_gradient).abs() < 1e-12);
        let row_gradients = gradient[1].elements::<f64>().unwrap();
        assert_eq!(row_gradients.len(), 6);
        for (actual, expected) in
            row_gradients.iter().zip([first_row_gradient, 0.0, 0.0, second_row_gradient, 0.0, 0.0])
        {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_rematerialize_differentiation_scan_body_recomputes_carries() {
        // The scans below apply `h ↦ sin(dot(h, x)) + h` over scalar slices `x`, whose linearization reads the carry
        // `h` of every iteration. Under `DotsSavable`, the differentiated call of a single scan recomputes those
        // carries from the initial carry and the saved dot products instead of the primal scan stacking them. The
        // derivatives agree with plain differentiation under several policies and with finite differences for that
        // scan, for a scan whose body scans the rows of a matrix in turn, and for a scan without iterations.
        let step_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let h = builder.add_input(ArrayType::scalar(DataType::F64));
            let x = builder.add_input(ArrayType::scalar(DataType::F64));
            let dot = DotOperation::new(DotDimensionNumbers::new(vec![], vec![], vec![], vec![]));
            let t = builder.add_instruction(dot, Vec::new(), vec![h, x], None).unwrap()[0];
            let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![t], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sine, h], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![next], vec![Placeholder; 3], vec![Placeholder])
                .unwrap()
        };
        let row_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let step_body = builder.import_program(step_body.clone());
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let h = builder.add_input(ArrayType::scalar(DataType::F64));
            let row = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
            let scan = ScanOperation::new(1, 3);
            let next = builder.add_instruction(scan, vec![step_body], vec![h, row], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![next], vec![Placeholder; 3], vec![Placeholder])
                .unwrap()
        };
        let scan_program = |body: &TestProgram, iteration_count: usize, slice_shape: &[usize]| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let body = builder.import_program(body.clone());
            let h = builder.add_input(ArrayType::scalar(DataType::F64));
            let xs_shape = std::iter::once(iteration_count).chain(slice_shape.iter().copied()).collect::<Vec<_>>();
            let xs = builder.add_input(ArrayType::new_static(DataType::F64, xs_shape));
            let scan = ScanOperation::new(1, iteration_count);
            let output = builder.add_instruction(scan, vec![body], vec![h, xs], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let program = scan_program(&step_body, 3, &[]);
        let linearization =
            rematerialized_program(&program, ResidualPolicyReference::new(DotsSavable)).linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f64[], %1:f64[3] .
                let %2:f64[], %3:f64[3] = scan [carry_count=1, iteration_count=3, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = dot [
                            dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                        ] %1 %2
                            %4:f64[] = sin %3
                            %5:f64[] = add %4 %1
                        in (%5, %3)
                    },
                ]
                in (%2, %1, %3, %0)
                lambda %0:f64[], %1:f64[3], %2:f64[3], %3:f64[3], %4:f64[] .
                let %5:f64[] = rematerialize [policy=\"dots_savable\", differentiated=true] %0 %1 %2 %3 %4 [
                    body={
                        lambda %0:f64[], %1:f64[3], %2:f64[3], %3:f64[3], %4:f64[] .
                        let %5:f64[], %6:f64[3] = scan [carry_count=1, iteration_count=3, reverse=false] %4 %3 [
                            body={
                                lambda %0:i64[], %1:f64[], %2:f64[] .
                                let %3:f64[] = sin %2
                                    %4:f64[] = add %3 %1
                                in (%4, %1)
                            },
                        ]
                            %7:f64[] = scan [carry_count=1, iteration_count=3, reverse=false] %0 %1 %2 %6 %3 [
                                body={
                                    lambda %0:i64[], %1:f64[], %2:f64[], %3:f64[], %4:f64[], %5:f64[] .
                                    let %6:f64[] = cos %5
                                        %7:f64[] = dot [
                                            dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                                        ] %1 %3
                                        %8:f64[] = dot [
                                            dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                                        ] %4 %2
                                        %9:f64[] = add %7 %8
                                        %10:f64[] = mul %6 %9
                                        %11:f64[] = add %10 %1
                                    in (%11)
                                },
                            ]
                        in (%7)
                    },
                ]
                in (%5)"},
        );

        let h = Array::scalar(0.5f64).unwrap();
        let cases = [
            (program, Array::vector(vec![0.25f64, -1.5, 2.0]).unwrap()),
            (scan_program(&row_body, 2, &[3]), Array::matrix(2, 3, vec![0.25f64, -1.5, 2.0, 1.0, 0.5, -0.75]).unwrap()),
            (scan_program(&step_body, 0, &[]), Array::vector(Vec::<f64>::new()).unwrap()),
        ];
        for (program, xs) in cases {
            let inputs = [h.clone(), xs.clone()];
            assert_rematerialized_derivatives(&program, &inputs, ResidualPolicyReference::new(DotsSavable));
            assert_rematerialized_derivatives(&program, &inputs, ResidualPolicyReference::new(NothingSavable));
            assert_rematerialized_derivatives(&program, &inputs, ResidualPolicyReference::new(EverythingSavable));
            let program = &rematerialized_program(&program, ResidualPolicyReference::new(DotsSavable));
            check_gradient!(
                |h, xs| program.interpret_in_context(&h.domain(), vec![h, xs]).map(|mut outputs| outputs.remove(0)),
                at = h.clone(),
                with = xs.clone(),
                step = 1e-6,
                tolerance = 1e-6,
            );
            check_gradient!(
                |xs, h| program.interpret_in_context(&xs.domain(), vec![h, xs]).map(|mut outputs| outputs.remove(0)),
                at = xs,
                with = h.clone(),
                step = 1e-6,
                tolerance = 1e-6,
            );
        }
    }

    #[test]
    fn test_rematerialize_differentiation_scan_body_stacks_carries_with_effects() {
        // The body `h ↦ sin(dot(h, x)) + print(h)` prints its carry, so its carry chain has an effect that the
        // differentiated call must not replay. The primal scan therefore keeps stacking the carries that the
        // linearization reads, exactly as without a residual policy, and the gradient still agrees with finite
        // differences.
        let body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let h = builder.add_input(ArrayType::scalar(DataType::F64));
            let x = builder.add_input(ArrayType::scalar(DataType::F64));
            let dot = DotOperation::new(DotDimensionNumbers::new(vec![], vec![], vec![], vec![]));
            let t = builder.add_instruction(dot, Vec::new(), vec![h, x], None).unwrap()[0];
            let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![t], None).unwrap()[0];
            let printed = builder.add_instruction(PrintOperation::new("h"), Vec::new(), vec![h], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sine, printed], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![next], vec![Placeholder; 3], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let h = builder.add_input(ArrayType::scalar(DataType::F64));
        let xs = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
        let output = builder.add_instruction(ScanOperation::new(1, 3), vec![body], vec![h, xs], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let program = &rematerialized_program(&program, ResidualPolicyReference::new(DotsSavable));
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[3] .
                let %2:f64[], %3:f64[3], %4:f64[3] = scan [carry_count=1, iteration_count=3, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = dot [
                            dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                        ] %1 %2
                            %4:f64[] = sin %3
                            %5:f64[] = print [label=h] %1
                            %6:f64[] = add %4 %5
                        in (%6, %1, %3)
                    },
                ]
                in (%2, %1, %3, %4)"},
        );
        check_gradient!(
            |h, xs| program.interpret_in_context(&h.domain(), vec![h, xs]).map(|mut outputs| outputs.remove(0)),
            at = Array::scalar(0.5f64).unwrap(),
            with = Array::vector(vec![0.25f64, -1.5, 2.0]).unwrap(),
            step = 1e-6,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_rematerialize_differentiation_bounded_while_body() {
        // The predicate remains true, so the semantic bound ends the loop after two squarings: x ↦ x⁴.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut condition = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = condition.add_input(scalar_type.clone());
        let predicate = condition
            .add_instruction(CompareOperation::new(ComparisonDirection::Equal), Vec::new(), vec![input, input], None)
            .unwrap()[0];
        let condition = condition
            .build::<Vec<Array>, Vec<Array>>(vec![predicate], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let (_, square) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |x: TestTracer| Ok(x.clone() * x),
            scalar_type.clone(),
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let condition = builder.import_program(condition);
        let square = builder.import_program(square);
        let input = builder.add_input(scalar_type);
        let output = builder
            .add_instruction(
                WhileOperation::new().with_iteration_bound(2).unwrap(),
                vec![condition, square],
                vec![input],
                None,
            )
            .unwrap()[0];
        let body = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = while [iteration_bound=2] %0 [
                    condition={
                        lambda %0:f64[] .
                        let %1:bool[] = compare [direction=Equal] %0 %0
                        in (%1)
                    },
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = mul %0 %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );
        let inputs = [Array::scalar(2f64).unwrap()];
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(NothingSavable));
        assert_rematerialized_derivatives(&body, &inputs, ResidualPolicyReference::new(EverythingSavable));
    }

    #[test]
    fn test_rematerialize_differentiation_unbounded_while_body() {
        // The body `while (x < 16) { x = x * x }` has no reverse mode derivative, but evaluating it and differentiating
        // it in forward mode derive nothing that only reverse mode needs. At `x = 2`, the loop computes `x⁴` locally.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let condition = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let x = builder.add_input(scalar_type.clone());
            let threshold = builder.add_constant(Array::scalar(16.0f64).unwrap());
            let comparison = CompareOperation::new(ComparisonDirection::LessThan);
            let predicate = builder.add_instruction(comparison, Vec::new(), vec![x, threshold], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![predicate], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let while_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let x = builder.add_input(scalar_type.clone());
            let square = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![square], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let condition = builder.import_program(condition);
            let while_body = builder.import_program(while_body);
            let x = builder.add_input(scalar_type.clone());
            let output =
                builder.add_instruction(WhileOperation::new(), vec![condition, while_body], vec![x], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type);
        let output = builder.add_instruction(rematerialize_operation(), vec![body], vec![x], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(program.interpret(vec![Array::scalar(2.0f64).unwrap()]), Ok(vec![Array::scalar(16.0f64).unwrap()]));
        let jvp = program.jvp().unwrap();
        assert_eq!(
            jvp.interpret(vec![Array::scalar(2.0f64).unwrap(), Array::scalar(1.0f64).unwrap()]),
            Ok(vec![Array::scalar(16.0f64).unwrap(), Array::scalar(32.0f64).unwrap()]),
        );
        assert!(matches!(
            program.linearize().unwrap().pullback(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message })) if message
                == format!(
                    "`{WHILE_OPERATION_NAME}` does not support transposition (reverse mode differentiation through \
                     staged linear `{WHILE_OPERATION_NAME}` loops is not supported; eager differentiation executes \
                     concrete duals, and the forward mode rule of loops built with `with_iteration_bound` stages a \
                     transposable masked scan)",
                ),
        ));
    }

    #[test]
    fn test_rematerialize_differentiation_excess_precision() {
        // Saving everything for `x ↦ sin(x)²` over `bf16` saves `sin(x)` and `cos(x)`. The primal program also squares
        // `sin(x)`, so it is rounded to `bf16` right after its producer, and both its primal consumer and the tangent
        // program observe the rounded value even when a backend computes `sin(x)` in a wider type. The cosine feeds
        // only the tangent program and is not rounded.
        let scalar_type = ArrayType::scalar(DataType::BF16);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(scalar_type.clone());
        let sine = body.add_instruction(SinOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let square = body.add_instruction(MulOperation::new(), Vec::new(), vec![sine, sine], None).unwrap()[0];
        let body = body.build::<Vec<Array>, Vec<Array>>(vec![square], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type);
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(EverythingSavable));
        let output = builder.add_instruction(operation, vec![body], vec![x], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:bf16[] .
                let %1:bf16[] = sin %0
                    %2:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %1
                    %3:bf16[] = cos %0
                    %4:bf16[] = mul %2 %2
                in (%4, %3, %2)
                lambda %0:bf16[], %1:bf16[], %2:bf16[] .
                let %3:bf16[] = rematerialize [policy=\"everything_savable\", differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:bf16[], %1:bf16[], %2:bf16[] .
                        let %3:bf16[] = mul %1 %0
                            %4:bf16[] = mul %2 %3
                            %5:bf16[] = mul %2 %3
                            %6:bf16[] = add %4 %5
                        in (%6)
                    },
                ]
                in (%3)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_excess_precision_condition_body() {
        // The body `(x, s) ↦ w · s` computes `w = f32(t)` for `t = tag(x², "t")` (or `tag(x³, "t")` when `x ≤ 0`) over
        // `bf16` in a condition on `stop_gradient(x)`, which therefore has no tangent inputs. Saving `t` splits the
        // all-known condition on residual demand: the primal condition saves `t` from the branch that runs and computes
        // `w` from it, and the tangent condition recomputes `w` from the saved `t`. Each primal branch rounds `t` right
        // after its producer, so that `w` and the tangent agree even when a backend computes `t` in a wider type,
        // rather than only the enclosing primal program receiving a rounded `t`.
        let branch = |cube: bool| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::BF16));
            let mut t = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            if cube {
                t = builder.add_instruction(MulOperation::new(), Vec::new(), vec![t, x], None).unwrap()[0];
            }
            let t = builder.add_instruction(TagOperation::new("t"), Vec::new(), vec![t], None).unwrap()[0];
            let to_f32 = ConvertElementTypeOperation::new(DataType::F32, false);
            let w = builder.add_instruction(to_f32, Vec::new(), vec![t], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![w], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let square = builder.import_program(branch(false));
        let cube = builder.import_program(branch(true));
        let x = builder.add_input(ArrayType::scalar(DataType::BF16));
        let s = builder.add_input(ArrayType::scalar(DataType::F32));
        let x = builder.add_instruction(StopGradientOperation::default(), Vec::new(), vec![x], None).unwrap()[0];
        let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let predicate = CompareOperation::new(ComparisonDirection::GreaterThan);
        let predicate = builder.add_instruction(predicate, Vec::new(), vec![x, zero], None).unwrap()[0];
        let condition = ConditionOperation::new();
        let w = builder.add_instruction(condition, vec![square, cube], vec![predicate, x], None).unwrap()[0];
        let y = builder.add_instruction(MulOperation::new(), Vec::new(), vec![w, s], None).unwrap()[0];
        let body = builder.build::<Vec<Array>, Vec<Array>>(vec![y], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let program = rematerialized_program(&body, ResidualPolicyReference::new(SaveOnlyTheseNames::new(["t"])));
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:bf16[], %1:f32[] .
                let %2:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %0
                    %3:bf16[] = stop_gradient %2
                    %4:bf16[] = zero [type=bf16[]]
                    %5:bool[] = compare [direction=GreaterThan] %3 %4
                    %6:f32[], %7:bf16[] = condition %5 %3 [
                        true={
                            lambda %0:bf16[] .
                            let %1:bf16[] = mul %0 %0
                                %2:bf16[] = tag [key=t] %1
                                %3:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %2
                                %4:f32[] = convert_element_type [data_type=f32] %3
                            in (%4, %3)
                        },
                        false={
                            lambda %0:bf16[] .
                            let %1:bf16[] = mul %0 %0
                                %2:bf16[] = mul %1 %0
                                %3:bf16[] = tag [key=t] %2
                                %4:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %3
                                %5:f32[] = convert_element_type [data_type=f32] %4
                            in (%5, %4)
                        },
                    ]
                    %8:f32[] = mul %6 %1
                in (%8, %2, %7)
                lambda %0:bf16[], %1:f32[], %2:bf16[], %3:bf16[] .
                let %4:f32[] = rematerialize [policy=\"save_only_these_names\", differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:bf16[], %1:f32[], %2:bf16[], %3:bf16[] .
                        let %4:bf16[] = stop_gradient %2
                            %5:bf16[] = zero [type=bf16[]]
                            %6:bool[] = compare [direction=GreaterThan] %4 %5
                            %7:f32[] = condition %6 %3 [
                                true={
                                    lambda %0:bf16[] .
                                    let %1:f32[] = convert_element_type [data_type=f32] %0
                                    in (%1)
                                },
                                false={
                                    lambda %0:bf16[] .
                                    let %1:f32[] = convert_element_type [data_type=f32] %0
                                    in (%1)
                                },
                            ]
                            %8:f32[] = mul %7 %1
                        in (%8)
                    },
                ]
                in (%4)"},
        );
    }

    #[test]
    fn test_rematerialize_excess_precision_rounds_split_values_before_their_interior_consumers() {
        // The body `(x, y) ↦ f32(s) · y` computes `s = d · d` for a saved `d = tag(sin(x), "save")` over `bf16`, in a
        // condition on `stop_gradient(x)` or in a scan over the elements of `x`. The known part of the region returns
        // `d` as an additional result, rounded right after its producer inside the region. Linearization keeps `s` in
        // the primal program, where it reads the rounded `d`, so that `s` and the tangent work that receives the saved
        // `d` agree even when a backend computes `d` in a wider type. Partial evaluation with only `x` known leaves
        // `s` to the residual program, so its known region only returns the rounded `d`.
        let program = |scan: bool| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let shape: &[usize] = if scan { &[2] } else { &[] };
            let x = builder.add_input(ArrayType::new_static(DataType::BF16, shape.to_vec()));
            let y = builder.add_input(ArrayType::new_static(DataType::F32, shape.to_vec()));
            let w = if scan {
                let body = builder.import_program(interior_consumer_region(true));
                builder.add_instruction(ScanOperation::new(0, 2), vec![body], vec![x], None).unwrap()[0]
            } else {
                let x =
                    builder.add_instruction(StopGradientOperation::default(), Vec::new(), vec![x], None).unwrap()[0];
                let zero = builder.add_instruction(ZeroLikeOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
                let predicate = CompareOperation::new(ComparisonDirection::GreaterThan);
                let predicate = builder.add_instruction(predicate, Vec::new(), vec![x, zero], None).unwrap()[0];
                let branches = [
                    builder.import_program(interior_consumer_region(false)),
                    builder.import_program(interior_consumer_region(false)),
                ];
                builder
                    .add_instruction(ConditionOperation::new(), branches.to_vec(), vec![predicate, x], None)
                    .unwrap()[0]
            };
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![w, y], None).unwrap()[0];
            let body = builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap();
            rematerialized_program(&body, ResidualPolicyReference::new(SaveOnlyTheseNames::new(["save"])))
        };

        let condition = program(false);
        assert_eq!(
            condition.linearize().unwrap().primal().to_string(),
            indoc! {"
                lambda %0:bf16[], %1:f32[] .
                let %2:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %0
                    %3:bf16[] = stop_gradient %2
                    %4:bf16[] = zero [type=bf16[]]
                    %5:bool[] = compare [direction=GreaterThan] %3 %4
                    %6:f32[], %7:bf16[] = condition %5 %3 [
                        true={
                            lambda %0:bf16[] .
                            let %1:bf16[] = sin %0
                                %2:bf16[] = tag [key=save] %1
                                %3:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %2
                                %4:bf16[] = mul %3 %3
                                %5:f32[] = convert_element_type [data_type=f32] %4
                            in (%5, %3)
                        },
                        false={
                            lambda %0:bf16[] .
                            let %1:bf16[] = sin %0
                                %2:bf16[] = tag [key=save] %1
                                %3:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %2
                                %4:bf16[] = mul %3 %3
                                %5:f32[] = convert_element_type [data_type=f32] %4
                            in (%5, %3)
                        },
                    ]
                    %8:f32[] = mul %6 %1
                in (%8, %2, %7)"},
        );
        assert_eq!(
            condition.partition(&[true, false]).unwrap().known_program().to_string(),
            indoc! {"
                lambda %0:bf16[] .
                let %1:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %0
                    %2:bf16[] = stop_gradient %1
                    %3:bf16[] = zero [type=bf16[]]
                    %4:bool[] = compare [direction=GreaterThan] %2 %3
                    %5:bf16[] = condition %4 %2 [
                        true={
                            lambda %0:bf16[] .
                            let %1:bf16[] = sin %0
                                %2:bf16[] = tag [key=save] %1
                                %3:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %2
                            in (%3)
                        },
                        false={
                            lambda %0:bf16[] .
                            let %1:bf16[] = sin %0
                                %2:bf16[] = tag [key=save] %1
                                %3:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %2
                            in (%3)
                        },
                    ]
                in (%1, %5)"},
        );

        let scan = program(true);
        assert_eq!(
            scan.linearize().unwrap().primal().to_string(),
            indoc! {"
                lambda %0:bf16[2], %1:f32[2] .
                let %2:bf16[2] = reduce_precision [exponent_bits=8, mantissa_bits=7] %0
                    %3:f32[2], %4:bf16[2] = scan [carry_count=0, iteration_count=2, reverse=false] %2 [
                        body={
                            lambda %0:i64[], %1:bf16[] .
                            let %2:bf16[] = sin %1
                                %3:bf16[] = tag [key=save] %2
                                %4:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %3
                                %5:bf16[] = mul %4 %4
                                %6:f32[] = convert_element_type [data_type=f32] %5
                            in (%6, %4)
                        },
                    ]
                    %5:f32[2] = mul %3 %1
                in (%5, %4, %2, %1)"},
        );
        assert_eq!(
            scan.partition(&[true, false]).unwrap().known_program().to_string(),
            indoc! {"
                lambda %0:bf16[2] .
                let %1:bf16[2] = scan [carry_count=0, iteration_count=2, reverse=false] %0 [
                    body={
                        lambda %0:i64[], %1:bf16[] .
                        let %2:bf16[] = sin %1
                            %3:bf16[] = tag [key=save] %2
                            %4:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %3
                        in (%4)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_excess_precision_scan_body() {
        // The body `(xs, s) ↦ ws ⊙ s` scans `w = f32(t)` for `t = tag(x², "t")` over the `bf16` elements `x` of `xs`.
        // Saving `t` splits the scan by knownness: the primal scan stacks `t` on every iteration and computes `w` from
        // it. Each iteration of the primal scan rounds `t` right after its producer, so that `w` and the stacked `t`
        // that the tangent program receives agree even when a backend computes `t` in a wider type.
        let scan_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let x = builder.add_input(ArrayType::scalar(DataType::BF16));
            let t = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            let t = builder.add_instruction(TagOperation::new("t"), Vec::new(), vec![t], None).unwrap()[0];
            let to_f32 = ConvertElementTypeOperation::new(DataType::F32, false);
            let w = builder.add_instruction(to_f32, Vec::new(), vec![t], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![w], vec![Placeholder; 2], vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let scan_body = builder.import_program(scan_body);
        let xs = builder.add_input(ArrayType::new_static(DataType::BF16, [2]));
        let s = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let ws = builder.add_instruction(ScanOperation::new(0, 2), vec![scan_body], vec![xs], None).unwrap()[0];
        let y = builder.add_instruction(MulOperation::new(), Vec::new(), vec![ws, s], None).unwrap()[0];
        let body = builder.build::<Vec<Array>, Vec<Array>>(vec![y], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let program = rematerialized_program(&body, ResidualPolicyReference::new(SaveOnlyTheseNames::new(["t"])));
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:bf16[2], %1:f32[2] .
                let %2:bf16[2] = reduce_precision [exponent_bits=8, mantissa_bits=7] %0
                    %3:f32[2], %4:bf16[2] = scan [carry_count=0, iteration_count=2, reverse=false] %2 [
                        body={
                            lambda %0:i64[], %1:bf16[] .
                            let %2:bf16[] = mul %1 %1
                                %3:bf16[] = tag [key=t] %2
                                %4:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %3
                                %5:f32[] = convert_element_type [data_type=f32] %4
                            in (%5, %4)
                        },
                    ]
                    %5:f32[2] = mul %3 %1
                in (%5, %2, %1, %4)
                lambda %0:bf16[2], %1:f32[2], %2:bf16[2], %3:f32[2], %4:bf16[2] .
                let %5:f32[2] = rematerialize [policy=\"save_only_these_names\", differentiated=true] %0 %1 %2 %3 %4 [
                    body={
                        lambda %0:bf16[2], %1:f32[2], %2:bf16[2], %3:f32[2], %4:bf16[2] .
                        let %5:f32[2] = scan [carry_count=0, iteration_count=2, reverse=false] %4 [
                            body={
                                lambda %0:i64[], %1:bf16[] .
                                let %2:f32[] = convert_element_type [data_type=f32] %1
                                in (%2)
                            },
                        ]
                            %6:f32[2] = scan [carry_count=0, iteration_count=2, reverse=false] %0 %2 [
                                body={
                                    lambda %0:i64[], %1:bf16[], %2:bf16[] .
                                    let %3:bf16[] = mul %2 %1
                                        %4:bf16[] = mul %2 %1
                                        %5:bf16[] = add %3 %4
                                        %6:f32[] = convert_element_type [data_type=f32] %5
                                    in (%6)
                                },
                            ]
                            %7:f32[2] = mul %3 %6
                            %8:f32[2] = mul %5 %1
                            %9:f32[2] = add %7 %8
                        in (%9)
                    },
                ]
                in (%5)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_excess_precision_scan_carries() {
        // The body scans `c ↦ sin(c) + f32(t)` for `t = tag(x², "t")` over the `bf16` elements `x` of `xs`. The tangent
        // program reads the carry `c` of every iteration, which the carry recomputation recomputes from the initial
        // carry and from the values of `t` that the primal scan stacks, because the policy saves `t`. Each iteration of
        // the primal scan rounds `t` right after its producer, so that the carries that it computes and the carries
        // that the recomputation computes agree even when a backend computes `t` in a wider type.
        let scan_body = {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let _index = builder.add_input(ArrayType::scalar(DataType::I64));
            let c = builder.add_input(ArrayType::scalar(DataType::F32));
            let x = builder.add_input(ArrayType::scalar(DataType::BF16));
            let t = builder.add_instruction(MulOperation::new(), Vec::new(), vec![x, x], None).unwrap()[0];
            let t = builder.add_instruction(TagOperation::new("t"), Vec::new(), vec![t], None).unwrap()[0];
            let to_f32 = ConvertElementTypeOperation::new(DataType::F32, false);
            let w = builder.add_instruction(to_f32, Vec::new(), vec![t], None).unwrap()[0];
            let sine = builder.add_instruction(SinOperation::new(), Vec::new(), vec![c], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sine, w], None).unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![next], vec![Placeholder; 3], vec![Placeholder])
                .unwrap()
        };
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let scan_body = builder.import_program(scan_body);
        let c = builder.add_input(ArrayType::scalar(DataType::F32));
        let xs = builder.add_input(ArrayType::new_static(DataType::BF16, [2]));
        let output = builder.add_instruction(ScanOperation::new(1, 2), vec![scan_body], vec![c, xs], None).unwrap()[0];
        let body = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let program = rematerialized_program(&body, ResidualPolicyReference::new(SaveOnlyTheseNames::new(["t"])));
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f32[], %1:bf16[2] .
                let %2:bf16[2] = reduce_precision [exponent_bits=8, mantissa_bits=7] %1
                    %3:f32[], %4:bf16[2] = scan [carry_count=1, iteration_count=2, reverse=false] %0 %2 [
                        body={
                            lambda %0:i64[], %1:f32[], %2:bf16[] .
                            let %3:bf16[] = mul %2 %2
                                %4:bf16[] = tag [key=t] %3
                                %5:bf16[] = reduce_precision [exponent_bits=8, mantissa_bits=7] %4
                                %6:f32[] = convert_element_type [data_type=f32] %5
                                %7:f32[] = sin %1
                                %8:f32[] = add %7 %6
                            in (%8, %5)
                        },
                    ]
                in (%3, %2, %0, %4)
                lambda %0:f32[], %1:bf16[2], %2:bf16[2], %3:f32[], %4:bf16[2] .
                let %5:f32[] = rematerialize [policy=\"save_only_these_names\", differentiated=true] %0 %1 %2 %3 %4 [
                    body={
                        lambda %0:f32[], %1:bf16[2], %2:bf16[2], %3:f32[], %4:bf16[2] .
                        let %5:f32[], %6:f32[2] = scan [carry_count=1, iteration_count=2, reverse=false] %3 %4 [
                            body={
                                lambda %0:i64[], %1:f32[], %2:bf16[] .
                                let %3:f32[] = convert_element_type [data_type=f32] %2
                                    %4:f32[] = sin %1
                                    %5:f32[] = add %4 %3
                                in (%5, %1)
                            },
                        ]
                            %7:f32[] = scan [carry_count=1, iteration_count=2, reverse=false] %0 %1 %2 %6 [
                                body={
                                    lambda %0:i64[], %1:f32[], %2:bf16[], %3:bf16[], %4:f32[] .
                                    let %5:f32[] = cos %4
                                        %6:bf16[] = mul %3 %2
                                        %7:bf16[] = mul %3 %2
                                        %8:bf16[] = add %6 %7
                                        %9:f32[] = convert_element_type [data_type=f32] %8
                                        %10:f32[] = mul %5 %1
                                        %11:f32[] = add %10 %9
                                    in (%11)
                                },
                            ]
                        in (%7)
                    },
                ]
                in (%5)"},
        );
    }

    #[test]
    fn test_rematerialize_differentiation_external_reference_mutation() {
        // The body `(r, x) ↦ (r += x²; read(r) · x)` mutates an external reference. Its mutation runs once, in the
        // primal computation, and is never recomputed, so the reference holds `r + x²` afterwards, and the derivative
        // of `(r + x²) · x` with respect to `x` is `r + 3x²`, as without rematerialization.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference_type = ReferenceType::new(scalar_type.clone());
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = body.add_input(reference_type.clone().into());
        let x = body.add_input(scalar_type.clone().into());
        let square = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let square = body.add_instruction(square, Vec::new(), vec![x, x], None).unwrap()[0];
        body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, square], None)
            .unwrap();
        let value = body.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let product = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let product = body.add_instruction(product, Vec::new(), vec![value, x], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let reference = builder.add_input(reference_type.into());
        let x = builder.add_input(scalar_type.into());
        let output = builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![reference, x], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let scalar = |value: f32| TestIrValue::Array(Array::scalar(value).unwrap());
        let reference = ArrayReference::new(Array::scalar(1.0f32).unwrap());
        let (value, pullback) = differentiate_at((TestIrValue::Reference(reference.clone()), scalar(2.0)))
            .vjp(|(reference, x)| Ok(program.interpret_in_context(&x.domain(), vec![reference, x])?.remove(0)))
            .unwrap();
        assert_eq!(value, scalar(10.0));
        assert_eq!(reference.read(), Ok(Array::scalar(5.0f32).unwrap()));
        assert_eq!(
            pullback.apply_with_destinations(
                CotangentSeed::Value(scalar(1.0)),
                (CotangentDestination::Ignore, CotangentDestination::Return),
            ),
            Ok((None, Some(MaybeZero::Value(scalar(13.0))))),
        );
        assert_eq!(reference.read(), Ok(Array::scalar(5.0f32).unwrap()));
    }

    #[test]
    fn test_rematerialize_transposition() {
        // Transposing the tangent program binds the same differentiated call over the transposed body, which recomputes
        // the cosine of the dot product from the saved `x` before using it.
        let linearization = sine_of_dot_program(rematerialize_operation()).linearize().unwrap();
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[3], %2:f64[] .
                let %3:f64[3], %4:f64[] = rematerialize [differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:f64[], %1:f64[3], %2:f64[] .
                        let %3:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %1 %1
                            %4:f64[] = sin %3
                            %5:f64[] = mul %4 %0
                            %6:f64[] = mul %2 %0
                            %7:f64[] = cos %3
                            %8:f64[] = mul %7 %6
                            %9:f64[3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                            ] %1 %8
                            %10:f64[3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                            ] %8 %1
                            %11:f64[3] = add %9 %10
                        in (%11, %5)
                    },
                ]
                in (%3, %4)"},
        );

        // The optimization barrier of the transposed call selects its cotangent input, followed by the selection of
        // the known inputs.
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true]));
        let linearization = sine_of_dot_program(operation).linearize().unwrap();
        assert_eq!(
            linearization.pullback().unwrap().program().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[3], %2:f64[] .
                let %3:f64[3], %4:f64[] = rematerialize [optimization_barrier=[true, false, true], differentiated=true] %0 %1 %2 [
                    body={
                        lambda %0:f64[], %1:f64[3], %2:f64[] .
                        let %3:f64[] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        ] %1 %1
                            %4:f64[] = sin %3
                            %5:f64[] = mul %4 %0
                            %6:f64[] = mul %2 %0
                            %7:f64[] = cos %3
                            %8:f64[] = mul %7 %6
                            %9:f64[3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                            ] %1 %8
                            %10:f64[3] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                            ] %8 %1
                            %11:f64[3] = add %9 %10
                        in (%11, %5)
                    },
                ]
                in (%3, %4)"},
        );
    }

    #[test]
    fn test_rematerialize_transposition_disconnected_symbolic_input() {
        // The body returns only its scalar input. Its symbolic array input requires no zero constructor or extent
        // residual in the pullback, while the live scalar cotangent still crosses the rematerialization boundary.
        let extent = DimensionType::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.simplified_dimension()]));
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        body.add_input(input_type.clone());
        let value = body.add_input(scalar_type.clone());
        let body = body.build::<Vec<Array>, Vec<Array>>(vec![value], vec![Placeholder; 2], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(input_type.clone());
        let value = builder.add_input(scalar_type.clone());
        let body = builder.import_program(body);
        let output =
            builder.add_instruction(rematerialize_operation(), vec![body], vec![input, value], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(linearization.residual_count(), 0);
        let pullback = linearization.pullback().unwrap();
        assert_eq!(pullback.cotangents(), &[TransposedProgramCotangent::Zero, TransposedProgramCotangent::Output]);
        assert_eq!(
            pullback.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = rematerialize [differentiated=true] %0 [
                    body={
                        lambda %0:f32[] .
                        in (%0)
                    },
                ]
                in (%1)"},
        );
        let seed = Array::scalar(7.0f32).unwrap();
        let outputs = pullback.program().interpret(vec![seed.clone()]).unwrap();
        assert_eq!(
            pullback.assemble_cotangents(&[input_type, scalar_type], outputs),
            Ok(vec![Some(MaybeZero::Zero(program.input_types()[0].clone())), Some(MaybeZero::Value(seed))]),
        );
    }

    #[test]
    fn test_rematerialize_transposition_omits_dead_seeds() {
        // The body `(s, x, y) ↦ (x, s · y)` returns its symbolically shaped input `x` next to a scaled `y`, and only
        // the scaled `y` is live. The dead output's seed is a structural zero of type `f64[extent]`, which neither the
        // live seed nor the known `s` could shape. The transposed call has no input for it: it consumes the live seed
        // and `s`, and its optimization barrier selects the seed followed by the original selection of `s`.
        let extent = DimensionType::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![extent.simplified_dimension()]));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let scale = body.add_input(scalar_type.clone());
        let x = body.add_input(vector_type.clone());
        let y = body.add_input(scalar_type.clone());
        let scaled = body.add_instruction(MulOperation::new(), Vec::new(), vec![scale, y], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![x, scaled], vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let body = builder.import_program(body);
        let scale = builder.add_input(scalar_type.clone());
        let x = builder.add_input(vector_type);
        let y = builder.add_input(scalar_type);
        let operation = rematerialize_operation()
            .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![false, true, true]));
        let outputs = builder.add_instruction(operation, vec![body], vec![scale, x, y], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[1]], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let transposed = program.entry_region_ref().transpose(&[1, 2], &[], &[]).unwrap();
        assert_eq!(transposed.cotangents(), &[TransposedProgramCotangent::Zero, TransposedProgramCotangent::Output]);
        assert_eq!(
            transposed.program().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = rematerialize [optimization_barrier=[true, false]] %0 %1 [
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = mul %1 %0
                        in (%2)
                    },
                ]
                in (%2)"},
        );
        assert_eq!(
            transposed.program().interpret(vec![Array::scalar(2.0f64).unwrap(), Array::scalar(3.0f64).unwrap()]),
            Ok(vec![Array::scalar(6.0f64).unwrap()]),
        );
    }

    #[test]
    fn test_rematerialize_transposition_runs_deferred_work_without_live_seeds() {
        // The body forwards `x` and holds a dormant backward rule that adds one to its known reference `r` when the
        // body is transposed. With the forwarded output dead, its seed is a structural zero, so the transposed call has
        // no input for it, but the backward update still runs on every application of the pullback.
        let reference_type: ArrayIrType = ReferenceType::new(ArrayType::scalar(DataType::F64)).into();
        let scalar_type = ArrayIrType::from(ArrayType::scalar(DataType::F64));
        let mut backward = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = backward.add_input(reference_type.clone());
        let update = backward.add_constant(ArrayIrValue::Array(Array::scalar(1.0f64).unwrap()));
        backward
            .add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, update], None)
            .unwrap();
        let backward = backward
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(Vec::new(), vec![Placeholder], Vec::new())
            .unwrap();
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let reference = body.add_input(reference_type.clone());
        let x = body.add_input(scalar_type.clone());
        let backward = body.import_program(backward);
        body.add_instruction(
            TestIrOperation::CompositeTranspose(CompositeTransposeOperation::from_backward_region(
                1,
                Vec::new(),
                Vec::new(),
            )),
            vec![backward],
            vec![reference],
            None,
        )
        .unwrap();
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![x], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert!(body.effects().has_deferred_work());
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let reference = builder.add_input(reference_type);
        let x = builder.add_input(scalar_type);
        builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![reference, x], None)
            .unwrap();
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(Vec::new(), vec![Placeholder; 2], Vec::new())
            .unwrap();
        let transposed = program.entry_region_ref().transpose(&[1], &[], &[]).unwrap();
        assert_eq!(transposed.cotangents(), &[TransposedProgramCotangent::Zero]);
        assert_eq!(
            transposed.program().to_string(),
            indoc! {"
                lambda %0:ref<f64[]> .
                let () = rematerialize %0 [
                    body={
                        lambda %0:ref<f64[]> .
                        let %1:f64[] = const 1.0
                            () = reference_add_update %0 %1
                        in ()
                    },
                ]
                in ()"},
        );
        let reference = ArrayReference::new(Array::scalar(4.0f64).unwrap());
        assert_eq!(transposed.program().interpret(vec![TestIrValue::Reference(reference.clone())]), Ok(Vec::new()));
        assert_eq!(reference.read(), Ok(Array::scalar(5.0f64).unwrap()));
    }

    #[test]
    fn test_rematerialize_transposition_omits_dead_seeds_with_buffered_destinations() {
        // The body `(x, y) ↦ (x, y²)` is used only through `y²`, and both inputs' cotangents go to caller-owned
        // buffers. The transposed call consumes the live seed followed by both buffers and no input for the dead seed.
        // The buffer of `x` is left unchanged, and the buffer of `y` accumulates `2y`.
        let scalar_type = ArrayIrType::from(ArrayType::scalar(DataType::F32));
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let x = body.add_input(scalar_type.clone());
        let y = body.add_input(scalar_type.clone());
        let square = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let square = body.add_instruction(square, Vec::new(), vec![y, y], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![x, square], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type.clone());
        let y = builder.add_input(scalar_type);
        let outputs = builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![x, y], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let scalar = |value: f32| TestIrValue::Array(Array::scalar(value).unwrap());
        let (value, pullback) = differentiate_at((scalar(2.0), scalar(3.0)))
            .vjp(|(x, y)| Ok(program.interpret_in_context(&x.domain(), vec![x, y])?.remove(1)))
            .unwrap();
        assert_eq!(value, scalar(9.0));
        let destination_kinds = [CotangentDestinationKind::Reference, CotangentDestinationKind::Reference];
        assert_eq!(
            pullback.transposed_program(&destination_kinds).unwrap().program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:ref<f32[]>, %2:ref<f32[]>, %3:f32[] .
                let () = rematerialize [differentiated=true] %0 %1 %2 %3 [
                    body={
                        lambda %0:f32[], %1:ref<f32[]>, %2:ref<f32[]>, %3:f32[] .
                        let %4:f32[] = mul %3 %0
                            () = reference_add_update %2 %4
                            %5:f32[] = mul %3 %0
                            () = reference_add_update %2 %5
                        in ()
                    },
                ]
                in ()"},
        );
        let x_buffer = ArrayReference::new(Array::scalar(10.0f32).unwrap());
        let y_buffer = ArrayReference::new(Array::scalar(20.0f32).unwrap());
        assert_eq!(
            pullback.apply_with_destinations(
                CotangentSeed::Value(scalar(1.0)),
                (
                    CotangentDestination::Reference(TestIrValue::Reference(x_buffer.clone())),
                    CotangentDestination::Reference(TestIrValue::Reference(y_buffer.clone())),
                ),
            ),
            Ok((None, None)),
        );
        assert_eq!(x_buffer.read(), Ok(Array::scalar(10.0f32).unwrap()));
        assert_eq!(y_buffer.read(), Ok(Array::scalar(26.0f32).unwrap()));
    }

    #[test]
    fn test_rematerialize_transposition_omits_dead_seeds_under_higher_order_differentiation() {
        // The rematerialized function `y ↦ (y + y, y²)` is used only through its square, so the staged gradient's
        // differentiated call receives the seed of `y²` alone. Differentiating the staged gradient in forward mode,
        // and the eager gradient in reverse mode, both compose through that compact call: the gradient is `2y` and
        // its derivative is `2`.
        let function = rematerialize(|y: TestTracer| Ok((y.clone() + y.clone(), y.clone() * y)));
        let (_, gradient) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |y: TestTracer| Ok(differentiate_at(y).gradient(|y| Ok(function.call(y)?.1))?),
            ArrayType::scalar(DataType::F64),
        )
        .unwrap();
        let gradient = gradient.into_flat_program();
        assert_eq!(
            gradient.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = add %0 %0
                    %2:f64[] = mul %0 %0
                    %3:f64[] = one [type=f64[]]
                    %4:f64[] = rematerialize [differentiated=true] %3 %0 [
                        body={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = mul %1 %0
                                %3:f64[] = mul %1 %0
                                %4:f64[] = add %2 %3
                            in (%4)
                        },
                    ]
                in (%4)"},
        );
        let scalar = |value: f64| Array::scalar(value).unwrap();
        assert_eq!(gradient.interpret(vec![scalar(3.0)]), Ok(vec![scalar(6.0)]));
        assert_eq!(
            gradient.jvp().unwrap().interpret(vec![scalar(3.0), scalar(1.0)]),
            Ok(vec![scalar(6.0), scalar(2.0)])
        );
        assert_eq!(
            differentiate_at(scalar(3.0))
                .gradient(|y| Ok::<_, ProgramError>(differentiate_at(y).gradient(|y| Ok(function.call(y)?.1))?)),
            Ok(scalar(2.0)),
        );
    }

    #[test]
    fn test_rematerialize_transposition_zero_linear_map() {
        // A call without live output cotangents and without live reference state is a zero linear map, so its rule
        // stages nothing and leaves structural zeros for its inputs. Program transposition skips such a call before
        // reaching the rule, so the rule is invoked directly, through a driver that exposes the body `(x, t) ↦ x · t`
        // and refuses to transpose it, because a zero linear map never needs its transposed body.
        struct BodyDriver<'r> {
            body: RegionRef<'r, Array, ArrayOperation<Array>>,
        }

        impl RegionDriver<Array, ArrayOperation<Array>> for BodyDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, Array, ArrayOperation<Array>>>
            where
                Array: 'r,
                ArrayOperation<Array>: 'r,
            {
                std::iter::once(self.body)
            }
        }

        impl TranspositionDriver<Array, ArrayOperation<Array>> for BodyDriver<'_> {
            fn transpose_program(
                &self,
                _region: RegionRef<'_, Array, ArrayOperation<Array>>,
                _input_indices: &[usize],
                _materialize_zeros: &[bool],
                _destination_kinds: &[CotangentDestinationKind],
            ) -> Result<TransposedProgram<Array, ArrayOperation<Array>>, DifferentiationError> {
                Err(ProgramError::UnsupportedOperation {
                    message: "a zero linear map never transposes its body".to_string(),
                }
                .into())
            }
        }

        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut body = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = body.add_input(scalar_type.clone());
        let t = body.add_input(scalar_type.clone());
        let product = body.add_instruction(MulOperation::new(), Vec::new(), vec![x, t], None).unwrap()[0];
        let body = body
            .build::<Vec<Array>, Vec<Array>>(vec![product], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let driver = BodyDriver { body: body.entry_region_ref() };
        let trace = TracingContext::<Array, ArrayOperation<Array>>::new();
        let mut context = TranspositionContext::new(trace.clone());
        let inputs =
            [PartialValue::Known(trace.input(scalar_type.clone())), PartialValue::Unknown(scalar_type.clone())];
        let accumulators = context.cotangent_accumulators(&inputs, &[]).unwrap();
        rematerialize_operation()
            .transpose(&mut context, &driver, &inputs, &[MaybeZero::Zero(scalar_type)], &accumulators)
            .unwrap();
        let cotangents = context.take_cotangents(&accumulators).unwrap();
        assert_eq!(cotangents.len(), 2);
        assert!(cotangents.iter().all(MaybeZero::is_zero));
        assert!(trace.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_rematerialize_transposition_local_reference_lifecycle() {
        // The body `x ↦ freeze(new(x) += x²) · x` computes `x² + x³` through a local reference whose lifecycle the
        // pullback recomputes from the saved `x`, afresh for every application.
        let scalar_type = ArrayIrType::from(ArrayType::scalar(DataType::F32));
        let mut body = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let x = body.add_input(scalar_type.clone());
        let reference = body.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let square = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let square = body.add_instruction(square, Vec::new(), vec![x, x], None).unwrap()[0];
        body.add_instruction(ReferenceAddUpdateOperation::new(), Vec::new(), vec![reference, square], None)
            .unwrap();
        let frozen =
            body.add_instruction(ReferenceFreezeOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let product = ArrayOperation::<Array>::from(MulOperation::<ArrayType>::new());
        let product = body.add_instruction(product, Vec::new(), vec![frozen, x], None).unwrap()[0];
        let body = body
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![product], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestIrValue, TestIrOperation>::new();
        let body = builder.import_program(body);
        let x = builder.add_input(scalar_type);
        let output = builder
            .add_instruction(rematerialize_operation().lift::<ArrayIrType>(), vec![body], vec![x], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestIrValue>, Vec<TestIrValue>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(
            format!("{}\n{}", linearization.primal(), linearization.tangent()),
            indoc! {"
                lambda %0:f32[] .
                let %1:ref<f32[]> = reference_new %0
                    %2:f32[] = mul %0 %0
                    () = reference_add_update %1 %2
                    %3:f32[] = reference_freeze %1
                    %4:f32[] = mul %3 %0
                in (%4, %0)
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = rematerialize [differentiated=true] %0 %1 [
                    body={
                        lambda %0:f32[], %1:f32[] .
                        let %2:ref<f32[]> = reference_new %1
                            %3:f32[] = mul %1 %1
                            () = reference_add_update %2 %3
                            %4:f32[] = reference_freeze %2
                            %5:ref<f32[]> = reference_new %0
                            %6:f32[] = mul %1 %0
                            %7:f32[] = mul %1 %0
                            %8:f32[] = add %6 %7
                            () = reference_add_update %5 %8
                            %9:f32[] = reference_freeze %5
                            %10:f32[] = mul %1 %9
                            %11:f32[] = mul %4 %0
                            %12:f32[] = add %10 %11
                        in (%12)
                    },
                ]
                in (%2)"},
        );
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = rematerialize [differentiated=true] %0 %1 [
                    body={
                        lambda %0:f32[], %1:f32[] .
                        let %2:ref<f32[]> = reference_new %1
                            %3:f32[] = mul %1 %1
                            () = reference_add_update %2 %3
                            %4:f32[] = reference_freeze %2
                            %5:f32[] = mul %4 %0
                            %6:f32[] = mul %1 %0
                            %7:f32[] = zero [type=f32[]]
                            %8:ref<f32[]> = reference_new %7
                            () = reference_add_update %8 %6
                            %9:f32[] = reference_read %8
                            %10:f32[] = mul %1 %9
                            %11:f32[] = add %5 %10
                            %12:f32[] = mul %1 %9
                            %13:f32[] = add %11 %12
                            %14:f32[] = reference_freeze %8
                            %15:f32[] = add %13 %14
                        in (%15)
                    },
                ]
                in (%2)"},
        );
        let scalar = |value: f32| TestIrValue::Array(Array::scalar(value).unwrap());
        assert_eq!(pullback.interpret(vec![scalar(1.0), scalar(2.0)]), Ok(vec![scalar(16.0)]));
        assert_eq!(pullback.interpret(vec![scalar(1.0), scalar(2.0)]), Ok(vec![scalar(16.0)]));

        // Reverse mode over the call itself recomputes the lifecycle in the pullback too.
        let (value, pullback) = differentiate_at(scalar(2.0))
            .vjp(|x| Ok(program.interpret_in_context(&x.domain(), vec![x])?.remove(0)))
            .unwrap();
        assert_eq!(value, scalar(12.0));
        assert_eq!(pullback.apply(scalar(1.0)), Ok(MaybeZero::Value(scalar(16.0))));
        assert_eq!(pullback.apply(scalar(1.0)), Ok(MaybeZero::Value(scalar(16.0))));
    }

    #[test]
    fn test_excess_precision_rounding() {
        // IEEE-style formats narrower than `f32` are rounded to their own exponent and mantissa widths.
        let rounding = |data_type: DataType| {
            ExcessPrecisionRounding
                .rounding_operation(&ArrayType::scalar(data_type))
                .map(|operation| operation.downcast::<ReducePrecisionOperation<ArrayType>>().unwrap())
        };
        assert_eq!(rounding(DataType::BF16), Some(ReducePrecisionOperation::new(8, 7)));
        assert_eq!(rounding(DataType::F16), Some(ReducePrecisionOperation::new(5, 10)));
        assert_eq!(rounding(DataType::F8E5M2), Some(ReducePrecisionOperation::new(5, 2)));
        assert_eq!(rounding(DataType::F8E4M3), Some(ReducePrecisionOperation::new(4, 3)));
        assert_eq!(rounding(DataType::F8E3M4), Some(ReducePrecisionOperation::new(3, 4)));

        // Wider types, finite-only formats, and types that are not floating-point are left unchanged.
        assert_eq!(rounding(DataType::F32), None);
        assert_eq!(rounding(DataType::F64), None);
        assert_eq!(rounding(DataType::F8E4M3FN), None);
        assert_eq!(rounding(DataType::I32), None);

        // Only a reduction to the widths of the type of a value is its rounding.
        let is_rounding = |data_type: DataType, operation: ArrayOperation<Array>| {
            ExcessPrecisionRounding.is_rounding(&ArrayType::scalar(data_type), &operation)
        };
        assert!(is_rounding(DataType::BF16, ReducePrecisionOperation::new(8, 7).into()));
        assert!(!is_rounding(DataType::BF16, ReducePrecisionOperation::new(5, 10).into()));
        assert!(!is_rounding(DataType::BF16, SinOperation::new().into()));
        assert!(!is_rounding(DataType::F32, ReducePrecisionOperation::new(8, 7).into()));
    }
}
