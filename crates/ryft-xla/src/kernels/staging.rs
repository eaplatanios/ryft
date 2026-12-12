//! Kernel staging, program transformation rules, and compiler selection for XLA.
//!
//! This module carries portable and adapter-extended kernels inside XLA's [`Operation`] family until lowering selects a
//! concrete compiler and custom call adapter.
//!
//! - [`KernelExtension`] erases adapter-specific extension families while forwarding every core, reference access, and
//!   kernel extension contract and preserving family identity for [`KernelExtension::downcast`].
//! - [`KernelOperation`] wraps canonical kernel operations so attached kernel bodies stay visible to effect, reference,
//!   partial evaluation, and batching passes, including per-device `shard_map` batching when a batch axis is sharded
//!   outside enclosing manual regions.
//! - [`stage_kernel`], [`stage_kernel_with_jvp`], [`stage_kernel_with_vjp`], [`stage_kernel_with_rules`], and
//!   [`stage_kernel_with_fallback`] bind kernel calls with optional explicit derivative contracts.
//! - [`KernelDeviceFacts`], [`KernelExecutionFacts`], [`KernelTarget`], and [`KernelCompilerBinding`] join live PJRT
//!   device and plugin facts with an explicitly chosen compiler and [`KernelCustomCallAdapter`], and `select_kernels`
//!   replaces reachable kernel calls with verified XLA custom calls before lowering.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt::{Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ryft_core::{
    Array, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrValue, ArrayOperation, ArrayReferenceTransform, Atom, AtomId,
    BatchableOperation, BatchingContext, BatchingDriver, BatchingError, CompositeJvpRule, CompositeOperation,
    ConstantOperation, Context, CotangentAccumulator, CustomCallOperation, CustomRuleSource, DeviceMesh,
    DifferentiableOperation, DifferentiationContext, DifferentiationDriver, DifferentiationDual, DifferentiationError,
    DifferentiationPolicy, DimensionVariable, Domain, EffectClass, Effects, FlatProgram, GuardOperation,
    InputRegionProvenance, Instruction, InterpretableOperation, InterpretationDriver, LogicalMesh, MaybeZero,
    MeshAxisType, MeshContext, NamedAxis, Operation as CoreOperation, OperationBoundaryPruning, OperationFoldOutput,
    OperationProvider, OutputRegionProvenance, PartialEvaluationContext, PartialEvaluationDriver,
    PartialEvaluationValue, PartialValue, PartiallyEvaluatableOperation, Placeholder, Program, ProgramBuilder,
    ProgramError, ReferenceAccessDescriptor, ReferenceAccessMode, ReferenceAccessOperation, ReferenceDischargeContext,
    ReferenceDischargeDriver, ReferenceDischargePolicy, ReferenceDischargeValue, ReferenceDischargeableOperation,
    Region, RegionArena, RegionDataFlow, RegionId, RegionInterface, RegionLiveness, RegionRef, RegionRole, RegionSlot,
    ShardMapBoundary, ShardMapOperation, Sharding, ShardingDimension, Tracer, TracingContext, TransposableOperation,
    TranspositionContext, TranspositionDriver, Type as CoreType, TypeError, TypeIdentityRenaming, Typed, TypedProgram,
    Value,
};
use ryft_kernels::{
    DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS, KernelCall, KernelCallFamily, KernelCallOperation, KernelCompiler,
    KernelDefinition, KernelError, KernelExtension as PortableKernelExtension, KernelExtensionMemorySemantics,
    KernelInitializationError, KernelOperation as PortableKernelOperation, KernelParameterAccess, KernelSchedule,
    KernelTransformError, NoKernelExtension, VerifiedKernel, prepare_batched_inputs, validate_kernel_call,
};
use ryft_mlir::ValueRef;
use ryft_pjrt::{Value as PjrtValue, Version as PjrtVersion};
use serde_json::{Value as JsonValue, json};

use crate::kernels::{
    CompiledKernel, KernelCallError, KernelCustomCallAdapter, encode_length_prefixed_pair, placed_custom_call,
    unbound_kernel_axis_message, validate_kernel_input_sharding,
};
use crate::lowering::programs::{CallTraversal, RegionLoweringExtension};
use crate::lowering::rules::LoweringRules;
use crate::{
    Array as XlaArray, Constant, Error, LowerableOperation, LoweringContext, LoweringError, Operation,
    ProgramLoweringOperation, Session, Target, Type, Value as XlaValue,
};

// TODO(eaplatanios): Review this module.

/// Kernel extension operation of any adapter family, carried by XLA staging until explicit compiler selection.
///
/// Portable operations remain ordinary [`PortableKernelOperation`](ryft_kernels::KernelOperation) variants. This
/// carrier erases the family of an extension operation (i.e., the type that implements
/// [`KernelExtension`](ryft_kernels::KernelExtension) for an adapter), so that the XLA operation family does not name
/// any adapter. It forwards every operation contract to the operation that it holds, and two carriers are equal only
/// when they hold equal operations of the same family. It does not choose a compiler or erase extension semantics. A
/// [`KernelCompilerBinding`] recovers the family of its compiler with [`Self::downcast`] and rejects every other one.
///
/// An adapter makes its family usable with [`stage_kernel`] and [`KernelCompilerBinding::new_with_extensions`] by
/// implementing `From<Family> for KernelExtension` with [`Self::new`] and `TryFrom<KernelExtension> for Family` with
/// [`Self::downcast`].
#[derive(Clone, Debug)]
pub struct KernelExtension(Arc<dyn ErasedKernelExtension>);

impl KernelExtension {
    /// Creates a new [`KernelExtension`] that holds the provided extension `operation` of an adapter family.
    pub fn new<Extension>(operation: Extension) -> Self
    where
        Extension: Debug + Eq + Hash + Send + Sync + PortableKernelExtension,
    {
        Self(Arc::new(operation))
    }

    /// Returns the extension operation that this carrier holds, if it belongs to the `Extension` family.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] naming the held operation when its family differs from
    /// `Extension`.
    pub fn downcast<Extension: 'static + Clone>(&self) -> Result<Extension, ProgramError> {
        self.0
            .as_any()
            .downcast_ref::<Extension>()
            .cloned()
            .ok_or_else(|| ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel extension operation `{}` does not belong to the family of the selected compiler",
                    self.0.erased_name(),
                ),
            })
    }
}

impl PartialEq for KernelExtension {
    fn eq(&self, other: &Self) -> bool {
        self.0.erased_eq(other.0.as_any())
    }
}

impl Eq for KernelExtension {}

impl Hash for KernelExtension {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.erased_hash(state);
    }
}

impl From<NoKernelExtension> for KernelExtension {
    fn from(extension: NoKernelExtension) -> Self {
        match extension {}
    }
}

impl TryFrom<KernelExtension> for NoKernelExtension {
    type Error = ProgramError;

    fn try_from(extension: KernelExtension) -> Result<Self, Self::Error> {
        Err(ProgramError::UnsupportedOperation {
            message: format!(
                "portable kernel compiler binding cannot consume kernel extension operation `{}`",
                extension.0.erased_name(),
            ),
        })
    }
}

impl Display for KernelExtension {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl ReferenceAccessOperation for KernelExtension {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        self.0.erased_base_input_count()
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        self.0.erased_reference_access_descriptor(input_index)
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        self.0.erased_with_reference_access_transforms(input_index, transforms)
    }
}

impl PortableKernelExtension for KernelExtension {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        self.0.erased_semantic_key(identity)
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        self.0.erased_memory_semantics()
    }

    fn replay_cost(&self) -> Option<usize> {
        self.0.erased_replay_cost()
    }
}

impl CoreOperation for KernelExtension {
    type Type = Type;

    fn name(&self) -> &'static str {
        self.0.erased_name()
    }

    fn defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.0.erased_defined_type_identities()
    }

    fn region_slots(&self) -> &'static [RegionSlot] {
        self.0.erased_region_slots()
    }

    fn validate_region_interfaces(&self, region_interfaces: &[RegionInterface<Type>]) -> Result<(), ProgramError> {
        self.0.erased_validate_region_interfaces(region_interfaces)
    }

    fn infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.0.erased_infer_region_input_types(input_types, region_interfaces)
    }

    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.0.erased_infer_output_types(input_types, region_interfaces)
    }

    fn fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.0.erased_fold(input_types, region_interfaces)
    }

    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.0.erased_input_region_provenance(region_index, input_index)
    }

    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.0.erased_output_region_provenance(output_index)
    }

    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        self.0.erased_region_data_flow()
    }

    fn prune_boundary(
        &self,
        input_types: &[Self::Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        self.0.erased_prune_boundary(input_types, used_outputs, regions)
    }

    fn is_zero(&self, output_index: usize) -> bool {
        self.0.erased_is_zero(output_index)
    }

    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.0.erased_region_capture_input_count(region_index)
    }

    fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.0.erased_reference_output_identity_input(output_index)
    }

    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        self.0.erased_allows_reference_access_through_region_input(region_index, mode)
    }

    fn defers_reference_discharge(&self) -> bool {
        self.0.erased_defers_reference_discharge()
    }

    fn requires_fresh_storage(&self) -> bool {
        self.0.erased_requires_fresh_storage()
    }

    fn effects(&self) -> Cow<'_, Effects> {
        self.0.erased_effects()
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.0.erased_render(formatter, indentation)
    }

    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        self.0.erased_rename_type_identities(renaming)
    }
}

/// Canonical kernel instruction retained inside the XLA operation family until explicit compiler selection.
///
/// The payload contains only operation metadata. Its computations remain ordinary attached regions of the XLA
/// program, so effect, reference, identity, and structural validation continue to inspect the actual current body.
/// Generic differentiation requires a kernel rule supported by the owner and rejects this carrier. Reference
/// discharge replays a kernel call over value inputs with its local body region intact, so unselected calls in
/// dormant custom rules survive outer reference discharge, while rejecting individual kernel body instructions.
/// [`Operation::region_data_flow`](CoreOperation::region_data_flow) forwards the payload's declaration unchanged,
/// including custom rules and opaque carriers that publish references.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelOperation(PortableKernelOperation<KernelExtension>);

impl KernelOperation {
    /// Wraps a canonical kernel instruction without changing its semantic contract.
    pub fn new<Extension>(operation: PortableKernelOperation<Extension>) -> Self
    where
        Extension: CoreOperation<Type = Type> + Into<KernelExtension>,
    {
        Self::from(operation)
    }

    /// Wraps a [`KernelCallOperation`] in a [`KernelOperation`].
    fn call(operation: KernelCallOperation) -> Self {
        Self(PortableKernelOperation::Call(operation))
    }

    /// Returns the canonical operation metadata. Computations belong to the containing instruction's regions.
    #[inline]
    pub fn operation(&self) -> &PortableKernelOperation<KernelExtension> {
        &self.0
    }
}

impl<Extension: CoreOperation<Type = Type> + Into<KernelExtension>> From<PortableKernelOperation<Extension>>
    for KernelOperation
{
    fn from(operation: PortableKernelOperation<Extension>) -> Self {
        // Widening an extension family into `KernelExtension` is infallible.
        Self(operation.map_extension(|extension| Ok(extension.into())).unwrap())
    }
}

impl Display for KernelOperation {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.0, formatter)
    }
}

impl CoreOperation for KernelOperation {
    type Type = Type;

    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.0.defined_type_identities()
    }

    fn region_slots(&self) -> &'static [RegionSlot] {
        self.0.region_slots()
    }

    fn validate_region_interfaces(&self, region_interfaces: &[RegionInterface<Type>]) -> Result<(), ProgramError> {
        self.0.validate_region_interfaces(region_interfaces)
    }

    fn infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.0.infer_region_input_types(input_types, region_interfaces)
    }

    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.0.infer_output_types(input_types, region_interfaces)
    }

    fn fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.0.fold(input_types, region_interfaces)
    }

    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.0.input_region_provenance(region_index, input_index)
    }

    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.0.output_region_provenance(output_index)
    }

    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        self.0.region_data_flow()
    }

    fn prune_boundary(
        &self,
        input_types: &[Self::Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        Ok(self
            .0
            .prune_boundary(input_types, used_outputs, regions)?
            .map(|pruning| pruning.map_operation(Self)))
    }

    fn is_zero(&self, output_index: usize) -> bool {
        self.0.is_zero(output_index)
    }

    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.0.region_capture_input_count(region_index)
    }

    fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.0.reference_output_identity_input(output_index)
    }

    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        self.0.allows_reference_access_through_region_input(region_index, mode)
    }

    fn defers_reference_discharge(&self) -> bool {
        self.0.defers_reference_discharge()
    }

    fn requires_fresh_storage(&self) -> bool {
        self.0.requires_fresh_storage()
    }

    fn effects(&self) -> Cow<'_, Effects> {
        self.0.effects()
    }

    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.0.render(formatter, indentation)
    }

    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        Ok(Self(self.0.rename_type_identities(renaming)?))
    }
}

impl<C: Context<Type = Type>, P: ReferenceDischargePolicy<C>> ReferenceDischargeableOperation<C, P> for KernelOperation
where
    Self: Into<C::Operation>,
{
    fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        let PortableKernelOperation::Call(_) = &self.0 else {
            return Err(ProgramError::MalformedProgram(format!(
                "unselected kernel operation `{}` requires owner reference discharge",
                self.name(),
            )));
        };
        self.validate_region_count(driver.region_count())?;
        let value_inputs = inputs
            .iter()
            .enumerate()
            .map(|(input_index, input)| {
                input.try_as_value(&format!("a value input {} of `{}`", input_index, self.name())).cloned()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let body = driver.region(0)?.to_program();
        let outputs = context.parent().bind(self.clone(), vec![body], &value_inputs)?;
        Ok(outputs.into_iter().map(ReferenceDischargeValue::Value).collect())
    }
}

impl<C: Domain<Type = Type>> InterpretableOperation<C> for KernelOperation {
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        let _ = (context, driver, inputs);
        Err(ProgramError::MalformedProgram(format!(
            "unselected kernel operation `{}` requires XLA compiler selection before interpretation",
            self.name(),
        )))
    }
}

impl<C: Context<Type = Type>> PartiallyEvaluatableOperation<C> for KernelOperation
where
    Self: Into<C::Operation>,
{
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        if let PortableKernelOperation::Call(call) = &self.0 {
            // The inputs are validated against the original call signature first, because the trailing scalar prefetch
            // values are split off by position.
            let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            call.infer_output_types(&input_types, &driver.region_interfaces())?;
            let prefetch_count = call.prefetch_types().len();
            if prefetch_count != 0 && inputs[inputs.len() - prefetch_count..].iter().all(|input| input.is_known()) {
                return Err(ProgramError::UnsupportedOperation {
                    message: "scalar prefetched inputs of XLA kernels must be specialized on the host before partial \
                              evaluation"
                        .to_owned(),
                });
            }
            let regions = driver.regions().map(|region| region.to_program()).collect::<Vec<_>>();
            context.residualize(self.clone(), regions, inputs)
        } else {
            let regions = driver.regions().map(|region| region.to_program()).collect::<Vec<_>>();
            context.fold_or_residualize(self.clone(), regions, inputs, None)
        }
    }
}

impl<C> BatchableOperation<C, ArrayIrBatchingPolicy> for KernelOperation
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation> + MeshContext,
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        let PortableKernelOperation::Call(call) = &self.0 else {
            return Err(BatchingError::UnsupportedOperation {
                message: format!("kernel operation `{}` must be batched through its complete kernel call", self.name()),
            });
        };
        call.validate_region_count(driver.region_count())?;
        let definition = definition_from_body(call, driver.region(0)?).map_err(|error| match error {
            KernelError::Program(error) => error,
            error => ProgramError::custom(error),
        })?;

        // One kernel call runs on one device, so a batch that is placed on mesh axes outside of every manual region
        // is batched per device inside a `shard_map` over those axes. Scalar prefetched inputs are not parameters and
        // must be specialized before batching, which the ordinary path reports. The placement is the batch axis
        // sharding that preparing the inputs reconciles, and not the placement of the packed inputs alone, because the
        // batching context may place the batch explicitly while a mapped input is unplaced. The copy that batching
        // broadcasts from a placed replicated input then carries that placement, and one call could not hold it.
        let bound_axes = context.parent().manual_axes();
        let prepared = prepare_batched_inputs(context, &definition, inputs.to_vec())?;
        let placement = match (prepared.mesh(), prepared.axis_sharding()) {
            (Some(mesh), ShardingDimension::Sharded(axes))
                if call.prefetch_types().is_empty()
                    && prepared.inputs().iter().any(|input| input.batch_axis_position().is_some()) =>
            {
                unbound_batch_placement(mesh.clone(), axes.clone(), &bound_axes)?
            }
            _ => None,
        };
        if let Some((mesh, axes)) = placement {
            return batch_in_shard_map(context.parent(), &definition, prepared.inputs(), &mesh, axes, &bound_axes);
        }

        // Staging verifies the batched call like every other staged call.
        let (definition, axes) = definition
            .batched_inputs_unverified(prepared.inputs(), prepared.explicit_batch_size())
            .map_err(|error| match error {
                KernelTransformError::Kernel(KernelError::Type(error)) => BatchingError::from(error),
                error @ KernelTransformError::Kernel(_) => ProgramError::custom(error).into(),
                error @ KernelTransformError::Initialization(_) => ProgramError::custom(error).into(),
                KernelTransformError::Batching(error) => error,
                error @ KernelTransformError::Unsupported { .. } => ProgramError::custom(error).into(),
            })?;
        let values = stage_kernel(
            context.parent(),
            &definition,
            &prepared.inputs().iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
        )?;
        prepared.finish_outputs(context.parent(), &definition, &axes, values)
    }
}

impl<C: Context<Type = Type>> DifferentiableOperation<C> for KernelOperation {
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        let _ = (context, driver, inputs);
        Err(ProgramError::MalformedProgram(format!(
            "unselected kernel operation `{}` has no differentiation rule",
            self.name(),
        ))
        .into())
    }
}

impl<V: Value<Type = Type>, O: CoreOperation<Type = Type>> TransposableOperation<V, O> for KernelOperation
where
    O: OperationProvider<Type, GuardOperation<Type>, Operation = O>,
{
    fn transpose<D: TranspositionDriver<V, O>>(
        &self,
        context: &mut TranspositionContext<V, O>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<V, O>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<V, O>>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        let _ = (context, driver, inputs, outputs, accumulators);
        Err(ProgramError::MalformedProgram(format!(
            "unselected kernel operation `{}` has no transposition rule",
            self.name(),
        ))
        .into())
    }
}

impl LowerableOperation for KernelOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Backend dispatch calls this rule if compiler selection leaves a portable kernel in the program.
        let _ = (context, input_values, input_types, output_types);
        Err(LoweringError::UnsupportedOperation {
            operation: self.name().to_string(),
            reason: "unselected kernel operation requires an explicit XLA compiler binding".to_string(),
        }
        .into())
    }
}

impl KernelCallFamily<Constant> for Operation {
    fn stage_kernel_call(
        definition: &KernelDefinition,
    ) -> Result<(Self, Program<Constant, Self, Vec<Constant>, Vec<Constant>>), ProgramError> {
        Ok((Self::Kernel(KernelOperation::call(definition.operation().clone())), stage_body(definition)?))
    }
}

impl KernelCall for XlaArray {
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        let first = inputs.first().ok_or_else(|| {
            ProgramError::Type(TypeError::invalid(
                "zero-input XLA kernel calls require an explicit context via `Session::call_kernel` or `stage_kernel`",
            ))
        })?;
        let values = inputs.iter().cloned().map(XlaValue::Array).collect::<Vec<_>>();
        stage_kernel(first.session(), definition, &values)?
            .into_iter()
            .map(|value| match value {
                XlaValue::Array(array) => Ok(array),
                _ => Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array result"))),
            })
            .collect()
    }
}

/// Binds an unselected kernel with its real body attached to the surrounding XLA program.
///
/// Portable instructions and enabled typed extensions remain visible to ordinary region, effect, and reference
/// traversal. Lowering uses the enclosing XLA session's immutable compilation options to select the compiler and
/// custom call adapter. Staging records the call without acquiring native runtime resources. Before staging, use
/// [`KernelDefinition::specialize_prefetch`] to turn scalar prefetch values into static parameters. Partial evaluation
/// requires an explicit transfer to materialize XLA capture references as host scalars.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `definition` fails qualification or if binding the call into `context` fails.
pub fn stage_kernel<C, Extension>(
    context: &C,
    definition: &KernelDefinition<Extension>,
    inputs: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
    Extension: PortableKernelExtension + Into<KernelExtension>,
{
    context.bind(
        Operation::Kernel(KernelOperation::call(definition.operation().clone())),
        vec![stage_body(definition)?],
        inputs,
    )
}

/// Stages a native kernel primal with an explicit canonical JVP region. The JVP receives primal inputs followed by
/// active tangents and returns primal outputs followed by their tangents, as checked by a [`CompositeOperation`]
/// with a JVP rule region. The supplied rule owns derivative semantics, and the mutable kernel body is never
/// implicitly differentiated. The primal applies the kernel to inputs of the types of `inputs`, which may be placed
/// (refer to [`KernelCallOperation`]), so the rule region must be staged for those types.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
pub fn stage_kernel_with_jvp<C, Extension>(
    context: &C,
    definition: &KernelDefinition<Extension>,
    jvp: &FlatProgram<Session>,
    inputs: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
    Extension: PortableKernelExtension + Into<KernelExtension>,
{
    context.bind(
        CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Explicit, false),
        vec![kernel_program(definition, input_types(inputs))?, jvp.clone()],
        inputs,
    )
}

/// Stages a native kernel primal with explicit canonical forward and backward VJP regions. The forward region returns
/// primal outputs and residuals. The backward region receives residuals and output cotangents and returns input
/// cotangents. A [`CompositeOperation`] with reverse mode rules validates these boundaries and retains its contract
/// that supports only reverse mode. A forward rule may itself stage a kernel when its primal must execute natively
/// during differentiation.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
pub fn stage_kernel_with_vjp<C, Extension>(
    context: &C,
    definition: &KernelDefinition<Extension>,
    forward: &FlatProgram<Session>,
    backward: &FlatProgram<Session>,
    inputs: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
    Extension: PortableKernelExtension + Into<KernelExtension>,
{
    context.bind(
        CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Absent, true),
        vec![kernel_program(definition, input_types(inputs))?, forward.clone(), backward.clone()],
        inputs,
    )
}

/// Stages a native kernel primal whose derivative rules are the retained callbacks of a registered custom rule set.
/// The rules are traced lazily, on the first derivative request of each specialization, and ordinary execution only
/// ever runs the native kernel. `rules` is either a [`CustomRuleReference`](ryft_core::CustomRuleReference) to a rule
/// set registered in the XLA operation family, whose rules are written against XLA tracers, or a
/// [`LiftedCustomRules`](ryft_core::LiftedCustomRules) of a rule set registered in the array member family, whose
/// rules are written against array tracers and whose specializations are converted into this family.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
pub fn stage_kernel_with_rules<C, Extension, S>(
    context: &C,
    definition: &KernelDefinition<Extension>,
    rules: S,
    inputs: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
    Extension: PortableKernelExtension + Into<KernelExtension>,
    S: CustomRuleSource<Constant, Operation>,
    Operation: From<CompositeOperation<Constant, Operation, S>>,
{
    context.bind(CompositeOperation::new(rules), vec![kernel_program(definition, input_types(inputs))?], inputs)
}

/// Uses an explicitly supplied pure equivalent program for differentiation while ordinary execution retains the native
/// kernel primal. This is an AD contract, not recovery from compiler errors, so the caller guarantees equivalence for
/// every admitted input. Complete input and output types must agree with the declared signature, and for placed inputs
/// the fallback is staged again over their types and must give the outputs of the call. The fallback cannot contain
/// references or effects, and the native call cannot have observable effects beyond its confined local reference state,
/// which [`KernelDefinition::effects`] summarizes together with the assertions of its mappings and scalar prefetch
/// conversions. The assertion that a call declares only because its qualification may exceed the staging budget does
/// not count when the definition is verified within that budget (refer to [`VerifiedKernel::effects`]), and it is
/// retained when that qualification is inconclusive, whereas a definition that fails it is rejected with the error of
/// that failure. State that the body declares explicitly (e.g., through an external call) is observable and is
/// rejected, as it is at the compiled custom call boundary. Existing canonical JVP construction derives the fallback
/// rule, so reverse mode uses the same primitive transpose machinery and rematerialization can recompute only the
/// explicitly selected pure derivative computation.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `fallback` does not preserve the kernel signature, if `inputs` do not match the
/// kernel call, if `definition` has observable effects or fails qualification, if `fallback` contains references or
/// effects, or if JVP construction or staging fails.
pub fn stage_kernel_with_fallback<C, Extension>(
    context: &C,
    definition: &KernelDefinition<Extension>,
    fallback: &FlatProgram<Session>,
    inputs: &[C::Value],
) -> Result<Vec<C::Value>, ProgramError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
    Extension: PortableKernelExtension + Into<KernelExtension>,
{
    let signature_error_message = "pure kernel fallback must preserve the complete signature";
    if fallback.input_types() != definition.operation().input_types()
        || fallback.output_types() != definition.operation().output_types()
    {
        return Err(ProgramError::Type(TypeError::invalid(signature_error_message)));
    }

    // Validate the actual call inputs, definition effects, and original fallback purity before restaging on placed
    // inputs so invalid definitions or unused reference atoms in `fallback` fail before `interpret_in_context` runs.
    let actual_types = input_types(inputs);
    let expected_outputs = definition.operation().output_types_for(&actual_types)?;

    // Only the private reference state of the body may be dropped with the primal. State that the body declares
    // explicitly (e.g., an external call) is observable, like every other effect class. An assertion may only stand
    // for a qualification that the call alone cannot predict to finish, which verifying the definition discharges.
    let mut effects = definition.effects();
    if effects.classes().contains(EffectClass::OrderedAssertion) {
        match VerifiedKernel::new(definition, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS) {
            Ok(verified) => effects = verified.effects(),
            Err(
                KernelInitializationError::QualificationLimit { .. }
                | KernelInitializationError::UnsupportedLaunch { .. },
            ) => {}
            Err(error) => return Err(ProgramError::custom(error)),
        }
    }
    if effects.has_explicit_ordered_state()
        || effects.classes().into_iter().any(|effect| effect != EffectClass::OrderedState)
    {
        return Err(ProgramError::UnsupportedOperation {
            message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
        });
    }
    if !fallback.effects().classes().is_empty()
        || fallback
            .regions()
            .iter()
            .flat_map(|region| region.atoms())
            .any(|atom| matches!(atom.r#type().as_ref(), Type::Reference(_)))
    {
        return Err(ProgramError::UnsupportedOperation {
            message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
        });
    }

    // The fallback is declared over the physical signature. For placed inputs it is staged again over their types, so
    // that it and its derivative rule have the interface of this call, and it must then give the outputs the types
    // that the kernel call gives them.
    let restaged;
    let fallback = if actual_types == definition.operation().input_types() {
        fallback
    } else {
        let (output_types, program) = TracingContext::<Constant, Operation>::trace_with_context_and_named_axes(
            |context, values: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                fallback.interpret_in_context(context, values)
            },
            actual_types.clone(),
            Vec::new(),
        )?;
        if output_types != expected_outputs {
            return Err(ProgramError::Type(TypeError::invalid(signature_error_message)));
        }
        restaged = program.into_flat_program();
        &restaged
    };
    let jvp = fallback.jvp().map_err(ProgramError::from)?;
    stage_kernel_with_jvp(context, definition, &jvp, inputs)
}

/// PJRT facts for one selected execution device, in the mesh's physical order.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelDeviceFacts {
    /// PJRT device kind, including the implementation's architecture description.
    kind: String,

    /// Typed plugin attributes, including compute capability when the plugin exposes it.
    attributes: BTreeMap<String, PjrtValue>,
}

impl KernelDeviceFacts {
    /// Creates the facts of one execution device from its PJRT device `kind` and its typed plugin `attributes`.
    pub fn new<K: Into<String>>(kind: K, attributes: BTreeMap<String, PjrtValue>) -> Self {
        Self { kind: kind.into(), attributes }
    }

    /// Returns the PJRT device kind, including the implementation's architecture description.
    #[inline]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// Returns the typed plugin attributes, including compute capability when the plugin exposes it.
    #[inline]
    pub fn attributes(&self) -> &BTreeMap<String, PjrtValue> {
        &self.attributes
    }
}

/// Actual execution facts joined with the adapter target before kernel admission and compilation.
///
/// These facts come from the live PJRT client and selected mesh, rather than target claims provided by the caller.
/// They enter the selected custom call's configuration identity before the ordinary cache lookup of lowered programs.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelExecutionFacts {
    /// Live PJRT platform name.
    platform_name: String,

    /// Live PJRT platform implementation version.
    platform_version: String,

    /// Live plugin's PJRT C API version.
    pjrt_version: PjrtVersion,

    /// Whether the live plugin exposes the PJRT FFI extension.
    has_ffi_extension: bool,

    /// Live client attributes, in deterministic name order.
    attributes: BTreeMap<String, PjrtValue>,

    /// Actual selected devices, preserving mesh order and multiplicity.
    devices: Vec<KernelDeviceFacts>,
}

impl KernelExecutionFacts {
    /// Creates execution facts from explicit values. Facts that describe a live client come from
    /// [`Self::from_target`]. This constructor serves callers that describe an execution environment without opening
    /// one (e.g., to check whether a kernel target admits it).
    ///
    /// # Parameters
    ///
    ///   - `platform_name`: PJRT platform name.
    ///   - `platform_version`: PJRT platform implementation version.
    ///   - `pjrt_version`: PJRT C API version of the plugin.
    ///   - `has_ffi_extension`: Whether the plugin exposes the PJRT FFI extension.
    ///   - `attributes`: Client attributes.
    ///   - `devices`: Facts of the selected devices, in mesh order and with their multiplicity.
    pub fn new<N: Into<String>, V: Into<String>>(
        platform_name: N,
        platform_version: V,
        pjrt_version: PjrtVersion,
        has_ffi_extension: bool,
        attributes: BTreeMap<String, PjrtValue>,
        devices: Vec<KernelDeviceFacts>,
    ) -> Self {
        Self {
            platform_name: platform_name.into(),
            platform_version: platform_version.into(),
            pjrt_version,
            has_ffi_extension,
            attributes,
            devices,
        }
    }

    /// Selects the facts of the devices of `mesh`, in mesh order, from the [`Target`] of the execution owner,
    /// without loading an additional device runtime.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Invalid`] if any device in `mesh` is not visible to `target`.
    pub fn from_target(target: &Target, mesh: &DeviceMesh) -> Result<Self, KernelCallError> {
        let devices = mesh
            .devices()
            .iter()
            .map(|mesh_device| {
                let device = target.device(mesh_device.id()).ok_or_else(|| KernelCallError::Invalid {
                    message: format!("kernel execution device {} is not visible to the live client", mesh_device.id()),
                })?;
                Ok(KernelDeviceFacts { kind: device.kind().to_owned(), attributes: device.attributes().clone() })
            })
            .collect::<Result<Vec<_>, KernelCallError>>()?;
        Ok(Self {
            platform_name: target.platform_name().to_owned(),
            platform_version: target.platform_version().to_owned(),
            pjrt_version: target.pjrt_version(),
            has_ffi_extension: target.has_ffi_extension(),
            attributes: target.attributes().clone(),
            devices,
        })
    }

    /// Returns the live PJRT platform name.
    #[inline]
    pub fn platform_name(&self) -> &str {
        &self.platform_name
    }

    /// Returns the live PJRT platform implementation version.
    #[inline]
    pub fn platform_version(&self) -> &str {
        &self.platform_version
    }

    /// Returns the live plugin's PJRT C API version.
    #[inline]
    pub fn pjrt_version(&self) -> PjrtVersion {
        self.pjrt_version
    }

    /// Returns whether the live plugin exposes the PJRT FFI extension.
    #[inline]
    pub fn has_ffi_extension(&self) -> bool {
        self.has_ffi_extension
    }

    /// Returns the live client attributes, in deterministic name order.
    #[inline]
    pub fn attributes(&self) -> &BTreeMap<String, PjrtValue> {
        &self.attributes
    }

    /// Returns the actual selected devices, preserving mesh order and multiplicity.
    #[inline]
    pub fn devices(&self) -> &[KernelDeviceFacts] {
        &self.devices
    }

    /// Encodes platform, plugin, and ordered device capabilities using exact attribute variants and floating-point
    /// bits. Profiling and tuning records can hash these same bytes to reject incompatible measurements. Logical
    /// placement and process/device identifiers remain part of the caller's mesh contract, independently of capability
    /// identity.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Payload`] if JSON serialization of the capability payload fails.
    pub fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
        /// Encodes the finite PJRT attribute family without lossy floating-point formatting.
        fn attributes(values: &BTreeMap<String, PjrtValue>) -> JsonValue {
            JsonValue::Array(
                values
                    .iter()
                    .map(|(name, value)| {
                        let value = match value {
                            PjrtValue::Bool(value) => json!(["bool", value]),
                            PjrtValue::I64(value) => json!(["i64", value]),
                            PjrtValue::I64List(value) => json!(["i64_list", value]),
                            PjrtValue::F32(value) => json!(["f32", value.to_bits()]),
                            PjrtValue::String(value) => json!(["string", value]),
                        };
                        json!([name, value])
                    })
                    .collect(),
            )
        }
        Ok(serde_json::to_vec(&json!([
            1,
            self.platform_name,
            self.platform_version,
            self.pjrt_version.major,
            self.pjrt_version.minor,
            self.has_ffi_extension,
            attributes(&self.attributes),
            self.devices
                .iter()
                .map(|device| json!([device.kind, attributes(&device.attributes)]))
                .collect::<Vec<_>>(),
        ]))?)
    }
}

/// XLA integration contract joining a target owned by an adapter with actual PJRT execution facts.
///
/// Implementations belong in the integration that knows both systems, so adapter crates need not depend on XLA.
/// Reject unsupported platforms, device architectures, and plugin ABI requirements before adapter admission.
/// A successful check grants no fallback, implicit target substitution, or unchecked runtime feature support.
pub trait KernelTarget {
    /// Validates this immutable compilation target against all actual selected execution devices and the plugin ABI.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCallError`] if `facts` do not satisfy this target's platform, device, or ABI requirements.
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError>;
}

impl<T: KernelTarget> KernelTarget for Arc<T> {
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        self.as_ref().admit_execution(facts)
    }
}

/// One explicitly enabled compiler and its custom call adapter, selected by the enclosing XLA compilation options.
///
/// The binding is immutable and uses its extension family identity, complete configuration key, and verification
/// budget for equality and hashing. It does not own an executable, runtime registry, or cache. Each selection
/// revalidates the current attached body before invoking the captured typed adapter. There is no fallback to another
/// compiler or host interpretation.
#[derive(Clone)]
pub struct KernelCompilerBinding {
    /// Type identity of the [`KernelExtension`] family accepted by this binding's compiler.
    extension_type_id: TypeId,

    /// Complete compiler and adapter identity, with unambiguous component lengths.
    configuration: Vec<u8>,

    /// Host verifier work limit, which affects admission work but not compiled kernel semantics.
    maximum_programs: usize,

    /// Typed compiler and adapter retained behind the selection boundary owned by XLA.
    compile: Arc<
        dyn Fn(
                &KernelDefinition<KernelExtension>,
                &KernelExecutionFacts,
            ) -> Result<CustomCallOperation, KernelCallError>
            + Send
            + Sync,
    >,
}

impl KernelCompilerBinding {
    /// Binds a [`KernelCompiler`] and [`KernelCustomCallAdapter`] with an immutable [`KernelTarget`], options, and
    /// [`KernelSchedule`].
    ///
    /// The adapter supplies every integration choice through its configuration key, including handler target,
    /// physical mapping, payload schema, and plugin ABI requirements. `maximum_programs` bounds core verification work.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Compiler`] if querying the compiler configuration key fails, or any
    /// [`KernelCallError`] returned by `adapter.configuration_key()`.
    pub fn new<C, A>(
        compiler: C,
        target: C::Target,
        options: C::Options,
        schedule: KernelSchedule,
        adapter: A,
        maximum_programs: usize,
    ) -> Result<Self, KernelCallError>
    where
        C: 'static + Send + Sync + KernelCompiler<Error: 'static + Send + Sync>,
        C::Target: 'static + Send + Sync + KernelTarget,
        C::Options: 'static + Send + Sync,
        A: 'static + Send + Sync + KernelCustomCallAdapter<C::Output>,
    {
        Self::new_with_extensions::<C, A, NoKernelExtension>(
            compiler,
            target,
            options,
            schedule,
            adapter,
            maximum_programs,
        )
    }

    /// Binds an explicitly selected extension family without changing portable constructor inference.
    ///
    /// Before compilation, the current attached body is reconstructed into this exact family. An operation owned by
    /// another family fails conversion rather than falling back to a different compiler. Validation and custom call
    /// construction use the same path through execution facts and immutable configuration as ordinary portable kernels.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Compiler`] if querying the compiler configuration key fails, or any
    /// [`KernelCallError`] returned by `adapter.configuration_key()`.
    pub fn new_with_extensions<C, A, Extension>(
        compiler: C,
        target: C::Target,
        options: C::Options,
        schedule: KernelSchedule,
        adapter: A,
        maximum_programs: usize,
    ) -> Result<Self, KernelCallError>
    where
        C: 'static + Send + Sync + KernelCompiler<Extension, Error: 'static + Send + Sync>,
        C::Target: 'static + Send + Sync + KernelTarget,
        C::Options: 'static + Send + Sync,
        A: 'static + Send + Sync + KernelCustomCallAdapter<C::Output, Extension>,
        Extension: 'static + Send + Sync + PortableKernelExtension + TryFrom<KernelExtension, Error = ProgramError>,
    {
        let compiler_configuration = compiler
            .configuration_key(&target, &options, &schedule)
            .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
        let adapter_configuration = adapter.configuration_key()?;
        let configuration = encode_length_prefixed_pair(&compiler_configuration, &adapter_configuration);
        let compile = Arc::new(move |definition: &KernelDefinition<KernelExtension>, facts: &KernelExecutionFacts| {
            target.admit_execution(facts)?;
            let current_configuration = compiler
                .configuration_key(&target, &options, &schedule)
                .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
            if current_configuration != compiler_configuration {
                return Err(KernelCallError::Invalid {
                    message: "selected kernel compiler configuration changed after binding".to_owned(),
                });
            }
            if adapter.configuration_key()? != adapter_configuration {
                return Err(KernelCallError::Invalid {
                    message: "selected kernel custom call adapter configuration changed after binding".to_owned(),
                });
            }
            let body = definition
                .body()
                .map_operations(|operation| operation.clone().map_extension(Extension::try_from))
                .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
            let definition = KernelDefinition::new(definition.operation().clone(), body)?;
            let verified = VerifiedKernel::new(&definition, maximum_programs)?;
            let output = verified
                .compile(&compiler, &target, &options, &schedule)
                .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
            let facts_configuration = facts.configuration_key()?;
            // `CompiledKernel::from_output` appends the adapter key exactly once. This component retains the
            // compiler and execution facts identity, and the binding separately checks both captured configurations.
            let configuration = encode_length_prefixed_pair(&compiler_configuration, &facts_configuration);
            Ok(CompiledKernel::from_output(&verified, &configuration, &output, &adapter)?.into_custom_call())
        });
        Ok(Self { extension_type_id: TypeId::of::<Extension>(), configuration, maximum_programs, compile })
    }

    /// Returns the complete deterministic identity of the compiler and custom call adapter configurations.
    #[inline]
    pub fn configuration(&self) -> &[u8] {
        &self.configuration
    }

    /// Returns the host verifier work limit configured for this binding.
    #[inline]
    pub fn maximum_programs(&self) -> usize {
        self.maximum_programs
    }

    /// Returns whether this binding's captured configuration matches the given compiler and adapter key components.
    #[inline]
    pub(super) fn matches_configuration_components(
        &self,
        compiler_configuration: &[u8],
        adapter_configuration: &[u8],
    ) -> bool {
        self.configuration == encode_length_prefixed_pair(compiler_configuration, adapter_configuration)
    }

    /// Verifies and compiles the attached body using the selected target, then builds its custom call.
    fn compile(
        &self,
        definition: &KernelDefinition<KernelExtension>,
        facts: &KernelExecutionFacts,
    ) -> Result<CustomCallOperation, KernelCallError> {
        (self.compile)(definition, facts)
    }
}

impl Debug for KernelCompilerBinding {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KernelCompilerBinding")
            .field("extension_type_id", &self.extension_type_id)
            .field("configuration", &self.configuration)
            .field("maximum_programs", &self.maximum_programs)
            .finish_non_exhaustive()
    }
}

impl PartialEq for KernelCompilerBinding {
    fn eq(&self, other: &Self) -> bool {
        self.extension_type_id == other.extension_type_id
            && self.configuration == other.configuration
            && self.maximum_programs == other.maximum_programs
    }
}

impl Eq for KernelCompilerBinding {}

impl Hash for KernelCompilerBinding {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.extension_type_id.hash(state);
        self.configuration.hash(state);
        self.maximum_programs.hash(state);
    }
}

/// Selects reachable kernel calls, discharges their state proven local, and extracts the remaining region closure.
/// Dormant transform rule regions retain their unselected carriers until a transform makes them executable. A kernel
/// operation outside a selected call is rejected only in a region that `lowering_rules` emit for `target_platforms`
/// (refer to [`RegionLoweringExtension::emitted_regions`]). `target_platforms` must be non-empty.
pub(crate) fn select_kernels(
    program: &FlatProgram<Session>,
    binding: Option<&KernelCompilerBinding>,
    target_platforms: &[String],
    lowering_rules: &LoweringRules,
    execution_facts: impl FnOnce() -> Result<KernelExecutionFacts, KernelCallError>,
) -> Result<Option<FlatProgram<Session>>, KernelCallError> {
    if target_platforms.is_empty() {
        return Err(KernelCallError::Invalid {
            message: "kernel selection requires at least one target platform".to_owned(),
        });
    }

    /// Rejects any kernel operation remaining in a region that `lowering_rules` emit for `platform`.
    fn validate_no_emitted_kernels(
        program: &FlatProgram<Session>,
        platform: Option<&str>,
        lowering_rules: &LoweringRules,
    ) -> Result<(), KernelCallError> {
        // Only the regions that lowering emits for `platform` must be free of kernel operations (refer to
        // `emitted_regions`), as lowering never emits the others.
        for region in program.entry_region_ref().emitted_regions(platform, lowering_rules, CallTraversal::Enter) {
            if let Some(instruction) = region
                .instructions()
                .iter()
                .find(|instruction| matches!(instruction.operation(), Operation::Kernel(_)))
            {
                return Err(KernelCallError::Invalid {
                    message: format!(
                        "kernel operation `{}` remains outside a selected kernel call",
                        instruction.operation().name(),
                    ),
                });
            }
        }
        Ok(())
    }

    /// Walks computation regions that `lowering_rules` emit for `target_platform`, returning each reachable region's
    /// intersected enclosing manual mesh axes together with whether any kernel call or stray kernel operation was
    /// encountered.
    fn collect_executable_regions(
        program: &FlatProgram<Session>,
        target_platform: &str,
        lowering_rules: &LoweringRules,
    ) -> (HashMap<RegionId, BTreeMap<String, LogicalMesh>>, bool, bool) {
        // A selected call owns its entire body. Do not separately select descendants that its compiler consumes.
        // Ordinary computation edges remain visible, omitted bodies and dormant rule edges are skipped without being
        // compiled, and stray kernel operations are tracked so programs without any kernel call still reject them.
        let mut executable_regions: HashMap<RegionId, BTreeMap<String, LogicalMesh>> = HashMap::new();
        let mut pending: Vec<(RegionId, BTreeMap<String, LogicalMesh>)> = vec![(program.entry(), BTreeMap::new())];
        let mut has_kernel = false;
        let mut has_unselected_kernel = false;
        while let Some((id, mut bound_axes)) = pending.pop() {
            if let Some(previous) = executable_regions.get(&id) {
                // A shared region must be safe under every executable caller, including an unbound caller or one with a
                // different mesh topology.
                bound_axes = previous
                    .iter()
                    .filter(|&(name, previous_mesh)| {
                        bound_axes.get(name).is_some_and(|mesh| mesh.has_same_topology(previous_mesh))
                    })
                    .map(|(name, mesh)| (name.clone(), mesh.clone()))
                    .collect();
                if previous.len() == bound_axes.len() {
                    continue;
                }
            }
            executable_regions.insert(id, bound_axes.clone());
            let region = program.region_ref(id).unwrap();
            for instruction in region.instructions() {
                let operation = instruction.operation();
                match operation {
                    Operation::Kernel(KernelOperation(PortableKernelOperation::Call(_))) => {
                        has_kernel = true;
                        continue;
                    }
                    Operation::Kernel(_) => {
                        has_unselected_kernel = true;
                        continue;
                    }
                    _ => {}
                }
                if operation.omits_regions(Some(target_platform), lowering_rules, || {
                    region.instruction_boundary_types(instruction)
                }) {
                    continue;
                }
                let mut child_axes = bound_axes.clone();
                if let Operation::ShardMap(operation) = operation {
                    let map = operation.boundary();
                    child_axes.extend(map.manual_axes().iter().map(|name| (name.clone(), map.mesh().clone())));
                }
                pending.extend(
                    instruction
                        .regions()
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(index, _)| operation.region_role(index) == Some(RegionRole::Computation))
                        .map(|(_, id)| (id, child_axes.clone())),
                );
            }
        }
        (executable_regions, has_kernel, has_unselected_kernel)
    }

    /// Merges executable-region reachability across `target_platforms`, intersecting enclosing manual mesh axes when
    /// a region is reachable on multiple platforms and OR-ing kernel discovery flags across all platforms.
    fn collect_executable_regions_for_platforms(
        program: &FlatProgram<Session>,
        target_platforms: &[String],
        lowering_rules: &LoweringRules,
    ) -> (HashMap<RegionId, BTreeMap<String, LogicalMesh>>, bool, bool) {
        let mut executable_regions: HashMap<RegionId, BTreeMap<String, LogicalMesh>> = HashMap::new();
        let mut has_kernel = false;
        let mut has_unselected_kernel = false;
        for target_platform in target_platforms {
            let (platform_regions, platform_has_kernel, platform_has_unselected_kernel) =
                collect_executable_regions(program, target_platform, lowering_rules);
            has_kernel |= platform_has_kernel;
            has_unselected_kernel |= platform_has_unselected_kernel;
            for (region_id, bound_axes) in platform_regions {
                if let Some(previous) = executable_regions.get_mut(&region_id) {
                    previous.retain(|name, previous_mesh| {
                        bound_axes.get(name).is_some_and(|mesh| mesh.has_same_topology(previous_mesh))
                    });
                } else {
                    executable_regions.insert(region_id, bound_axes);
                }
            }
        }
        (executable_regions, has_kernel, has_unselected_kernel)
    }

    let platforms = target_platforms.iter().map(|platform| Some(platform.as_str())).collect::<Vec<_>>();
    let (executable_regions, has_kernel, has_unselected_kernel) =
        collect_executable_regions_for_platforms(program, target_platforms, lowering_rules);
    if !has_kernel && !has_unselected_kernel {
        return Ok(None);
    }
    if !has_kernel {
        for &platform in &platforms {
            validate_no_emitted_kernels(program, platform, lowering_rules)?;
        }
        return Ok(None);
    }
    let binding = binding.ok_or_else(|| KernelCallError::Invalid {
        message: "kernel call has no explicitly enabled XLA compiler binding".to_owned(),
    })?;
    let facts = execution_facts()?;
    let regions = program
        .regions()
        .iter()
        .enumerate()
        .map(|(index, region)| {
            let instructions = region
                .instructions()
                .iter()
                .map(|instruction| {
                    if let Some(bound_axes) = executable_regions.get(&RegionId::new(index))
                        && let Operation::Kernel(KernelOperation(PortableKernelOperation::Call(operation))) =
                            instruction.operation()
                    {
                        let [body_id] = instruction.regions() else {
                            return Err(KernelCallError::Invalid {
                                message: format!(
                                    "kernel call has {} attached region(s), expected 1",
                                    instruction.regions().len(),
                                ),
                            });
                        };
                        let body = RegionRef::new(program.regions(), *body_id)
                            .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
                        let definition = definition_from_body(operation, body)?;
                        // Validate the logical input signature before checking sharding or compiling, so malformed
                        // calls fail directly rather than invoking the compiler or misindexing inputs.
                        let actual_input_types = instruction
                            .inputs()
                            .iter()
                            .map(|atom| region.atoms()[atom.index()].r#type().into_owned())
                            .collect::<Vec<_>>();
                        operation.output_types_for(&actual_input_types)?;
                        // The parameter types of a kernel are physical, so the placement to validate is that of the
                        // values that the call receives, preserving original input indices for diagnostics.
                        for (input_index, r#type) in actual_input_types.iter().enumerate() {
                            if let Type::Array(r#type) = r#type
                                && let Some(sharding) = r#type.sharding()
                            {
                                validate_kernel_input_sharding(input_index, sharding, bound_axes)?;
                            }
                        }

                        // The compiler sees the physical kernel. The custom call that replaces the kernel call is
                        // declared for the placement of the values that the call receives and must give its outputs
                        // the types that the kernel call gave them, since the instruction keeps its output atoms.
                        let compiled = binding.compile(&definition, &facts)?;
                        let compiled = placed_custom_call(operation, &compiled, &actual_input_types)?;
                        return Ok(Instruction::new(
                            compiled.into(),
                            instruction.inputs().to_vec(),
                            instruction.outputs().to_vec(),
                            vec![],
                        )
                        .with_provenance(instruction.provenance().clone()));
                    }
                    Ok(instruction.clone())
                })
                .collect::<Result<Vec<_>, KernelCallError>>()?;
            Ok(Region::new(
                region.atoms().to_vec(),
                region.input_ids().to_vec(),
                region.output_ids().to_vec(),
                instructions,
            ))
        })
        .collect::<Result<Vec<_>, KernelCallError>>()?;
    let arena =
        RegionArena::from_regions(regions).map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
    let selected = RegionRef::new(&arena, program.entry())
        .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?
        .to_program();
    for &platform in &platforms {
        validate_no_emitted_kernels(&selected, platform, lowering_rules)?;
    }
    Ok(Some(selected))
}

/// Builds the ordinary functional primal region shared by canonical composite carriers, which applies `definition` to
/// inputs of `input_types`. These are its declared input types up to their shardings (e.g., the local shards of a
/// manual region).
pub(super) fn kernel_program<Extension: PortableKernelExtension + Into<KernelExtension>>(
    definition: &KernelDefinition<Extension>,
    input_types: Vec<Type>,
) -> Result<FlatProgram<Session>, ProgramError> {
    let mut builder = ProgramBuilder::new();
    let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
    let body = stage_body(definition)?;
    let body_region = builder.import_region(body.entry_region_ref());
    let outputs = builder
        .add_instruction(
            Operation::Kernel(KernelOperation::call(definition.operation().clone())),
            vec![body_region],
            inputs.clone(),
            None,
        )?
        .to_vec();
    builder.build(
        outputs,
        vec![Placeholder; inputs.len()],
        vec![Placeholder; definition.operation().parameter_output_types().count()],
    )
}

/// Object-safe form of the contracts of an extension operation, which [`KernelExtension`] forwards to. It is
/// implemented for every type that [`KernelExtension::new`] accepts. A function that returns `Self` in those
/// contracts returns a [`KernelExtension`] here.
trait ErasedKernelExtension: 'static + Debug + Send + Sync {
    /// Returns this extension operation as a dynamically typed [`Any`] reference for family downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Returns whether `other` holds an equal operation of the same concrete extension family.
    fn erased_eq(&self, other: &dyn Any) -> bool;

    /// Hashes the concrete extension family identity together with this operation's payload into `state`.
    fn erased_hash(&self, state: &mut dyn Hasher);

    /// Forwards [`ReferenceAccessOperation::base_input_count`].
    fn erased_base_input_count(&self) -> usize;

    /// Forwards [`ReferenceAccessOperation::reference_access_descriptor`].
    fn erased_reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>>;

    /// Forwards [`ReferenceAccessOperation::with_reference_access_transforms`].
    fn erased_with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<KernelExtension, ProgramError>;

    /// Forwards [`PortableKernelExtension::semantic_key`].
    fn erased_semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError>;

    /// Forwards [`PortableKernelExtension::memory_semantics`].
    fn erased_memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError>;

    /// Forwards [`PortableKernelExtension::replay_cost`].
    fn erased_replay_cost(&self) -> Option<usize>;

    /// Forwards [`Operation::name`](CoreOperation::name).
    fn erased_name(&self) -> &'static str;

    /// Forwards [`Operation::defined_type_identities`](CoreOperation::defined_type_identities).
    fn erased_defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]>;

    /// Forwards [`Operation::region_slots`](CoreOperation::region_slots).
    fn erased_region_slots(&self) -> &'static [RegionSlot];

    /// Forwards [`Operation::validate_region_interfaces`](CoreOperation::validate_region_interfaces).
    fn erased_validate_region_interfaces(
        &self,
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<(), ProgramError>;

    /// Forwards [`Operation::infer_region_input_types`](CoreOperation::infer_region_input_types).
    fn erased_infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError>;

    /// Forwards [`Operation::infer_output_types`](CoreOperation::infer_output_types).
    fn erased_infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError>;

    /// Forwards [`Operation::fold`](CoreOperation::fold).
    fn erased_fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError>;

    /// Forwards [`Operation::input_region_provenance`](CoreOperation::input_region_provenance).
    fn erased_input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance;

    /// Forwards [`Operation::output_region_provenance`](CoreOperation::output_region_provenance).
    fn erased_output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance>;

    /// Forwards [`Operation::region_data_flow`](CoreOperation::region_data_flow).
    fn erased_region_data_flow(&self) -> RegionDataFlow<'_>;

    /// Forwards [`Operation::prune_boundary`](CoreOperation::prune_boundary).
    fn erased_prune_boundary(
        &self,
        input_types: &[Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<KernelExtension>>, ProgramError>;

    /// Forwards [`Operation::is_zero`](CoreOperation::is_zero).
    fn erased_is_zero(&self, output_index: usize) -> bool;

    /// Forwards [`Operation::region_capture_input_count`](CoreOperation::region_capture_input_count).
    fn erased_region_capture_input_count(&self, region_index: usize) -> Option<usize>;

    /// Forwards [`Operation::reference_output_identity_input`](CoreOperation::reference_output_identity_input).
    fn erased_reference_output_identity_input(&self, output_index: usize) -> Option<usize>;

    /// Forwards
    /// [`Operation::allows_reference_access_through_region_input`](CoreOperation::allows_reference_access_through_region_input).
    fn erased_allows_reference_access_through_region_input(
        &self,
        region_index: usize,
        mode: ReferenceAccessMode,
    ) -> bool;

    /// Forwards [`Operation::defers_reference_discharge`](CoreOperation::defers_reference_discharge).
    fn erased_defers_reference_discharge(&self) -> bool;

    /// Forwards [`Operation::requires_fresh_storage`](CoreOperation::requires_fresh_storage).
    fn erased_requires_fresh_storage(&self) -> bool;

    /// Forwards [`Operation::effects`](CoreOperation::effects).
    fn erased_effects(&self) -> Cow<'_, Effects>;

    /// Forwards [`Operation::render`](CoreOperation::render).
    fn erased_render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result;

    /// Forwards [`Operation::rename_type_identities`](CoreOperation::rename_type_identities).
    fn erased_rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<KernelExtension, TypeError>;
}

impl<Extension> ErasedKernelExtension for Extension
where
    Extension: Debug + Eq + Hash + Send + Sync + PortableKernelExtension,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn erased_eq(&self, other: &dyn Any) -> bool {
        other.downcast_ref::<Self>().is_some_and(|other| self == other)
    }

    fn erased_hash(&self, mut state: &mut dyn Hasher) {
        // Operations of different families may hash their payloads alike, so the family is part of the hash.
        TypeId::of::<Self>().hash(&mut state);
        self.hash(&mut state);
    }

    fn erased_base_input_count(&self) -> usize {
        self.base_input_count()
    }

    fn erased_reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        self.reference_access_descriptor(input_index)
    }

    fn erased_with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<KernelExtension, ProgramError> {
        self.with_reference_access_transforms(input_index, transforms).map(KernelExtension::new)
    }

    fn erased_semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        self.semantic_key(identity)
    }

    fn erased_memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        self.memory_semantics()
    }

    fn erased_replay_cost(&self) -> Option<usize> {
        self.replay_cost()
    }

    fn erased_name(&self) -> &'static str {
        self.name()
    }

    fn erased_defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.defined_type_identities()
    }

    fn erased_region_slots(&self) -> &'static [RegionSlot] {
        self.region_slots()
    }

    fn erased_validate_region_interfaces(
        &self,
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<(), ProgramError> {
        self.validate_region_interfaces(region_interfaces)
    }

    fn erased_infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.infer_region_input_types(input_types, region_interfaces)
    }

    fn erased_infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.infer_output_types(input_types, region_interfaces)
    }

    fn erased_fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.fold(input_types, region_interfaces)
    }

    fn erased_input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.input_region_provenance(region_index, input_index)
    }

    fn erased_output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.output_region_provenance(output_index)
    }

    fn erased_region_data_flow(&self) -> RegionDataFlow<'_> {
        self.region_data_flow()
    }

    fn erased_prune_boundary(
        &self,
        input_types: &[Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<KernelExtension>>, ProgramError> {
        Ok(self
            .prune_boundary(input_types, used_outputs, regions)?
            .map(|pruning| pruning.map_operation(KernelExtension::new)))
    }

    fn erased_is_zero(&self, output_index: usize) -> bool {
        self.is_zero(output_index)
    }

    fn erased_region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.region_capture_input_count(region_index)
    }

    fn erased_reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.reference_output_identity_input(output_index)
    }

    fn erased_allows_reference_access_through_region_input(
        &self,
        region_index: usize,
        mode: ReferenceAccessMode,
    ) -> bool {
        self.allows_reference_access_through_region_input(region_index, mode)
    }

    fn erased_defers_reference_discharge(&self) -> bool {
        self.defers_reference_discharge()
    }

    fn erased_requires_fresh_storage(&self) -> bool {
        self.requires_fresh_storage()
    }

    fn erased_effects(&self) -> Cow<'_, Effects> {
        self.effects()
    }

    fn erased_render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.render(formatter, indentation)
    }

    fn erased_rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<KernelExtension, TypeError> {
        self.rename_type_identities(renaming).map(KernelExtension::new)
    }
}

/// Returns `mesh` and `axes`, the mesh axes that the batch axis of a kernel call is placed on, when no enclosing
/// manual region binds those axes, and [`None`] when the batch is already the local batch of an enclosing manual
/// region.
///
/// `bound_axes` are the mesh axes that the enclosing manual regions made manual (refer to
/// [`MeshContext::manual_axes`]). A batch dimension that is placed on such axes is a local shard, whether or not the
/// region tracks manual variation, and one that is placed on other axes is a global value.
///
/// # Errors
///
/// Returns [`BatchingError::UnsupportedOperation`] when the enclosing manual regions bind only a part of `axes`.
fn unbound_batch_placement(
    mesh: LogicalMesh,
    axes: Vec<String>,
    bound_axes: &[(String, NamedAxis)],
) -> Result<Option<(LogicalMesh, Vec<String>)>, BatchingError> {
    let bound_count = axes
        .iter()
        .filter(|axis| {
            bound_axes.iter().any(|(name, binding)| {
                name == *axis
                    && matches!(binding, NamedAxis::Mesh { mesh: bound, .. } if bound.has_same_topology(&mesh))
            })
        })
        .count();
    match bound_count {
        0 => Ok(Some((mesh, axes))),
        bound if bound == axes.len() => Ok(None),
        _ => Err(BatchingError::UnsupportedOperation {
            message: format!(
                "kernel batch axis is placed on `{}`, of which an enclosing manual region binds only a part",
                ShardingDimension::Sharded(axes),
            ),
        }),
    }
}

/// Batches `definition` over packed `inputs` whose batch axes are placed on the `axes` of `mesh`, by staging a
/// `shard_map` over those axes whose body batches the kernel over the local batch of each device. A kernel runs on one
/// device and its compiler cannot partition it, while its batch items are independent, so every device runs the grid
/// of its own items. This follows the batching rule of JAX's `pallas_call`, which binds the batched call inside a
/// `shard_map` over the mesh axes of the batch with the local batch size.
///
/// The parameter types of a kernel are physical, so the body applies the kernel that is batched over the local batch
/// extent to the local shards as they are. Its outputs vary along the manual axes like its inputs, and the output
/// shardings of the map place the batch axis of every output on those axes while preserving enclosing manual axis
/// shardings on read-write outputs. The outputs are typed over `mesh`, which types the axes either as manual or, for a
/// caller in JAX's explicit sharding mode, as explicit (refer to [`ShardMapBoundary::caller_mesh`]).
///
/// The input of a read-write parameter that the body only reads may stay replicated (refer to
/// [`prepare_batched_inputs`]). The output of that parameter is that input, so the local kernel declares the parameter
/// read-only and the returned output is the input itself, which keeps its placement and stays unbatched.
///
/// An input that carries pending reductions, unconstrained dimensions, unbound manual variation, or non-batch
/// dimensions placed on axes that no enclosing manual region binds (i.e., none of `bound_axes` with matching mesh
/// topology) is rejected, because one device would hold only a part of it or an incomplete reduction.
fn batch_in_shard_map<C>(
    context: &C,
    definition: &KernelDefinition<KernelExtension>,
    inputs: &[ArrayIrBatch<C::Value>],
    mesh: &LogicalMesh,
    axes: Vec<String>,
    bound_axes: &[(String, NamedAxis)],
) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError>
where
    C: Context<Type = Type, Constant = Constant, Operation = Operation>,
{
    let explicit_count = axes.iter().filter(|axis| mesh.axis_type(axis) == Some(MeshAxisType::Explicit)).count();
    if explicit_count != 0 && explicit_count != axes.len() {
        return Err(BatchingError::UnsupportedOperation {
            message: format!(
                "kernel batch axis is placed on `{}`, which mixes explicit and manual mesh axes",
                ShardingDimension::Sharded(axes),
            ),
        });
    }
    let map_mesh = mesh.with_axis_types(&axes, MeshAxisType::Manual).map_err(ProgramError::custom)?;
    let is_bound = |sharding_mesh: &LogicalMesh, axis: &str| {
        sharding_mesh.axis_type(axis) == Some(MeshAxisType::Manual)
            && bound_axes.iter().any(|(name, binding)| {
                name == axis
                    && matches!(binding, NamedAxis::Mesh { mesh: bound, .. } if bound.has_same_topology(sharding_mesh))
            })
    };

    // The placement of every input over the mesh of the map, and the batch axis of every parameter.
    let mut input_types = Vec::with_capacity(inputs.len());
    let mut input_shardings = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let r#type = input.value().r#type();
        let Type::Array(r#type) = r#type.as_ref() else {
            return Err(BatchingError::UnsupportedOperation {
                message: "kernel batching accepts only ordinary array inputs".to_owned(),
            });
        };

        // The map makes only the axes of the batch manual. An input with pending reductions, unconstrained
        // dimensions, unbound manual variation, or non-batch dimensions placed on axes that no enclosing manual region
        // binds would reach the kernel split across devices or incomplete, and gathering or reducing it is a choice
        // with a communication cost that belongs to the caller.
        if let Some(sharding) = r#type.sharding() {
            if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
                return Err(BatchingError::UnsupportedOperation {
                    message: format!(
                        "kernel input {index} carries a pending reduction, which a kernel cannot complete",
                    ),
                });
            }
            if let Some(axis) = sharding.varying_manual_axes().iter().find(|axis| !is_bound(sharding.mesh(), axis)) {
                return Err(BatchingError::UnsupportedOperation { message: unbound_kernel_axis_message(index, axis) });
            }
            for (dimension_index, dimension) in sharding.dimensions().iter().enumerate() {
                match dimension {
                    ShardingDimension::Replicated => {}
                    ShardingDimension::Sharded(names) => {
                        let is_batch_dimension = input.batch_axis_position() == Some(dimension_index);
                        if let Some(axis) = names.iter().find(|name| {
                            !(is_batch_dimension && axes.contains(name) && sharding.mesh().has_same_topology(mesh))
                                && !is_bound(sharding.mesh(), name)
                        }) {
                            return Err(BatchingError::UnsupportedOperation {
                                message: unbound_kernel_axis_message(index, axis),
                            });
                        }
                    }
                    ShardingDimension::Unconstrained => {
                        return Err(BatchingError::UnsupportedOperation {
                            message: format!(
                                "kernel input {index} has an unconstrained dimension placement, so it is not known to \
                                 be a local shard",
                            ),
                        });
                    }
                }
            }
        }

        // A mapped input enters the map split along its batch axis, so that every device receives its own batch items.
        // The mapped inputs that are placed either place their batch axes on `axes` already or replicate them, while
        // an unplaced mapped input and the copy that batching broadcasts from an unplaced replicated input of a
        // mutated read-write parameter carry no placement.
        let mut dimensions = match r#type.sharding() {
            Some(sharding) => sharding.dimensions().to_vec(),
            None => vec![ShardingDimension::Replicated; r#type.rank()],
        };
        if let Some(axis) = input.batch_axis_position() {
            *dimensions.get_mut(axis).ok_or_else(|| BatchingError::UnsupportedOperation {
                message: "kernel batch axis is out of bounds for its parameter".to_owned(),
            })? = ShardingDimension::Sharded(axes.clone());
        }
        input_shardings.push(Sharding::new(map_mesh.clone(), dimensions).map_err(ProgramError::custom)?);
        input_types.push(r#type.clone());
    }
    let mut packed = inputs.iter().enumerate();
    let mut unbatched = Cow::Borrowed(definition);
    let mut batch_axes = Vec::with_capacity(definition.operation().parameters().len());
    let mut output_shardings = Vec::new();
    let mut outputs = Vec::new();
    for (index, parameter) in definition.operation().parameters().iter().enumerate() {
        let input = match parameter.access() {
            KernelParameterAccess::WriteOnly => None,
            _ => Some(packed.next().ok_or_else(|| BatchingError::UnsupportedOperation {
                message: "kernel batching requires one input for every readable parameter".to_owned(),
            })?),
        };
        let axis = input.map_or(Some(0), |(_, input)| input.batch_axis_position());
        batch_axes.push(axis);
        match (parameter.access(), axis, input) {
            (KernelParameterAccess::ReadOnly, _, _) => {}
            // Read-write outputs preserve enclosing manual shardings on non-batch dimensions from their inputs, while
            // write-only outputs shard only their batch axis on the map's axes.
            (access, Some(axis), input) => {
                let mut dimensions = match (access, input) {
                    (KernelParameterAccess::ReadWrite, Some((input_index, _))) => {
                        input_shardings[input_index].dimensions().to_vec()
                    }
                    _ => vec![ShardingDimension::Replicated; parameter.r#type().rank() + 1],
                };
                *dimensions.get_mut(axis).ok_or_else(|| BatchingError::UnsupportedOperation {
                    message: "kernel batch axis is out of bounds for its parameter".to_owned(),
                })? = ShardingDimension::Sharded(axes.clone());
                output_shardings.push(Sharding::new(map_mesh.clone(), dimensions).map_err(ProgramError::custom)?);
                outputs.push(Ok(axis));
            }
            // Preparing the inputs maps every read-write parameter that the body mutates, so the body only reads a
            // parameter whose input stays replicated, and the output of that parameter is its input. The local kernel
            // declares the parameter read-only, because a read-write input must vary along the manual axes like the
            // mapped inputs, and the caller keeps the replicated input as the output.
            (_, None, Some((_, input))) => {
                let shared = unbatched.with_parameter_access(index, KernelParameterAccess::ReadOnly);
                unbatched = Cow::Owned(shared.map_err(ProgramError::custom)?);
                outputs.push(Err(input));
            }
            (_, None, None) => unreachable!("every write-only parameter is mapped"),
        }
    }

    let boundary =
        ShardMapBoundary::new(map_mesh, input_shardings, output_shardings, axes).map_err(ProgramError::custom)?;
    let boundary = if explicit_count != 0 { boundary.with_explicit_caller_axes() } else { boundary };
    // The local shard of an input keeps the memory of that input, which is the memory that the kernel declares.
    let local_input_types = input_types
        .iter()
        .enumerate()
        .map(|(index, r#type)| boundary.local_input_type(index, &boundary.global_input_type(index, r#type)?))
        .collect::<Result<Vec<_>, _>>()
        .map_err(ProgramError::custom)?;
    let local_batch_size = inputs
        .iter()
        .zip(&local_input_types)
        .find_map(|(input, r#type)| Some(r#type.static_shape()?.dimensions()[input.batch_axis_position()?]))
        .ok_or_else(|| BatchingError::UnsupportedOperation {
            message: "kernel batching requires a mapped input with a static shape".to_owned(),
        })?;
    // Staging the body of the local kernel verifies it like every other staged call.
    let local = unbatched.batched_unverified(local_batch_size, &batch_axes).map_err(ProgramError::custom)?;
    let body = kernel_program(&local, local_input_types.into_iter().map(Type::Array).collect())?;
    let operation =
        ShardMapOperation::from_program(&body, input_types.into_iter().map(Type::Array).collect(), boundary)
            .map_err(ProgramError::custom)?;
    let values = context.bind(
        Operation::ShardMap(Box::new(operation)),
        vec![body],
        &inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
    )?;
    let mut values = values.into_iter();
    outputs
        .into_iter()
        .map(|output| match output {
            Ok(axis) => ArrayIrBatch::new(values.next().unwrap(), Some(axis as isize)),
            Err(input) => Ok(input.clone()),
        })
        .collect::<Result<Vec<_>, _>>()
}

/// Validates `definition` with [`validate_kernel_call`] and converts its body into the XLA value universe without
/// hiding its region graph. Every staging path of a kernel call converts its body here, so a definition that fails
/// static qualification is rejected before its call is staged.
///
/// This is a structural conversion of the whole arena, like
/// [`Program::map_operations`](ryft_core::Program::map_operations), so atom and region identifiers stay stable,
/// including shared descendants. Array literal atoms become variables defined by existing constant instructions at the
/// region entrance. No runtime buffers, captures, or references become literal XLA values.
fn stage_body<Extension: PortableKernelExtension + Into<KernelExtension>>(
    definition: &KernelDefinition<Extension>,
) -> Result<FlatProgram<Session>, ProgramError> {
    validate_kernel_call(definition).map_err(ProgramError::custom)?;
    let body = definition.body();
    let regions = body
        .regions()
        .iter()
        .map(|region| {
            let mut instructions = Vec::new();
            let atoms = region
                .atoms()
                .iter()
                .enumerate()
                .map(|(index, atom)| {
                    Ok(match atom {
                        Atom::Variable(r#type) => Atom::Variable(r#type.clone()),
                        Atom::Constant(ArrayIrValue::Dimension(value)) => {
                            Atom::Constant(Constant::Dimension(value.clone()))
                        }
                        Atom::Constant(ArrayIrValue::Array(value)) => {
                            instructions.push(Instruction::new(
                                ConstantOperation::new(value.clone()).into(),
                                vec![],
                                vec![AtomId::new(index)],
                                vec![],
                            ));
                            Atom::Variable(Type::Array(value.r#type().into_owned()))
                        }
                        Atom::Constant(ArrayIrValue::Reference(_)) => {
                            return Err(ProgramError::MalformedProgram(
                                "kernel body cannot capture a literal reference".to_owned(),
                            ));
                        }
                    })
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            instructions.extend(region.instructions().iter().map(|instruction| {
                Instruction::new(
                    Operation::Kernel(KernelOperation::from(instruction.operation().clone())),
                    instruction.inputs().to_vec(),
                    instruction.outputs().to_vec(),
                    instruction.regions().to_vec(),
                )
                .with_provenance(instruction.provenance().clone())
            }));
            Ok(Region::new(atoms, region.input_ids().to_vec(), region.output_ids().to_vec(), instructions))
        })
        .collect::<Result<Vec<_>, ProgramError>>()?;
    Program::new(vec![Placeholder; body.input_count()], vec![Placeholder; body.output_count()], regions, body.entry())
}

/// Returns the types of `inputs`, which are the types that a kernel call on them is staged for.
fn input_types<V: Value<Type = Type>>(inputs: &[V]) -> Vec<Type> {
    inputs.iter().map(|input| input.r#type().into_owned()).collect()
}

/// Restores the current attached body for the core verifier, folding array constant instructions emitted by
/// [`stage_body`] back into literal atoms while keeping explicit kernel constant instructions intact. Retained
/// operation metadata is never a body proof.
fn definition_from_body(
    operation: &KernelCallOperation,
    body: RegionRef<'_, Constant, Operation>,
) -> Result<KernelDefinition<KernelExtension>, KernelError> {
    let body = body.to_program();
    let regions = body
        .regions()
        .iter()
        .map(|region| {
            let mut atoms = region
                .atoms()
                .iter()
                .map(|atom| {
                    Ok(match atom {
                        Atom::Variable(r#type) => Atom::Variable(r#type.clone()),
                        Atom::Constant(Constant::Dimension(value)) => {
                            Atom::Constant(ArrayIrValue::<Array>::Dimension(value.clone()))
                        }
                        Atom::Constant(Constant::Boolean(value)) => {
                            Atom::Constant(ArrayIrValue::Array(Array::scalar(*value)?))
                        }
                        Atom::Constant(Constant::Captured(_) | Constant::Session(_) | Constant::Host(_)) => {
                            return Err(ProgramError::MalformedProgram(
                                "kernel body cannot capture an external XLA value".to_owned(),
                            ));
                        }
                    })
                })
                .collect::<Result<Vec<_>, ProgramError>>()?;
            let mut instructions = Vec::new();
            for instruction in region.instructions() {
                match instruction.operation() {
                    Operation::Kernel(operation) => {
                        instructions.push(
                            Instruction::new(
                                operation.0.clone(),
                                instruction.inputs().to_vec(),
                                instruction.outputs().to_vec(),
                                instruction.regions().to_vec(),
                            )
                            .with_provenance(instruction.provenance().clone()),
                        );
                    }
                    Operation::Array(ArrayOperation::Constant(operation))
                        if instruction.inputs().is_empty()
                            && instruction.regions().is_empty()
                            && let [output_atom] = instruction.outputs() =>
                    {
                        atoms[output_atom.index()] = Atom::Constant(ArrayIrValue::Array(operation.value().clone()));
                    }
                    operation => {
                        return Err(ProgramError::MalformedProgram(format!(
                            "operation `{}` of the XLA family has no kernel reconstruction",
                            operation.name(),
                        )));
                    }
                }
            }
            Ok(Region::new(atoms, region.input_ids().to_vec(), region.output_ids().to_vec(), instructions))
        })
        .collect::<Result<Vec<_>, ProgramError>>()?;
    let body = Program::new(
        vec![Placeholder; body.input_count()],
        vec![Placeholder; body.output_count()],
        regions,
        body.entry(),
    )?;
    KernelDefinition::new(operation.clone(), body)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, Array as CoreArray, ArrayIrOperation, ArrayReference, ArrayReferenceDischarge, ArrayType,
        AssertOperation, AttachedRegions, CallOperation, CompilationDomain, CompilationTracer, CompositeKey,
        ConditionOperation, CotangentDestinationKind, CustomRuleDefinition, CustomRuleRegistration, DataType, Device,
        DimensionBounds, DimensionFromScalarOperation, DimensionType, DimensionValue, EmptyRegionDriver,
        Error as CoreError, LiftedCustomRules, Memory, MeshAxis, MulOperation, NamedComposite, NothingSavable,
        PartialEvaluation, PartitionedProgram, ProgramBuilder as CoreProgramBuilder, RecursiveBatchingDriver,
        RecursiveReferenceDischargeDriver, ReferenceAddUpdate, ReferenceAtomicAddUpdate, ReferenceDischargeTarget,
        ReferenceNewOperation, ReferenceRead, ReferenceReadOperation, ReferenceSource, ReferenceType, ReferenceWrite,
        ReferenceWriteOperation, RegionDriver, RematerializeOperation, ReshapeOperation, ResidualPolicyReference,
        ReverseModeDifferentiate, SCAN_OPERATION_NAME, ScanOperation, StagedFunction, StagedProgram, StagingContext,
        TransferToMemoryOperation, WhileOperation,
    };
    use ryft_kernels::{
        BlockMapping, BoundaryPolicy, Grid, GridAxis, KERNEL_CALL_OPERATION_NAME, KernelCallContext,
        KernelCompilationError, KernelParameter, MappingExpression, ParameterWindow, TileLoadOperation, call_kernel_in,
        mapped_call, scratch, whole_array_parameter,
    };
    use ryft_mlir::dialects::stable_hlo;
    use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue};
    use sha2::{Digest, Sha256};

    use crate::kernels::tests::{FixtureAdapter as Adapter, FixtureCompiler as Compiler, FixtureTarget, binding};
    use crate::kernels::{KERNEL_SCHEMA_ATTRIBUTE, configuration_digest, validate_custom_call_identity};
    use crate::lowering::rules::tests::DefaultLoweringRule;
    use crate::operations::composites::tests::SquareLoweringRule;
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
    };
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, ArrayTracer, CompilationOptions, CompositeReplacement, FromPjrt,
        LoweringOptions, LoweringRule, LoweringRuleContext, ProgramLoweringExtension, Reference,
        SessionCompilationOptions, Value, compile, trace_with_context,
    };

    use super::*;

    /// Pure kernel extension family whose one operation returns its input unchanged and carries an opaque `key`.
    /// `FAMILY` distinguishes otherwise identical families, so that tests can stage the operations of one family and
    /// select a compiler for another.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct FixtureExtension<const FAMILY: usize> {
        key: u32,
    }

    impl<const FAMILY: usize> CoreOperation for FixtureExtension<FAMILY> {
        type Type = Type;

        fn name(&self) -> &'static str {
            "fixture.identity"
        }

        fn infer_output_types(
            &self,
            input_types: &[Type],
            region_interfaces: &[RegionInterface<Type>],
        ) -> Result<Vec<Type>, TypeError> {
            let _ = region_interfaces;
            Ok(input_types.to_vec())
        }

        fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
            let _ = indentation;
            write!(formatter, "{}[family={FAMILY}, key={}]", self.name(), self.key)
        }
    }

    impl<const FAMILY: usize> ReferenceAccessOperation for FixtureExtension<FAMILY> {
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
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation { message: "fixture extension has no reference inputs".to_owned() })
        }
    }

    impl<const FAMILY: usize> PortableKernelExtension for FixtureExtension<FAMILY> {
        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }

        fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
            let _ = identity;
            let mut key = b"ryft-xla.test.fixture\0v1\0".to_vec();
            key.extend_from_slice(&(FAMILY as u64).to_le_bytes());
            key.extend_from_slice(&self.key.to_le_bytes());
            Ok(key)
        }
    }

    impl<const FAMILY: usize> From<FixtureExtension<FAMILY>> for KernelExtension {
        fn from(extension: FixtureExtension<FAMILY>) -> Self {
            Self::new(extension)
        }
    }

    impl<const FAMILY: usize> TryFrom<KernelExtension> for FixtureExtension<FAMILY> {
        type Error = ProgramError;

        fn try_from(extension: KernelExtension) -> Result<Self, Self::Error> {
            extension.downcast()
        }
    }

    /// Minimal CPU target admitting any execution facts for end-to-end integration tests.
    struct CpuTarget;

    impl KernelTarget for CpuTarget {
        fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
            let _ = facts;
            Ok(())
        }
    }

    /// Minimal CPU compiler fixture paired with [`AddOneAdapter`] for end-to-end integration tests.
    struct CpuCompiler;

    impl<Extension: PortableKernelExtension> KernelCompiler<Extension> for CpuCompiler {
        type Target = CpuTarget;
        type Options = ();
        type Output = ();
        type Error = io::Error;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &CpuTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }

        fn configuration_key(
            &self,
            target: &CpuTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<io::Error>> {
            let _ = (target, options, schedule);
            Ok(vec![1])
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            target: &CpuTarget,
            options: &(),
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<io::Error>> {
            let _ = (kernel, target, options, schedule);
            Ok(())
        }
    }

    /// Adapter targeting [`ADD_ONE_CUSTOM_CALL_TARGET`] for end-to-end CPU integration tests.
    struct AddOneAdapter;

    impl<Extension: PortableKernelExtension> KernelCustomCallAdapter<(), Extension> for AddOneAdapter {
        fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
            Ok(ADD_ONE_CUSTOM_CALL_TARGET.as_bytes().to_vec())
        }

        fn custom_call(
            &self,
            kernel: &VerifiedKernel<'_, Extension>,
            output: &(),
        ) -> Result<CustomCallOperation, KernelCallError> {
            let _ = output;
            Ok(CustomCallOperation::new(
                ADD_ONE_CUSTOM_CALL_TARGET,
                vec![kernel.definition().operation().parameters()[1].r#type().into_owned()],
            ))
        }
    }

    /// Deterministic execution facts for the adapter fixture written by hand.
    fn facts() -> Result<KernelExecutionFacts, KernelCallError> {
        Ok(KernelExecutionFacts::new(
            "fixture",
            "1",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::new(),
            Vec::new(),
        ))
    }

    /// A scalar floating-point identity whose native body stays opaque to derivative construction.
    fn differentiable_definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// A scalar floating-point square kernel matching [`SquareLoweringRule`].
    fn square_definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = references[0].read()?;
            let squared = context
                .bind(
                    PortableKernelOperation::from(ArrayOperation::Mul(MulOperation::<ArrayType>::new())),
                    vec![],
                    &[value.clone(), value],
                )?
                .remove(0);
            references[0].write(&squared)
        })
        .unwrap()
    }

    /// Returns a 2-element `f32` kernel that adds `[1.0, 1.0]` into a write-only output.
    fn add_one_definition() -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let one = context.lift(ArrayIrValue::Array(CoreArray::vector(vec![1.0f32, 1.0])?))?;
            let sum = context
                .bind(
                    PortableKernelOperation::from(ArrayOperation::Add(AddOperation::<ArrayType>::new())),
                    vec![],
                    &[references[0].read()?, one],
                )?
                .remove(0);
            references[1].write(&sum)
        })
        .unwrap()
    }

    /// Creates a single-device CPU [`Session`] configured with [`CpuCompiler`] and [`AddOneAdapter`].
    fn add_one_session() -> (Session, DeviceMesh) {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let cpu_binding =
            KernelCompilerBinding::new(CpuCompiler, CpuTarget, (), KernelSchedule::default(), AddOneAdapter, 1)
                .unwrap();
        let session = Session::builder()
            .client(client)
            .compilation_options(SessionCompilationOptions::new().with_kernel_compiler_binding(cpu_binding))
            .build()
            .unwrap()
            .with_device_mesh(mesh.clone());
        (session, mesh)
    }

    /// Builds the primal program of `definition` over its declared input types.
    fn kernel_primal(definition: &KernelDefinition) -> Result<FlatProgram<Session>, ProgramError> {
        kernel_program(definition, definition.operation().input_types())
    }

    /// Compiles scalar derivative programs through the existing XLA session and waits for concrete results.
    fn execute_derivative(program: &FlatProgram<Session>, inputs: &[f32]) -> Vec<f32> {
        /// Keeps the traced input and output value lifetimes tied to the same execution client.
        fn replay(
            program: &FlatProgram<Session>,
            inputs: Vec<CompilationTracer<Session>>,
        ) -> Result<Vec<CompilationTracer<Session>>, Error> {
            let context = inputs[0].context().clone();
            Ok(program.interpret_in_context(&context, inputs)?)
        }

        let client = execution_client();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs| replay(program, inputs),
            vec![],
            program.input_types().into_owned(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let compiled = staged.lower(&session).unwrap().compile(&session).unwrap();
        let inputs = inputs
            .iter()
            .zip(program.input_types().into_owned())
            .map(|(value, r#type)| {
                let r#type = <&ArrayType>::try_from(&r#type).unwrap().clone();
                Value::Array(
                    Array::from_host_buffer(&session, r#type, mesh.clone(), None, value.to_ne_bytes()).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        compiled
            .executable()
            .execute(&session, inputs)
            .unwrap()
            .into_iter()
            .map(|value| {
                let Value::Array(value) = value else { panic!("derivative returned a non-array value") };
                value.block_until_ready().unwrap();
                let bytes = value
                    .addressable_shards()
                    .next()
                    .unwrap()
                    .buffer()
                    .unwrap()
                    .copy_to_host(None)
                    .unwrap()
                    .r#await()
                    .unwrap();
                f32::from_ne_bytes(bytes.as_slice().try_into().unwrap())
            })
            .collect()
    }

    /// Creates an ordinary XLA graph with a real attached scalar kernel body.
    fn program() -> FlatProgram<Session> {
        let definition = crate::kernels::tests::definition();
        TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel(inputs[0].context(), &definition, &inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap()
        .1
    }

    /// Returns a kernel whose parameters are a read-only `i32[2]` input and a read-write `i32[2]` accumulator, and
    /// whose body adds the input into the accumulator, atomically when `atomic` is set.
    fn accumulate_definition(atomic: bool) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector, KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let input = references[0].read()?;
            if atomic { references[1].atomic_add_update(&input) } else { references[1].add_update(&input) }
        })
        .unwrap()
    }

    /// Batches a call of `definition`, whose parameters are a read-only `i32[2]` input and a read-write `i32[2]`
    /// accumulator, over a batch of 4 items along axis 0 of a mapped input of type `packed` and a replicated
    /// accumulator of type `accumulator`, in a batching context that places the batch axis as `axis_sharding`. Returns
    /// the staged program together with the batch axis of every output.
    fn batch_replicated_accumulator(
        definition: &KernelDefinition,
        packed: ArrayType,
        accumulator: ArrayType,
        axis_sharding: ShardingDimension,
    ) -> (FlatProgram<Session>, Vec<Option<usize>>) {
        let callees = [Arc::new(stage_body(definition).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let mut axes = Vec::new();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent)
                    .with_axis_sharding(axis_sharding.clone());
                let outputs = KernelOperation::call(definition.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::new(inputs[0].clone(), Some(0))?, ArrayIrBatch::replicated(inputs[1].clone())],
                )?;
                axes = outputs.iter().map(ArrayIrBatch::batch_axis_position).collect();
                Ok::<_, ProgramError>(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![Type::Array(packed), Type::Array(accumulator)],
        )
        .unwrap();
        (program, axes)
    }

    /// Batches `definition`, whose only input is an `f32[3]` item, along axis 1 of a packed `f32[3, 4]` input with
    /// `sharding` in a fresh trace whose enclosing manual regions bind `bound_axes`. Returns the staged program
    /// together with the batch axis of every output, or the batching error.
    fn batch_sharded(
        definition: &KernelDefinition,
        sharding: Sharding,
        bound_axes: Vec<(String, NamedAxis)>,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let packed = ArrayType::new_static(DataType::F32, [3, 4]).with_sharding(sharding).unwrap();
        batch_packed(definition, packed, bound_axes)
    }

    /// Batches `definition` like [`batch_sharded`] over a packed input in `memory`, in a trace without enclosing
    /// manual regions.
    fn batch_sharded_with_memory(
        definition: &KernelDefinition,
        sharding: Sharding,
        memory: Memory,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let packed = ArrayType::new_static(DataType::F32, [3, 4]).with_memory(memory).with_sharding(sharding).unwrap();
        batch_packed(definition, packed, Vec::new())
    }

    /// Batches `definition` along axis 1 of one input of type `packed` in a fresh trace whose enclosing manual regions
    /// bind `bound_axes`. Returns the staged program together with the batch axis of every output, or the batching
    /// error.
    fn batch_packed(
        definition: &KernelDefinition,
        packed: ArrayType,
        bound_axes: Vec<(String, NamedAxis)>,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let callees = [Arc::new(stage_body(definition).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let mut result = None;
        let (_, program) = TracingContext::<Constant, Operation>::trace_with_named_axes(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                let outputs = KernelOperation::call(definition.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::new(inputs[0].clone(), Some(1))?],
                );
                Ok::<_, ProgramError>(match outputs {
                    Ok(outputs) => {
                        result = Some(Ok(outputs.iter().map(ArrayIrBatch::batch_axis_position).collect::<Vec<_>>()));
                        outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>()
                    }
                    Err(error) => {
                        result = Some(Err(error));
                        Vec::new()
                    }
                })
            },
            vec![Type::Array(packed)],
            bound_axes,
        )
        .unwrap();
        result.unwrap().map(|axes| (program.into_flat_program(), axes))
    }

    /// Returns a kernel over `f32[3]` items that copies its input into its output, through one read-write parameter
    /// when `in_place` is set and from a read-only parameter into a write-only parameter otherwise.
    fn item_copy_definition(in_place: bool) -> KernelDefinition {
        let item = ArrayType::new_static(DataType::F32, [3]);
        let parameters = if in_place {
            vec![whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap()]
        } else {
            vec![
                whole_array_parameter(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(item, KernelParameterAccess::WriteOnly).unwrap(),
            ]
        };
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| references[references.len() - 1].write(&references[0].read()?))
            .unwrap()
    }

    #[test]
    fn test_kernel_extension() {
        let extension = KernelExtension::new(FixtureExtension::<0> { key: 1 });
        let same = KernelExtension::from(FixtureExtension::<0> { key: 1 });
        let different_operation = KernelExtension::new(FixtureExtension::<0> { key: 2 });
        let different_family = KernelExtension::new(FixtureExtension::<1> { key: 1 });

        // Equal operations of one family are equal carriers with equal hashes, and anything else differs.
        assert_eq!(extension, same);
        assert_eq!(hash_of(&extension), hash_of(&same));
        assert_ne!(extension, different_operation);
        assert_ne!(extension, different_family);
        let indices = HashMap::from([(extension.clone(), 0), (different_operation.clone(), 1)]);
        assert_eq!(indices.get(&same), Some(&0));
        assert_eq!(indices.get(&different_operation), Some(&1));
        assert_eq!(indices.get(&different_family), None);

        // Downcasting recovers only operations of the requested family, and `NoKernelExtension` rejects all carriers.
        assert_eq!(extension.downcast::<FixtureExtension<0>>(), Ok(FixtureExtension::<0> { key: 1 }));
        assert_eq!(FixtureExtension::<0>::try_from(same), Ok(FixtureExtension::<0> { key: 1 }));
        assert!(matches!(
            extension.downcast::<FixtureExtension<1>>(),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "kernel extension operation `fixture.identity` does not belong to the family of the \
                    selected compiler",
        ));
        assert!(matches!(
            NoKernelExtension::try_from(extension.clone()),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "portable kernel compiler binding cannot consume kernel extension operation \
                    `fixture.identity`",
        ));

        // Operation, reference access, and portable kernel extension contracts forward to the held operation.
        struct UnusedRegionLiveness;

        impl RegionLiveness for UnusedRegionLiveness {
            fn used_region_inputs(
                &mut self,
                region_index: usize,
                used_outputs: &[bool],
            ) -> Result<Vec<bool>, ProgramError> {
                let _ = (region_index, used_outputs);
                unreachable!("fixture extension has no attached regions")
            }
        }

        let inner = FixtureExtension::<0> { key: 1 };
        let scalar = vec![Type::Array(ArrayType::scalar(DataType::F32))];
        assert_eq!(extension.name(), inner.name());
        assert_eq!(extension.to_string(), "fixture.identity[family=0, key=1]");
        assert_eq!(different_family.to_string(), "fixture.identity[family=1, key=1]");
        assert_eq!(extension.defined_type_identities().as_ref(), inner.defined_type_identities().as_ref());
        assert_eq!(extension.region_slots(), inner.region_slots());
        assert_eq!(extension.validate_region_interfaces(&[]), Ok(()));
        assert_eq!(extension.infer_region_input_types(&scalar, &[]), inner.infer_region_input_types(&scalar, &[]));
        assert_eq!(extension.infer_output_types(&scalar, &[]), Ok(scalar.clone()));
        assert_eq!(extension.fold(&scalar, &[]), Ok(None));
        assert_eq!(extension.input_region_provenance(0, 0), inner.input_region_provenance(0, 0));
        assert_eq!(extension.output_region_provenance(0), inner.output_region_provenance(0));
        assert!(matches!(extension.region_data_flow(), RegionDataFlow::Opaque));
        let mut liveness = UnusedRegionLiveness;
        assert_eq!(extension.prune_boundary(&scalar, &[true], &mut liveness), Ok(None));
        assert_eq!(extension.is_zero(0), inner.is_zero(0));
        assert_eq!(extension.region_capture_input_count(0), inner.region_capture_input_count(0));
        assert_eq!(extension.reference_output_identity_input(0), inner.reference_output_identity_input(0));
        assert_eq!(
            extension.allows_reference_access_through_region_input(0, ReferenceAccessMode::Read),
            inner.allows_reference_access_through_region_input(0, ReferenceAccessMode::Read),
        );
        assert_eq!(extension.defers_reference_discharge(), inner.defers_reference_discharge());
        assert_eq!(extension.requires_fresh_storage(), inner.requires_fresh_storage());
        assert_eq!(extension.effects().as_ref(), inner.effects().as_ref());
        assert_eq!(extension.rename_type_identities(&TypeIdentityRenaming::new()), Ok(extension.clone()));
        assert_eq!(extension.base_input_count(), 1);
        assert!(extension.reference_access_descriptor(0).is_none());
        assert!(matches!(
            extension.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "fixture extension has no reference inputs",
        ));
        assert_eq!(extension.semantic_key(&mut |_| 0), inner.semantic_key(&mut |_| 0));
        assert_eq!(extension.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        assert_eq!(extension.replay_cost(), inner.replay_cost());
    }

    #[test]
    fn test_kernel_operation_new() {
        let definition = crate::kernels::tests::definition();
        let carrier =
            KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Call(definition.operation().clone()));
        assert_eq!(carrier, KernelOperation::call(definition.operation().clone()));
        assert_eq!(carrier.operation(), &PortableKernelOperation::Call(definition.operation().clone()));
        assert_eq!(carrier.name(), definition.operation().name());
        assert_eq!(carrier.region_slots(), definition.operation().region_slots());
        assert_eq!(carrier.input_region_provenance(0, 0), InputRegionProvenance::Local);

        // `KernelOperation::new` also widens adapter extension operations directly.
        let extended = KernelOperation::new(PortableKernelOperation::Extension(FixtureExtension::<0> { key: 7 }));
        assert_eq!(extended.name(), "fixture.identity");
        assert_eq!(extended.to_string(), "fixture.identity[family=0, key=7]");
    }

    #[test]
    fn test_kernel_operation_region_data_flow() {
        let definition = crate::kernels::tests::definition();
        let opaque = KernelOperation::call(definition.operation().clone());
        assert!(matches!(opaque.region_data_flow(), RegionDataFlow::Opaque));
        let ordinary = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(
            ArrayOperation::Condition(ConditionOperation::new()),
        ));
        assert!(matches!(ordinary.region_data_flow(), RegionDataFlow::Provenance));

        let recurrent = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Portable(
            ArrayIrOperation::<CoreArray>::from(ArrayOperation::Scan(ScanOperation::new(2, 3usize))),
        ));
        let RegionDataFlow::Custom(expected) = recurrent.0.region_data_flow() else {
            panic!("a scan must declare its custom region data flow");
        };
        let RegionDataFlow::Custom(forwarded) = recurrent.region_data_flow() else {
            panic!("the XLA kernel carrier must retain custom region data flow");
        };
        assert!(std::ptr::eq(forwarded, expected));

        assert!(matches!(
            KernelExtension::new(FixtureExtension::<0> { key: 1 }).region_data_flow(),
            RegionDataFlow::Opaque,
        ));
    }

    #[test]
    fn test_kernel_operation_discharge_references() {
        let definition = differentiable_definition();
        let scalar = ArrayType::scalar(DataType::F32);
        let outer = TracingContext::<Constant, Operation>::new();
        let discharge_context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer.clone());

        // Individual kernel body operations still require owner reference discharge.
        let non_call = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(
            AddOperation::<ArrayType>::new(),
        )));
        assert_eq!(
            non_call.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(
                "unselected kernel operation `add` requires owner reference discharge".to_owned(),
            )),
        );

        // A kernel call validates its region count and rejects reference-typed outer inputs.
        let call_carrier = KernelOperation::call(definition.operation().clone());
        assert_eq!(
            call_carrier.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(
                "operation `kernel_call` declares 1 region slots but 0 regions were attached".to_owned(),
            )),
        );
        let body = [Arc::new(stage_body(&definition).unwrap())];
        let attached = AttachedRegions::Callees(&body);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);
        let reference = discharge_context
            .bind_discharged(ReferenceType::new(scalar.clone()), outer.input(scalar.clone().into()))
            .unwrap();
        let expected_reference_error =
            format!("reference discharge expected a value input 0 of `kernel_call` but received {reference}");
        assert_eq!(
            call_carrier.discharge_references(&discharge_context, &driver, &[ReferenceDischargeValue::from(reference)]),
            Err(ProgramError::MalformedProgram(expected_reference_error)),
        );

        // Inside a dormant custom VJP rule region, an unselected `kernel_call` passes through outer reference
        // discharge with its local `body` references intact so later differentiation and native selection can consume
        // it.
        let forward = kernel_primal(&definition).unwrap();
        let mut backward = ProgramBuilder::<Constant, Operation>::new();
        let cotangent = backward.add_input(scalar.clone().into());
        let backward = backward
            .build::<Vec<Constant>, Vec<Constant>>(vec![cotangent], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let (_, composite_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_vjp(inputs[0].context(), &definition, &forward, &backward, &inputs)
            },
            vec![Type::Array(scalar.clone())],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let state = builder.add_input(Type::Reference(ReferenceType::new(scalar)));
        let current = builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![state],
                None,
            )
            .unwrap()[0];
        let outputs = builder.splice_program(&composite_program, &[current]).unwrap();
        builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![state, outputs[0]],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let selected =
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        let targets = selected.reference_discharge_targets(0).unwrap();
        assert_eq!(targets, vec![ReferenceDischargeTarget::External(ReferenceSource::Input { index: 0 })]);
        let discharged = selected.partially_discharge_references(0, &targets).unwrap();
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(discharged.external_reference_bindings().len(), 1);
        assert_eq!(discharged.external_reference_bindings()[0].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(discharged.external_reference_bindings()[0].output_index(), Some(1));
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = custom_call [
                            target=ryft.test.aot,
                            ryft.kernel.schema=1,
                            ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                            ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                            input_output_alias=0->0,
                        ] %0
                        in (%1)
                    },
                    forward={
                        lambda %0:f32[] .
                        let %1:f32[] = kernel_call [
                            grid=[],
                            parameter_0=read-write f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] %0 [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = reference_read %0
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%1)
                    },
                    backward={
                        lambda %0:f32[] .
                        in (%0)
                    },
                ]
                in (%1, %1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_interpret() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let call = KernelOperation::call(differentiable_definition().operation().clone());
        assert_eq!(
            call.interpret(&session, &EmptyRegionDriver, &[]).map(|_| ()),
            Err(ProgramError::MalformedProgram(
                "unselected kernel operation `kernel_call` requires XLA compiler selection before interpretation"
                    .to_owned(),
            )),
        );
        let non_call = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(
            AddOperation::<ArrayType>::new(),
        )));
        assert_eq!(
            non_call.interpret(&session, &EmptyRegionDriver, &[]).map(|_| ()),
            Err(ProgramError::MalformedProgram(
                "unselected kernel operation `add` requires XLA compiler selection before interpretation".to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_operation_partially_evaluate() {
        // An ordinary `kernel_call` without prefetch residualizes for both unknown and known inputs.
        let definition = differentiable_definition();
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let program = kernel_primal(&definition).unwrap();
        let outer = TracingContext::<Constant, Operation>::new();
        let residual = program.partially_evaluate_in_context(&outer, &[PartialValue::Unknown(scalar.clone())]).unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = kernel_call [
                    grid=[],
                    parameter_0=read-write f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<f32[]> .
                        let %1:f32[] = reference_read %0
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let known = outer.input(scalar.clone());
        let residual_from_known = program.partially_evaluate_in_context(&outer, &[PartialValue::Known(known)]).unwrap();
        assert_eq!(residual_from_known.program().to_string(), residual.program().to_string());

        // Non-call kernel operations fold or residualize through `fold_or_residualize`.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar.clone());
        let right = builder.add_input(scalar.clone());
        let sum = builder
            .add_instruction(
                Operation::Kernel(KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(
                    ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                ))),
                vec![],
                vec![left, right],
                None,
            )
            .unwrap()[0];
        let non_call = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let residual_non_call = non_call
            .partially_evaluate_in_context(
                &outer,
                &[PartialValue::Unknown(scalar.clone()), PartialValue::Unknown(scalar)],
            )
            .unwrap();
        assert_eq!(
            residual_non_call.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = add %0 %1
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_partially_evaluate_prefetch() {
        let scalar = ArrayType::scalar(DataType::I32);
        let mut mapping = CoreProgramBuilder::<ArrayIrValue<CoreArray>, ArrayIrOperation<CoreArray>>::new();
        mapping.add_input(DimensionType::new("prefetched", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let parameter = KernelParameter::new(
            scalar.clone(),
            KernelParameterAccess::WriteOnly,
            BlockMapping::new(
                mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap(),
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(
            KernelCallOperation::new_with_prefetch(Grid::new(vec![]).unwrap(), vec![parameter], vec![scalar.clone()])
                .unwrap(),
            |(references, _, values)| references[0].write(&values[0]),
        )
        .unwrap();
        let program = kernel_primal(&definition).unwrap();
        let outer = TracingContext::<Constant, Operation>::new();
        let known = outer.input(scalar.clone().into());
        let expected_error = ProgramError::UnsupportedOperation {
            message: "scalar prefetched inputs of XLA kernels must be specialized on the host before partial \
                      evaluation"
                .to_owned(),
        };
        assert_eq!(
            program.partially_evaluate_in_context(&outer, &[PartialValue::Known(known.clone())]).unwrap_err(),
            expected_error,
        );
        let residual = program
            .partially_evaluate_in_context(&outer, &[PartialValue::Unknown(scalar.clone().into())])
            .unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetched ∈ [0, 4)> .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );

        // The host can specialize the scalar prefetch inputs only when all of them are known, so partial evaluation
        // rejects only that case and residualizes a call whose prefetch inputs are partly known.
        let mut two_prefetch_mapping =
            CoreProgramBuilder::<ArrayIrValue<CoreArray>, ArrayIrOperation<CoreArray>>::new();
        two_prefetch_mapping
            .add_input(DimensionType::new("first", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        two_prefetch_mapping
            .add_input(DimensionType::new("second", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let two_prefetch_parameter = KernelParameter::new(
            scalar.clone(),
            KernelParameterAccess::WriteOnly,
            BlockMapping::new(
                two_prefetch_mapping.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
                vec![],
                BoundaryPolicy::InBounds,
            )
            .unwrap(),
        )
        .unwrap();
        let two_prefetch_definition: KernelDefinition = KernelDefinition::trace_with_prefetch(
            KernelCallOperation::new_with_prefetch(
                Grid::new(vec![]).unwrap(),
                vec![two_prefetch_parameter],
                vec![scalar.clone(), scalar.clone()],
            )
            .unwrap(),
            |(references, _, values)| references[0].write(&values[0]),
        )
        .unwrap();
        let two_prefetch_program = kernel_primal(&two_prefetch_definition).unwrap();
        assert_eq!(
            two_prefetch_program
                .partially_evaluate_in_context(
                    &outer,
                    &[PartialValue::Known(known.clone()), PartialValue::Known(known.clone())],
                )
                .unwrap_err(),
            expected_error,
        );
        let residual = two_prefetch_program
            .partially_evaluate_in_context(
                &outer,
                &[PartialValue::Known(known.clone()), PartialValue::Unknown(scalar.clone().into())],
            )
            .unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[] .
                let %2:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    prefetch_1=i32[],
                    identities=[0, 1],
                    identity_0_bounds=[0, 4),
                    identity_1_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<first ∈ [0, 4)>, %1:dimension<second ∈ [0, 4)> .
                        in ()
                    },
                ] %1 %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[], %2:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        let residual = two_prefetch_program
            .partially_evaluate_in_context(&outer, &[PartialValue::Unknown(scalar.into()), PartialValue::Known(known)])
            .unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[] .
                let %2:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    prefetch_1=i32[],
                    identities=[0, 1],
                    identity_0_bounds=[0, 4),
                    identity_1_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<first ∈ [0, 4)>, %1:dimension<second ∈ [0, 4)> .
                        in ()
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[], %2:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_partially_evaluate_inputs() {
        /// Region driver that exposes the staged body of one kernel call and supports no recursive partial evaluation.
        struct CallBodyDriver<'o> {
            body: &'o FlatProgram<Session>,
        }

        impl RegionDriver<Constant, Operation> for CallBodyDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, Constant, Operation>>
            where
                Constant: 'r,
                Operation: 'r,
            {
                std::iter::once(self.body.entry_region_ref())
            }
        }

        impl PartialEvaluationDriver<TracingContext<Constant, Operation>> for CallBodyDriver<'_> {
            fn partially_evaluate_region(
                &self,
                context: &PartialEvaluationContext<TracingContext<Constant, Operation>>,
                index: usize,
                inputs: Vec<PartialEvaluationValue<Tracer<TracingContext<Constant, Operation>>>>,
            ) -> Result<Vec<PartialEvaluationValue<Tracer<TracingContext<Constant, Operation>>>>, ProgramError>
            {
                let _ = (context, index, inputs);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partially_evaluate_program(
                &self,
                context: &PartialEvaluationContext<TracingContext<Constant, Operation>>,
                region: RegionRef<'_, Constant, Operation>,
                knowledge: &[PartialValue<Tracer<TracingContext<Constant, Operation>>>],
            ) -> Result<PartialEvaluation<TracingContext<Constant, Operation>>, ProgramError> {
                let _ = (context, region, knowledge);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partition_program(
                &self,
                context: &PartialEvaluationContext<TracingContext<Constant, Operation>>,
                region: RegionRef<'_, Constant, Operation>,
                input_known: &[bool],
            ) -> Result<PartitionedProgram<Constant, Operation>, ProgramError> {
                let _ = (context, region, input_known);
                panic!("a kernel call never partitions its body")
            }
        }

        // A call that copies the element of its `i32[4]` data input at the prefetched start into its `i32[1]` output,
        // whose logical inputs are therefore `[i32[4], i32[]]`.
        let data_type = ArrayType::new_static(DataType::I32, vec![4]);
        let prefetch_type = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (
                    data_type.clone(),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::Prefetch(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![1]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![prefetch_type.clone()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let body = stage_body(&definition).unwrap();
        let driver = CallBodyDriver { body: &body };
        let operation = KernelOperation::call(definition.operation().clone());
        let outer = TracingContext::<Constant, Operation>::new();
        let evaluate = |known: &[bool], types: &[ArrayType]| {
            let context = PartialEvaluationContext::new(outer.clone());
            let inputs = known
                .iter()
                .zip(types)
                .enumerate()
                .map(|(index, (known, r#type))| {
                    if *known {
                        PartialEvaluationValue::known_input(outer.input(r#type.clone().into()))
                    } else {
                        context.unknown_input(r#type.clone().into(), index)
                    }
                })
                .collect::<Vec<_>>();
            let outputs = operation.partially_evaluate(&context, &driver, &inputs)?;
            context.into_evaluation(outputs)
        };
        let mismatch =
            ProgramError::Type(TypeError::invalid("`kernel_call` input types do not match its logical signature"));

        // Inputs that do not match the original signature are rejected before the prefetch values are split off,
        // whether the trailing input is known or not.
        let i64_type = ArrayType::scalar(DataType::I64);
        assert_eq!(evaluate(&[], &[]).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[true], std::slice::from_ref(&prefetch_type)).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[false], std::slice::from_ref(&prefetch_type)).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[true], std::slice::from_ref(&data_type)).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(
            evaluate(&[false, false, true], &[data_type.clone(), data_type.clone(), prefetch_type.clone()]).map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(evaluate(&[false, true], &[data_type.clone(), i64_type.clone()]).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[false, false], &[data_type.clone(), i64_type]).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[true, false], &[prefetch_type.clone(), data_type.clone()]).map(|_| ()), Err(mismatch));

        // A known prefetch value must be specialized on the host instead, whether the data input is known or not.
        let unspecialized = ProgramError::UnsupportedOperation {
            message: "scalar prefetched inputs of XLA kernels must be specialized on the host before partial \
                      evaluation"
                .to_owned(),
        };
        assert_eq!(
            evaluate(&[false, true], &[data_type.clone(), prefetch_type.clone()]).map(|_| ()),
            Err(unspecialized.clone()),
        );
        assert_eq!(
            evaluate(&[true, true], &[data_type.clone(), prefetch_type.clone()]).map(|_| ()),
            Err(unspecialized),
        );

        // An unknown prefetch value leaves the original call and its complete input list residual.
        let residual = evaluate(&[false, false], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[] .
                let %2:i32[1] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0, 0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                    parameter_1=write-only i32[1] [1] InBounds,
                    mapping_1={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:i32[] .
                        let %3:i32[1] = reference_read %0
                            () = reference_write %1 %3
                        in ()
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );

        // A known data input becomes a residual program input after the unknown prefetch value.
        let residual = evaluate(&[true, false], &[data_type, prefetch_type]).unwrap();
        assert_eq!(
            residual.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[4] .
                let %2:i32[1] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0, 0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                    parameter_1=write-only i32[1] [1] InBounds,
                    mapping_1={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %1 %0 [
                    body={
                        lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:i32[] .
                        let %3:i32[1] = reference_read %0
                            () = reference_write %1 %3
                        in ()
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch() {
        let definition = differentiable_definition();
        let callees = [Arc::new(stage_body(&definition).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let vector = Type::Array(ArrayType::new_static(DataType::F32, [3]));
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                let outputs = KernelOperation::call(definition.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::new(inputs[0].clone(), Some(0))?],
                )?;
                Ok::<_, ProgramError>(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![vector],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[3] .
                let %1:dimension<3> = const 3
                    %2:f32[3] = kernel_call [
                        grid=[3:parallel],
                        identities=[0, 0],
                        identity_0_bounds=[0, 3),
                        parameter_0=read-write f32[3] [1] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 3)> .
                            in (%0)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<f32[1]>, %1:dimension<batch ∈ [0, 3)> .
                            let %2:f32[] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                () = reference_write [transforms=[index(axis=0, index=0)]] %0 %2
                            in ()
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        let Operation::Kernel(KernelOperation(PortableKernelOperation::Call(call))) =
            program.instructions()[0].operation()
        else {
            panic!("expected a batched kernel call");
        };
        let body = program.region_ref(program.instructions()[0].regions()[0]).unwrap();
        assert_eq!(definition_from_body(call, body).unwrap().operation().input_types(), program.input_types().as_ref());

        // Individual non-call kernel operations cannot be batched outside a complete kernel call.
        let parent = TracingContext::<Constant, Operation>::new();
        let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
        let batch_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let non_call = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(
            AddOperation::<ArrayType>::new(),
        )));
        assert!(matches!(
            non_call.batch(&batch_context, &EmptyRegionDriver, &[]),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "kernel operation `add` must be batched through its complete kernel call",
        ));

        // A positive symbolic batch extent needs no batch grid axis when every input is replicated, so the unbatched
        // call is staged once and its result is replicated.
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let copy: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let callees = [Arc::new(stage_body(&copy).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let items = DimensionType::new("n", DimensionBounds::new(1, Some(9)).unwrap());
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let context =
                    BatchingContext::<_, ArrayIrBatchingPolicy>::new(inputs[0].context().clone(), inputs[0].clone());
                let outputs = KernelOperation::call(copy.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::new(inputs[1].clone(), None)?],
                )?;
                assert_eq!(outputs.iter().map(ArrayIrBatch::batch_axis_position).collect::<Vec<_>>(), vec![None]);
                Ok::<_, ProgramError>(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![Type::Dimension(items), Type::Array(scalar)],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<n ∈ [1, 9)>, %1:f32[] .
                let %2:f32[] = kernel_call [
                    grid=[],
                    parameter_0=read-only f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                    parameter_1=write-only f32[] [] InBounds,
                    mapping_1={
                        lambda  .
                        in ()
                    },
                ] %1 [
                    body={
                        lambda %0:ref<f32[]>, %1:ref<f32[]> .
                        let %2:f32[] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch_rejects_extra_regions() {
        let definition = differentiable_definition();
        let body = Arc::new(stage_body(&definition).unwrap());
        let callees = [body.clone(), body];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let parent = TracingContext::<Constant, Operation>::new();
        let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
        let value = parent.input(Type::Array(ArrayType::new_static(DataType::F32, [3])));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let operation = KernelOperation::call(definition.operation().clone());
        let input = ArrayIrBatch::new(value, Some(0)).unwrap();
        assert_eq!(
            operation.batch(&context, &driver, &[input]).map(|_| ()),
            Err(BatchingError::Program(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 2 regions were attached",
            )))),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_atomic_read_write() {
        // Every batch item accumulates atomically into its own copy of the replicated accumulator, which batching
        // broadcasts to a leading batch axis.
        let definition = accumulate_definition(true);
        let accumulator = ArrayType::new_static(DataType::I32, [2]);
        let (program, axes) = batch_replicated_accumulator(
            &definition,
            ArrayType::new_static(DataType::I32, [4, 2]),
            accumulator.clone(),
            ShardingDimension::Replicated,
        );
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[4, 2], %1:i32[2] .
                let %2:dimension<4> = const 4
                    %3:i32[4, 2] = broadcast [output_type=i32[4, 2], output_axes=[1]] %1
                    %4:i32[4, 2] = kernel_call [
                        grid=[4:parallel],
                        identities=[0, 0, 0],
                        identity_0_bounds=[0, 4),
                        parameter_0=read-only i32[4, 2] [1, 2] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%0, %1)
                        },
                        parameter_1=read-write i32[4, 2] [1, 2] InBounds,
                        mapping_1={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%0, %1)
                        },
                    ] %0 %3 [
                        body={
                            lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, %2:dimension<batch ∈ [0, 4)> .
                            let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                () = reference_atomic_add_update [transforms=[index(axis=0, index=0)]] %1 %3
                            in ()
                        },
                    ]
                in (%4)
            "}
            .trim_end(),
        );

        // A batch that is placed on a mesh axis that no enclosing manual region binds is batched per device inside a
        // `shard_map`, which splits the broadcast accumulator along its batch axis like the mapped input.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap();
        let packed = ArrayType::new_static(DataType::I32, [4, 2]).with_sharding(sharding).unwrap();
        let (program, axes) =
            batch_replicated_accumulator(&definition, packed, accumulator, ShardingDimension::Replicated);
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}], %1:i32[2] .
                let %2:dimension<4> = const 4
                    %3:i32[4, 2] = broadcast [output_type=i32[4, 2], output_axes=[1]] %1
                    %4:i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}] = shard_map [
                        mesh=['x'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}, {mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        manual_axes=['x'],
                        global_input_types=[i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}], i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}]],
                        global_output_types=[i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}]],
                    ] %0 %3 [
                        body={
                            lambda %0:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}], %1:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %2:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-only i32[2, 2] [1, 2] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                                parameter_1=read-write i32[2, 2] [1, 2] InBounds,
                                mapping_1={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                            ] %0 %1 [
                                body={
                                    lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, %2:dimension<batch ∈ [0, 2)> .
                                    let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                        () = reference_atomic_add_update [transforms=[index(axis=0, index=0)]] %1 %3
                                    in ()
                                },
                            ]
                            in (%2)
                        },
                    ]
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_read_write() {
        // Every batch item updates its own copy of the replicated accumulator non-atomically.
        let (program, axes) = batch_replicated_accumulator(
            &accumulate_definition(false),
            ArrayType::new_static(DataType::I32, [4, 2]),
            ArrayType::new_static(DataType::I32, [2]),
            ShardingDimension::Replicated,
        );
        assert_eq!(axes, vec![Some(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[4, 2], %1:i32[2] .
                let %2:dimension<4> = const 4
                    %3:i32[4, 2] = broadcast [output_type=i32[4, 2], output_axes=[1]] %1
                    %4:i32[4, 2] = kernel_call [
                        grid=[4:parallel],
                        identities=[0, 0, 0],
                        identity_0_bounds=[0, 4),
                        parameter_0=read-only i32[4, 2] [1, 2] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%0, %1)
                        },
                        parameter_1=read-write i32[4, 2] [1, 2] InBounds,
                        mapping_1={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%0, %1)
                        },
                    ] %0 %3 [
                        body={
                            lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, %2:dimension<batch ∈ [0, 4)> .
                            let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                () = reference_add_update [transforms=[index(axis=0, index=0)]] %1 %3
                            in ()
                        },
                    ]
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_read_write_explicit_placement() {
        // The batching context places the batch on a mesh axis, while the mapped input is unplaced and the replicated
        // accumulator is placed. The copy of the accumulator that batching broadcasts is then sharded along its batch
        // axis, so the kernel is batched per device inside a `shard_map` like a batch that the mapped input places.
        let expected = indoc! {"
                lambda %0:i32[4, 2], %1:i32[2][sharding={mesh<['x'=2:explicit]>, [{}]}] .
                let %2:dimension<4> = const 4
                    %3:i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] = broadcast [
                        output_type=i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}],
                        output_axes=[1],
                    ] %1
                    %4:i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] = shard_map [
                        mesh=['x'=2:manual],
                        caller_mesh=['x'=2:explicit],
                        input_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}, {mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        manual_axes=['x'],
                        global_input_types=[i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}], i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}]],
                        global_output_types=[i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}]],
                    ] %0 %3 [
                        body={
                            lambda %0:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}], %1:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %2:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-only i32[2, 2] [1, 2] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                                parameter_1=read-write i32[2, 2] [1, 2] InBounds,
                                mapping_1={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                            ] %0 %1 [
                                body={
                                    lambda %0:ref<i32[1, 2]>, %1:ref<i32[1, 2]>, %2:dimension<batch ∈ [0, 2)> .
                                    let %3:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                        () = reference_add_update [transforms=[index(axis=0, index=0)]] %1 %3
                                    in ()
                                },
                            ]
                            in (%2)
                        },
                    ]
                in (%4)
            "};
        for (atomic, update) in [(false, "reference_add_update"), (true, "reference_atomic_add_update")] {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            let accumulator =
                ArrayType::new_static(DataType::I32, [2]).with_sharding(Sharding::replicated(mesh, 1)).unwrap();
            let (program, axes) = batch_replicated_accumulator(
                &accumulate_definition(atomic),
                ArrayType::new_static(DataType::I32, [4, 2]),
                accumulator,
                ShardingDimension::sharded(["x"]),
            );
            assert_eq!(axes, vec![Some(0)]);
            assert_eq!(program.to_string(), expected.trim_end().replace("reference_add_update", update));
        }
    }

    #[test]
    fn test_kernel_operation_batch_replicated_unmutated_read_write_explicit_placement() {
        // The body only reads its read-write parameter, so batching leaves the replicated input of that parameter
        // unmapped. Its output is that input, and it stays replicated when the batch is placed on a mesh axis.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let sum = references[0].context().bind(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                &[references[0].read()?, references[1].read()?],
            )?;
            references[2].write(&sum[0])
        })
        .unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let (program, axes) = batch_replicated_accumulator(
            &definition,
            ArrayType::new_static(DataType::I32, [4, 2]),
            vector.with_sharding(Sharding::replicated(mesh, 1)).unwrap(),
            ShardingDimension::sharded(["x"]),
        );
        assert_eq!(axes, vec![None, Some(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[4, 2], %1:i32[2][sharding={mesh<['x'=2:explicit]>, [{}]}] .
                let %2:dimension<4> = const 4
                    %3:i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] = shard_map [
                        mesh=['x'=2:manual],
                        caller_mesh=['x'=2:explicit],
                        input_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}, {mesh<['x'=2:manual]>, [{}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        manual_axes=['x'],
                        global_input_types=[i32[4, 2][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}], i32[2][sharding={mesh<['x'=2:manual]>, [{}]}]],
                        global_output_types=[i32[4, 2][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}]],
                    ] %0 %1 [
                        body={
                            lambda %0:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}], %1:i32[2][sharding={mesh<['x'=2:manual]>, [{}]}] .
                            let %2:i32[2, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0, 0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-only i32[2, 2] [1, 2] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                                parameter_1=read-only i32[2] [2] InBounds,
                                mapping_1={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1)
                                },
                                parameter_2=write-only i32[2, 2] [1, 2] InBounds,
                                mapping_2={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                            ] %0 %1 [
                                body={
                                    lambda %0:ref<i32[1, 2]>, %1:ref<i32[2]>, %2:ref<i32[1, 2]>, %3:dimension<batch ∈ [0, 2)> .
                                    let %4:i32[2] = reference_read [transforms=[index(axis=0, index=0)]] %0
                                        %5:i32[2] = reference_read %1
                                        %6:i32[2] = add %4 %5
                                        () = reference_write [transforms=[index(axis=0, index=0)]] %2 %6
                                    in ()
                                },
                            ]
                            in (%2)
                        },
                    ]
                in (%1, %3)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch_sharded_batch_axes() {
        // The batch axis is placed on the mesh axis `x`, which no enclosing manual region binds. The rule stages a
        // `shard_map` over `x` whose body batches the kernel over the local batch of each device, because a kernel
        // runs on one device and cannot be partitioned.
        let stage = |axis_type: MeshAxisType, in_place: bool| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap();
            let sharding =
                Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
            let (program, axes) = batch_sharded(&item_copy_definition(in_place), sharding, Vec::new()).unwrap();
            assert_eq!(axes, vec![Some(if in_place { 1 } else { 0 })]);
            program
        };
        // A caller that types `x` as explicit receives outputs typed over its own mesh. The body applies the physical
        // kernel to the local shard, and the write-only output gains the batch as its leading dimension, which the
        // output sharding of the map places like the batch axis of the input.
        assert_eq!(
            stage(MeshAxisType::Explicit, false).to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[4, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] = shard_map [
                        mesh=['x'=2:manual],
                        caller_mesh=['x'=2:explicit],
                        input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                        global_output_types=[f32[4, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %1:f32[2, 3][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-only f32[3, 2] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                                parameter_1=write-only f32[2, 3] [1, 3] InBounds,
                                mapping_1={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%0, %1)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]>, %1:ref<f32[1, 3]>, %2:dimension<batch ∈ [0, 2)> .
                                    let %3:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );

        // A read-write parameter keeps the batch axis of its input.
        let manual = stage(MeshAxisType::Manual, true);
        assert_eq!(
            manual.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}] = shard_map [
                        mesh=['x'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-write f32[3, 2] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]>, %1:dimension<batch ∈ [0, 2)> .
                                    let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );

        // The local shards vary only along the axis that the map binds, so the compiler binding selects the kernel
        // inside the map, and the custom call types its output like the kernel call did.
        let binding = binding(1);
        assert_eq!(
            select_kernels(&manual, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts).unwrap().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}] = shard_map [
                        mesh=['x'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = custom_call [
                                target=ryft.test.aot,
                                ryft.kernel.schema=1,
                                ryft.kernel.semantic=\"d85d6a83f3b3ea1d34ca437fedc79e00a287dd92215385d11c00d1663d8ef451\",
                                ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                input_output_alias=0->0,
                            ] %0
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            select_kernels(&stage(MeshAxisType::Explicit, true), Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap()
                .to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] = shard_map [
                        mesh=['x'=2:manual],
                        caller_mesh=['x'=2:explicit],
                        input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = custom_call [
                                target=ryft.test.aot,
                                ryft.kernel.schema=1,
                                ryft.kernel.semantic=\"d85d6a83f3b3ea1d34ca437fedc79e00a287dd92215385d11c00d1663d8ef451\",
                                ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                input_output_alias=0->0,
                            ] %0
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_batch_bound_and_mixed_batch_axes() {
        // Batches an in-place kernel in a trace whose enclosing manual regions bind the mesh axes named `bound`, and
        // returns the staged program and output batch axes or the batching error.
        let mesh = |x: MeshAxisType| {
            LogicalMesh::new(vec![
                MeshAxis::new("x", 2, x).unwrap(),
                MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
            ])
            .unwrap()
        };
        let batch = |sharding: Sharding, bound: &[&str], checks_manual_variation: bool| {
            let bound_axes = bound
                .iter()
                .map(|name| {
                    let mesh = sharding.mesh().clone();
                    let axis = mesh.axis_index(name).unwrap();
                    (name.to_string(), NamedAxis::Mesh { mesh, axis, size: 2, checks_manual_variation })
                })
                .collect();
            batch_sharded(&item_copy_definition(true), sharding, bound_axes)
        };
        let sharded = |mesh: LogicalMesh, axes: &[&str]| {
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(axes.iter().copied())])
                .unwrap()
        };

        // A batch that is placed on mesh axes that an enclosing manual region binds is the local batch of that region,
        // so the kernel is batched in place, whether or not the region tracks manual variation, and a write-only
        // output retains both the batch-axis sharding and the manual variation of the input.
        let local = sharded(mesh(MeshAxisType::Manual), &["x"]);
        let local_varying = local.clone().with_varying_manual_axes(["x"]).unwrap();
        let (local_varying_program, local_varying_axes) = batch(local_varying.clone(), &["x"], true).unwrap();
        assert_eq!(local_varying_axes, vec![Some(1)]);
        assert_eq!(
            local_varying_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}], varying_manual={'x'}}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}], varying_manual={'x'}}] = kernel_call [
                        grid=[4:parallel],
                        identities=[0, 0],
                        identity_0_bounds=[0, 4),
                        parameter_0=read-write f32[3, 4] [3, 1] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%1, %0)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<f32[3, 1]>, %1:dimension<batch ∈ [0, 4)> .
                            let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                            in ()
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        let (local_program, local_axes) = batch(local, &["x"], false).unwrap();
        assert_eq!(local_axes, vec![Some(1)]);
        assert_eq!(
            local_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}] = kernel_call [
                        grid=[4:parallel],
                        identities=[0, 0],
                        identity_0_bounds=[0, 4),
                        parameter_0=read-write f32[3, 4] [3, 1] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%1, %0)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<f32[3, 1]>, %1:dimension<batch ∈ [0, 4)> .
                            let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                            in ()
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        let bound_x = vec![(
            "x".to_string(),
            NamedAxis::Mesh { mesh: local_varying.mesh().clone(), axis: 0, size: 2, checks_manual_variation: true },
        )];
        let (write_only_program, write_only_axes) =
            batch_sharded(&item_copy_definition(false), local_varying.clone(), bound_x).unwrap();
        assert_eq!(write_only_axes, vec![Some(0)]);
        assert_eq!(
            write_only_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}], varying_manual={'x'}}] .
                let %1:dimension<4> = const 4
                    %2:f32[4, 3][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                        grid=[4:parallel],
                        identities=[0, 0, 0],
                        identity_0_bounds=[0, 4),
                        parameter_0=read-only f32[3, 4] [3, 1] InBounds,
                        mapping_0={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%1, %0)
                        },
                        parameter_1=write-only f32[4, 3] [1, 3] InBounds,
                        mapping_1={
                            lambda %0:dimension<batch ∈ [0, 4)> .
                            let %1:dimension<0> = const 0
                            in (%0, %1)
                        },
                    ] %0 [
                        body={
                            lambda %0:ref<f32[3, 1]>, %1:ref<f32[1, 3]>, %2:dimension<batch ∈ [0, 4)> .
                            let %3:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                            in ()
                        },
                    ]
                    %3:f32[4, 3][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'x'}, {}], varying_manual={'x'}}] = broadcast [
                        output_type=f32[4, 3][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'x'}, {}], varying_manual={'x'}}],
                        output_axes=[0, 1],
                    ] %2
                in (%3)
            "}
            .trim_end(),
        );

        // A global batch is wrapped in a `shard_map` over the axes that it is placed on, including when an enclosing
        // manual region binds another axis.
        let (two_axis_program, two_axis_axes) =
            batch(sharded(mesh(MeshAxisType::Manual), &["x", "y"]), &[], true).unwrap();
        assert_eq!(two_axis_axes, vec![Some(1)]);
        assert_eq!(
            two_axis_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}] = shard_map [
                        mesh=['x'=2:manual, 'y'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}],
                        output_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}],
                        manual_axes=['x', 'y'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x', 'y'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 1][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {}], varying_manual={'x', 'y'}}] .
                            let %1:f32[3, 1][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {}], varying_manual={'x', 'y'}}] = kernel_call [
                                grid=[1:parallel],
                                identities=[0, 0],
                                identity_0_bounds=[0, 1),
                                parameter_0=read-write f32[3, 1] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<0> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]>, %1:dimension<0> .
                                    let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        let (other_bound_program, other_bound_axes) =
            batch(sharded(mesh(MeshAxisType::Manual), &["x"]), &["y"], true).unwrap();
        assert_eq!(other_bound_axes, vec![Some(1)]);
        assert_eq!(
            other_bound_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}] = shard_map [
                        mesh=['x'=2:manual, 'y'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {'x'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-write f32[3, 2] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]>, %1:dimension<batch ∈ [0, 2)> .
                                    let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );

        // The item dimension is placed on `y`, which the map over the batch axis `x` does not make manual. One device
        // would hold only a part of each item, unless an enclosing manual region binds `y` with the same mesh
        // topology. When `y` is bound, a read-write output preserves its `{'y'}` sharding alongside `{'x'}`.
        let split = Sharding::new(
            mesh(MeshAxisType::Manual),
            vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        assert!(matches!(
            batch(split.clone(), &[], true),
            Err(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(0, "y"),
        ));
        let bound_y = vec![(
            "y".to_string(),
            NamedAxis::Mesh { mesh: split.mesh().clone(), axis: 1, size: 2, checks_manual_variation: true },
        )];
        let (split_program, split_axes) = batch_sharded(&item_copy_definition(true), split.clone(), bound_y).unwrap();
        assert_eq!(split_axes, vec![Some(1)]);
        assert_eq!(
            split_program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}] = shard_map [
                        mesh=['x'=2:manual, 'y'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {'x'}]}]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {}], varying_manual={'x'}}] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual, 'y'=2:manual]>, [{'y'}, {}], varying_manual={'x'}}] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-write f32[3, 2] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]>, %1:dimension<batch ∈ [0, 2)> .
                                    let %2:f32[3] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );

        // An enclosing manual axis named `y` on a different mesh topology does not bind `y` on `split`'s mesh.
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let wrong_topology = vec![(
            "y".to_string(),
            NamedAxis::Mesh { mesh: other_mesh, axis: 0, size: 2, checks_manual_variation: true },
        )];
        assert!(matches!(
            batch_sharded(&item_copy_definition(true), split, wrong_topology),
            Err(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(0, "y"),
        ));

        // A placement of which an enclosing manual region binds only a part, or that mixes explicit and manual axes,
        // is neither.
        assert!(matches!(
            batch(sharded(mesh(MeshAxisType::Manual), &["x", "y"]), &["x"], true),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "kernel batch axis is placed on `{'x', 'y'}`, of which an enclosing manual region binds \
                               only a part",
        ));
        assert!(matches!(
            batch(sharded(mesh(MeshAxisType::Explicit), &["x", "y"]), &[], true),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "kernel batch axis is placed on `{'x', 'y'}`, which mixes explicit and manual mesh axes",
        ));
    }

    #[test]
    fn test_kernel_operation_batch_sharded_extent_mismatch() {
        // The enclosing batch has four items. Check its global extent before deriving a per-device grid.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
        let packed = ArrayType::new_static(DataType::F32, [3, 6]).with_sharding(sharding).unwrap();
        assert_eq!(
            batch_packed(&item_copy_definition(false), packed, vec![]).map(|_| ()),
            Err(BatchingError::MismatchedBatchSizes { expected: 4, actual: 6 }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_sharded_input_validation() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();

        // An input with an unconstrained non-batch dimension is rejected before staging `shard_map`.
        let unconstrained =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Unconstrained, ShardingDimension::sharded(["x"])])
                .unwrap();
        assert!(matches!(
            batch_sharded(&item_copy_definition(true), unconstrained, Vec::new()),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "kernel input 0 has an unconstrained dimension placement, so it is not known to be \
                               a local shard",
        ));

        // An input carrying unbound manual variation along `y` is rejected.
        let varying =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])])
                .unwrap()
                .with_varying_manual_axes(["y"])
                .unwrap();
        assert!(matches!(
            batch_sharded(&item_copy_definition(true), varying, Vec::new()),
            Err(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(0, "y"),
        ));

        // Inputs carrying pending reductions (`unreduced_axes` or `reduced_axes`) are rejected by `kernel_call`
        // signature validation before `shard_map` batching.
        let base = Sharding::new(mesh.clone(), vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])])
            .unwrap();
        for (reduction, unbatched_sharding) in [
            (
                base.clone().with_unreduced_axes(["y"]).unwrap(),
                Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["y"]).unwrap(),
            ),
            (
                base.with_reduced_axes(["y"]).unwrap(),
                Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["y"]).unwrap(),
            ),
        ] {
            let unbatched = ArrayType::new_static(DataType::F32, [3]).with_sharding(unbatched_sharding).unwrap();
            let expected = format!("`kernel_call` input type `{unbatched}` carries a pending reduction");
            assert_eq!(
                batch_sharded(&item_copy_definition(true), reduction, Vec::new()).map(|_| ()),
                Err(BatchingError::from(TypeError::invalid(expected))),
            );
        }

        // A replicated (unmapped) input sharded along the batch axis `x` would be split across devices if passed into
        // the `shard_map`, so it is rejected with `unbound_kernel_axis_message`.
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let sum = references[0].context().bind(
                ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                vec![],
                &[references[0].read()?, references[1].read()?],
            )?;
            references[2].write(&sum[0])
        })
        .unwrap();
        let callees = [Arc::new(stage_body(&definition).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let mapped_type = ArrayType::new_static(DataType::I32, [4, 2])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                    .unwrap(),
            )
            .unwrap();
        let replicated_sharded =
            vector.with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap()).unwrap();
        let mut error = None;
        TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                error = KernelOperation::call(definition.operation().clone())
                    .batch(
                        &context,
                        &driver,
                        &[ArrayIrBatch::new(inputs[0].clone(), Some(0))?, ArrayIrBatch::replicated(inputs[1].clone())],
                    )
                    .err();
                Ok::<_, ProgramError>(Vec::<Tracer<TracingContext<Constant, Operation>>>::new())
            },
            vec![Type::Array(mapped_type), Type::Array(replicated_sharded)],
        )
        .unwrap();
        assert!(matches!(
            error,
            Some(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(1, "x"),
        ));
    }

    #[test]
    fn test_kernel_operation_batch_sharded_constant_store() {
        // The body stores a constant, which is the same on every device, into the window of each batch item. Kernel
        // types are physical, so the constant carries no mesh and fits the local kernel of every device.
        let item = ArrayType::new_static(DataType::F32, [3]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(item.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut body = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        body.add_input(call.parameters()[0].body_type());
        let output = body.add_input(call.parameters()[1].body_type());
        let value = CoreArray::from_elements(item, &[1.0f32, 2.0, 3.0]).unwrap();
        let value = body.add_constant(ArrayIrValue::Array(value));
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, value], None).unwrap();
        let definition =
            KernelDefinition::new(call, body.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        for (axis_type, expected) in [
            (
                MeshAxisType::Explicit,
                indoc! {"
                    lambda %0:f32[3, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] .
                    let %1:dimension<4> = const 4
                        %2:f32[4, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] = shard_map [
                            mesh=['x'=2:manual],
                            caller_mesh=['x'=2:explicit],
                            input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                            output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                            manual_axes=['x'],
                            global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                            global_output_types=[f32[4, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}]],
                        ] %0 [
                            body={
                                lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                                let %1:f32[2, 3][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                    grid=[2:parallel],
                                    identities=[0, 0, 0],
                                    identity_0_bounds=[0, 2),
                                    parameter_0=read-only f32[3, 2] [3, 1] InBounds,
                                    mapping_0={
                                        lambda %0:dimension<batch ∈ [0, 2)> .
                                        let %1:dimension<0> = const 0
                                        in (%1, %0)
                                    },
                                    parameter_1=write-only f32[2, 3] [1, 3] InBounds,
                                    mapping_1={
                                        lambda %0:dimension<batch ∈ [0, 2)> .
                                        let %1:dimension<0> = const 0
                                        in (%0, %1)
                                    },
                                ] %0 [
                                    body={
                                        lambda %0:ref<f32[3, 1]>, %1:ref<f32[1, 3]>, %2:dimension<batch ∈ [0, 2)> .
                                        let %3:f32[3] = constant [value=[1.0, 2.0, 3.0]]
                                            () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                                        in ()
                                    },
                                ]
                                in (%1)
                            },
                        ]
                    in (%2)
                "},
            ),
            (
                MeshAxisType::Manual,
                indoc! {"
                    lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}] .
                    let %1:dimension<4> = const 4
                        %2:f32[4, 3][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}] = shard_map [
                            mesh=['x'=2:manual],
                            input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                            output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                            manual_axes=['x'],
                            global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]],
                            global_output_types=[f32[4, 3][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}]],
                        ] %0 [
                            body={
                                lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] .
                                let %1:f32[2, 3][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = kernel_call [
                                    grid=[2:parallel],
                                    identities=[0, 0, 0],
                                    identity_0_bounds=[0, 2),
                                    parameter_0=read-only f32[3, 2] [3, 1] InBounds,
                                    mapping_0={
                                        lambda %0:dimension<batch ∈ [0, 2)> .
                                        let %1:dimension<0> = const 0
                                        in (%1, %0)
                                    },
                                    parameter_1=write-only f32[2, 3] [1, 3] InBounds,
                                    mapping_1={
                                        lambda %0:dimension<batch ∈ [0, 2)> .
                                        let %1:dimension<0> = const 0
                                        in (%0, %1)
                                    },
                                ] %0 [
                                    body={
                                        lambda %0:ref<f32[3, 1]>, %1:ref<f32[1, 3]>, %2:dimension<batch ∈ [0, 2)> .
                                        let %3:f32[3] = constant [value=[1.0, 2.0, 3.0]]
                                            () = reference_write [transforms=[index(axis=0, index=0)]] %1 %3
                                        in ()
                                    },
                                ]
                                in (%1)
                            },
                        ]
                    in (%2)
                "},
            ),
        ] {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap();
            let sharding =
                Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
            let (program, axes) = batch_sharded(&definition, sharding, Vec::new()).unwrap();
            assert_eq!(axes, vec![Some(0)]);
            assert_eq!(program.to_string(), expected.trim_end());
        }
    }

    #[test]
    fn test_kernel_operation_batch_sharded_memory() {
        // The kernel declares pinned host memory. The packed input must have that memory, and the local kernel of
        // each device keeps it.
        let memory = Memory::Host { pinned: true };
        let definition = |memory: Memory| {
            let item = ArrayType::new_static(DataType::F32, [3]).with_memory(memory);
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(item, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(call, |(references, _)| references[0].write(&references[0].read()?)).unwrap();
            definition
        };
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
        let (program, axes) = batch_sharded_with_memory(&definition(memory), sharding.clone(), memory).unwrap();
        assert_eq!(axes, vec![Some(1)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]@Host[Pinned] .
                let %1:dimension<4> = const 4
                    %2:f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]@Host[Pinned] = shard_map [
                        mesh=['x'=2:manual],
                        input_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        output_shardings=[{mesh<['x'=2:manual]>, [{}, {'x'}]}],
                        manual_axes=['x'],
                        global_input_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]@Host[Pinned]],
                        global_output_types=[f32[3, 4][sharding={mesh<['x'=2:manual]>, [{}, {'x'}]}]@Host[Pinned]],
                    ] %0 [
                        body={
                            lambda %0:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}]@Host[Pinned] .
                            let %1:f32[3, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}]@Host[Pinned] = kernel_call [
                                grid=[2:parallel],
                                identities=[0, 0],
                                identity_0_bounds=[0, 2),
                                parameter_0=read-write f32[3, 2]@Host[Pinned] [3, 1] InBounds,
                                mapping_0={
                                    lambda %0:dimension<batch ∈ [0, 2)> .
                                    let %1:dimension<0> = const 0
                                    in (%1, %0)
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[3, 1]@Host[Pinned]>, %1:dimension<batch ∈ [0, 2)> .
                                    let %2:f32[3]@Host[Pinned] = reference_read [transforms=[index(axis=1, index=0)]] %0
                                        () = reference_write [transforms=[index(axis=1, index=0)]] %0 %2
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );

        // A packed input in another memory than the kernel declares is not an input of that kernel.
        let error = batch_sharded_with_memory(&definition(Memory::Device), sharding, memory).unwrap_err();
        assert_eq!(error.to_string(), "`kernel_call` input types do not match its logical signature");
    }

    #[test]
    fn test_kernel_operation_batch_sharded_prefetch() {
        // The kernel has no parameters and one scalar prefetched input, whose packed values are placed on `x`. A
        // prefetched input is not a parameter, so no kernel can be batched per device, and batching reports that the
        // input must be specialized first.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(
            KernelCallOperation::new_with_prefetch(Grid::new(vec![]).unwrap(), vec![], vec![scalar]).unwrap(),
            |_| Ok(()),
        )
        .unwrap();
        let callees = [Arc::new(stage_body(&definition).unwrap())];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let packed = ArrayType::new_static(DataType::I32, [4])
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let mut error = None;
        TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                error = KernelOperation::call(definition.operation().clone())
                    .batch(&context, &driver, &[ArrayIrBatch::new(inputs[0].clone(), Some(0))?])
                    .err();
                Ok::<_, ProgramError>(Vec::<Tracer<TracingContext<Constant, Operation>>>::new())
            },
            vec![Type::Array(packed)],
        )
        .unwrap();
        assert_eq!(
            error.map(|error| error.to_string()),
            Some(
                "kernel transform is unsupported: scalar prefetched inputs must be specialized before batching"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_kernel_operation_jvp() {
        let program = kernel_primal(&differentiable_definition()).unwrap();
        assert_eq!(
            program.jvp().unwrap_err(),
            DifferentiationError::from(ProgramError::MalformedProgram(
                "unselected kernel operation `kernel_call` has no differentiation rule".to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_operation_transpose() {
        let program = kernel_primal(&differentiable_definition()).unwrap();
        assert_eq!(
            program.transpose().unwrap_err(),
            DifferentiationError::from(ProgramError::MalformedProgram(
                "unselected kernel operation `kernel_call` has no transposition rule".to_owned(),
            )),
        );
    }

    #[test]
    fn test_kernel_operation_lower() {
        // An empty-parameter kernel call has no reference state, so lowering without pruning reaches
        // `KernelOperation::lower` directly.
        let empty_call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let empty_definition: KernelDefinition = KernelDefinition::trace(empty_call, |_| Ok(())).unwrap();
        let empty_program = kernel_program(&empty_definition, vec![]).unwrap();
        assert!(matches!(
            empty_program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "kernel_call"
                    && reason == "unselected kernel operation requires an explicit XLA compiler binding",
        ));

        // Non-call kernel operations likewise fail lowering when left unselected.
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar);
        let sum = builder
            .add_instruction(
                Operation::Kernel(KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(
                    ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                ))),
                vec![],
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let non_call = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            non_call.to_rendered_mlir("main", &LoweringOptions::default()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "add"
                    && reason == "unselected kernel operation requires an explicit XLA compiler binding",
        ));
    }

    #[test]
    fn test_operation_stage_kernel_call() {
        let definition = differentiable_definition();
        let scalar = ArrayType::scalar(DataType::F32);
        let traced = trace_with_context(
            |context, tracer: ArrayTracer| {
                let first = ArrayTracer::call_kernel(&definition, &[tracer])?.remove(0);
                let second = call_kernel_in(context, &definition, &[first])?.remove(0);
                Ok(second)
            },
            scalar,
        )
        .unwrap();
        assert_eq!(
            traced.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = kernel_call [
                    grid=[],
                    parameter_0=read-write f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<f32[]> .
                        let %1:f32[] = reference_read %0
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                    %2:f32[] = kernel_call [
                        grid=[],
                        parameter_0=read-write f32[] [] InBounds,
                        mapping_0={
                            lambda  .
                            in ()
                        },
                    ] %1 [
                        body={
                            lambda %0:ref<f32[]> .
                            let %1:f32[] = reference_read %0
                                () = reference_write %0 %1
                            in ()
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_call_kernel() {
        let (session, _) = add_one_session();
        let definition = add_one_definition();
        let vector = ArrayType::new_static(DataType::F32, [2]);

        // Zero-input eager calls cannot recover a session from input arrays.
        assert_eq!(
            Array::call_kernel(&definition, &[]).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "zero-input XLA kernel calls require an explicit context via `Session::call_kernel` or `stage_kernel`",
            ))),
        );

        // Eager `Array::call_kernel` executes through `Session::bind` and `select_kernels`.
        let bytes = [1.5f32, 2.5].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector.clone(), None, None, bytes).unwrap();
        let eager_outputs = Array::call_kernel(&definition, std::slice::from_ref(&input)).unwrap();
        assert_eq!(eager_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);

        // A `kernel_call` whose body declares explicit `OrderedState` is rejected by eager `Session::bind`.
        let mut opaque_body = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        let input_reference = opaque_body.add_input(Type::Reference(ReferenceType::new(vector.clone())));
        let output_reference = opaque_body.add_input(Type::Reference(ReferenceType::new(vector.clone())));
        let current = opaque_body
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![input_reference],
                None,
            )
            .unwrap()[0];
        let stateful =
            CustomCallOperation::new("ryft.test.stateful", vec![vector]).with_effect_class(EffectClass::OrderedState);
        let updated = opaque_body.add_instruction(stateful, vec![], vec![current], None).unwrap()[0];
        opaque_body
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![output_reference, updated],
                None,
            )
            .unwrap();
        let stateful_definition = KernelDefinition::new(
            definition.operation().clone(),
            opaque_body.build(vec![], vec![Placeholder; 2], vec![]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            Array::call_kernel(&stateful_definition, &[input]).map(|_| ()),
            Err(ProgramError::UnsupportedOperation {
                message: "`kernel_call` carries reference state that XLA eager execution cannot lower; \
                          discharge references before lowering"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_stage_kernel() {
        let program = program();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    parameter_0=read-write i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = reference_read %0
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert!(program.effects().classes().contains(EffectClass::OrderedState));
    }

    #[test]
    fn test_stage_kernel_session_and_compile() {
        let (session, mesh) = add_one_session();
        let definition = add_one_definition();
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let bytes = [1.5f32, 2.5].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector.clone(), None, None, bytes).unwrap();

        // `Session` implements `KernelCallContext` directly.
        let session_outputs = session.call_kernel(&definition, &[Value::Array(input.clone())]).unwrap();
        let [Value::Array(session_output)] = session_outputs.as_slice() else {
            panic!("expected one array output from session kernel call");
        };
        assert_eq!(session_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);

        // `ArrayCompilationTracer` stages and compiles `kernel_call` end to end.
        let compiled = compile::<ArrayType, ArrayType, _>(
            |tracer: ArrayCompilationTracer| {
                ArrayCompilationTracer::call_kernel(&definition, &[tracer]).unwrap().remove(0)
            },
            vector,
            &session,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let compiled_output = compiled.executable().execute(&session, input).unwrap();
        assert_eq!(compiled_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
    }

    #[test]
    fn test_stage_kernel_rejects_unqualified_definition() {
        // A write-only output that the body never writes fails qualification. Its call declares no effect, so staging
        // reports the failure instead of staging a call that simplification could delete.
        let unwritten = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let unwritten: KernelDefinition = KernelDefinition::trace(unwritten, |_| Ok(())).unwrap();
        let incomplete = ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 });
        assert_eq!(Operation::stage_kernel_call(&unwritten).err(), Some(incomplete.clone()));
        let mut error = None;
        TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                error = stage_kernel(inputs[0].context(), &unwritten, &[]).err();
                Ok::<_, ProgramError>(Vec::<Tracer<TracingContext<Constant, Operation>>>::new())
            },
            vec![Type::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap();
        assert_eq!(error, Some(incomplete.clone()));
        assert_eq!(kernel_program(&unwritten, vec![]).err(), Some(incomplete));
    }

    #[test]
    fn test_stage_kernel_unused_outputs_preserve_assertions() {
        let logical = crate::kernels::tests::definition().operation().clone();
        let definition = KernelDefinition::<NoKernelExtension>::trace(logical, |(references, _)| {
            let value = references[0].read()?;
            references[0].context().bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                    DimensionVariable::new("checked", DimensionBounds::new(0, Some(10)).unwrap()).into(),
                )),
                vec![],
                std::slice::from_ref(&value),
            )?;
            references[0].write(&value)?;
            Ok(())
        })
        .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                // The complete kernel output is deliberately unused by its enclosing computation.
                stage_kernel(inputs[0].context(), &definition, &inputs)?;
                Ok(Vec::<Tracer<TracingContext<Constant, Operation>>>::new())
            },
            definition.operation().input_types(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    parameter_0=read-write i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = reference_read %0
                            %2:dimension<checked ∈ [0, 10)> = dimension_from_scalar [bounds=[0, 10)] %1
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in ()
            "}
            .trim_end(),
        );
        assert!(program.effects().classes().contains(EffectClass::OrderedAssertion));
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());
        assert!(simplified.effects().classes().contains(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_stage_kernel_unused_outputs_preserve_mapping_assertions() {
        let definition = crate::kernels::tests::mapping_assertion_definition();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                // The complete kernel output is deliberately unused by its enclosing computation.
                stage_kernel(inputs[0].context(), &definition, &inputs)?;
                Ok(Vec::<Tracer<TracingContext<Constant, Operation>>>::new())
            },
            definition.operation().input_types(),
        )
        .unwrap();
        assert!(program.effects().classes().contains(EffectClass::OrderedAssertion));
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());

        // Selection requires an adapter that preserves the assertion of the mapping.
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("ryft.test.aot"),
            2,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_stage_kernel_with_jvp() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let primal = builder.add_input(scalar.clone());
        let tangent = builder.add_input(scalar.clone());
        let doubled = builder
            .add_instruction(
                ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                vec![],
                vec![tangent, tangent],
                None,
            )
            .unwrap()[0];
        let rule = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![primal, doubled], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_jvp(inputs[0].context(), &definition, &rule, &inputs)
            },
            vec![scalar],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = kernel_call [
                            grid=[],
                            parameter_0=read-write f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] %0 [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = reference_read %0
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%1)
                    },
                    jvp={
                        lambda %0:f32[], %1:f32[] .
                        let %2:f32[] = add %1 %1
                        in (%0, %2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(execute_derivative(&program.jvp().unwrap(), &[3.0, 4.0]), vec![3.0, 8.0]);
    }

    #[test]
    fn test_stage_kernel_with_vjp() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut forward = ProgramBuilder::<Constant, Operation>::new();
        let input = forward.add_input(scalar.clone());
        let forward = forward
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut backward = ProgramBuilder::<Constant, Operation>::new();
        let cotangent = backward.add_input(scalar.clone());
        let doubled = backward
            .add_instruction(
                ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                vec![],
                vec![cotangent, cotangent],
                None,
            )
            .unwrap()[0];
        let tripled = backward
            .add_instruction(
                ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                vec![],
                vec![doubled, cotangent],
                None,
            )
            .unwrap()[0];
        let backward = backward
            .build::<Vec<Constant>, Vec<Constant>>(vec![tripled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_vjp(inputs[0].context(), &definition, &forward, &backward, &inputs)
            },
            vec![scalar],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = kernel_call [
                            grid=[],
                            parameter_0=read-write f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] %0 [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = reference_read %0
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%1)
                    },
                    forward={
                        lambda %0:f32[] .
                        in (%0)
                    },
                    backward={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                            %2:f32[] = add %1 %0
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let context = TracingContext::<Constant, Operation>::new();
        let input = context.input(program.input_types()[0].clone());
        let (_, pullback) = context
            .vjp(|input, ()| program.interpret_in_context(input.context(), vec![input.clone()]), input, ())
            .unwrap();
        let backward = pullback.transposed_program(&[CotangentDestinationKind::Return]).unwrap().into_program();
        assert_eq!(execute_derivative(&backward, &[2.0]), vec![6.0]);
    }

    #[test]
    fn test_stage_kernel_with_rules() {
        // A rule set registered in the XLA family, whose rules are written against XLA tracers, and one registered in
        // the array member family, whose rules are written against array tracers, both double the tangent of the
        // identity kernel.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let native = CustomRuleRegistration::new(CustomRuleDefinition::<Constant, Operation>::new("double").with_jvp(
            |primals, tangents| {
                let doubled = tangents[0].context().bind(
                    ArrayOperation::Add(AddOperation::<ArrayType>::new()),
                    Vec::new(),
                    &[tangents[0].clone(), tangents[0].clone()],
                )?;
                Ok((primals.to_vec(), doubled))
            },
        ));
        let member = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayConstant, ArrayOperation<ArrayConstant>>::new("double")
                .with_jvp(|primals, tangents| Ok((primals.to_vec(), vec![tangents[0].clone() + tangents[0].clone()]))),
        );
        let (_, native_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_rules(inputs[0].context(), &definition, native.reference(), &inputs)
            },
            vec![scalar.clone()],
        )
        .unwrap();
        let (_, member_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_rules(
                    inputs[0].context(),
                    &definition,
                    LiftedCustomRules::Member(member.reference()),
                    &inputs,
                )
            },
            vec![scalar],
        )
        .unwrap();
        // Both calls render the same, because rendering does not show where a call's rules come from, so only the
        // operation variants distinguish the definition registered in this family from the lifted member definition.
        assert!(matches!(native_program.instructions()[0].operation(), Operation::Composite(_)));
        assert!(matches!(member_program.instructions()[0].operation(), Operation::LiftedComposite(_)));
        for program in [native_program, member_program] {
            assert_eq!(
                program.to_string(),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = composite [name=\"double\"] %0 [
                        primal={
                            lambda %0:f32[] .
                            let %1:f32[] = kernel_call [
                                grid=[],
                                parameter_0=read-write f32[] [] InBounds,
                                mapping_0={
                                    lambda  .
                                    in ()
                                },
                            ] %0 [
                                body={
                                    lambda %0:ref<f32[]> .
                                    let %1:f32[] = reference_read %0
                                        () = reference_write %0 %1
                                    in ()
                                },
                            ]
                            in (%1)
                        },
                    ]
                    in (%1)
                "}
                .trim_end(),
            );
            assert_eq!(execute_derivative(&program.jvp().unwrap(), &[3.0, 4.0]), vec![3.0, 8.0]);
        }
    }

    #[test]
    fn test_stage_kernel_with_fallback() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar.clone());
        let fallback = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = kernel_call [
                            grid=[],
                            parameter_0=read-write f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] %0 [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = reference_read %0
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%1)
                    },
                    jvp={
                        lambda %0:f32[], %1:f32[] .
                        in (%0, %1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(execute_derivative(&program.jvp().unwrap(), &[3.0, 4.0]), vec![3.0, 4.0]);
    }

    #[test]
    fn test_stage_kernel_with_fallback_placed_inputs() {
        // The input is replicated on a mesh. Ordinary staging accepts it, and so does the fallback staging, which
        // stages the fallback and its derivative rule for the placed type. The output has the type of the input.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar);
        let fallback = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed = ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let placed = Type::Array(placed);
        let (staged_outputs, staged_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel(inputs[0].context(), &definition, &inputs)
            },
            vec![placed.clone()],
        )
        .unwrap();
        assert_eq!(staged_outputs, vec![placed.clone()]);
        assert_eq!(
            staged_program.to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                let %1:f32[][sharding={mesh<['x'=2:manual]>, []}] = kernel_call [
                    grid=[],
                    parameter_0=read-write f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<f32[]> .
                        let %1:f32[] = reference_read %0
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let (fallback_outputs, fallback_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![placed.clone()],
        )
        .unwrap();
        assert_eq!(fallback_outputs, vec![placed]);
        assert_eq!(
            fallback_program.to_string(),
            indoc! {"
                lambda %0:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                let %1:f32[][sharding={mesh<['x'=2:manual]>, []}] = composite %0 [
                    primal={
                        lambda %0:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                        let %1:f32[][sharding={mesh<['x'=2:manual]>, []}] = kernel_call [
                            grid=[],
                            parameter_0=read-write f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] %0 [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = reference_read %0
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%1)
                    },
                    jvp={
                        lambda %0:f32[][sharding={mesh<['x'=2:manual]>, []}], %1:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                        in (%0, %1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_stage_kernel_with_fallback_zero_and_mismatched_inputs() {
        // A zero-input write-only kernel stages cleanly with a matching zero-input fallback.
        let scalar = ArrayType::scalar(DataType::F32);
        let zero_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_definition: KernelDefinition = KernelDefinition::trace(zero_call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(CoreArray::scalar(1.0f32)?))?;
            references[0].write(&value)
        })
        .unwrap();
        let mut zero_fallback = ProgramBuilder::<Constant, Operation>::new();
        let constant = zero_fallback
            .add_instruction(ConstantOperation::new(CoreArray::scalar(1.0f32).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let zero_fallback = zero_fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![constant], vec![], vec![Placeholder])
            .unwrap();
        let (outputs, zero_program) = TracingContext::<Constant, Operation>::trace_with_context_and_named_axes(
            |context, inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(context, &zero_definition, &zero_fallback, &inputs)
            },
            Vec::<Type>::new(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(outputs, vec![Type::Array(scalar.clone())]);
        assert_eq!(
            zero_program.to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = composite [
                    primal={
                        lambda  .
                        let %0:f32[] = kernel_call [
                            grid=[],
                            parameter_0=write-only f32[] [] InBounds,
                            mapping_0={
                                lambda  .
                                in ()
                            },
                        ] [
                            body={
                                lambda %0:ref<f32[]> .
                                let %1:f32[] = constant [value=1.0]
                                    () = reference_write %0 %1
                                in ()
                            },
                        ]
                        in (%0)
                    },
                    jvp={
                        lambda  .
                        let %0:f32[] = constant [value=1.0]
                            %1:f32[] = zero [type=f32[]]
                        in (%0, %1)
                    },
                ]
                in (%0)
            "}
            .trim_end(),
        );

        // Passing empty or mismatched inputs for a 1-input kernel fails signature validation before interpreting
        // `fallback` (and never panics indexing `inputs[0]`).
        let definition = differentiable_definition();
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(Type::Array(scalar));
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mismatch =
            ProgramError::Type(TypeError::invalid("`kernel_call` input types do not match its logical signature"));
        let empty_error = TracingContext::<Constant, Operation>::trace_with_context_and_named_axes(
            |context, inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(context, &definition, &fallback, &inputs)
            },
            Vec::<Type>::new(),
            Vec::new(),
        )
        .unwrap_err();
        assert_eq!(empty_error, mismatch);
        let mismatched_error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![Type::Array(ArrayType::scalar(DataType::I32))],
        )
        .unwrap_err();
        assert_eq!(mismatched_error, mismatch);
    }

    #[test]
    fn test_stage_kernel_with_fallback_qualification_assertion() {
        // Stages a kernel that leaves its read-write input as it is, with an identity fallback. The windows of the
        // `overlapping` kernel share elements, so its call declares an assertion beyond the staging budget, because
        // the call alone cannot tell that the body never writes them. Verification within that budget discharges it.
        // The `reversed` kernel copies its elements in place in an order that has no affine proof, so its
        // qualification does not finish beyond the budget and its assertion remains. A kernel that reads scratch
        // storage before writing it fails qualification at every budget, and is rejected with that failure whether
        // or not its call declares the assertion.
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        let stage = |programs: usize, is_reversed: bool, reads_scratch: bool| {
            let vector = ArrayType::new_static(DataType::F32, [programs + 1]);
            let (block_extent, start) = if is_reversed {
                (1, MappingExpression::Constant(programs) - MappingExpression::GridCoordinate(0))
            } else {
                (2, MappingExpression::GridCoordinate(0))
            };
            let call = mapped_call(
                Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
                vec![(
                    vector.clone(),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![block_extent],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![start],
                    },
                )],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                if reads_scratch {
                    scratch::<f32, _>(references[0].context(), [1], 4)?.read()?;
                }
                let block = references[0].read()?;
                if is_reversed { references[0].write(&block) } else { Ok(()) }
            })
            .unwrap();
            assert_eq!(definition.effects().classes().contains(EffectClass::OrderedAssertion), programs > maximum);
            let mut fallback = ProgramBuilder::<Constant, Operation>::new();
            let input = fallback.add_input(Type::Array(vector.clone()));
            let fallback = fallback
                .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap();
            TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
                },
                vec![Type::Array(vector)],
            )
            .map(|(output_types, program)| (output_types.len(), program.instructions().len()))
        };
        assert_eq!(stage(maximum, false, false), Ok((1, 1)));
        assert_eq!(stage(maximum + 1, false, false), Ok((1, 1)));
        assert_eq!(stage(maximum, true, false), Ok((1, 1)));
        assert_eq!(
            stage(maximum + 1, true, false),
            Err(ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            }),
        );
        let uninitialized =
            "kernel instruction ^0[1] reads uninitialized elements of allocation at ^0[0] output 0".to_owned();
        assert_eq!(stage(maximum, false, true).map_err(|error| error.to_string()), Err(uninitialized.clone()));
        assert_eq!(stage(maximum + 1, false, true).map_err(|error| error.to_string()), Err(uninitialized));
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_changed_signature() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(ArrayType::scalar(DataType::F64).into());
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::Type(TypeError::invalid("pure kernel fallback must preserve the complete signature")),
        );
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_effectful_fallback() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(scalar.clone());
        let predicate = fallback
            .add_instruction(ConstantOperation::new(CoreArray::scalar(true).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        fallback
            .add_instruction(AssertOperation::<Type>::new("check"), vec![], vec![predicate], None)
            .unwrap();
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_reference_fallback() {
        // A fallback region containing an unused `Type::Reference` atom declares no effect classes, so this exercises
        // the `Type::Reference` atom guard directly.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let Type::Array(scalar_array) = scalar.clone() else { unreachable!() };
        let region = Region::new(
            vec![Atom::Variable(scalar.clone()), Atom::Variable(Type::Reference(ReferenceType::new(scalar_array)))],
            vec![AtomId::new(0)],
            vec![AtomId::new(0)],
            vec![],
        );
        let fallback = Program::<Constant, Operation, Vec<Constant>, Vec<Constant>>::new(
            vec![Placeholder],
            vec![Placeholder],
            vec![region],
            RegionId::new(0),
        )
        .unwrap();
        assert!(fallback.effects().classes().is_empty());
        let expected = ProgramError::UnsupportedOperation {
            message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
        };
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap_err();
        assert_eq!(error, expected);

        // Placed inputs trigger restaging, which must not drop the unused reference atom before validation runs.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed =
            Type::Array(ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh, 0)).unwrap());
        let placed_error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![placed],
        )
        .unwrap_err();
        assert_eq!(placed_error, expected);
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_external_state() {
        // The body calls an external function that declares state. A pure fallback would replace the primal under
        // differentiation, and that call with it, although only the private reference state of a body may be dropped.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut body = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        let inputs = definition
            .body()
            .input_types()
            .into_owned()
            .into_iter()
            .map(|r#type| body.add_input(r#type))
            .collect::<Vec<_>>();
        body.splice_program(definition.body(), &inputs).unwrap();
        body.add_instruction(
            ArrayOperation::<CoreArray>::CustomCall(
                CustomCallOperation::new("test.external", vec![]).with_effect_class(EffectClass::OrderedState),
            ),
            vec![],
            vec![],
            None,
        )
        .unwrap();
        let definition = KernelDefinition::new(
            definition.operation().clone(),
            body.build(vec![], vec![Placeholder], vec![]).unwrap(),
        )
        .unwrap();
        assert!(definition.effects().has_explicit_ordered_state());
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(scalar.clone());
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_fallible_tile_loads() {
        // The body loads the tile of extent one at start 4 of its `f32[4]` parameter, which lies beyond the parameter
        // and fails when the kernel runs. An identity fallback would drop that failure under differentiation. A load
        // at start 3 is proved valid and leaves the kernel free of observable effects.
        let stage = |start: usize| {
            let vector = ArrayType::new_static(DataType::F32, [4]);
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(vector.clone(), KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap();
            let input_types = call.body_input_types();
            let start = DimensionValue::constant(start).unwrap();
            let operation = TileLoadOperation::new(vec![1], BoundaryPolicy::InBounds)
                .unwrap()
                .with_input_types(&[
                    input_types[0].clone(),
                    Type::Dimension(start.r#type().into_owned()),
                    Type::Array(ArrayType::scalar(DataType::F32)),
                ])
                .unwrap();
            let mut body = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
            let reference = body.add_input(input_types[0].clone());
            let start = body.add_constant(ArrayIrValue::Dimension(start));
            let other = body.add_constant(ArrayIrValue::Array(CoreArray::scalar(-1f32).unwrap()));
            body.add_instruction(operation, vec![], vec![reference, start, other], None).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            let mut fallback = ProgramBuilder::<Constant, Operation>::new();
            let input = fallback.add_input(Type::Array(vector.clone()));
            let fallback = fallback
                .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap();
            TracingContext::<Constant, Operation>::trace(
                |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
                },
                vec![Type::Array(vector)],
            )
            .map(|_| ())
        };
        assert_eq!(
            stage(4),
            Err(ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            }),
        );
        assert_eq!(stage(3), Ok(()));
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_observable_primal_effects() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut body = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        let inputs = definition
            .body()
            .input_types()
            .into_owned()
            .into_iter()
            .map(|r#type| body.add_input(r#type))
            .collect::<Vec<_>>();
        body.splice_program(definition.body(), &inputs).unwrap();
        let predicate = body.add_constant(ArrayIrValue::Array(CoreArray::scalar(false).unwrap()));
        body.add_instruction(
            PortableKernelOperation::from(ArrayIrOperation::Assert(AssertOperation::new("check"))),
            vec![],
            vec![predicate],
            None,
        )
        .unwrap();
        let definition = KernelDefinition::new(
            definition.operation().clone(),
            body.build(vec![], vec![Placeholder], vec![]).unwrap(),
        )
        .unwrap();
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(scalar.clone());
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![scalar],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_stage_kernel_with_fallback_rejects_mapping_assertions() {
        let definition = crate::kernels::tests::mapping_assertion_definition();
        let vector = definition.operation().input_types()[0].clone();
        let mut fallback = ProgramBuilder::<Constant, Operation>::new();
        let input = fallback.add_input(vector.clone());
        let fallback = fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let error = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_fallback(inputs[0].context(), &definition, &fallback, &inputs)
            },
            vec![vector],
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_device_facts_new() {
        let attributes = BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("9.0".to_owned()))]);
        let device = KernelDeviceFacts::new("gpu", attributes.clone());
        assert_eq!(device.kind(), "gpu");
        assert_eq!(device.attributes(), &attributes);
        assert_eq!(device, KernelDeviceFacts::new("gpu", attributes.clone()));
        assert_ne!(device, KernelDeviceFacts::new("cpu", attributes));
        assert_ne!(device, KernelDeviceFacts::new("gpu", BTreeMap::new()));
    }

    #[test]
    fn test_kernel_execution_facts_new() {
        let attributes = BTreeMap::from([("driver".to_owned(), PjrtValue::I64(570))]);
        let device = KernelDeviceFacts::new(
            "gpu",
            BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("9.0".to_owned()))]),
        );
        let version = PjrtVersion { major: 0, minor: 115 };
        let facts = KernelExecutionFacts::new("cuda", "12.8", version, true, attributes.clone(), vec![device.clone()]);
        assert_eq!(facts.platform_name(), "cuda");
        assert_eq!(facts.platform_version(), "12.8");
        assert_eq!(facts.pjrt_version(), version);
        assert!(facts.has_ffi_extension());
        assert_eq!(facts.attributes(), &attributes);
        assert_eq!(facts.devices(), std::slice::from_ref(&device));
        assert_eq!(
            facts,
            KernelExecutionFacts::new("cuda", "12.8", version, true, attributes.clone(), vec![device.clone()]),
        );
        assert_ne!(
            facts,
            KernelExecutionFacts::new("rocm", "12.8", version, true, attributes.clone(), vec![device.clone()]),
        );
        assert_ne!(
            facts,
            KernelExecutionFacts::new("cuda", "12.9", version, true, attributes.clone(), vec![device.clone()]),
        );
        assert_ne!(
            facts,
            KernelExecutionFacts::new(
                "cuda",
                "12.8",
                PjrtVersion { major: 0, minor: 116 },
                true,
                attributes.clone(),
                vec![device.clone()],
            ),
        );
        assert_ne!(facts, KernelExecutionFacts::new("cuda", "12.8", version, false, attributes, vec![device]));
        assert_ne!(facts, KernelExecutionFacts::new("cuda", "12.8", version, true, BTreeMap::new(), vec![]));
    }

    #[test]
    fn test_kernel_execution_facts_from_target() {
        let client = cpu_client(1);
        let devices = client.addressable_devices().unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            devices.iter().map(|device| Device::from_pjrt(device.clone()).unwrap()).collect(),
        )
        .unwrap();
        let target = Target::from_client(client).unwrap();
        let facts = KernelExecutionFacts::from_target(&target, &mesh).unwrap();
        assert_eq!(facts.platform_name(), client.platform_name().unwrap());
        assert_eq!(facts.platform_version(), client.platform_version().unwrap());
        assert_eq!(facts.pjrt_version(), client.version());
        assert_eq!(facts.has_ffi_extension(), client.ffi_extension().is_ok());
        assert_eq!(facts.attributes(), target.attributes());
        assert_eq!(facts.devices().len(), 1);
        assert_eq!(facts.devices()[0].kind(), devices[0].kind().unwrap());
        assert_eq!(
            facts.devices()[0].attributes(),
            &devices[0]
                .attributes()
                .unwrap()
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect::<BTreeMap<_, _>>(),
        );

        let unknown_mesh =
            DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![Device::new(usize::MAX, 0)]).unwrap();
        assert!(matches!(
            KernelExecutionFacts::from_target(&target, &unknown_mesh),
            Err(KernelCallError::Invalid { message })
                if message == format!("kernel execution device {} is not visible to the live client", usize::MAX),
        ));
    }

    #[test]
    fn test_kernel_execution_facts_ignore_the_bodies_of_scans_without_iterations() {
        // A lowered program records its target's execution facts when it contains a custom call carrying
        // `ryft.kernel.schema`. Lowering omits the bodies of scans with zero iterations (refer to `omits_regions`).
        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar.clone().into());
        let kernel = CustomCallOperation::new("ryft.test.kernel", vec![scalar.clone()])
            .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
        let output = body.add_instruction(kernel, Vec::new(), vec![carry], None).unwrap()[0];
        let body = body
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let contains_kernel_calls = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let carry = builder.add_input(scalar.clone().into());
            let region = builder.import_region(body.entry_region_ref());
            let outputs = builder
                .add_instruction(Operation::Scan(ScanOperation::new(1, length)), vec![region], vec![carry], None)
                .unwrap()
                .to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap();
            session
                .lower_program(&program, 0, &CompilationOptions::new(mesh.clone()))
                .unwrap()
                .invocation()
                .kernel_execution_facts()
                .is_some()
        };
        assert!(!contains_kernel_calls(0));
        assert!(contains_kernel_calls(1));
    }

    #[test]
    fn test_kernel_execution_facts_configuration_key() {
        let first = facts().unwrap();
        let key = first.configuration_key().unwrap();
        assert_eq!(key, first.clone().configuration_key().unwrap());
        assert_ne!(
            key,
            KernelExecutionFacts::new(
                "other",
                "1",
                PjrtVersion { major: 0, minor: 115 },
                true,
                BTreeMap::new(),
                vec![],
            )
            .configuration_key()
            .unwrap(),
        );
        assert_ne!(
            key,
            KernelExecutionFacts::new(
                "fixture",
                "2",
                PjrtVersion { major: 0, minor: 115 },
                true,
                BTreeMap::new(),
                vec![],
            )
            .configuration_key()
            .unwrap(),
        );
        assert_ne!(
            key,
            KernelExecutionFacts::new(
                "fixture",
                "1",
                PjrtVersion { major: 0, minor: 116 },
                true,
                BTreeMap::new(),
                vec![],
            )
            .configuration_key()
            .unwrap(),
        );
        assert_ne!(
            key,
            KernelExecutionFacts::new(
                "fixture",
                "1",
                PjrtVersion { major: 0, minor: 115 },
                false,
                BTreeMap::new(),
                vec![],
            )
            .configuration_key()
            .unwrap(),
        );
        let with_device = KernelExecutionFacts::new(
            "fixture",
            "1",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::new(),
            vec![KernelDeviceFacts::new("device", BTreeMap::new())],
        );
        let before_attribute = with_device.configuration_key().unwrap();
        assert_ne!(key, before_attribute);
        let with_device_attribute = KernelExecutionFacts::new(
            "fixture",
            "1",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::new(),
            vec![KernelDeviceFacts::new(
                "device",
                BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("12.1".to_owned()))]),
            )],
        );
        assert_ne!(before_attribute, with_device_attribute.configuration_key().unwrap());
        for (first_value, second_value) in [
            (PjrtValue::Bool(true), PjrtValue::String("true".to_owned())),
            (PjrtValue::I64(1), PjrtValue::I64List(vec![1])),
            (PjrtValue::F32(f32::from_bits(0x7fc0_0001)), PjrtValue::F32(f32::from_bits(0x7fc0_0002))),
        ] {
            let first_key = KernelExecutionFacts::new(
                "fixture",
                "1",
                PjrtVersion { major: 0, minor: 115 },
                true,
                BTreeMap::from([("value".to_owned(), first_value)]),
                vec![],
            )
            .configuration_key()
            .unwrap();
            let second_key = KernelExecutionFacts::new(
                "fixture",
                "1",
                PjrtVersion { major: 0, minor: 115 },
                true,
                BTreeMap::from([("value".to_owned(), second_value)]),
                vec![],
            )
            .configuration_key()
            .unwrap();
            assert_ne!(first_key, second_key);
        }
    }

    #[test]
    fn test_kernel_compiler_binding_new() {
        let portable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("first"),
            1,
        )
        .unwrap();
        let same = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("first"),
            1,
        )
        .unwrap();
        let different = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("second"),
            1,
        )
        .unwrap();
        let different_budget = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("first"),
            2,
        )
        .unwrap();
        assert_eq!(portable.maximum_programs(), 1);
        assert_eq!(different_budget.maximum_programs(), 2);
        assert_eq!(portable, same);
        assert_eq!(hash_of(&portable), hash_of(&same));
        assert_ne!(portable, different);
        assert_eq!(portable.configuration(), different_budget.configuration());
        assert_ne!(portable, different_budget);

        let debug = format!("{portable:?}");
        assert!(debug.starts_with("KernelCompilerBinding {"));
        assert!(debug.contains("extension_type_id:"));
        assert!(debug.contains("configuration:"));
        assert!(debug.contains("maximum_programs: 1"));
        assert!(debug.ends_with(".. }"));

        // Distinct extension families never compare equal or collide in maps even with identical configuration bytes.
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<0>>(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("first"),
            1,
        )
        .unwrap();
        let other = KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<1>>(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("first"),
            1,
        )
        .unwrap();
        assert_eq!(portable.configuration(), binding.configuration());
        assert_eq!(binding.configuration(), other.configuration());
        assert_eq!(portable.maximum_programs(), binding.maximum_programs());
        assert_ne!(portable, binding);
        assert_ne!(binding, other);
        assert_ne!(portable, other);

        let mut bindings = HashMap::new();
        bindings.insert(portable.clone(), "portable");
        bindings.insert(binding.clone(), "family-0");
        assert_eq!(bindings.get(&same), Some(&"portable"));
        assert_eq!(bindings.get(&binding), Some(&"family-0"));
        assert_eq!(bindings.get(&different), None);
        assert_eq!(bindings.get(&different_budget), None);
        assert_eq!(bindings.get(&other), None);
    }

    #[test]
    fn test_kernel_compiler_binding_new_with_extensions() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();
        let definition = KernelDefinition::<FixtureExtension<0>>::trace(call, |(references, _)| {
            let input = references[0].read()?;
            let output = references[0].context().bind(
                PortableKernelOperation::Extension(FixtureExtension::<0> { key: 1 }),
                vec![],
                &[input],
            )?;
            references[0].write(&output[0])
        })
        .unwrap();
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel(inputs[0].context(), &definition, &inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap();
        let body_id = program.instructions()[0].regions()[0];
        assert_eq!(
            program
                .region_ref(body_id)
                .unwrap()
                .instructions()
                .iter()
                .filter(|instruction| {
                    matches!(
                        instruction.operation(),
                        Operation::Kernel(KernelOperation(PortableKernelOperation::Extension(extension)))
                            if *extension == KernelExtension::new(FixtureExtension::<0> { key: 1 }),
                    )
                })
                .count(),
            1,
        );
        let restored = definition_from_body(definition.operation(), program.region_ref(body_id).unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());

        let portable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&portable), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "portable kernel compiler binding cannot consume kernel extension operation \
                               `fixture.identity`",
        ));

        let binding = KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<0>>(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        // Identical compiler configuration never bypasses the current body's family admission.
        assert_eq!(portable.configuration(), binding.configuration());
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        let compiler_configuration = <Compiler as KernelCompiler<FixtureExtension<0>>>::configuration_key(
            &Compiler,
            &FixtureTarget(true),
            &1,
            &KernelSchedule::default(),
        )
        .unwrap();
        let producer =
            encode_length_prefixed_pair(&compiler_configuration, &facts().unwrap().configuration_key().unwrap());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = configuration_digest(&producer, b"fixture");
        assert_eq!(
            selected.to_string(),
            formatdoc! {r#"
                lambda %0:f32[] .
                let %1:f32[] = custom_call [
                    target=fixture,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic="{semantic}",
                    ryft.kernel.configuration="{configuration}",
                    input_output_alias=0->0,
                ] %0
                in (%1)
            "#}
            .trim_end(),
        );
        assert!(!selected.effects().classes().contains(EffectClass::OrderedState));
        assert_eq!(selected.regions().len(), 1);

        // A binding for another family rejects the operation rather than reinterpreting it.
        let other = KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<1>>(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&other), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel extension operation `fixture.identity` does not belong to the family of the \
                               selected compiler",
        ));
    }

    #[test]
    fn test_kernel_compiler_binding_matches_configuration_components() {
        let binding = binding(1);
        let compiler_configuration = <Compiler as KernelCompiler>::configuration_key(
            &Compiler,
            &FixtureTarget(true),
            &1,
            &KernelSchedule::default(),
        )
        .unwrap();
        let adapter_configuration = b"ryft.test.aot";
        assert!(binding.matches_configuration_components(&compiler_configuration, adapter_configuration));
        assert!(!binding.matches_configuration_components(&[0, 1, 0, 0, 0], adapter_configuration));
        assert!(!binding.matches_configuration_components(&compiler_configuration, b"ryft.test.other"));

        // Length-prefixed encoding prevents shifted component boundaries from colliding.
        let mut shifted_compiler = compiler_configuration.clone();
        shifted_compiler.push(adapter_configuration[0]);
        assert!(!binding.matches_configuration_components(&shifted_compiler, &adapter_configuration[1..]));
    }

    #[test]
    fn test_kernel_compiler_binding_compile() {
        let binding = binding(1);
        let portable = crate::kernels::tests::definition();
        let staged = stage_body(&portable).unwrap();
        let definition = definition_from_body(portable.operation(), staged.entry_region_ref()).unwrap();
        let first_facts = facts().unwrap();
        let first = binding.compile(&definition, &first_facts).unwrap();
        assert_eq!(
            first.to_string(),
            indoc! {"
                custom_call [
                    target=ryft.test.aot,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic=\"df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d\",
                    ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                    input_output_alias=0->0,
                ]
            "}
            .trim_end(),
        );
        let verified = VerifiedKernel::new(&portable, 1).unwrap();
        let compiler_configuration = <Compiler as KernelCompiler>::configuration_key(
            &Compiler,
            &FixtureTarget(true),
            &1,
            &KernelSchedule::default(),
        )
        .unwrap();
        let producer = encode_length_prefixed_pair(&compiler_configuration, &first_facts.configuration_key().unwrap());
        assert_eq!(validate_custom_call_identity(&first, &verified, Some((&producer, b"ryft.test.aot"))), Ok(()));
        let changed_version = KernelExecutionFacts::new(
            "fixture",
            "2",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::new(),
            vec![],
        );
        let second = binding.compile(&definition, &changed_version).unwrap();
        assert_eq!(
            validate_custom_call_identity(&second, &verified, Some((&producer, b"ryft.test.aot"))),
            Err(KernelCallError::Invalid {
                message: "kernel configuration digest differs from the expected binding".into(),
            }),
        );
        assert_ne!(first.attributes(), second.attributes());
        let changed_platform = KernelExecutionFacts::new(
            "other",
            "2",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::new(),
            vec![],
        );
        assert!(matches!(
            binding.compile(&definition, &changed_platform),
            Err(KernelCallError::Invalid { message }) if message == "fixture execution platform mismatch",
        ));
        // Target mismatch wins over adapter rejection, proving the execution check precedes compiler admission.
        let unavailable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(false),
            1,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        assert!(matches!(
            unavailable.compile(&definition, &changed_platform),
            Err(KernelCallError::Invalid { message }) if message == "fixture execution platform mismatch",
        ));
    }

    #[test]
    fn test_kernel_compiler_binding_compile_rejects_changed_adapter() {
        /// Adapter with externally mutable configuration to exercise the immutable binding contract.
        struct MutableAdapter {
            /// Configuration shared with the caller after the binding is created.
            configuration: Arc<AtomicUsize>,
        }

        impl KernelCustomCallAdapter<()> for MutableAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
                Ok(self.configuration.load(Ordering::SeqCst).to_le_bytes().to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &(),
            ) -> Result<CustomCallOperation, KernelCallError> {
                Adapter("fixture").custom_call(kernel, output)
            }
        }

        let configuration = Arc::new(AtomicUsize::new(0));
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            MutableAdapter { configuration: Arc::clone(&configuration) },
            1,
        )
        .unwrap();
        let portable = crate::kernels::tests::definition();
        let staged = stage_body(&portable).unwrap();
        let definition = definition_from_body(portable.operation(), staged.entry_region_ref()).unwrap();
        assert!(binding.compile(&definition, &facts().unwrap()).is_ok());
        configuration.store(1, Ordering::SeqCst);
        assert!(matches!(
            binding.compile(&definition, &facts().unwrap()),
            Err(KernelCallError::Invalid { message })
                if message == "selected kernel custom call adapter configuration changed after binding",
        ));
    }

    #[test]
    fn test_kernel_compiler_binding_compile_rejects_changed_compiler() {
        /// Compiler with externally mutable configuration to exercise the immutable binding contract.
        struct MutableCompiler {
            /// Configuration shared with the caller after the binding is created.
            configuration: Arc<AtomicUsize>,
        }

        impl KernelCompiler for MutableCompiler {
            type Target = FixtureTarget;
            type Options = u32;
            type Output = ();
            type Error = io::Error;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &FixtureTarget,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<io::Error>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }

            fn configuration_key(
                &self,
                target: &FixtureTarget,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<io::Error>> {
                let _ = (target, options, schedule);
                Ok(self.configuration.load(Ordering::SeqCst).to_le_bytes().to_vec())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &FixtureTarget,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<io::Error>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }
        }

        let configuration = Arc::new(AtomicUsize::new(0));
        let binding = KernelCompilerBinding::new(
            MutableCompiler { configuration: Arc::clone(&configuration) },
            FixtureTarget(true),
            1,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        let portable = crate::kernels::tests::definition();
        let staged = stage_body(&portable).unwrap();
        let definition = definition_from_body(portable.operation(), staged.entry_region_ref()).unwrap();
        binding.compile(&definition, &facts().unwrap()).unwrap();
        configuration.store(1, Ordering::SeqCst);
        assert!(matches!(
            binding.compile(&definition, &facts().unwrap()),
            Err(KernelCallError::Invalid { message })
                if message == "selected kernel compiler configuration changed after binding",
        ));
    }

    #[test]
    fn test_select_kernels() {
        let program = program();
        assert!(program.effects().classes().contains(EffectClass::OrderedState));
        let binding = binding(1);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = custom_call [
                    target=ryft.test.aot,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic=\"df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d\",
                    ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                    input_output_alias=0->0,
                ] %0
                in (%1)
            "}
            .trim_end(),
        );
        assert!(selected.effects().classes().is_empty());
        assert_eq!(selected.regions().len(), 1);
    }

    #[test]
    fn test_select_kernels_preserves_verification_error() {
        let definition = crate::kernels::tests::mapping_assertion_definition();
        let program = kernel_program(&definition, definition.operation().input_types()).unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Verification(error))
                if *error == KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 },
        ));
    }

    #[test]
    fn test_select_kernels_in_shard_map() {
        // Builds a `shard_map` whose body applies a kernel to its local shard and returns that body and the program,
        // so that independently built equal programs can be compared. With `Some(request)`, the kernel also reshapes
        // the value of its parameter, requesting a replicated output sharding when `request` is `true`, and reads
        // the result back from a local reference, which keeps the reshape in the body. The result cannot be written
        // to the parameter, because a parameter is physical and has no sharding.
        let build = |reshape: Option<bool>| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
            let sharding =
                Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])]).unwrap();
            let global = ArrayType::new_static(DataType::I32, [4]).with_sharding(sharding.clone()).unwrap();
            let local = ArrayType::new_static(DataType::I32, [2])
                .with_sharding(sharding.clone().with_varying_manual_axes(["device"]).unwrap())
                .unwrap();
            let physical = ArrayType::new_static(DataType::I32, [2]);
            let definition: KernelDefinition = KernelDefinition::trace(
                KernelCallOperation::new(
                    Grid::new(vec![]).unwrap(),
                    vec![whole_array_parameter(physical.clone(), KernelParameterAccess::ReadWrite).unwrap()],
                )
                .unwrap(),
                |(references, _)| {
                    if let Some(request) = reshape {
                        let shape = physical.shape().clone();
                        let operation = ReshapeOperation::new(shape.clone(), shape)
                            .with_output_sharding(request.then(|| Sharding::replicated(mesh.clone(), 1)));
                        let value = references[0].read()?;
                        let operation = ArrayIrOperation::Array(ArrayOperation::Reshape(operation));
                        let reshaped = references[0].context().bind(operation, vec![], std::slice::from_ref(&value))?;
                        let local = references[0].context().bind(ReferenceNewOperation::new(), vec![], &reshaped)?;
                        references[0].context().bind(ReferenceReadOperation::new(), vec![], &local)?;
                        references[0].write(&value)?;
                    }
                    Ok(())
                },
            )
            .unwrap();
            let body = kernel_program(&definition, vec![local.into()]).unwrap();
            let operation = ShardMapOperation::from_program(
                &body,
                vec![global.clone().into()],
                ShardMapBoundary::new(mesh, vec![sharding.clone()], vec![sharding], vec!["device".to_owned()]).unwrap(),
            )
            .unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(global.into());
            let region = builder.import_region(body.entry_region_ref());
            let outputs = builder
                .add_instruction(Operation::ShardMap(Box::new(operation)), vec![region], vec![input], None)
                .unwrap()
                .to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap();
            (body, program)
        };
        let (body, program) = build(None);
        let binding = binding(1);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected.to_string(),
            indoc! {"
                lambda %0:i32[4][sharding={mesh<['device'=2:manual]>, [{'device'}]}] .
                let %1:i32[4][sharding={mesh<['device'=2:manual]>, [{'device'}]}] = shard_map [
                    mesh=['device'=2:manual],
                    input_shardings=[{mesh<['device'=2:manual]>, [{'device'}]}],
                    output_shardings=[{mesh<['device'=2:manual]>, [{'device'}]}],
                    manual_axes=['device'],
                    global_input_types=[i32[4][sharding={mesh<['device'=2:manual]>, [{'device'}]}]],
                    global_output_types=[i32[4][sharding={mesh<['device'=2:manual]>, [{'device'}]}]],
                ] %0 [
                    body={
                        lambda %0:i32[2][sharding={mesh<['device'=2:manual]>, [{'device'}], varying_manual={'device'}}] .
                        let %1:i32[2][sharding={mesh<['device'=2:manual]>, [{'device'}], varying_manual={'device'}}] = custom_call [
                            target=ryft.test.aot,
                            ryft.kernel.schema=1,
                            ryft.kernel.semantic=\"301ecdb7ca666f3bac68bcd7a7e10ab81445a10e8ec791d9aa59227b0a133c21\",
                            ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                            input_output_alias=0->0,
                        ] %0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert!(matches!(
            select_kernels(&body, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));

        // An independently built equal program selects the same keyed custom call, so it reuses the same entry.
        let (_, again) = build(None);
        assert_eq!(
            select_kernels(&again, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap()
                .to_string(),
            selected.to_string(),
        );

        // A kernel body with a requested output sharding also has a key, which equal programs share and which differs
        // from the key of the same body without the request.
        let select = |reshape| {
            select_kernels(&build(reshape).1, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap()
                .to_string()
        };
        let requested = select(Some(true));
        assert_eq!(select(Some(true)), requested);
        assert_ne!(select(Some(false)), requested);
        assert_ne!(select(Some(false)), selected.to_string());
    }

    #[test]
    fn test_select_kernels_rejects_shared_region_called_outside_shard_map() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])]).unwrap();
        let global = ArrayType::new_static(DataType::I32, [4]).with_sharding(sharding.clone()).unwrap();
        let local = ArrayType::new_static(DataType::I32, [2])
            .with_sharding(sharding.clone().with_varying_manual_axes(["device"]).unwrap())
            .unwrap();
        let physical = ArrayType::new_static(DataType::I32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(physical, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |_| Ok(()),
        )
        .unwrap();
        let body = kernel_program(&definition, vec![local.clone().into()]).unwrap();
        let shard_map = ShardMapOperation::from_program(
            &body,
            vec![global.clone().into()],
            ShardMapBoundary::new(mesh, vec![sharding.clone()], vec![sharding], vec!["device".to_owned()]).unwrap(),
        )
        .unwrap();
        let binding = binding(1);
        for call_first in [false, true] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let global_input = builder.add_input(global.clone().into());
            let local_input = builder.add_input(local.clone().into());
            let shared = builder.import_region(body.entry_region_ref());
            let outputs = if call_first {
                let called = builder
                    .add_instruction(Operation::Call(CallOperation::new(0)), vec![shared], vec![local_input], None)
                    .unwrap()[0];
                let mapped = builder
                    .add_instruction(
                        Operation::ShardMap(Box::new(shard_map.clone())),
                        vec![shared],
                        vec![global_input],
                        None,
                    )
                    .unwrap()[0];
                vec![mapped, called]
            } else {
                let mapped = builder
                    .add_instruction(
                        Operation::ShardMap(Box::new(shard_map.clone())),
                        vec![shared],
                        vec![global_input],
                        None,
                    )
                    .unwrap()[0];
                let called = builder
                    .add_instruction(Operation::Call(CallOperation::new(0)), vec![shared], vec![local_input], None)
                    .unwrap()[0];
                vec![mapped, called]
            };
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap();
            assert!(matches!(
                select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts),
                Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
            ));
        }
    }

    #[test]
    fn test_select_kernels_rejects_cross_topology_shard_map_mismatch() {
        let outer_mesh = LogicalMesh::new(vec![
            MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("model", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let outer_sharding =
            Sharding::new(outer_mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])]).unwrap();
        let global = ArrayType::new_static(DataType::I32, [4]).with_sharding(outer_sharding.clone()).unwrap();
        let outer_local = ArrayType::new_static(DataType::I32, [2])
            .with_sharding(outer_sharding.clone().with_varying_manual_axes(["device"]).unwrap())
            .unwrap();

        // Same manual axis name and size (`'device'=2:manual`), but a different logical mesh topology.
        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let other_sharding = Sharding::new(other_mesh, vec![ShardingDimension::Sharded(vec!["device".to_owned()])])
            .unwrap()
            .with_varying_manual_axes(["device"])
            .unwrap();
        let other_local = ArrayType::new_static(DataType::I32, [2]).with_sharding(other_sharding).unwrap();
        let physical = ArrayType::new_static(DataType::I32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![whole_array_parameter(physical, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |_| Ok(()),
        )
        .unwrap();
        let inner = kernel_program(&definition, vec![other_local.clone().into()]).unwrap();

        let mut body_builder = ProgramBuilder::<Constant, Operation>::new();
        let carry = body_builder.add_input(outer_local.into());
        let other_value = body_builder
            .add_instruction(CustomCallOperation::new("ryft.test.other_mesh", vec![other_local]), vec![], vec![], None)
            .unwrap()[0];
        body_builder.splice_program(&inner, &[other_value]).unwrap();
        let body = body_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![carry], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let shard_map = ShardMapOperation::from_program(
            &body,
            vec![global.clone().into()],
            ShardMapBoundary::new(
                outer_mesh,
                vec![outer_sharding.clone()],
                vec![outer_sharding],
                vec!["device".to_owned()],
            )
            .unwrap(),
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(global.into());
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::ShardMap(Box::new(shard_map)), vec![region], vec![input], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message }) if message == unbound_kernel_axis_message(0, "device"),
        ));
    }

    #[test]
    fn test_select_kernels_preserves_call_and_rematerialization_regions() {
        let definition = differentiable_definition();
        let body = kernel_primal(&definition).unwrap();
        let scalar = body.input_types()[0].clone();
        let binding = binding(1);
        for (operation, expected) in [
            (
                Operation::Call(CallOperation::new(0)),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = call %0 [
                        callee={
                            lambda %0:f32[] .
                            let %1:f32[] = custom_call [
                                target=ryft.test.aot,
                                ryft.kernel.schema=1,
                                ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                                ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                input_output_alias=0->0,
                            ] %0
                            in (%1)
                        },
                    ]
                    in (%1)
                "},
            ),
            (
                Operation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = rematerialize %0 [
                        body={
                            lambda %0:f32[] .
                            let %1:f32[] = custom_call [
                                target=ryft.test.aot,
                                ryft.kernel.schema=1,
                                ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                                ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                input_output_alias=0->0,
                            ] %0
                            in (%1)
                        },
                    ]
                    in (%1)
                "},
            ),
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar.clone());
            let body = builder.import_region(body.entry_region_ref());
            let outputs = builder.add_instruction(operation.clone(), vec![body], vec![input], None).unwrap().to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap();
            let selected =
                select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                    .unwrap()
                    .unwrap();
            assert_eq!(selected.to_string(), expected.trim_end());
        }
    }

    #[test]
    fn test_select_kernels_preserves_condition_and_while_regions() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = body.input_types()[0].clone();
        let mut predicate = ProgramBuilder::<Constant, Operation>::new();
        predicate.add_input(scalar.clone());
        let result = predicate
            .add_instruction(ConstantOperation::new(CoreArray::scalar(true).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let predicate = predicate
            .build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let binding = binding(1);
        for (operation, expected) in [
            (
                Operation::Condition(ConditionOperation::new()),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:bool[] = constant [value=true]
                        %2:f32[] = condition %1 %0 [
                            true=^0={
                                lambda %0:f32[] .
                                let %1:f32[] = custom_call [
                                    target=ryft.test.aot,
                                    ryft.kernel.schema=1,
                                    ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                                    ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                    input_output_alias=0->0,
                                ] %0
                                in (%1)
                            },
                            false=^0,
                        ]
                    in (%2)
                "},
            ),
            (
                Operation::While(WhileOperation::new().with_iteration_bound(2).unwrap()),
                indoc! {"
                    lambda %0:f32[] .
                    let %1:f32[] = while [iteration_bound=2] %0 [
                        condition={
                            lambda %0:f32[] .
                            let %1:bool[] = constant [value=true]
                            in (%1)
                        },
                        body={
                            lambda %0:f32[] .
                            let %1:f32[] = custom_call [
                                target=ryft.test.aot,
                                ryft.kernel.schema=1,
                                ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                                ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                                input_output_alias=0->0,
                            ] %0
                            in (%1)
                        },
                    ]
                    in (%1)
                "},
            ),
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar.clone());
            let body_region = builder.import_region(body.entry_region_ref());
            let (regions, inputs) = if operation.name() == "condition" {
                let choice = builder
                    .add_instruction(ConstantOperation::new(CoreArray::scalar(true).unwrap()), vec![], vec![], None)
                    .unwrap()[0];
                (vec![body_region, body_region], vec![choice, input])
            } else {
                let predicate_region = builder.import_region(predicate.entry_region_ref());
                (vec![predicate_region, body_region], vec![input])
            };
            let outputs = builder.add_instruction(operation.clone(), regions, inputs, None).unwrap().to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap();
            let selected =
                select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                    .unwrap()
                    .unwrap();
            assert_eq!(selected.to_string(), expected.trim_end());
        }
    }

    #[test]
    fn test_select_kernels_preserves_scan_region() {
        let primal = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = primal.input_types()[0].clone();
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar.clone());
        let outputs = body.splice_program(&primal, &[carry]).unwrap();
        let body = body
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let carry = builder.add_input(scalar);
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, 3usize)), vec![region], vec![carry], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let binding = binding(1);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = scan [carry_count=1, iteration_count=3, reverse=false] %0 [
                    body={
                        lambda %0:i64[], %1:f32[] .
                        let %2:f32[] = custom_call [
                            target=ryft.test.aot,
                            ryft.kernel.schema=1,
                            ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                            ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                            input_output_alias=0->0,
                        ] %1
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_select_kernels_skips_zero_iteration_scan_body() {
        let primal = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = primal.input_types()[0].clone();
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar.clone());
        let outputs = body.splice_program(&primal, &[carry]).unwrap();
        let body = body
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let carry = builder.add_input(scalar);
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, 0usize)), vec![region], vec![carry], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(
            select_kernels(&program, None, &["fixture".to_owned()], LoweringRules::builtin(), || unreachable!(
                "execution facts should not be queried"
            ))
            .unwrap()
            .is_none(),
        );

        // A registered custom `scan` lowering rule can enter a zero-iteration scan body, so `select_kernels` visits
        // and selects kernels inside it instead of skipping the body.
        let custom_scan_rules =
            LoweringRules::default().with_rule(SCAN_OPERATION_NAME.to_string(), Arc::new(DefaultLoweringRule));
        let selected_custom_scan =
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], &custom_scan_rules, facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected_custom_scan.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = scan [carry_count=1, iteration_count=0, reverse=false] %0 [
                    body={
                        lambda %0:i64[], %1:f32[] .
                        let %2:f32[] = custom_call [
                            target=ryft.test.aot,
                            ryft.kernel.schema=1,
                            ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                            ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                            input_output_alias=0->0,
                        ] %1
                        in (%2)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_select_kernels_skips_replaced_composite_body_and_allows_reference_discharge() {
        struct RequiredSquareLoweringRule {
            platform: &'static str,
        }

        impl LoweringRule for RequiredSquareLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let input = context.input_values()[0];
                let location = context.location();
                let square = context.block().append_operation(stable_hlo::multiply(input, input, location)?)?;
                Ok(vec![square.result(0)?.as_ref()])
            }

            fn replacement(
                &self,
                key: &CompositeKey,
                input_types: &[Type],
                output_types: &[Type],
                target_platform: Option<&str>,
            ) -> Result<CompositeReplacement, Error> {
                let _ = (input_types, output_types);
                if key.version() == 1 && target_platform == Some(self.platform) {
                    Ok(CompositeReplacement::Required)
                } else {
                    Ok(CompositeReplacement::None)
                }
            }
        }

        let composite_name = "ryft.test.square";
        let scalar = ArrayType::scalar(DataType::F32);
        let scalar_type = Type::Array(scalar.clone());
        let fallback = Arc::new(kernel_primal(&square_definition()).unwrap());
        let named = NamedComposite::new(
            CompositeKey::new(composite_name.to_string(), 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone() * inputs[0].clone()]),
        );
        let composite_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::new("square").with_named_composite(named));

        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let sessions = [
            Session::builder()
                .client(client)
                .named_composite_lowering_rule(composite_name, SquareLoweringRule { platform: "cpu" })
                .build()
                .unwrap(),
            Session::builder()
                .client(client)
                .named_composite_lowering_rule(composite_name, RequiredSquareLoweringRule { platform: "cpu" })
                .build()
                .unwrap(),
        ];

        // A replaced composite whose fallback body stages a square kernel (carrying local `ref<f32[]>`) lowers on CPU
        // without a kernel compiler binding and emits the replacement multiply.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone());
        let fallback_region = builder.intern_callee(&fallback, None).unwrap();
        let output = builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(composite_rules.reference())),
                vec![fallback_region],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // Both optional and required replacements keep the composite's key across reference discharge of an unrelated
        // external reference, so its fallback kernel body stays omitted whether or not a compiler binding is supplied.
        let mut stateful_builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = stateful_builder.add_input(Type::Reference(ReferenceType::new(scalar.clone())));
        let value = stateful_builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference],
                None,
            )
            .unwrap()[0];
        let fallback_region = stateful_builder.intern_callee(&fallback, None).unwrap();
        let squared = stateful_builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(composite_rules.reference())),
                vec![fallback_region],
                vec![value],
                None,
            )
            .unwrap()[0];
        stateful_builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference, squared],
                None,
            )
            .unwrap();
        let stateful_program = stateful_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![squared], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let identity_adapter_binding = KernelCompilerBinding::new(
            CpuCompiler,
            CpuTarget,
            (),
            KernelSchedule::default(),
            Adapter("ryft.test.identity"),
            1,
        )
        .unwrap();

        for session in &sessions {
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            assert!(lowered.stable_hlo().contains("stablehlo.multiply"));
            assert!(!lowered.stable_hlo().contains("custom_call"));
            assert!(lowered.invocation().kernel_execution_facts().is_none());
            let compiled = session.compile_program(&lowered).unwrap();
            let input =
                Array::from_host_buffer(session, scalar.clone(), mesh.clone(), None, 3.0f32.to_ne_bytes()).unwrap();
            let outputs = session.execute(&compiled, vec![Value::Array(input)]).unwrap();
            assert_eq!(outputs.len(), 1);
            let Value::Array(output) = &outputs[0] else {
                panic!("expected an array output");
            };
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);

            for options in [
                CompilationOptions::new(mesh.clone()),
                CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(identity_adapter_binding.clone()),
            ] {
                let lowered_stateful = session.lower_program(&stateful_program, 0, &options).unwrap();
                assert!(lowered_stateful.stable_hlo().contains("stablehlo.multiply"));
                assert!(!lowered_stateful.stable_hlo().contains("@ryft.test.identity"));
                assert!(!lowered_stateful.stable_hlo().contains("custom_call"));
                assert!(lowered_stateful.invocation().kernel_execution_facts().is_none());
                assert_eq!(lowered_stateful.invocation().reference_states().len(), 1);
                assert_eq!(
                    lowered_stateful.invocation().reference_states()[0].source(),
                    ReferenceSource::Input { index: 0 },
                );
                assert_eq!(lowered_stateful.invocation().reference_states()[0].output_index(), Some(1));
                let compiled_stateful = session.compile_program(&lowered_stateful).unwrap();
                let reference = ArrayReference::new(
                    Array::from_host_buffer(session, scalar.clone(), mesh.clone(), None, 3.0f32.to_ne_bytes()).unwrap(),
                );
                let outputs = session
                    .execute(
                        &compiled_stateful,
                        vec![Value::Reference(Reference::new(reference.clone(), session.clone()))],
                    )
                    .unwrap();
                assert_eq!(outputs.len(), 1);
                let Value::Array(output) = &outputs[0] else {
                    panic!("expected an array output");
                };
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);
                assert_eq!(reference.read().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);
            }
        }

        // A replaced composite whose unused fallback body creates a local `ref<f32[]>` and passes it to a nested
        // `CompositeOperation` (which reference discharge rejects whenever it enters the fallback body) still lowers
        // and executes cleanly on CPU alongside an outer external reference because discharge skips omitted composite
        // bodies.
        let mut nested_body_builder = ProgramBuilder::<Constant, Operation>::new();
        let nested_reference = nested_body_builder.add_input(Type::Reference(ReferenceType::new(scalar.clone())));
        let nested_value = nested_body_builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![nested_reference],
                None,
            )
            .unwrap()[0];
        let nested_squared = nested_body_builder
            .add_instruction(MulOperation::<ArrayType>::new(), vec![], vec![nested_value, nested_value], None)
            .unwrap()[0];
        nested_body_builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![nested_reference, nested_squared],
                None,
            )
            .unwrap();
        let nested_body = Arc::new(
            nested_body_builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![nested_squared], vec![Placeholder], vec![Placeholder])
                .unwrap(),
        );
        let nested_rules = CustomRuleRegistration::new(CustomRuleDefinition::new("nested_ref_square"));

        let mut nested_fallback_builder = ProgramBuilder::<Constant, Operation>::new();
        let nested_fallback_input = nested_fallback_builder.add_input(scalar_type);
        let local_reference = nested_fallback_builder
            .add_instruction(
                Operation::ReferenceNew(ReferenceNewOperation::new()),
                vec![],
                vec![nested_fallback_input],
                None,
            )
            .unwrap()[0];
        let nested_region = nested_fallback_builder.intern_callee(&nested_body, None).unwrap();
        let nested_fallback_output = nested_fallback_builder
            .add_instruction(
                Operation::Composite(
                    CompositeOperation::new(nested_rules.reference()).with_non_differentiated_count(1).unwrap(),
                ),
                vec![nested_region],
                vec![local_reference],
                None,
            )
            .unwrap()[0];
        let nested_fallback = Arc::new(
            nested_fallback_builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![nested_fallback_output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap(),
        );

        let mut nested_stateful_builder = ProgramBuilder::<Constant, Operation>::new();
        let outer_reference = nested_stateful_builder.add_input(Type::Reference(ReferenceType::new(scalar.clone())));
        let outer_value = nested_stateful_builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![outer_reference],
                None,
            )
            .unwrap()[0];
        let nested_fallback_region = nested_stateful_builder.intern_callee(&nested_fallback, None).unwrap();
        let outer_squared = nested_stateful_builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(composite_rules.reference())),
                vec![nested_fallback_region],
                vec![outer_value],
                None,
            )
            .unwrap()[0];
        nested_stateful_builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![outer_reference, outer_squared],
                None,
            )
            .unwrap();
        let nested_stateful_program = nested_stateful_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![outer_squared], vec![Placeholder], vec![Placeholder])
            .unwrap();

        for session in &sessions {
            let lowered =
                session.lower_program(&nested_stateful_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            assert!(lowered.stable_hlo().contains("stablehlo.multiply"));
            assert!(!lowered.stable_hlo().contains("custom_call"));
            assert!(lowered.invocation().kernel_execution_facts().is_none());
            assert_eq!(lowered.invocation().reference_states().len(), 1);
            assert_eq!(lowered.invocation().reference_states()[0].source(), ReferenceSource::Input { index: 0 });
            assert_eq!(lowered.invocation().reference_states()[0].output_index(), Some(1));
            let compiled = session.compile_program(&lowered).unwrap();
            let reference = ArrayReference::new(
                Array::from_host_buffer(session, scalar.clone(), mesh.clone(), None, 3.0f32.to_ne_bytes()).unwrap(),
            );
            let outputs = session
                .execute(&compiled, vec![Value::Reference(Reference::new(reference.clone(), session.clone()))])
                .unwrap();
            assert_eq!(outputs.len(), 1);
            let Value::Array(output) = &outputs[0] else {
                panic!("expected an array output");
            };
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);
            assert_eq!(reference.read().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);
        }

        // Without the CPU replacement rule, the fallback body is emitted and reference discharge enters it and rejects
        // the nested composite receiving a reference input.
        let unreplaced_session = Session::builder().client(client).build().unwrap();
        assert!(matches!(
            unreplaced_session.lower_program(&nested_stateful_program, 0, &CompilationOptions::new(mesh.clone())),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message == "`composite` `nested_ref_square` cannot discharge the reference state of its input \
                        0, because its rules receive non-differentiated reference inputs by identity and cannot \
                        thread their state explicitly; pass reference-free inputs or discharge external references \
                        first",
            ),
        ));

        // A zero-iteration scan whose carry comes from an external reference read also skips its unused body during
        // reference discharge, preserving the zero-iteration carry and empty stacked output without entering a nested
        // composite receiving a local reference inside the dead scan body.
        let mut zero_scan_body_builder = ProgramBuilder::<Constant, Operation>::new();
        let _scan_index = zero_scan_body_builder.add_input(Type::Array(ArrayType::scalar(DataType::I64)));
        let scan_carry = zero_scan_body_builder.add_input(Type::Array(scalar.clone()));
        let scan_local_ref = zero_scan_body_builder
            .add_instruction(ReferenceNewOperation::<ArrayType, Type>::new(), vec![], vec![scan_carry], None)
            .unwrap()[0];
        let scan_nested_region = zero_scan_body_builder.intern_callee(&nested_body, None).unwrap();
        let scan_squared = zero_scan_body_builder
            .add_instruction(
                Operation::Composite(
                    CompositeOperation::new(nested_rules.reference()).with_non_differentiated_count(1).unwrap(),
                ),
                vec![scan_nested_region],
                vec![scan_local_ref],
                None,
            )
            .unwrap()[0];
        let zero_scan_body = Arc::new(
            zero_scan_body_builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![scan_squared, scan_squared],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder, Placeholder],
                )
                .unwrap(),
        );
        let mut zero_scan_builder = ProgramBuilder::<Constant, Operation>::new();
        let scan_outer_ref = zero_scan_builder.add_input(Type::Reference(ReferenceType::new(scalar.clone())));
        let scan_outer_value = zero_scan_builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![scan_outer_ref],
                None,
            )
            .unwrap()[0];
        let zero_scan_region = zero_scan_builder.intern_callee(&zero_scan_body, None).unwrap();
        let zero_scan_outputs = zero_scan_builder
            .add_instruction(
                Operation::Scan(ScanOperation::new(1, 0usize)),
                vec![zero_scan_region],
                vec![scan_outer_value],
                None,
            )
            .unwrap()
            .to_vec();
        zero_scan_builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![scan_outer_ref, zero_scan_outputs[0]],
                None,
            )
            .unwrap();
        let zero_scan_program = zero_scan_builder
            .build::<Vec<Constant>, Vec<Constant>>(zero_scan_outputs, vec![Placeholder], vec![Placeholder, Placeholder])
            .unwrap();
        let lowered_zero_scan = unreplaced_session
            .lower_program(&zero_scan_program, 0, &CompilationOptions::new(mesh.clone()))
            .unwrap();
        assert_eq!(lowered_zero_scan.invocation().reference_states().len(), 1);
        let compiled_zero_scan = unreplaced_session.compile_program(&lowered_zero_scan).unwrap();
        let scan_reference = ArrayReference::new(
            Array::from_host_buffer(&unreplaced_session, scalar.clone(), mesh.clone(), None, 3.0f32.to_ne_bytes())
                .unwrap(),
        );
        let scan_outputs = unreplaced_session
            .execute(
                &compiled_zero_scan,
                vec![Value::Reference(Reference::new(scan_reference.clone(), unreplaced_session.clone()))],
            )
            .unwrap();
        assert_eq!(scan_outputs.len(), 2);
        let Value::Array(scan_carry_output) = &scan_outputs[0] else {
            panic!("expected an array carry output");
        };
        let Value::Array(scan_stacked_output) = &scan_outputs[1] else {
            panic!("expected an array stacked output");
        };
        assert_eq!(scan_carry_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0f32]);
        assert_eq!(scan_stacked_output.r#type().data_type(), DataType::F32);
        assert_eq!(scan_stacked_output.r#type().static_dimensions().unwrap(), vec![0]);
        assert!(scan_stacked_output.copy_to_host().unwrap().elements::<f32>().unwrap().is_empty());
        assert_eq!(scan_reference.read().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0f32]);

        // A composite rule that supplies a replacement for an unspecified platform (`None`) and `"cuda"` while falling
        // back to the attached kernel body on `"cpu"` selects the CPU fallback kernel when targeting `["cpu"]`, omits
        // the body without querying facts when targeting `["cuda"]`, and selects the fallback when targeting
        // `["cpu", "cuda"]`.
        struct NonCpuSquareLoweringRule;

        impl LoweringRule for NonCpuSquareLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let input = context.input_values()[0];
                let location = context.location();
                let square = context.block().append_operation(stable_hlo::multiply(input, input, location)?)?;
                Ok(vec![square.result(0)?.as_ref()])
            }

            fn replacement(
                &self,
                key: &CompositeKey,
                input_types: &[Type],
                output_types: &[Type],
                target_platform: Option<&str>,
            ) -> Result<CompositeReplacement, Error> {
                let _ = (input_types, output_types);
                if key.version() == 1 && target_platform != Some("cpu") {
                    Ok(CompositeReplacement::Optional)
                } else {
                    Ok(CompositeReplacement::None)
                }
            }
        }

        let non_cpu_session = Session::builder()
            .client(client)
            .named_composite_lowering_rule(composite_name, NonCpuSquareLoweringRule)
            .build()
            .unwrap();
        let cpu_facts = || {
            let target = non_cpu_session.target().unwrap();
            KernelExecutionFacts::from_target(target, &mesh)
        };
        assert!(
            select_kernels(
                &program,
                Some(&identity_adapter_binding),
                &["cpu".to_owned()],
                non_cpu_session.lowering_rules(),
                cpu_facts,
            )
            .unwrap()
            .is_some(),
        );
        assert!(
            select_kernels(&program, None, &["cuda".to_owned()], non_cpu_session.lowering_rules(), || unreachable!(
                "replaced export platform should not query execution facts"
            ),)
            .unwrap()
            .is_none(),
        );
        assert!(
            select_kernels(
                &program,
                Some(&identity_adapter_binding),
                &["cpu".to_owned(), "cuda".to_owned()],
                non_cpu_session.lowering_rules(),
                cpu_facts,
            )
            .unwrap()
            .is_some(),
        );

        // By contrast, an external reference paired with a `stage_kernel_with_vjp` call keeps its dormant `forward`
        // rule's unselected `kernel_call` (with local `ref<f32[]>`) intact through partial discharge and lowers
        // cleanly.
        let forward = kernel_primal(&differentiable_definition()).unwrap();
        let mut backward = ProgramBuilder::<Constant, Operation>::new();
        let cotangent = backward.add_input(Type::Array(scalar.clone()));
        let backward = backward
            .build::<Vec<Constant>, Vec<Constant>>(vec![cotangent], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let (_, vjp_program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                stage_kernel_with_vjp(inputs[0].context(), &differentiable_definition(), &forward, &backward, &inputs)
            },
            vec![Type::Array(scalar.clone())],
        )
        .unwrap();
        let mut vjp_stateful_builder = ProgramBuilder::<Constant, Operation>::new();
        let vjp_reference = vjp_stateful_builder.add_input(Type::Reference(ReferenceType::new(scalar)));
        let vjp_value = vjp_stateful_builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![vjp_reference],
                None,
            )
            .unwrap()[0];
        let vjp_outputs = vjp_stateful_builder.splice_program(&vjp_program, &[vjp_value]).unwrap();
        vjp_stateful_builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![vjp_reference, vjp_outputs[0]],
                None,
            )
            .unwrap();
        let vjp_stateful_program = vjp_stateful_builder
            .build::<Vec<Constant>, Vec<Constant>>(vjp_outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered_vjp_stateful = sessions[0]
            .lower_program(
                &vjp_stateful_program,
                0,
                &CompilationOptions::new(mesh).with_kernel_compiler_binding(identity_adapter_binding),
            )
            .unwrap();
        assert!(lowered_vjp_stateful.stable_hlo().contains("@ryft.test.identity"));
        assert_eq!(lowered_vjp_stateful.invocation().reference_states().len(), 1);
    }

    #[test]
    fn test_select_kernels_respects_explicit_target_platforms() {
        let composite_name = "ryft.test.cuda_only_square";
        let definition = square_definition();
        let scalar_type = definition.operation().input_types()[0].clone();
        let named = NamedComposite::new(
            CompositeKey::new(composite_name.to_string(), 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone() * inputs[0].clone()]),
        );
        let composite_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::new("cuda_only_square").with_named_composite(named));

        let client = cpu_client(1);
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let session = Session::builder()
            .client(client)
            .named_composite_lowering_rule(composite_name, SquareLoweringRule { platform: "cuda" })
            .build()
            .unwrap();
        let staged = StagedProgram::<Session>::stage(
            |_, _, inputs| {
                Ok(stage_kernel_with_rules(inputs[0].context(), &definition, composite_rules.reference(), &inputs)?)
            },
            vec![],
            vec![scalar_type],
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let program = staged.lifted_program().unwrap();
        let cuda_only = ["cuda".to_string()];
        let cpu_and_cuda = ["cpu".to_string(), "cuda".to_string()];
        let rules = LoweringRules::default()
            .with_named_composite_rule(composite_name.to_string(), Arc::new(SquareLoweringRule { platform: "cuda" }));

        // Passing no target platforms is rejected before querying execution facts.
        assert!(matches!(
            select_kernels(&program, Some(&binding(1)), &[], &rules, || unreachable!(
                "execution facts should not be queried without target platforms",
            )),
            Err(KernelCallError::Invalid { message })
                if message == "kernel selection requires at least one target platform",
        ));

        // Targeting only `"cuda"` skips the fallback kernel without requiring a binding or querying execution facts,
        // even when lowered on a CPU session with no kernel compiler binding.
        assert!(
            select_kernels(&program, None, &cuda_only, &rules, || unreachable!(
                "execution facts should not be queried",
            ))
            .unwrap()
            .is_none(),
        );
        let lowered_cuda = session.lower_staged_program(&staged, Some(&cuda_only)).unwrap();
        assert!(lowered_cuda.stable_hlo().contains("stablehlo.multiply"));
        assert!(!lowered_cuda.stable_hlo().contains("custom_call"));
        assert!(lowered_cuda.invocation().kernel_execution_facts().is_none());

        // Targeting both `"cpu"` and `"cuda"` still needs the fallback kernel on `"cpu"`, so selection demands a
        // compiler binding and selects the fallback kernel once one is provided.
        assert!(matches!(
            select_kernels(&program, None, &cpu_and_cuda, &rules, || unreachable!(
                "execution facts should not be queried without a binding",
            )),
            Err(KernelCallError::Invalid { message })
                if message == "kernel call has no explicitly enabled XLA compiler binding",
        ));
        assert!(matches!(
            session.lower_staged_program(&staged, Some(&cpu_and_cuda)),
            Err(Error::KernelCall(KernelCallError::Invalid { message }))
                if message == "kernel call has no explicitly enabled XLA compiler binding",
        ));
        let selected = select_kernels(&program, Some(&binding(1)), &cpu_and_cuda, &rules, facts).unwrap().unwrap();
        assert!(selected.to_string().contains("target=ryft.test.aot"));
    }

    #[test]
    fn test_select_kernels_preserves_external_reference_order() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let Type::Array(scalar) = body.input_types()[0].clone() else {
            panic!("expected an array");
        };
        let reference_type = Type::Reference(ReferenceType::new(scalar));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(reference_type);
        let value = builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference],
                None,
            )
            .unwrap()[0];
        let outputs = builder.splice_program(&body, &[value]).unwrap();
        builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference, outputs[0]],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let binding = binding(1);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected.to_string(),
            indoc! {"
                lambda %0:ref<f32[]> .
                let %1:f32[] = reference_read %0
                    %2:f32[] = custom_call [
                        target=ryft.test.aot,
                        ryft.kernel.schema=1,
                        ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                        ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                        input_output_alias=0->0,
                    ] %1
                    () = reference_write %0 %2
                in (%2)
            "}
            .trim_end(),
        );
        assert!(selected.effects().classes().contains(EffectClass::OrderedState));
    }

    #[test]
    fn test_select_kernels_preserves_memory_transfers() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let Type::Array(scalar) = body.input_types()[0].clone() else {
            panic!("expected an array");
        };
        let host = scalar.with_memory(Memory::Host { pinned: true });
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(Type::Array(host));
        let device = builder
            .add_instruction(TransferToMemoryOperation::new(Memory::Device), vec![], vec![input], None)
            .unwrap()[0];
        let result = builder.splice_program(&body, &[device]).unwrap()[0];
        let output = builder
            .add_instruction(TransferToMemoryOperation::new(Memory::Host { pinned: true }), vec![], vec![result], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let binding = binding(1);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            selected.to_string(),
            indoc! {"
                lambda %0:f32[]@Host[Pinned] .
                let %1:f32[] = transfer_to_memory [destination=Device] %0
                    %2:f32[] = custom_call [
                        target=ryft.test.aot,
                        ryft.kernel.schema=1,
                        ryft.kernel.semantic=\"59fa821c8e64b747f445acef6a9b04f061cd9982ea99c51b508f59bad87bdfd9\",
                        ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                        input_output_alias=0->0,
                    ] %1
                    %3:f32[]@Host[Pinned] = transfer_to_memory [destination=Host[Pinned]] %2
                in (%3)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_select_kernels_missing_binding() {
        assert!(matches!(
            select_kernels(&program(), None, &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel call has no explicitly enabled XLA compiler binding",
        ));
    }

    #[test]
    fn test_select_kernels_rejects_unselected_kernel_operation() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = body.input_types()[0].clone();

        // A stray non-`Call` kernel operation is rejected even when the program contains no `kernel_call`.
        let mut stray_builder = ProgramBuilder::<Constant, Operation>::new();
        let stray_input = stray_builder.add_input(scalar.clone());
        let stray_output = stray_builder
            .add_instruction(
                Operation::Kernel(KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Portable(
                    ArrayOperation::<CoreArray>::Add(AddOperation::<ArrayType>::new()).into(),
                ))),
                vec![],
                vec![stray_input, stray_input],
                None,
            )
            .unwrap()[0];
        let stray_only = stray_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![stray_output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            select_kernels(&stray_only, None, &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel operation `add` remains outside a selected kernel call",
        ));

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar.clone());
        let outputs = builder.splice_program(&body, &[input]).unwrap();
        let doubled = builder
            .add_instruction(
                Operation::Kernel(KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Portable(
                    ArrayOperation::<CoreArray>::Add(AddOperation::<ArrayType>::new()).into(),
                ))),
                vec![],
                vec![outputs[0], outputs[0]],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel operation `add` remains outside a selected kernel call",
        ));

        // Lowering emits nothing of the body of a scan that admits no iteration (refer to `omits_regions`), so
        // selection skips it cleanly, while the same operation is rejected in the body of a scan that iterates.
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar.clone());
        let outputs = body.splice_program(&program, &[carry]).unwrap();
        let body = body
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let scan = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let carry = builder.add_input(scalar.clone());
            let region = builder.import_region(body.entry_region_ref());
            let outputs = builder
                .add_instruction(Operation::Scan(ScanOperation::new(1, length)), vec![region], vec![carry], None)
                .unwrap()
                .to_vec();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        assert!(
            select_kernels(&scan(0), None, &["fixture".to_owned()], LoweringRules::builtin(), || unreachable!(
                "execution facts should not be queried"
            ))
            .unwrap()
            .is_none(),
        );
        assert!(matches!(
            select_kernels(&scan(1), Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel operation `add` remains outside a selected kernel call",
        ));
    }

    #[test]
    fn test_select_kernels_admission_failure() {
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(false),
            1,
            KernelSchedule::default(),
            Adapter("ryft.test.selected"),
            1,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program(), Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::Compiler(error))
                if error.to_string() == "kernel compiler is unavailable: fixture target unavailable",
        ));
    }

    #[test]
    fn test_select_kernels_compiler_failure_does_not_poison_later_selection() {
        let program = program();
        let original = program.to_string();
        let failing = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget(true),
            u32::MAX,
            KernelSchedule::default(),
            Adapter("fixture"),
            1,
        )
        .unwrap();
        let successful = binding(1);
        let failure =
            select_kernels(&program, Some(&failing), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap_err();
        assert!(matches!(&failure, KernelCallError::Compiler(error) if error.to_string() == "fixture compiler failed"));
        assert_eq!(failure.source().unwrap().to_string(), "fixture compiler failed");
        assert_eq!(program.to_string(), original);
        let first =
            select_kernels(&program, Some(&successful), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        let second =
            select_kernels(&program, Some(&successful), &["fixture".to_owned()], LoweringRules::builtin(), facts)
                .unwrap()
                .unwrap();
        assert_eq!(
            first.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = custom_call [
                    target=ryft.test.aot,
                    ryft.kernel.schema=1,
                    ryft.kernel.semantic=\"df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d\",
                    ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
                    input_output_alias=0->0,
                ] %0
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(second.to_string(), first.to_string());
        assert!(first.effects().classes().is_empty());
    }

    #[test]
    fn test_select_kernels_revalidates_current_body_effects() {
        let program = program();
        let regions = program
            .regions()
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let mut instructions = region.instructions().to_vec();
                if index == 0 {
                    instructions.push(Instruction::new(
                        Operation::Kernel(KernelOperation::new(
                            PortableKernelOperation::<NoKernelExtension>::Portable(
                                ArrayOperation::<CoreArray>::CustomCall(
                                    CustomCallOperation::new("test.external", vec![])
                                        .with_effect_class(EffectClass::OrderedIo),
                                )
                                .into(),
                            ),
                        )),
                        vec![],
                        vec![],
                        vec![],
                    ));
                }
                Region::new(
                    region.atoms().to_vec(),
                    region.input_ids().to_vec(),
                    region.output_ids().to_vec(),
                    instructions,
                )
            })
            .collect();
        let changed = Program::new(vec![Placeholder], vec![Placeholder], regions, program.entry()).unwrap();
        let binding = binding(1);
        assert!(matches!(
            select_kernels(&changed, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), facts),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
        ));
    }

    #[test]
    fn test_stage_body() {
        let definition = crate::kernels::tests::definition();
        let body = stage_body(&definition).unwrap();
        assert_eq!(
            body.to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = reference_read %0
                    () = reference_write %0 %1
                in ()
            "}
            .trim_end(),
        );
        let restored = definition_from_body(definition.operation(), body.entry_region_ref()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(restored.body().effects().classes(), definition.body().effects().classes());
    }

    #[test]
    fn test_stage_body_materializes_array_literals() {
        let operation = crate::kernels::tests::definition().operation().clone();
        let mut builder = CoreProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        let reference = builder.add_input(operation.body_input_types()[0].clone());
        let explicit = builder
            .add_instruction(
                PortableKernelOperation::Portable(
                    ArrayOperation::Constant(ConstantOperation::new(CoreArray::scalar(2i32).unwrap())).into(),
                ),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let literal = builder.add_constant(ArrayIrValue::Array(CoreArray::scalar(40i32).unwrap()));
        let sum = builder
            .add_instruction(
                PortableKernelOperation::Portable(ArrayOperation::Add(AddOperation::<ArrayType>::new()).into()),
                vec![],
                vec![literal, explicit],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference, sum],
                None,
            )
            .unwrap();
        let definition =
            KernelDefinition::new(operation, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = constant [value=2]
                    %2:i32[] = const 40
                    %3:i32[] = add %2 %1
                    () = reference_write %0 %3
                in ()
            "}
            .trim_end(),
        );
        let staged = stage_body(&definition).unwrap();
        assert_eq!(
            staged.to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = constant [value=2]
                    %2:i32[] = constant [value=40]
                    %3:i32[] = add %2 %1
                    () = reference_write %0 %3
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(staged.instructions()[0].outputs(), &[literal]);
        let restored = definition_from_body(definition.operation(), staged.entry_region_ref()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(restored.body().to_string(), definition.body().to_string());
        let portable = KernelDefinition::new(
            restored.operation().clone(),
            restored
                .body()
                .map_operations(|operation| operation.clone().map_extension(NoKernelExtension::try_from))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            portable.interpret(vec![CoreArray::scalar(0i32).unwrap()], 1).unwrap(),
            vec![CoreArray::scalar(42i32).unwrap()],
        );
    }

    #[test]
    fn test_definition_from_body_rejects_unreconstructible_operations() {
        let definition = crate::kernels::tests::definition();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let output = builder
            .add_instruction(ArrayOperation::Add(AddOperation::<ArrayType>::new()), vec![], vec![input, input], None)
            .unwrap()[0];
        let body = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            definition_from_body(definition.operation(), body.entry_region_ref()),
            Err(KernelError::Program(ProgramError::MalformedProgram(message)))
                if message == "operation `add` of the XLA family has no kernel reconstruction",
        ));
    }
}
