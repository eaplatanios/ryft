//! Kernel staging, program transformation rules, and compiler selection for XLA.
//!
//! This module carries portable and extended kernels inside XLA's [`Operation`] family until lowering selects
//! a concrete compiler and custom call adapter.
//!
//!   - [`KernelExtension`] erases compiler-specific extension families while forwarding every core, reference access,
//!     and kernel extension contract and preserving family identity for [`KernelExtension::downcast`].
//!   - [`KernelOperation`] wraps canonical kernel operations so attached kernel bodies stay visible to effect,
//!     reference, partial evaluation, and batching passes, including per-device `shard_map` batching when a batch axis
//!     is sharded outside enclosing manual regions.
//!   - [`KernelCallContext`] binds portable and extended kernels. [`KernelStagingContext`] stages peer communication
//!     around a local call or attaches explicit derivative rules or a pure fallback to a call.
//!   - [`KernelDeviceFacts`], [`KernelExecutionFacts`], [`KernelTarget`], and [`KernelCompilerBinding`] join live PJRT
//!     device and plugin facts with an explicitly chosen compiler and [`KernelCustomCallAdapter`]. Before lowering,
//!     Ryft uses this binding to replace reachable kernel calls with verified XLA custom calls.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::fmt::{Debug, Display, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde_json::{Value as JsonValue, json};

use ryft_core::macros::{check_builders, check_count};
use ryft_core::{
    Array, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrValue, ArrayOperation, ArrayReferenceTransform, ArrayType, Atom,
    AtomId, AttachedRegions, AxisIndex, BatchAxis, BatchableOperation, BatchingContext, BatchingDriver, BatchingError,
    Cast, CollectiveOptions, Compare, CompositeJvpRule, CompositeOperation, ConstantOperation, Context,
    CotangentAccumulator, CustomCallOperation, CustomRuleSource, DataType, DeviceMesh, DifferentiableOperation,
    DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual, DifferentiationError,
    DifferentiationPolicy, DifferentiationRule, DimensionValue, DimensionVariable, DiskCache, Domain,
    DynamicUpdateSlice, EffectClass, EffectClasses, Effects, ElementwiseDerivativeAlignment, Fill, FlatProgram,
    InputRegionProvenance, Instruction, InterpretableOperation, InterpretationDriver, LogicalMesh, MaybeZero,
    MeshAxisType, MeshContext, NamedAxes, NamedAxis, Operation as CoreOperation, OperationBoundaryPruning,
    OperationFoldOutput, OperationProvider, OutputRegionProvenance, ParallelAllGather, ParallelAllGatherOutputVariance,
    ParallelPermute, ParallelReduce, ParallelReduceOperation, PartialEvaluationContext, PartialEvaluationDriver,
    PartialEvaluationValue, PartialValue, PartiallyEvaluatableOperation, Placeholder, Program, ProgramBuilder,
    ProgramError, Provenance, RecursiveBatchingDriver, ReductionKind, ReferenceAccessDescriptor, ReferenceAccessMode,
    ReferenceAccessOperation, ReferenceDischargeContext, ReferenceDischargeDriver, ReferenceDischargePolicy,
    ReferenceDischargeValue, ReferenceDischargeableOperation, ReferencePlacement, Region, RegionArena, RegionDataFlow,
    RegionId, RegionInterface, RegionLiveness, RegionRef, RegionRole, RegionSlot, Reshape, Select, ShardMapBoundary,
    ShardMapOperation, Sharding, ShardingDimension, Slice, StagingContext, Tracer, TracingContext,
    TransposableOperation, TranspositionContext, TranspositionDriver, Type as CoreType, TypeError,
    TypeIdentityRenaming, Typed, TypedProgram, Value, ValueProjection, ZeroOperation,
};
use ryft_kernels::{
    KernelBatch, KernelCall, KernelCallContext, KernelCallOperation, KernelCallOperationFamily, KernelCompiler,
    KernelCompilerReport, KernelDefinition, KernelEffects, KernelError, KernelExecutionKey,
    KernelExtension as PortableKernelExtension, KernelExtensionMemorySemantics,
    KernelOperation as PortableKernelOperation, KernelParameterAccess, KernelReferenceSlice, KernelSchedule,
    KernelTransformError, NoKernelExtension, PeerBinding, PeerBuffer, PeerKernel, PeerProtocol,
};
use ryft_mlir::ValueRef;
use ryft_pjrt::{Value as PjrtValue, Version as PjrtVersion};

use crate::compilation::authentication::CacheKey;
use crate::kernels::caching::KernelArtifact;
use crate::kernels::tuning::SharedKernelCompiler;
use crate::kernels::{
    CustomCallOperationKernelExtension, KernelCallError, KernelCallKey, KernelCustomCallAdapter,
    PEER_COLLECTIVE_OUTPUTS_ATTRIBUTE, PEER_COUNTERS_ATTRIBUTE, VerifiedKernelCompilationExtension, loop_configuration,
    placed_custom_call, unbound_kernel_axis_message, validate_kernel_input_sharding,
};
use crate::lowering::programs::{CallTraversal, RegionLoweringExtension};
use crate::lowering::rules::LoweringRules;
use crate::{
    Array as XlaArray, Constant, CustomCallOperationExtension, Error, LowerableOperation, LoweringContext,
    LoweringError, Operation, ProgramLoweringOperation, RuntimeProvider, Session, Target, Type, Value as XlaValue,
};

/// Kernel extension operation from any compiler, carried by XLA staging until explicit compiler selection.
///
/// Portable operations remain ordinary [`ryft_kernels::KernelOperation`] variants. This carrier erases the family of an
/// extension operation (i.e., the type that implements [`ryft_kernels::KernelExtension`] for a compiler), so the XLA
/// operation family can hold extensions from any compiler. It forwards the operation's contracts, and two carriers
/// compare equal only when they hold equal operations of the same family. A [`KernelCompilerBinding`] recovers the
/// family of its compiler with [`Self::downcast`] and rejects every other one.
///
/// To use a family with [`KernelCallContext::call_kernel`] and [`KernelCompilerBinding::new_with_extensions`],
/// implement `From<Family> for KernelExtension` with [`Self::new`] and `TryFrom<KernelExtension> for Family` with
/// [`Self::downcast`].
#[derive(Clone, Debug)]
pub struct KernelExtension(Arc<dyn ErasedKernelExtension>);

impl KernelExtension {
    /// Creates a new [`KernelExtension`] that holds the provided extension `operation` of a compiler extension family.
    #[inline]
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
    #[inline]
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
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.erased_eq(other.0.as_any())
    }
}

impl Eq for KernelExtension {}

impl Hash for KernelExtension {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.erased_hash(state);
    }
}

impl Display for KernelExtension {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl ReferenceAccessOperation for KernelExtension {
    type Transform = ArrayReferenceTransform;

    #[inline]
    fn base_input_count(&self) -> usize {
        self.0.erased_base_input_count()
    }

    #[inline]
    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        self.0.erased_reference_access_descriptor(input_index)
    }

    #[inline]
    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        self.0.erased_with_reference_access_transforms(input_index, transforms)
    }
}

impl PortableKernelExtension for KernelExtension {
    #[inline]
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        self.0.erased_semantic_key(identity)
    }

    #[inline]
    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        self.0.erased_memory_semantics()
    }

    #[inline]
    fn read_condition_input(&self) -> Option<usize> {
        self.0.erased_read_condition_input()
    }

    #[inline]
    fn reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
        self.0.erased_reference_slice(input_index)
    }

    #[inline]
    fn replay_cost(&self) -> Option<usize> {
        self.0.erased_replay_cost()
    }
}

impl CoreOperation for KernelExtension {
    type Type = Type;

    #[inline]
    fn name(&self) -> &'static str {
        self.0.erased_name()
    }

    #[inline]
    fn defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.0.erased_defined_type_identities()
    }

    #[inline]
    fn region_slots(&self) -> &'static [RegionSlot] {
        self.0.erased_region_slots()
    }

    #[inline]
    fn validate_region_interfaces(&self, region_interfaces: &[RegionInterface<Type>]) -> Result<(), ProgramError> {
        self.0.erased_validate_region_interfaces(region_interfaces)
    }

    #[inline]
    fn infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.0.erased_infer_region_input_types(input_types, region_interfaces)
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.0.erased_infer_output_types(input_types, region_interfaces)
    }

    #[inline]
    fn fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.0.erased_fold(input_types, region_interfaces)
    }

    #[inline]
    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.0.erased_input_region_provenance(region_index, input_index)
    }

    #[inline]
    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.0.erased_output_region_provenance(output_index)
    }

    #[inline]
    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        self.0.erased_region_data_flow()
    }

    #[inline]
    fn prune_boundary(
        &self,
        input_types: &[Self::Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        self.0.erased_prune_boundary(input_types, used_outputs, regions)
    }

    #[inline]
    fn is_zero(&self, output_index: usize) -> bool {
        self.0.erased_is_zero(output_index)
    }

    #[inline]
    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.0.erased_region_capture_input_count(region_index)
    }

    #[inline]
    fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.0.erased_reference_output_identity_input(output_index)
    }

    #[inline]
    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        self.0.erased_allows_reference_access_through_region_input(region_index, mode)
    }

    #[inline]
    fn defers_reference_discharge(&self) -> bool {
        self.0.erased_defers_reference_discharge()
    }

    #[inline]
    fn requires_fresh_storage(&self) -> bool {
        self.0.erased_requires_fresh_storage()
    }

    #[inline]
    fn effects(&self) -> Cow<'_, Effects> {
        self.0.erased_effects()
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        self.0.erased_rename_type_identities(renaming)
    }

    #[inline]
    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.0.erased_render(formatter, indentation)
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

/// Canonical kernel operation retained inside the XLA operation family until explicit compiler selection.
///
/// The payload contains only the operation metadata and, for a native peer call, its communication protocol.
/// [`Self::operation`] does not expose the protocol. The computations of the operation remain ordinary attached regions
/// of the XLA program, so effect, reference, identity, and structural validation continue to inspect the actual current
/// body. Differentiation derives new kernels from the body and stages calls to them.
/// [`KernelStagingContext`](KernelStagingContext#automatic-derivatives) describes these calls. Reference discharge
/// replays a kernel call over value inputs with its local body region intact, so unselected calls in dormant custom
/// rules survive outer reference discharge, while rejecting individual kernel body instructions.
/// [`Operation::region_data_flow`](ryft_core::Operation::region_data_flow) forwards the payload's
/// declaration unchanged, including custom rules and opaque carriers that publish references.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelOperation {
    /// Canonical kernel instruction.
    operation: PortableKernelOperation<KernelExtension>,

    /// Protocol of a native peer call, whose remote inputs hold their local sources until the runtime maps them.
    peers: Option<Arc<PeerKernelCall>>,
}

impl KernelOperation {
    /// Wraps a canonical kernel instruction without changing its semantic contract.
    #[inline]
    pub fn new<Extension>(operation: PortableKernelOperation<Extension>) -> Self
    where
        Extension: PortableKernelExtension + Into<KernelExtension>,
    {
        Self::from(operation)
    }

    /// Wraps a [`KernelCallOperation`] in a [`KernelOperation`].
    #[inline]
    fn call(operation: KernelCallOperation) -> Self {
        Self { operation: PortableKernelOperation::Call(operation), peers: None }
    }

    /// Returns the canonical operation metadata. Computations belong to the containing instruction's regions.
    #[inline]
    pub fn operation(&self) -> &PortableKernelOperation<KernelExtension> {
        &self.operation
    }

    /// Returns the call that the differentiation and transposition rules apply to. They reject an instruction of a
    /// kernel body and a native peer call, whose protocol a derived kernel would not preserve.
    fn differentiable_call(&self) -> Result<&KernelCallOperation, DifferentiationError> {
        let PortableKernelOperation::Call(call) = &self.operation else {
            return Err(ProgramError::UnsupportedOperation {
                message: format!("kernel operation `{}` must be differentiated through its complete call", self.name()),
            }
            .into());
        };

        if self.peers.is_some() {
            return Err(ProgramError::UnsupportedOperation {
                message: "native peer calls require an explicit kernel derivative".to_owned(),
            }
            .into());
        }

        Ok(call)
    }
}

impl Display for KernelOperation {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl<Extension: PortableKernelExtension + Into<KernelExtension>> From<PortableKernelOperation<Extension>>
    for KernelOperation
{
    #[inline]
    fn from(operation: PortableKernelOperation<Extension>) -> Self {
        // Widening an extension family into `KernelExtension` is infallible.
        Self { operation: operation.map_extension(|extension| Ok(extension.into())).unwrap(), peers: None }
    }
}

impl CoreOperation for KernelOperation {
    type Type = Type;

    #[inline]
    fn name(&self) -> &'static str {
        self.operation.name()
    }

    #[inline]
    fn defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.operation.defined_type_identities()
    }

    #[inline]
    fn region_slots(&self) -> &'static [RegionSlot] {
        self.operation.region_slots()
    }

    #[inline]
    fn validate_region_interfaces(&self, region_interfaces: &[RegionInterface<Type>]) -> Result<(), ProgramError> {
        self.operation.validate_region_interfaces(region_interfaces)
    }

    #[inline]
    fn infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.operation.infer_region_input_types(input_types, region_interfaces)
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.operation.infer_output_types(input_types, region_interfaces)
    }

    #[inline]
    fn fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.operation.fold(input_types, region_interfaces)
    }

    #[inline]
    fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.operation.input_region_provenance(region_index, input_index)
    }

    #[inline]
    fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.operation.output_region_provenance(output_index)
    }

    #[inline]
    fn region_data_flow(&self) -> RegionDataFlow<'_> {
        self.operation.region_data_flow()
    }

    #[inline]
    fn prune_boundary(
        &self,
        input_types: &[Self::Type],
        used_outputs: &[bool],
        regions: &mut dyn RegionLiveness,
    ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
        Ok(self
            .operation
            .prune_boundary(input_types, used_outputs, regions)?
            .map(|pruning| pruning.map_operation(|operation| Self { operation, peers: self.peers.clone() })))
    }

    #[inline]
    fn is_zero(&self, output_index: usize) -> bool {
        self.operation.is_zero(output_index)
    }

    #[inline]
    fn region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.operation.region_capture_input_count(region_index)
    }

    #[inline]
    fn reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.operation.reference_output_identity_input(output_index)
    }

    #[inline]
    fn allows_reference_access_through_region_input(&self, region_index: usize, mode: ReferenceAccessMode) -> bool {
        self.operation.allows_reference_access_through_region_input(region_index, mode)
    }

    #[inline]
    fn defers_reference_discharge(&self) -> bool {
        self.operation.defers_reference_discharge()
    }

    #[inline]
    fn requires_fresh_storage(&self) -> bool {
        self.operation.requires_fresh_storage()
    }

    #[inline]
    fn effects(&self) -> Cow<'_, Effects> {
        self.operation.effects()
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        Ok(Self { operation: self.operation.rename_type_identities(renaming)?, peers: self.peers.clone() })
    }

    #[inline]
    fn render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        // An ordinary call reads every input it receives. Distinguish a native call that replaces some of them.
        if let Some(peers) = &self.peers {
            write!(formatter, "peer[mesh={}, counters={}] ", peers.mesh.logical_mesh(), peers.counters)?;
        }
        self.operation.render(formatter, indentation)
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
        let PortableKernelOperation::Call(_) = &self.operation else {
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
        if let PortableKernelOperation::Call(call) = &self.operation {
            // The inputs are validated against the original call signature first, because the trailing scalar prefetch
            // values are split off by position.
            let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let output_types = call.infer_output_types(&input_types, &driver.region_interfaces())?;

            let prefetch_count = call.prefetch_types().len();
            if prefetch_count != 0 && inputs[inputs.len() - prefetch_count..].iter().all(|input| input.is_known()) {
                return Err(ProgramError::UnsupportedOperation {
                    message: "scalar prefetched inputs of XLA kernels must be specialized on the host \
                              before partial evaluation"
                        .to_owned(),
                });
            }

            // The effects of a verified body stay in the arrays of its own call, so a known call can also run ahead
            // of ordered work that is already residual (e.g., the pushforward of an earlier kernel). The default rule
            // orders all effects, so fold such a call here and leave every other reason for deferring it to that rule.
            let effects = call.effects().summary().union(driver.region(0)?.effects());
            let is_specialization =
                context.reference_placement() == ReferencePlacement::Stage && context.parent().is_eager();
            if self.peers.is_none()
                && KernelEffects::from(effects) == KernelEffects::Local
                && context.can_fold_effects(EffectClasses::NONE)
                && context.allow_effect_folding()
                && context.allow_copy_folding()
                && !is_specialization
                && let Some(known) = inputs.iter().map(|input| input.as_known().cloned()).collect::<Option<Vec<_>>>()
            {
                let outputs = context.parent().bind(self.clone(), driver.region_programs(), &known)?;
                let outputs = outputs.into_iter().map(|output| context.known_value(output)).collect();
                return if inputs.iter().any(|input| input.declared_type().is_some()) {
                    PartialEvaluationValue::with_declared_output_types(outputs, &output_types)
                } else {
                    Ok(outputs)
                };
            }
        }

        // A call whose inputs are all known runs on the known side. A staging known side records the call in its outer
        // program, and an eager one executes it through its compiler binding. Linearization relies on this, because the
        // primal outputs of a composite whose forward rule calls a kernel must be known.
        context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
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
        let PortableKernelOperation::Call(call) = &self.operation else {
            return Err(BatchingError::UnsupportedOperation {
                message: format!("kernel operation `{}` must be batched through its complete kernel call", self.name()),
            });
        };

        if self.peers.is_some() {
            return Err(BatchingError::UnsupportedOperation {
                message: "batching would change the kernel verified by the native peer protocol".to_owned(),
            });
        }

        call.validate_region_count(driver.region_count())?;

        let definition = definition_from_body(call, driver.region(0)?).map_err(|error| match error {
            KernelError::Program(error) => error,
            error => ProgramError::custom(error),
        })?;

        // Use the placement reconciled by `KernelBatch`. The context can place the batch axis even when a
        // mapped input is unplaced, and a broadcast copy of a replicated input can carry that placement.
        let parent = context.parent();
        let bound_axes = parent.manual_axes();
        let batch = KernelBatch::new(context, &definition, inputs.to_vec())?;
        let inputs = batch.inputs();
        let requires_scan = batch.requires_scan(call);

        // An enclosing manual region binds an axis only on a mesh with the same topology. If it binds all
        // the batch axes, the batch is already local, even when the region does not track manual variation.
        let is_bound = |mesh: &LogicalMesh, axis: &str| {
            bound_axes.iter().any(|(name, binding)| {
                name == axis && matches!(binding, NamedAxis::Mesh { mesh: bound, .. } if bound.has_same_topology(mesh))
            })
        };

        let placement = match (batch.mesh(), batch.axis_sharding()) {
            (Some(mesh), ShardingDimension::Sharded(axes))
                if inputs.iter().any(|input| input.batch_axis_position().is_some()) =>
            {
                let bound_count = axes.iter().filter(|axis| is_bound(mesh, axis)).count();
                match bound_count {
                    0 => Some((mesh, axes)),
                    count if count == axes.len() => None,
                    // A partially bound batch would mix local and global extents along one dimension.
                    _ => {
                        return Err(BatchingError::UnsupportedOperation {
                            message: format!(
                                "kernel batch axis is placed on `{}`, of which an enclosing manual region \
                                 binds only a part",
                                batch.axis_sharding(),
                            ),
                        });
                    }
                }
            }
            _ => None,
        };

        // Each prefetched scalar participates in the window mappings. Only a shared scalar can be used by all items
        // of a single grid. A scan also skips all prefetch checks when the batch is empty.
        let Some((mesh, axes)) = placement else {
            if requires_scan {
                let (operation, body) = Operation::stage_kernel_call(&definition)?;
                return batch.scan(context, driver, definition.operation(), operation, body);
            }

            // Staging verifies the batched call like every other staged call.
            let (definition, axes) = definition
                .batched_inputs_unverified(inputs, batch.explicit_batch_size())
                .map_err(|error| match error {
                    KernelTransformError::Kernel(KernelError::Type(error)) => BatchingError::from(error),
                    KernelTransformError::Batching(error) => error,
                    error @ (KernelTransformError::Kernel(_)
                    | KernelTransformError::Initialization(_)
                    | KernelTransformError::Differentiation(_)
                    | KernelTransformError::Unsupported { .. }) => ProgramError::custom(error).into(),
                })?;

            let values = parent
                .call_kernel(&definition, &inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>())?;

            return batch.wrap_outputs(parent, definition.operation(), &axes, values);
        };

        // A kernel runs on one device and its compiler cannot partition it. As in JAX's `pallas_call` batching
        // rule, stage a `shard_map` so each device runs the grid for its own independent batch items.
        let explicit_count = axes.iter().filter(|axis| mesh.axis_type(axis) == Some(MeshAxisType::Explicit)).count();
        if explicit_count != 0 && explicit_count != axes.len() {
            return Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "kernel batch axis is placed on `{}`, which mixes explicit and manual mesh axes",
                    batch.axis_sharding(),
                ),
            });
        }
        let map_mesh = mesh.with_axis_types(axes, MeshAxisType::Manual).map_err(ProgramError::custom)?;
        let is_bound_manual_axis =
            |mesh: &LogicalMesh, axis: &str| mesh.axis_type(axis) == Some(MeshAxisType::Manual) && is_bound(mesh, axis);

        // Describe each packed input on the mesh that the map body sees.
        let mut input_types = Vec::with_capacity(inputs.len());
        let mut input_shardings = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            let r#type = input.value().r#type();
            let Type::Array(r#type) = r#type.as_ref() else {
                return Err(BatchingError::UnsupportedOperation {
                    message: "kernel batching accepts only ordinary array inputs".to_owned(),
                });
            };

            // The map partitions only the batch. Each device must already hold complete items, including any
            // local shards of enclosing manual regions. The caller decides whether to pay for a gather or reduction.
            if let Some(sharding) = r#type.sharding() {
                if !sharding.unreduced_axes().is_empty() || !sharding.reduced_axes().is_empty() {
                    return Err(BatchingError::UnsupportedOperation {
                        message: format!(
                            "kernel input {index} carries a pending reduction, which a kernel cannot complete",
                        ),
                    });
                }

                if let Some(axis) =
                    sharding.varying_manual_axes().iter().find(|axis| !is_bound_manual_axis(sharding.mesh(), axis))
                {
                    return Err(BatchingError::UnsupportedOperation {
                        message: unbound_kernel_axis_message(index, axis),
                    });
                }

                for (dimension_index, dimension) in sharding.dimensions().iter().enumerate() {
                    match dimension {
                        ShardingDimension::Replicated => {}
                        ShardingDimension::Sharded(names) => {
                            let is_batch_dimension = input.batch_axis_position() == Some(dimension_index);
                            if let Some(axis) = names.iter().find(|name| {
                                !(is_batch_dimension && axes.contains(name) && sharding.mesh().has_same_topology(mesh))
                                    && !is_bound_manual_axis(sharding.mesh(), name)
                            }) {
                                return Err(BatchingError::UnsupportedOperation {
                                    message: unbound_kernel_axis_message(index, axis),
                                });
                            }
                        }
                        ShardingDimension::Unconstrained => {
                            return Err(BatchingError::UnsupportedOperation {
                                message: format!(
                                    "kernel input {index} has an unconstrained dimension placement, so it is \
                                     not known to be a local shard",
                                ),
                            });
                        }
                    }
                }
            }

            // Split every mapped input along its batch dimension, including unplaced inputs and copies broadcast
            // from replicated read-write inputs. Preserve the placement of all other dimensions.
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

        // The kernel signature includes write-only parameters, but only readable parameters consume packed inputs.
        // Record the batch axis of each mapped output and retain the input of each unchanged, replicated output.
        let mut packed = inputs.iter().enumerate();
        let mut unbatched = Cow::Borrowed(&definition);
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
                (access, Some(axis), input) => {
                    // Read-write outputs inherit the input's enclosing manual shardings. Write-only outputs
                    // shard only the new batch dimension.
                    let mut dimensions = match (access, input) {
                        (KernelParameterAccess::ReadWrite, Some((input_index, _))) => {
                            input_shardings[input_index].dimensions().to_vec()
                        }
                        _ => vec![ShardingDimension::Replicated; parameter.r#type().rank() + 1],
                    };

                    *dimensions.get_mut(axis).ok_or_else(|| BatchingError::UnsupportedOperation {
                        message: "kernel batch axis is out of bounds for its parameter".to_owned(),
                    })? = ShardingDimension::Sharded(axes.clone());

                    // A scan stacks even read-write outputs along a leading axis.
                    let axis = if requires_scan {
                        dimensions[..=axis].rotate_right(1);
                        0
                    } else {
                        axis
                    };

                    output_shardings.push(Sharding::new(map_mesh.clone(), dimensions).map_err(ProgramError::custom)?);
                    outputs.push(Ok(axis));
                }
                (_, None, Some((_, input))) => {
                    // `KernelBatch` maps every mutated read-write parameter. A replicated one is therefore unchanged.
                    // Declare it read-only locally because a writable input must vary along the manual axes, and
                    // return the original input outside the map.
                    let shared = unbatched.with_parameter_access(index, KernelParameterAccess::ReadOnly);
                    unbatched = Cow::Owned(shared.map_err(ProgramError::custom)?);
                    outputs.push(Err(input));
                }
                (_, None, None) => unreachable!("every write-only parameter is mapped"),
            }
        }

        // The body runs on manual axes. Restore explicit axes at the boundary when the caller used explicit sharding.
        let boundary = ShardMapBoundary::new(map_mesh, input_shardings, output_shardings, axes.clone())
            .map_err(ProgramError::custom)?;
        let boundary = if explicit_count != 0 { boundary.with_explicit_caller_axes() } else { boundary };

        // Derive the grid extent from the local shard, keeping each input in the memory declared by the kernel.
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

        // Slice mapped prefetch values on each device so the scan never indexes a remote shard. No compiler accepts
        // the unspecialized calls in this scan, but batching a composite also batches its primal kernel, even when a
        // derivative rule then replaces that call. Other batches use one grid per device with a fresh parallel axis
        // for the local items.
        let local_input_types = local_input_types.into_iter().map(Type::Array).collect::<Vec<_>>();
        let body = if requires_scan {
            let (operation, body) = Operation::stage_kernel_call(unbatched.as_ref())?;
            let extent = DimensionValue::constant(local_batch_size).map_err(ProgramError::custom)?;
            let (_, program) = TracingContext::<Constant, Operation>::trace_with_context_and_named_axes(
                |parent, values: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    let extent = parent.constant(Constant::Dimension(extent));
                    let context = BatchingContext::new(parent.clone(), extent);
                    let local = values
                        .into_iter()
                        .zip(inputs)
                        .map(|(value, input)| ArrayIrBatch::new(value, input.batch_axis()))
                        .collect::<Result<Vec<_>, _>>()?;
                    let batch = KernelBatch::new(&context, unbatched.as_ref(), local)?;
                    let driver = RecursiveBatchingDriver::new(&AttachedRegions::Callees(&[]));
                    let outputs = batch.scan(&context, &driver, unbatched.operation(), operation, body)?;
                    Ok(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
                },
                local_input_types,
                Vec::new(),
            )?;
            program
        } else {
            let local = unbatched.batched_unverified(local_batch_size, &batch_axes).map_err(ProgramError::custom)?;
            kernel_program(&local, local_input_types)?
        };

        let operation =
            ShardMapOperation::from_program(&body, input_types.into_iter().map(Type::Array).collect(), boundary)
                .map_err(ProgramError::custom)?;
        let output_count = operation.global_output_types().len();
        let values = parent.bind(
            Operation::ShardMap(Box::new(operation)),
            vec![body],
            &inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
        )?;
        check_count!("output", values, output_count, ProgramError);

        // Only mapped outputs cross the boundary. Restore the replicated inputs in their original output slots.
        let mut values = values.into_iter();
        outputs
            .into_iter()
            .map(|output| match output {
                Ok(axis) => ArrayIrBatch::new(values.next().unwrap(), BatchAxis::from_position(axis)),
                Err(input) => Ok(input.clone()),
            })
            .collect::<Result<Vec<_>, _>>()
    }
}

impl<
    C: Context<
            Type = Type,
            Constant = Constant,
            Operation = Operation,
            Value: ValueProjection<ArrayType, Projected: ElementwiseDerivativeAlignment<ArrayType>>,
        >,
> DifferentiableOperation<C> for KernelOperation
{
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        let call = self.differentiable_call()?;
        call.validate_region_count(driver.region_count())?;

        // A structural zero needs no buffer. The body differentiates reads of an unselected input as constants.
        let primals = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
        let (indices, tangents): (Vec<_>, Vec<_>) = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| Some((index, input.tangent().as_value()?.clone())))
            .unzip();

        // One fused launch computes the primal outputs and their tangents together. That call cannot be divided later,
        // so tangents that wait for their own inputs or for transposition need a launch of their own. Rematerialization
        // is why the contexts alone do not decide this, because it derives its body in one context before dividing it.
        let is_fused = context.rule() == DifferentiationRule::Jvp && std::ptr::eq(context.primal(), context.tangent());
        let live = call
            .parameter_output_types()
            .map(|r#type| Ok(!r#type.tangent()?.is_zero_space()))
            .collect::<Result<Vec<_>, DifferentiationError>>()?;
        if indices.is_empty() || !live.contains(&true) {
            let outputs = context.primal().bind(self.clone(), driver.region_programs(), &primals)?;
            return outputs.into_iter().map(DifferentiationDual::new_with_zero_tangent).collect();
        }

        // Staging can defer verification to the consumer of the call, whose ordered assertion then keeps a failure
        // observable. A derivative accepts only effects on the kernel's own arrays, so the proof must exist here.
        let definition = definition_from_body(call, driver.region(0)?).map_err(ProgramError::custom)?;
        let verified = definition.verify().map_err(unsupported_derivative)?;

        // Some bodies only support separate launches (e.g., a tile load with a runtime bounds check). Any other error
        // does not depend on the number of launches.
        let jvp = match is_fused.then(|| verified.jvp(&indices)) {
            Some(Ok(jvp)) => Some(jvp),
            None
            | Some(Err(
                KernelTransformError::Unsupported { .. }
                | KernelTransformError::Kernel(
                    KernelError::UnsupportedOperation { .. }
                    | KernelError::Program(ProgramError::UnsupportedOperation { .. }),
                )
                | KernelTransformError::Differentiation(DifferentiationError::Program(
                    ProgramError::UnsupportedOperation { .. },
                )),
            )) => None,
            Some(Err(error)) => return Err(unsupported_derivative(error)),
        };

        let (outputs, tangents) = if let Some(jvp) = jvp {
            let mut outputs = context.primal().call_kernel(&jvp, &[primals, tangents].concat())?;
            check_count!("output", outputs, jvp.operation().parameter_output_types().count(), ProgramError);

            let tangents = outputs.split_off(live.len());
            (outputs, tangents)
        } else {
            // An eager context executes the primal call immediately, so report an unsupported derivative first.
            let pushforward = verified.pushforward(&indices).map_err(unsupported_derivative)?;
            pushforward.verify().map_err(unsupported_derivative)?;
            let outputs = context.primal().bind(self.clone(), driver.region_programs(), &primals)?;

            // The pushforward recomputes the intermediate values that it needs, so only the primal inputs are saved.
            let mut arguments =
                primals.into_iter().map(|primal| context.primal_to_tangent(primal)).collect::<Result<Vec<_>, _>>()?;
            arguments.extend(tangents);
            let tangents = context.tangent().call_kernel(&pushforward, &arguments)?;

            // An eager primal output has the placement of its session, which the staged tangent call does not know.
            let tangents = outputs
                .iter()
                .zip(&live)
                .filter_map(|(output, live)| live.then_some(output))
                .zip(tangents)
                .map(|(output, tangent)| {
                    let target = output.r#type().tangent()?;
                    let tangent = tangent.into_projected()?;
                    Ok(C::Value::from_projected(tangent.align_tangent(<&ArrayType>::try_from(&target)?, &tangent)?))
                })
                .collect::<Result<Vec<_>, DifferentiationError>>()?;

            (outputs, tangents)
        };

        DifferentiationDual::from_live_tangents(outputs, tangents, &live)
    }
}

impl TransposableOperation<Constant, Operation> for KernelOperation {
    fn transpose<D: TranspositionDriver<Constant, Operation>>(
        &self,
        context: &mut TranspositionContext<Constant, Operation>,
        driver: &D,
        inputs: &[PartialValue<Tracer<TracingContext<Constant, Operation>>>],
        outputs: &[MaybeZero<Tracer<TracingContext<Constant, Operation>>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), DifferentiationError> {
        let call = self.differentiable_call()?;
        call.validate_region_count(driver.region_count())?;
        check_count!("input", inputs, call.input_types().len(), ProgramError);
        check_count!("output", outputs, call.parameter_output_types().count(), ProgramError);
        check_count!("accumulator", accumulators, inputs.len(), DifferentiationError);

        // With no destination, only the checks of the call and its body matter. They need no output cotangents.
        let body = driver.region(0)?;
        let outputs = if accumulators.iter().any(CotangentAccumulator::is_needed) { outputs } else { &[] };
        let (output_indices, seeds): (Vec<_>, Vec<_>) = outputs
            .iter()
            .enumerate()
            .filter_map(|(index, output)| Some((index, output.as_value()?.clone())))
            .unzip();
        if seeds.is_empty()
            && KernelEffects::from(call.effects().summary().union(body.effects())) == KernelEffects::Local
        {
            return Ok(());
        }

        // Select every unknown input, even one whose cotangent is ignored. The call only has to be linear in all of
        // them together, and an unknown input has no value that the transposed call could take in its place.
        let mut input_indices = Vec::new();
        let mut arguments = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            match input {
                PartialValue::Known(value) => arguments.push(value.clone()),
                PartialValue::Unknown(r#type) if r#type.cotangent()?.is_zero_space() => {
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!(
                            "kernel call cannot be transposed because input {index} of type `{type}` is unknown and \
                             has no cotangent, so transpose the program only with respect to inputs that this value \
                             does not depend on",
                        ),
                    }
                    .into());
                }
                PartialValue::Unknown(_) => input_indices.push(index),
            }
        }
        arguments.extend(seeds);

        let definition = definition_from_body(call, body).map_err(ProgramError::custom)?;
        let verified = definition.verify().map_err(unsupported_derivative)?;
        let transposed = verified.transpose(&input_indices, &output_indices).map_err(unsupported_derivative)?;
        let cotangents =
            transposed.apply(&**context, &arguments, |definition, inputs| context.call_kernel(definition, inputs))?;
        check_count!("output", cotangents, input_indices.len(), ProgramError);

        // The checks have been staged. Keep the input cotangents structural zeros so earlier rules can skip them.
        if output_indices.is_empty() {
            return Ok(());
        }

        for (index, cotangent) in input_indices.into_iter().zip(cotangents) {
            if accumulators[index].is_needed() {
                let target = inputs[index].r#type().cotangent()?;
                let cotangent = place_cotangent(context, cotangent, &target)?;
                accumulators[index].accumulate(context, MaybeZero::Value(cotangent))?;
            }
        }

        Ok(())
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

impl<Extension: PortableKernelExtension + Into<KernelExtension>> KernelCallOperationFamily<Constant, Extension>
    for Operation
{
    fn stage_kernel_call(
        definition: &KernelDefinition<Extension>,
    ) -> Result<(Self, Program<Constant, Self, Vec<Constant>, Vec<Constant>>), ProgramError> {
        // The effects of a staged call rely on static qualification of its attached body.
        definition.validate_for_staging().map_err(ProgramError::custom)?;

        // Convert the entire region arena in its original order. Keeping atom and region identifiers stable preserves
        // references to shared descendants, including those reached through more than one instruction.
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
                                // Materialize array literals at region entry using their original atom identifiers.
                                // This keeps runtime buffers, captures and references out of the XLA literal family.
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

        let body = Program::new(
            vec![Placeholder; body.input_count()],
            vec![Placeholder; body.output_count()],
            regions,
            body.entry(),
        )?;

        Ok((Self::Kernel(KernelOperation::call(definition.operation().clone())), body))
    }
}

impl KernelCall for XlaArray {
    fn call_kernel(definition: &KernelDefinition, inputs: &[Self]) -> Result<Vec<Self>, ProgramError> {
        let first = inputs.first().ok_or_else(|| {
            ProgramError::Type(TypeError::invalid(
                "zero-input XLA kernel calls require an explicit context via `KernelCallContext::call_kernel`",
            ))
        })?;
        let values = inputs.iter().cloned().map(XlaValue::Array).collect::<Vec<_>>();
        first
            .session()
            .call_kernel(definition, &values)?
            .into_iter()
            .map(|value| match value {
                XlaValue::Array(array) => Ok(array),
                _ => Err(ProgramError::Type(TypeError::invalid("kernel call returned a non-array output"))),
            })
            .collect()
    }
}

/// Stages peer communication or explicit derivative rules around kernel calls in XLA contexts.
///
/// Use [`KernelCallContext::call_kernel`] for an ordinary call. Its derivatives can be
/// [derived automatically](#automatic-derivatives) for a pure body with separate inputs and outputs. For a mutable
/// kernel or a different derivative, supply explicit programs, a registered rule source, or a pure fallback.
///
/// # Automatic Derivatives
///
/// Each transform replaces the call with calls to kernels that it derives from the body. The example below shows the
/// calls for a kernel that computes `z = x * y`, where `dx` is the tangent and `cx` is the cotangent of `x`:
///
/// ```text
///   `jvp`          (x, y, dx, dy) ──▶ z, dz         `VerifiedKernel::jvp`, or the calls of `linearize`
///   `linearize`    (x, y)         ──▶ z             the original kernel
///                  (x, y, dx, dy) ──▶ dz            `VerifiedKernel::pushforward`
///   `vjp`          (x, y)         ──▶ z             the original kernel
///                  (x, y, cz)     ──▶ cx, cy        `VerifiedKernel::pullback`
/// ```
///
/// Linearization and reverse mode run the original kernel once and keep only its inputs.
/// The [pushforward](ryft_kernels::VerifiedKernel::pushforward) and the
/// [pullback](ryft_kernels::VerifiedKernel::pullback) recompute the intermediate values that they need, so one
/// linearization can be applied to several tangents or cotangents. An input without a tangent has no tangent slot,
/// and an output without a cotangent has no cotangent slot. A kernel that is already linear in some inputs can also
/// be [transposed](ryft_kernels::VerifiedKernel::transpose) directly.
///
/// If several grid points read the same element of an input, then their cotangents add up. The pullback and the
/// transpose can therefore stage several kernel calls as well as reductions and additions of their outputs. Refer to
/// [`KernelTranspose`](ryft_kernels::KernelTranspose) for details. The differentiated kernel can also accumulate its
/// output along a sequential axis, such as a tiled matrix product. Refer to
/// [carry axes](ryft_kernels::differentiation#carry-axes) for the conditions.
///
/// Forward mode can compute outputs and tangents in one launch even when loops or conditions access masked tiles. If
/// [`VerifiedKernel::jvp`](ryft_kernels::VerifiedKernel::jvp) does not support the body (e.g., a tile load requires a
/// runtime bounds check), forward mode tries the two calls of `linearize`. A [`shard_map`](ryft_core::shard_map())
/// also uses two calls because it computes the tangents of a body with kernels in a separate map.
///
/// Reverse mode also supports calls inside [`rematerialize`](ryft_core::rematerialize), except in a
/// [`scan`](ryft_core::scan()) there. A [`scan`](ryft_core::scan()) whose body is rematerialized is supported.
/// Linearization does not support calls inside [`rematerialize`](ryft_core::rematerialize), and neither does forward
/// mode if the [`rematerialize`](ryft_core::rematerialize) is inside a [`shard_map`](ryft_core::shard_map()).
///
/// Staging verifies every derived kernel within the default budget, except for the single kernel of forward mode. The
/// compiler binding compiles a derived kernel like any other kernel, and [`KernelCompilerBinding::with_kernel`] can
/// assign it a compiler of its own.
///
/// # Peer Kernels
///
/// A [`PeerKernel`] can be staged in three ways. All of them go inside a [`shard_map`](ryft_core::shard_map()) over
/// a checked manual mesh axis, take the local inputs of one device and return its outputs in the same order. They
/// differ in which exchanges they perform and in who performs them.
///
///   - [`Self::stage_peer_kernel`] performs only the exchanges that the kernel's [bindings](PeerBinding) declare.
///     XLA collectives supply the remote inputs before the local call and deliver peer and multicast outputs after
///     it. Use it for a kernel that needs no explicit [steps](ryft_kernels::PeerStep).
///   - [`Self::stage_peer_protocol`] takes the [`PeerProtocol`] that [`PeerKernel::verify_protocol`] returns for such
///     steps. It first stages the protocol's kernel exactly as [`Self::stage_peer_kernel`] does and then adds the
///     protocol's [transfers](PeerProtocol::transfers) between windows of the outputs as further XLA collectives. The
///     axis comes from the protocol's mesh. A protocol without transfers stages the same program as the first method.
///   - [`PeerKernelBinding::stage`] runs the same verified protocol inside the native kernel instead of through XLA
///     collectives. Only this form can serve a kernel with [exchange points](PeerKernel::exchange_points), because
///     a collective cannot run in the middle of a body.
///
/// ```text
///   stage_peer_kernel      collectives for remote inputs ─► local call ─► collectives for peer outputs
///   stage_peer_protocol    collectives for remote inputs ─► local call ─► collectives for peer outputs ─► transfers
///   PeerKernelBinding      one native call that signals, waits and transfers between the ranks itself
/// ```
pub trait KernelStagingContext: Context<Type = Type, Constant = Constant, Operation = Operation> {
    /// Stages a [`PeerKernel`] inside a [`shard_map`](ryft_core::shard_map()) over the checked manual mesh axis `axis`,
    /// performing only the exchanges that its [bindings](PeerBinding) declare. For a kernel with explicit
    /// [steps](ryft_kernels::PeerStep), use [`Self::stage_peer_protocol`] instead, which calls this function and then
    /// adds the transfers.
    ///
    /// Each device supplies its local `inputs` in [`PeerKernel::local_inputs`] order. Its rank is its coordinate on
    /// `axis`. Direct bindings form a [ring](PeerKernel::peer_permutation). Each rank reads peer inputs from its
    /// predecessor and writes peer outputs to its successor. The outputs follow [`PeerKernel::interpret`] order,
    /// including the complete gathered input before the declared outputs when present. Gathered inputs and multicast
    /// outputs are invariant on `axis`.
    ///
    /// XLA collectives materialize remote inputs before the local call and exchange completed outputs afterward. The
    /// selected compiler receives the local [`KernelDefinition`], including any extension operations, with all inputs
    /// supplied locally. Select a [binding](KernelCompilerBinding::new_with_extensions) for that extension family. A
    /// chunk size affects only native staging.
    ///
    /// XLA owns the buffers and the dependencies between the collectives and the call. To order two stages, pass the
    /// first call's output as an input to the second. Each participant must reach the calls in the same order on an
    /// addressable mesh. A single call cannot express a wait between two ranks' local kernel invocations.
    ///
    /// A [`shard_map`](ryft_core::shard_map()) body for a kernel with a single local input can pass its
    /// [`ArrayTracer`](crate::ArrayTracer) through the kernel's array IR context.
    ///
    /// ```no_run
    /// # use ryft_core::{ArrayType, ParameterProjection, ProgramError};
    /// # use ryft_kernels::PeerKernel;
    /// # use ryft_xla::{ArrayTracer, KernelStagingContext};
    ///
    /// fn per_device(kernel: &PeerKernel, local: ArrayTracer) -> Result<Vec<ArrayTracer>, ProgramError> {
    ///     let input = local.into_value();
    ///     let outputs = input.context().stage_peer_kernel(kernel, "device", std::slice::from_ref(&input))?;
    ///     outputs.project_parameters::<ArrayType>()
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] when the kernel has [exchange points](PeerKernel::exchange_points), which require
    /// a [`PeerKernelBinding`], or when the axis is absent, unchecked or has the wrong size. Propagates mismatched
    /// builders, input count errors and the errors of the collectives and [`KernelCallContext::call_kernel`].
    fn stage_peer_kernel<Extension: PortableKernelExtension + Into<KernelExtension>>(
        &self,
        kernel: &PeerKernel<Extension>,
        axis: &str,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext + NamedAxes,
        Tracer<Self>: Cast<Type> + ParallelAllGather<Type> + ParallelPermute<Type> + ParallelReduce<Type>,
    {
        /// Gather complete rows along the leading dimension in rank order.
        fn gather<C: StagingContext<Type = Type>>(value: &Tracer<C>, axis: &str) -> Result<Tracer<C>, ProgramError>
        where
            Tracer<C>: Cast<Type> + ParallelAllGather<Type>,
        {
            let gathered = value.parallel_all_gather_with_options(
                axis,
                0,
                CollectiveOptions::tiled(),
                ParallelAllGatherOutputVariance::Invariant,
            )?;

            // The gather clears the layout because it changes the shape. Restore the explicit row-major layout of
            // the input, keeping the new extent and manual variation.
            if let Some(layout) = <&ArrayType>::try_from(value.r#type().as_ref())?.layout() {
                let output = <&ArrayType>::try_from(gathered.r#type().as_ref())?.clone().with_layout(layout.clone());
                gathered.cast(Type::Array(output), &[])
            } else {
                Ok(gathered)
            }
        }

        // A collective can only run before or after the call. This check also covers [`Self::stage_peer_protocol`].
        if kernel.exchange_points() > 0 {
            let message = "XLA collectives cannot run at an exchange point, which requires a native peer binding";
            return Err(TypeError::invalid(message).into());
        }

        let ranks = kernel.ranks();
        if !matches!(
            self.named_axis(axis),
            Some(NamedAxis::Mesh { mesh, axis: index, size, checks_manual_variation: true })
                if size == ranks
                    && mesh.axis_index(axis) == Some(index)
                    && mesh.axis_size(axis) == Some(ranks)
                    && mesh.axis_type(axis) == Some(MeshAxisType::Manual)
        ) {
            return Err(TypeError::invalid(format!(
                "peer kernel requires a checked manual axis `{axis}` with {ranks} participants",
            ))
            .into());
        }

        check_count!("input", inputs, kernel.local_inputs().len(), ProgramError);
        check_builders!(self.builder(), [inputs.iter().map(Tracer::builder)])?;

        // A source can follow the binding that refers to it. Resolve all local inputs by parameter index before
        // materializing any remote input, then drop the empty write-only slots to recover the local call signature.
        let operation = kernel.definition().operation();
        let mut parameter_inputs = vec![None; operation.parameters().len()];
        for (parameter, input) in kernel.local_inputs().zip(inputs) {
            parameter_inputs[parameter] = Some(input.clone());
        }

        let mut received = HashMap::<usize, Self::Value>::new();
        let mut gathered = None;
        for &binding in kernel.peers() {
            let value = match binding {
                PeerBinding::Input { source, .. } | PeerBinding::StagedInput { source, .. } => {
                    // Different windows over the same immutable source can share one full exchange.
                    if let Some(value) = received.get(&source) {
                        value.clone()
                    } else {
                        let input = parameter_inputs[source].as_ref().unwrap();
                        let value = input.parallel_permute(axis, kernel.peer_permutation().collect())?;
                        received.insert(source, value.clone());
                        value
                    }
                }
                PeerBinding::Output { .. } | PeerBinding::MulticastOutput { .. } => continue,
                PeerBinding::GatheredInput { source, .. } => {
                    let value = gather(parameter_inputs[source].as_ref().unwrap(), axis)?;
                    gathered = Some(value.clone());
                    value
                }
                PeerBinding::SummedInput { source, .. } => {
                    parameter_inputs[source].as_ref().unwrap().parallel_reduce(ReductionKind::Sum, axis)?
                }
            };
            parameter_inputs[binding.parameter()] = Some(value);
        }

        let inputs = parameter_inputs.into_iter().flatten().collect::<Vec<_>>();
        let mut outputs = self.call_kernel(kernel.definition(), &inputs)?;
        check_count!("output", outputs, operation.parameter_output_types().count(), ProgramError);

        // The producer owns a local output until the collective consumes it. The extra gather output shifts all
        // output slots, so prepend it only after resolving the peer destinations.
        for (parameter, (_, output)) in operation.parameter_slots().enumerate() {
            if let Some(slot) = output
                && let Ok(index) = kernel.peers().binary_search_by_key(&parameter, PeerBinding::parameter)
            {
                outputs[slot] = match kernel.peers()[index] {
                    PeerBinding::Output { .. } => {
                        outputs[slot].parallel_permute(axis, kernel.peer_permutation().collect())?
                    }
                    PeerBinding::MulticastOutput { .. } => gather(&outputs[slot], axis)?,
                    _ => unreachable!(),
                };
            }
        }

        if let Some(value) = gathered {
            outputs.insert(0, value);
        }

        Ok(outputs)
    }

    /// Stages a verified [`PeerProtocol`] in a [`shard_map`](ryft_core::shard_map()) over its manual mesh axis. This
    /// stages the protocol's kernel with [`Self::stage_peer_kernel`], so each device runs the local body once and the
    /// exchanges of its [bindings](PeerBinding) happen as usual. XLA then transfers windows of the resulting arrays or
    /// of the local inputs in the order established by [`PeerKernel::verify_protocol`]. The next call can consume these
    /// outputs as ordinary inputs.
    ///
    /// The mesh supplies logical rank order. Use the protocol's [mesh](PeerProtocol::mesh) for compilation to select
    /// the same physical devices. Every participant enters the same collectives. XLA owns the buffers through their
    /// last use and can run independent transfers concurrently. Signals and waits become data dependencies between the
    /// calls and transfers. The bodies can run concurrently even if one rank waits for another before starting, because
    /// they read only immutable inputs.
    ///
    /// Inputs and outputs follow [`Self::stage_peer_kernel`]. A transfer snapshots its source before updating the
    /// destination, including when the windows overlap. A rank-specific update can make an invariant output vary over
    /// the mesh axis. A [multicast store](ryft_kernels::PeerStep::MulticastStore) gathers the window from every rank
    /// before selecting one, so it moves as much data as a [load-reduction](ryft_kernels::PeerStep::LoadReduce).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for an unverified protocol, a mesh other than the protocol's single checked manual
    /// axis or a kernel with [exchange points](PeerKernel::exchange_points). Propagates kernel staging and array
    /// operation errors.
    fn stage_peer_protocol<const N: usize, Extension: PortableKernelExtension + Into<KernelExtension>>(
        &self,
        protocol: &PeerProtocol<'_, N, Extension>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Self: StagingContext + NamedAxes,
        Tracer<Self>: Cast<Type> + ParallelAllGather<Type> + ParallelPermute<Type> + ParallelReduce<Type>,
    {
        if !protocol.is_verified() {
            return Err(TypeError::invalid("XLA requires a verified peer protocol").into());
        }

        let logical = protocol.mesh().logical_mesh();
        let [dimension] = logical.axes() else {
            return Err(TypeError::invalid("XLA peer protocols require one manual mesh axis").into());
        };
        let axis = dimension.name();
        if !matches!(self.named_axis(axis), Some(NamedAxis::Mesh { mesh, .. }) if &mesh == logical) {
            return Err(TypeError::invalid(format!("XLA peer protocol requires mesh `{logical}`")).into());
        }

        let mut outputs = self.stage_peer_kernel(protocol.kernel(), axis, inputs)?;
        for transfer in protocol.transfers() {
            let source = transfer.source();
            let destination = transfer.destination();
            let input = match source.buffer() {
                PeerBuffer::Input(index) => &inputs[index],
                PeerBuffer::Output(index) => &outputs[index],
            };

            let input = ValueProjection::<ArrayType>::into_projected(input.clone())?;
            let output = ValueProjection::<ArrayType>::into_projected(outputs[transfer.output_index()].clone())?;

            // Read just the source window. A reduction needs every contributor in rank order. A copy between two owners
            // can instead send the window directly to its only reader.
            let range = source.elements();
            let window = input.flatten()?.slice(&[range.start], &[range.end], &[1])?;
            let update = if transfer.reduction().is_none() && destination.owners().is_power_of_two() {
                let from = source.owners().trailing_zeros() as usize;
                let to = destination.owners().trailing_zeros() as usize;
                if from == to { window } else { window.parallel_permute(axis, vec![(from, to)])? }
            } else {
                // All ranks receive the same ordered rows and read the same source ranks. Only the later choice of
                // destination can introduce new variation.
                let rows = window.parallel_all_gather_with_options(
                    axis,
                    0,
                    CollectiveOptions::default(),
                    ParallelAllGatherOutputVariance::Invariant,
                )?;
                transfer.read(|rank| rows.index_axis(0, rank, false))?
            };

            // Only the destination rank changes for a unicast transfer. Keep both reads on the previous version of the
            // output until the new version is complete.
            let scalar = ArrayType::scalar(DataType::U64);
            let offset = output.domain().fill(&scalar, destination.elements().start as u64)?;
            let updated = output.flatten()?.dynamic_update_slice(&update, &[offset])?;
            let updated = updated.reshape(output.r#type().shape().clone())?;
            let updated = if destination.owners().is_power_of_two() {
                let owner = u64::from(destination.owners().trailing_zeros());
                let rank = output.domain().axis_index(axis)?;
                rank.equal(&output.domain().fill(&scalar, owner)?)?.select(&updated, &output)?
            } else {
                updated
            };

            // Updating the flattened window cleared the layout. Restore the explicit row-major layout of the output,
            // keeping the manual variation of the update.
            let updated = updated.into_value();
            outputs[transfer.output_index()] = match output.r#type().layout() {
                Some(layout) => {
                    let r#type = <&ArrayType>::try_from(updated.r#type().as_ref())?.clone().with_layout(layout.clone());
                    updated.cast(Type::Array(r#type), &[])?
                }
                None => updated,
            };
        }

        Ok(outputs)
    }

    /// Stages a native kernel primal with an explicit Jacobian-vector product (JVP) region. The [`CompositeOperation`]
    /// receives one tangent per primal input and returns one tangent per primal output in its JVP region. Each group of
    /// tangents follows the corresponding primals and includes slots for zero differential spaces. The supplied
    /// rule defines the derivative. Ryft never implicitly differentiates the mutable kernel body. Stage the rule
    /// for the actual types of `inputs`, including their placement (refer to [`KernelCallOperation`]).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
    #[inline]
    fn stage_kernel_with_jvp<Extension: PortableKernelExtension + Into<KernelExtension>>(
        &self,
        definition: &KernelDefinition<Extension>,
        jvp: &FlatProgram<Session>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError> {
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
        self.bind(
            CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Explicit, false),
            vec![kernel_program(definition, input_types)?, jvp.clone()],
            inputs,
        )
    }

    /// Stages a native kernel primal with explicit canonical forward and backward VJP regions. The forward region
    /// returns primal outputs and residuals. The backward region receives residuals and output cotangents and returns
    /// input cotangents. The [`CompositeOperation`] validates these boundaries and supports only reverse mode.
    /// A forward rule may itself stage a kernel when its primal must execute natively during differentiation.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
    #[inline]
    fn stage_kernel_with_vjp<Extension: PortableKernelExtension + Into<KernelExtension>>(
        &self,
        definition: &KernelDefinition<Extension>,
        forward: &FlatProgram<Session>,
        backward: &FlatProgram<Session>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError> {
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
        self.bind(
            CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Absent, true),
            vec![kernel_program(definition, input_types)?, forward.clone(), backward.clone()],
            inputs,
        )
    }

    /// Stages a native kernel primal with the retained callbacks of a registered custom rule set. Ryft traces the
    /// rules on the first derivative request for each specialization. Ordinary execution runs only the native kernel.
    ///
    /// Pass a [`CustomRuleReference`](ryft_core::CustomRuleReference) for rules written against XLA tracers and
    /// registered in the XLA operation family. For rules written against array tracers and registered in the array
    /// member family, use [`LiftedCustomRules`](ryft_core::LiftedCustomRules) to convert their specializations to XLA.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `definition` fails qualification or if binding the composite operation fails.
    #[inline]
    fn stage_kernel_with_rules<Extension, S>(
        &self,
        definition: &KernelDefinition<Extension>,
        rules: S,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        Extension: PortableKernelExtension + Into<KernelExtension>,
        S: CustomRuleSource<Constant, Operation>,
        Operation: From<CompositeOperation<Constant, Operation, S>>,
    {
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
        self.bind(CompositeOperation::new(rules), vec![kernel_program(definition, input_types)?], inputs)
    }

    /// Uses a pure equivalent program for differentiation while ordinary execution retains the native kernel primal.
    /// The caller guarantees equivalence for every admitted input. Compilation failures propagate to the caller.
    /// The complete signature must match the placed call or the unplaced kernel declaration. A fallback supplied for
    /// the declaration is staged again on placed inputs and must give the outputs of the call. For inputs varying over
    /// manual axes, supply the placed signature directly. The fallback and its derivative rules must be free of
    /// references and effects. The native call cannot have observable effects beyond its confined local reference
    /// state, which [`KernelDefinition::effects`] summarizes together with the assertions of its mappings and scalar
    /// prefetch conversions. If [`KernelDefinition::verify`] succeeds within the staging budget,
    /// [`VerifiedKernel::effects`](ryft_kernels::VerifiedKernel::effects) excludes the assertion that the call declares
    /// solely because qualification may exceed that budget. Inconclusive verification retains the assertion. A failed
    /// check rejects the definition with the corresponding error. State that the body declares explicitly (e.g.,
    /// through an external call) is observable and is rejected, as it is at the compiled custom call boundary.
    /// Existing canonical JVP construction derives the fallback rule, so reverse mode uses the same primitive transpose
    /// machinery and rematerialization can recompute only the explicitly selected pure derivative computation.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `fallback` does not preserve the kernel signature, if `inputs` do not match the
    /// kernel call, if `definition` has observable effects or fails qualification, if `fallback` or its JVP contains
    /// references or effects, or if JVP construction or staging fails.
    fn stage_kernel_with_fallback<Extension: PortableKernelExtension + Into<KernelExtension>>(
        &self,
        definition: &KernelDefinition<Extension>,
        fallback: &FlatProgram<Session>,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError> {
        /// Differentiation can activate a dormant rule whose effects the entry region's summary excludes.
        /// Check the complete closure, including reference atoms that no instruction uses.
        fn validate_purity(program: &FlatProgram<Session>) -> Result<(), ProgramError> {
            if program.entry_region_ref().any_region_in_closure(|region| {
                !region.effects().is_pure() || region.atoms().iter().any(|atom| atom.r#type().is_reference())
            }) {
                return Err(ProgramError::UnsupportedOperation {
                    message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
                });
            }
            Ok(())
        }

        // Validate the actual call inputs, definition effects, and original fallback purity before restaging on placed
        // inputs so invalid definitions or unused reference atoms in `fallback` fail before interpretation.
        let actual_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let expected_outputs = definition.operation().output_types_for(&actual_types)?;
        let signature_error_message = "pure kernel fallback must preserve the complete signature";
        let matches_call = fallback.input_types().as_ref() == actual_types.as_slice();

        let valid = if matches_call {
            fallback.output_types().as_ref() == expected_outputs.as_slice()
        } else {
            fallback.input_types() == definition.operation().input_types()
                && fallback.output_types() == definition.operation().output_types()
        };

        if !valid {
            return Err(ProgramError::Type(TypeError::invalid(signature_error_message)));
        }

        // Only the private reference state of the body may be dropped with the primal. State that the body declares
        // explicitly (e.g., an external call) is observable, like every other effect class. An assertion may only stand
        // for a qualification that the call alone cannot predict to finish, which verifying the definition discharges.
        let mut effects = definition.effects();
        if effects.classes().contains(EffectClass::OrderedAssertion) {
            match definition.verify() {
                Ok(verified) => effects = verified.effects(),
                Err(error) if error.is_deferrable() => {}
                Err(error) => return Err(ProgramError::custom(error)),
            }
        }

        if KernelEffects::from(effects) != KernelEffects::Local {
            return Err(ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            });
        }

        validate_purity(fallback)?;

        // A typed callback traces against the placed inputs directly. Replaying an unplaced trace would lose its manual
        // variation because a value varying on a manual axis cannot be bound to an unplaced parameter.
        let restaged;
        let fallback = if matches_call {
            fallback
        } else {
            let (output_types, program) = TracingContext::<Constant, Operation>::trace_with_context_and_named_axes(
                |context, values: Vec<Tracer<TracingContext<Constant, Operation>>>| {
                    fallback.interpret_in_context(context, values)
                },
                actual_types,
                Vec::new(),
            )?;

            if output_types != expected_outputs {
                return Err(ProgramError::Type(TypeError::invalid(signature_error_message)));
            }

            restaged = program.into_flat_program();

            &restaged
        };

        // `Program::jvp` omits tangent slots whose differential space contains only zero. The composite rule requires
        // one tangent per primal on both boundaries, so expand the compact JVP only when slots are missing.
        let mut jvp = fallback.jvp()?;
        let input_count = 2 * fallback.input_count();
        let output_count = 2 * fallback.output_count();
        if jvp.input_count() != input_count || jvp.output_count() != output_count {
            // Declare the complete input boundary, passing only live tangent slots to the compact program.
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input_types = fallback.input_types();
            let mut jvp_inputs = input_types.iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
            for r#type in input_types.iter() {
                let tangent = r#type.tangent()?;
                let live = !tangent.is_zero_space();
                let input = builder.add_input(tangent);
                if live {
                    jvp_inputs.push(input);
                }
            }

            // Restore each omitted output tangent in primal order, preserving the placement and manual variation
            // of the corresponding static array when constructing its zero.
            let mut outputs = builder.splice_program(&jvp, &jvp_inputs)?;
            let mut tangents = outputs.split_off(fallback.output_count()).into_iter();
            for r#type in fallback.output_types().iter() {
                let tangent = r#type.tangent()?;
                let output = if tangent.is_zero_space() {
                    let zero = Operation::<Constant>::provide(ZeroOperation::new(tangent), &[])?;
                    builder.add_instruction(zero, vec![], vec![], None)?[0]
                } else {
                    tangents.next().unwrap()
                };
                outputs.push(output);
            }

            jvp = builder.build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count])?;
        }

        // A retained derivative callback can introduce new operations when the fallback is differentiated.
        validate_purity(&jvp)?;

        self.stage_kernel_with_jvp(definition, &jvp, inputs)
    }
}

impl<C: Context<Type = Type, Constant = Constant, Operation = Operation>> KernelStagingContext for C {}

/// A native compiler binding paired with a verified communication protocol. Use the backend's constructor to obtain
/// one, pass [its compiler](Self::binding) to the compilation options, and [stage](Self::stage) inside a single checked
/// manual [`shard_map`](ryft_core::shard_map()). All ranks must enter the same call.
///
/// Direct peer inputs and outputs connect two to eight devices in a [ring](PeerKernel::peer_permutation). Each device
/// runs its whole kernel once. The signals, waits and transfers of the protocol run before the body, at each of its
/// [exchange points](PeerKernel::exchange_points) and after it.
///
/// Each device finds the buffers of its peers through the addresses of its own. An input of the program that shares
/// a buffer with an earlier one is therefore copied on its device at each call, even if neither of them reaches the
/// kernel. This includes one array passed twice. To avoid the copy, declare one input and use it several times in the
/// program.
///
/// The local kernel alone has no knowledge of its remote inputs or output destinations. The binding and the staged call
/// carry the same protocol identity so that neither can accidentally run as an ordinary local call.
#[derive(Clone, Debug)]
pub struct PeerKernelBinding<Extension: PortableKernelExtension> {
    /// Kernel to stage, including its bindings to neighboring ranks.
    kernel: PeerKernel<Extension>,

    /// Compiler that only accepts calls carrying the same protocol.
    binding: KernelCompilerBinding,
}

impl<Extension: PortableKernelExtension + Into<KernelExtension>> PeerKernelBinding<Extension> {
    /// Pairs a backend's native compiler with the verified protocol it implements.
    ///
    /// # Safety
    ///
    /// The backend must fully identify `protocol` in its compiler configuration and implement it on this mesh. Its
    /// custom call receives one extra input and aliased output after the respective ordinary buffers. This private,
    /// initially zeroed buffer holds `counters` unsigned 32-bit words. No device may start its kernel before the
    /// buffers of all devices are ready, because a protocol can access the inputs and outputs of other devices without
    /// a signal. No device may return from the call while another one can still access its buffers. If the protocol
    /// does not ensure this by itself, it [requires a final rendezvous](PeerProtocol::requires_final_rendezvous).
    ///
    /// If the devices of the mesh belong to several processes, one device cannot use the ordinary address of a buffer
    /// on another one. The custom call must then only access outputs of other devices, which `collective_outputs`
    /// lists together with the counters, and must return an error if a device cannot map the memory of another one.
    ///
    /// # Parameters
    ///
    ///   - `protocol`: Verified protocol that the native compiler implements.
    ///   - `binding`: Compiler for the local kernel body.
    ///   - `counters`: Number of private counter words on each device.
    ///   - `collective_outputs`: Increasing indices of the call outputs that XLA must allocate in collective memory,
    ///     which supports symmetric addresses. The index immediately after the ordinary outputs selects the
    ///     counters and their aliased input. Pass an empty slice if the handler needs none.
    ///
    /// # Errors
    ///
    /// Rejects unchecked protocols, unsupported bindings, empty counter allocations, collective outputs that are
    /// repeated, unordered or out of range, and meshes other than a single manual axis in contiguous device order.
    pub unsafe fn new<const N: usize>(
        protocol: &PeerProtocol<'_, N, Extension>,
        mut binding: KernelCompilerBinding,
        counters: u32,
        collective_outputs: &[usize],
    ) -> Result<Self, KernelCallError> {
        let kernel = protocol.kernel();
        let mesh = protocol.mesh();
        if !protocol.is_verified() || counters == 0 || binding.peers.is_some() || binding.assignments.is_some() {
            return Err(KernelCallError::Invalid {
                message: "native peer binding requires a verified protocol, one compiler and private counters".into(),
            });
        }

        if !matches!(mesh.logical_mesh().axes(), [axis] if axis.r#type() == MeshAxisType::Manual)
            || mesh.devices().iter().enumerate().any(|(index, device)| device.id() != index)
        {
            return Err(KernelCallError::Invalid {
                message: "native peers require one manual axis in contiguous device order".into(),
            });
        }

        if kernel
            .peers()
            .iter()
            .any(|peer| !matches!(peer, PeerBinding::Input { .. } | PeerBinding::Output { .. }))
        {
            return Err(KernelCallError::Invalid {
                message: "native peer calls support only direct input and output bindings".into(),
            });
        }

        // The private counters follow the ordinary outputs and are the only result that aliases an input.
        let output_count = kernel.definition().operation().parameter_output_types().count();
        if !collective_outputs.is_sorted_by(|first, second| first < second)
            || collective_outputs.last().is_some_and(|&index| index > output_count)
        {
            return Err(KernelCallError::Invalid {
                message: "native peer calls require increasing indices of collective outputs within range".into(),
            });
        }

        binding.peers = Some(Arc::new(PeerKernelCall {
            mesh: mesh.clone(),
            definition: kernel.definition().semantic_key()?,
            configuration: binding.configuration.clone(),
            counters,
            collective_outputs: collective_outputs.iter().map(|&index| index as u64).collect(),
        }));

        Ok(Self { kernel: kernel.clone(), binding })
    }

    /// Returns the compiler to select in [`CompilationOptions`](crate::CompilationOptions).
    #[inline]
    pub fn binding(&self) -> &KernelCompilerBinding {
        &self.binding
    }

    /// Stages the native call with local inputs in [`PeerKernel::local_inputs`] order. The handler resolves each remote
    /// input from the preceding rank and directs each remote output to the next rank. No remote address enters
    /// the staged program.
    ///
    /// # Errors
    ///
    /// Rejects a missing or unchecked manual axis, mismatched input builders and invalid input signatures.
    pub fn stage<C: StagingContext<Type = Type, Constant = Constant, Operation = Operation> + NamedAxes>(
        &self,
        context: &C,
        inputs: &[Tracer<C>],
    ) -> Result<Vec<Tracer<C>>, ProgramError> {
        let peers = self.binding.peers.as_ref().unwrap();
        let logical = peers.mesh.logical_mesh();
        let axis = logical.axes()[0].name();
        if !matches!(
            context.named_axis(axis),
            Some(NamedAxis::Mesh { mesh, checks_manual_variation: true, .. }) if &mesh == logical
        ) {
            return Err(TypeError::invalid(format!("native peer call requires checked manual mesh `{logical}`")).into());
        }

        check_count!("input", inputs, self.kernel.local_inputs().len(), ProgramError);
        check_builders!(context.builder(), [inputs.iter().map(Tracer::builder)])?;

        // Keep the logical slot of each remote input. The runtime maps this local source on every device.
        let definition = self.kernel.definition();
        let mut parameters = vec![None; definition.operation().parameters().len()];
        for (parameter, input) in self.kernel.local_inputs().zip(inputs) {
            parameters[parameter] = Some(input.clone());
        }

        for &peer in self.kernel.peers() {
            if let PeerBinding::Input { parameter, source } = peer {
                parameters[parameter] = parameters[source].clone();
            }
        }

        let inputs = parameters.into_iter().flatten().collect::<Vec<_>>();
        let (Operation::Kernel(mut operation), body) = Operation::stage_kernel_call(definition)? else {
            unreachable!()
        };
        operation.peers = Some(Arc::clone(peers));

        context.bind(operation, vec![body], &inputs)
    }
}

/// Immutable evidence shared by the call and its compiler. The compiler configuration identifies the protocol.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PeerKernelCall {
    /// Devices in rank order.
    mesh: DeviceMesh,

    /// Semantic key of the local body.
    definition: String,

    /// Compiler configuration, including the protocol.
    configuration: Vec<u8>,

    /// Number of private `U32` words on each device.
    counters: u32,

    /// Increasing indices of the outputs to allocate in collective memory.
    collective_outputs: Vec<u64>,
}

impl PeerKernelCall {
    /// Checks that this call is the only caller of `body` in one top-level checked manual shard map on the original
    /// mesh. A conditional or loop inside the manual region could make one rank miss the rendezvous. Require a single
    /// caller directly in the entry region and check the actual mesh again after all program transformations.
    fn validate(
        &self,
        program: &FlatProgram<Session>,
        body: RegionId,
        definition: &KernelDefinition<KernelExtension>,
        facts: &KernelExecutionFacts,
        inputs: &[Type],
    ) -> Result<(), KernelCallError> {
        let logical = self.mesh.logical_mesh();
        let axis = logical.axes()[0].name();
        if facts.participating_mesh.as_ref() != Some(&self.mesh) || definition.semantic_key()? != self.definition {
            return Err(KernelCallError::Invalid {
                message: "native peer call requires its original kernel and participating device mesh".into(),
            });
        }

        let mut callers = program.regions().iter().enumerate().flat_map(|(index, region)| {
            region
                .instructions()
                .iter()
                .filter(move |instruction| instruction.regions().contains(&body))
                .map(move |instruction| (RegionId::new(index), instruction.operation()))
        });
        let Some((parent, Operation::ShardMap(map))) = callers.next() else {
            return Err(KernelCallError::Invalid {
                message: "native peer call must be directly inside a shard map".into(),
            });
        };

        if callers.next().is_some()
            || parent != program.entry()
            || map.boundary().mesh() != logical
            || !map.boundary().checks_manual_variation()
            || map.boundary().manual_axes() != [axis]
        {
            return Err(KernelCallError::Invalid {
                message: "native peer call requires one top-level checked manual shard map".into(),
            });
        }

        // A rank-specific store can make even equal inputs produce different results. The local kernel's type rule
        // propagates variation from its inputs, so require a varying input to carry that fact to all outputs.
        if !inputs.iter().any(|input| {
            matches!(input, Type::Array(array) if array.sharding().is_some_and(
                |sharding| sharding.mesh() == logical && sharding.varying_manual_axes().iter().any(|name| name == axis)
            ))
        }) {
            return Err(KernelCallError::Invalid {
                message: "native peer call requires an input varying over its manual axis".into(),
            });
        }

        Ok(())
    }
}

/// PJRT facts for one selected execution device, in the mesh's device order.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelDeviceFacts {
    /// PJRT device kind, including the implementation's architecture description.
    kind: String,

    /// Typed plugin attributes, including compute capability when the plugin exposes it.
    attributes: BTreeMap<String, PjrtValue>,
}

impl KernelDeviceFacts {
    /// Creates the facts of one execution device from its PJRT device `kind` and its typed plugin `attributes`.
    #[inline]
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

/// Actual execution facts joined with the compiler's target before kernel admission and compilation. During lowering,
/// [`Self::from_target`] obtains these facts from the live PJRT client and the selected mesh. They enter the selected
/// custom call's configuration identity before the ordinary cache lookup of lowered programs.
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

    /// Selected mesh if the process of a live session [participates](Target::is_participating_mesh) in it, or `None`
    /// otherwise and for facts that were supplied by hand.
    participating_mesh: Option<DeviceMesh>,
}

impl KernelExecutionFacts {
    /// Creates execution facts from explicit values. Facts that describe a live client come from [`Self::from_target`].
    /// This constructor serves callers that describe an execution environment without opening one (e.g., to check
    /// whether a kernel target admins).
    ///
    /// # Parameters
    ///
    ///   - `platform_name`: PJRT platform name.
    ///   - `platform_version`: PJRT platform implementation version.
    ///   - `pjrt_version`: PJRT C API version of the plugin.
    ///   - `has_ffi_extension`: Whether the plugin exposes the PJRT FFI extension.
    ///   - `attributes`: Client attributes.
    ///   - `devices`: Facts of the selected devices, in mesh order and with their multiplicity.
    #[inline]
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
            participating_mesh: None,
        }
    }

    /// Selects the facts of the devices of `mesh`, in mesh order, from the [`Target`] of the execution owner, without
    /// loading an additional device runtime.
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
            participating_mesh: target.is_participating_mesh(mesh).then(|| mesh.clone()),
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

    /// Returns the [`KernelExecutionKey`] for the platform, plugin and devices in mesh order. Its versioned encoding
    /// preserves each attribute's variant and exact floating-point bits. Compilation, loading and tuning use the same
    /// key to check compatibility. The mesh records placement and process and device identifiers separately. Use
    /// [`Session::kernel_environment`](crate::Session::kernel_environment) to construct a device environment directly
    /// from a session and its mesh.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Payload`] if JSON serialization fails or [`KernelCallError::Invalid`] if the encoded
    /// key is empty.
    pub fn execution_key(&self) -> Result<KernelExecutionKey, KernelCallError> {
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

        let bytes = serde_json::to_vec(&json!([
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
        ]))?;

        KernelExecutionKey::new(bytes).map_err(|error| KernelCallError::Invalid { message: error.to_string() })
    }
}

/// An opaque runtime for kernels produced by one compiler and custom call adapter. Platform integrations supply
/// this through [`KernelTarget::runtime`]. A binding checks the concrete types before erasing them. Only a program
/// lowered from verified kernel bodies by that binding can use the provider. Neither the runtime identifier nor
/// serialized compiler metadata grants access to it.
#[derive(Clone)]
pub struct KernelRuntime {
    /// Identifies the exact Rust implementations authorized to produce native code and its launch contract.
    producers: [TypeId; 3],

    /// Private because handing this provider to a session would also authorize unrelated custom calls.
    provider: Arc<dyn RuntimeProvider>,
}

impl KernelRuntime {
    /// Associates `provider` with compiler `C` and adapter `A`. This lets a backend integrate its native launcher
    /// without making XLA depend on the backend or requiring a caller to install a session-wide provider.
    ///
    /// # Safety
    ///
    /// All implementations of `C` and `A` supported by the target must together produce safe native code for every
    /// admitted kernel, including its buffer accesses, aliases, and launch ABI. The provider must accept only the
    /// supported client and device contracts, retain its resources through completion, and support execution on
    /// PJRT streams without graph capture. Providers for the same runtime identifier must be interchangeable.
    #[inline]
    pub unsafe fn new<C: 'static, A: 'static>(provider: Arc<dyn RuntimeProvider>) -> Self {
        // The tuning runner shares its compiler and adapter across schedules. Both wrappers forward directly
        // to the same implementations. No other adapter can opt in by copying their configuration bytes.
        let producers =
            [TypeId::of::<(C, A)>(), TypeId::of::<(C, Arc<A>)>(), TypeId::of::<(SharedKernelCompiler<C>, Arc<A>)>()];
        Self { producers, provider }
    }

    /// Returns the provider only inside the execution integration. Never expose it through public program metadata.
    #[inline]
    pub(crate) fn provider(&self) -> &Arc<dyn RuntimeProvider> {
        &self.provider
    }
}

impl Debug for KernelRuntime {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_tuple("KernelRuntime").field(&self.provider.identifier()).finish()
    }
}

/// XLA integration contract joining a compiler's target with actual PJRT execution facts.
///
/// Implementations belong in the integration that knows both systems, so compiler crates need not depend on XLA.
/// Reject unsupported platforms, device architectures, and plugin ABI requirements before compiler admission.
/// A successful check grants no fallback, implicit target substitution, or unchecked runtime feature support.
pub trait KernelTarget {
    /// Validates this immutable compilation target against all actual selected execution devices and the plugin ABI.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCallError`] if `facts` do not satisfy this target's platform, device, or ABI requirements.
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError>;

    /// Returns the runtime for locally compiled kernels of the given extension family. Targets that use PJRT's
    /// native handlers or require explicit runtime installation return [`None`].
    #[inline]
    fn runtime(&self, extension: TypeId) -> Option<KernelRuntime> {
        let _ = extension;
        None
    }
}

impl<T: KernelTarget> KernelTarget for Arc<T> {
    #[inline]
    fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        self.as_ref().admit_execution(facts)
    }

    #[inline]
    fn runtime(&self, extension: TypeId) -> Option<KernelRuntime> {
        self.as_ref().runtime(extension)
    }
}

/// A default compiler and custom call adapter with optional [per-kernel assignments](Self::with_kernel).
///
/// Equality and hashing include the extension family, complete configuration key, verification budget and availability
/// of a private runtime for each binding. The binding owns no executable, runtime registry, or cache. Each selection
/// revalidates the attached body, checks the compiler and adapter configurations against the keys captured at binding
/// time before and after their use, and propagates failures to the caller.
#[derive(Clone)]
pub struct KernelCompilerBinding {
    /// Optional local runtime, checked against the compiler and adapter before type erasure.
    runtime: Option<KernelRuntime>,

    /// Type identity of the [`KernelExtension`] family accepted by this binding's compiler.
    extension_type_id: TypeId,

    /// Complete compiler and adapter identity, with unambiguous component lengths.
    configuration: Vec<u8>,

    /// Host verifier work limit, which affects admission work but not compiled kernel semantics.
    maximum_programs: usize,

    /// Checks a definition without producing a custom call. The same captured components serve compilation.
    inspect: Arc<InspectKernel>,

    /// Computes the compiler and adapter key from a report without inspecting a kernel body.
    code_generation_key: Arc<ComputeCodeGenerationKey>,

    /// Typed compiler and adapter retained behind the selection boundary owned by XLA.
    compile: Arc<CompileKernel>,

    /// Present only for a native peer call staged through the matching protocol.
    peers: Option<Arc<PeerKernelCall>>,

    /// Present only when individual kernels have their own bindings.
    assignments: Option<Arc<KernelAssignments>>,
}

impl KernelCompilerBinding {
    /// Binds a [`KernelCompiler`] and [`KernelCustomCallAdapter`] with an immutable [`KernelTarget`], options, and
    /// [`KernelSchedule`]. The adapter supplies every integration choice through its configuration key, including
    /// handler target, buffer mapping, payload schema, and plugin ABI requirements. `maximum_programs` bounds core
    /// verification work.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Compiler`] if querying the compiler configuration key fails, or any
    /// [`KernelCallError`] returned by `adapter.configuration_key()`.
    #[inline]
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
        let runtime = target
            .runtime(TypeId::of::<Extension>())
            .filter(|runtime| runtime.producers.contains(&TypeId::of::<(C, A)>()));
        let configuration = encode_length_prefixed_pair(&compiler_configuration, &adapter_configuration);
        let components = Arc::new((compiler, target, options, adapter, compiler_configuration, adapter_configuration));
        let checked = move || {
            let (compiler, target, options, adapter, compiler_configuration, adapter_configuration) =
                components.as_ref();
            let current_configuration = compiler
                .configuration_key(target, options, &schedule)
                .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
            if &current_configuration != compiler_configuration {
                return Err(KernelCallError::Invalid {
                    message: "selected kernel compiler configuration changed after binding".to_owned(),
                });
            }

            if &adapter.configuration_key()? != adapter_configuration {
                return Err(KernelCallError::Invalid {
                    message: "selected kernel custom call adapter configuration changed after binding".to_owned(),
                });
            }

            Ok(Arc::clone(&components))
        };

        let code_generation_key = {
            let checked = checked.clone();
            Arc::new(move |report: &KernelCompilerReport| {
                let components = checked()?;
                let (compiler, target, options, _, _, adapter_configuration) = components.as_ref();
                if report.requested_schedule() != schedule {
                    return Err(KernelCallError::Invalid {
                        message: "compiler report does not match the bound schedule".into(),
                    });
                }
                let key = compiler
                    .code_generation_key(target, options, report)
                    .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
                checked()?;
                Ok(encode_length_prefixed_pair(&key, adapter_configuration))
            })
        };

        let inspect = {
            let checked = checked.clone();
            let code_generation_key = Arc::clone(&code_generation_key);
            Arc::new(move |source: KernelSource<'_>, action: Inspection<'_>| {
                let components = checked()?;
                let (compiler, target, options, ..) = components.as_ref();
                let definition = source.into_definition::<Extension>()?;
                let verified = definition.verify_with_limit(maximum_programs)?;
                let report = || compiler.report(&verified, target, options, &schedule);
                let admit = |facts: &KernelExecutionFacts| {
                    target.admit_execution(facts)?;
                    compiler
                        .admit(&verified, target, options, &schedule)
                        .map_err(|error| KernelCallError::Compiler(Arc::new(error)))
                };
                match action {
                    Inspection::Admit(facts) => admit(facts)?,
                    Inspection::Report(output) => *output = report(),
                    Inspection::Candidate { facts, reports, key } => {
                        let decisions = report();
                        checked()?;
                        // Key construction checks the binding both after admission and before returning the key.
                        let result = admit(facts).and_then(|()| code_generation_key(&decisions));
                        reports.push(decisions);
                        *key = result?;
                        return Ok(());
                    }
                }
                checked()?;
                Ok(())
            })
        };

        let compile: Arc<CompileKernel> = Arc::new(move |definition, facts, entry, cache| {
            let components = checked()?;
            let (compiler, target, options, adapter, compiler_configuration, adapter_configuration) =
                components.as_ref();
            target.admit_execution(facts)?;
            let definition = KernelSource::Staged(definition).into_definition::<Extension>()?;
            let verified = definition.verify_with_limit(maximum_programs)?;

            // A hit still requires live admission, including resource limits and cancellation. On a miss without disk
            // storage the compiler performs these checks itself.
            let admit = || {
                compiler
                    .admit(&verified, target, options, &schedule)
                    .map_err(|error| KernelCallError::Compiler(Arc::new(error)))?;
                checked().map(|_| ())
            };

            let entry = match entry {
                Some(Entry::Occupied(entry)) => {
                    admit()?;
                    return Ok(Cow::Borrowed(entry.into_mut()));
                }
                Some(Entry::Vacant(entry)) => Some(entry),
                None => None,
            };

            let execution = facts.execution_key()?;
            let configuration = encode_length_prefixed_pair(compiler_configuration, execution.as_bytes());
            let key = entry.as_ref().map(|entry| entry.key());
            let artifact = if let Some(((disk, authentication, handler), key)) = cache.zip(key) {
                admit()?;
                Some(KernelArtifact::new(disk, authentication, handler, key, &configuration, adapter_configuration))
            } else {
                None
            };

            let call = if let Some(call) = artifact
                .as_ref()
                .and_then(|entry| entry.load(&verified, &configuration, adapter, adapter_configuration))
            {
                checked()?;
                call
            } else {
                let output = verified.compile_and_check_configuration(
                    compiler,
                    target,
                    options,
                    &schedule,
                    compiler_configuration,
                )?;
                let semantic = key.map(|key| key.semantic.as_str());
                let call =
                    verified.build_custom_call(semantic, &configuration, &output, adapter, adapter_configuration)?;
                if let Some(artifact) = artifact {
                    artifact.store(&verified, adapter, &call);
                }
                call
            };

            Ok(match entry {
                Some(entry) => Cow::Borrowed(entry.insert(call)),
                None => Cow::Owned(call),
            })
        });

        Ok(Self {
            runtime,
            extension_type_id: TypeId::of::<Extension>(),
            configuration,
            maximum_programs,
            inspect,
            code_generation_key,
            compile,
            peers: None,
            assignments: None,
        })
    }

    /// Uses `binding` for every call with the same [semantic key](KernelDefinition::semantic_key) as `definition`. A
    /// later assignment replaces the previous one for the same key. Only the compiler that `binding` selects for this
    /// definition is assigned. Other definitions keep their current compilers.
    ///
    /// This also applies to the kernels that [automatic derivatives](KernelStagingContext#automatic-derivatives)
    /// call. To select a compiler for the pullback of a kernel, call this function for each of the
    /// [definitions](ryft_kernels::KernelTranspose::definitions) that
    /// [`VerifiedKernel::pullback`](ryft_kernels::VerifiedKernel::pullback) returns for the inputs that are
    /// differentiated and the outputs whose cotangent is not a structural zero, both in ascending order. A different
    /// selection of inputs or outputs has different definitions with their own semantic keys, so they use the default
    /// compiler unless they are assigned as well.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError::Type`] if `definition` has no exact semantic key.
    pub fn with_kernel<Extension: PortableKernelExtension>(
        mut self,
        definition: &KernelDefinition<Extension>,
        binding: Self,
    ) -> Result<Self, KernelCallError> {
        let key = definition.semantic_key()?;
        let binding = if binding.assignments.is_some() { binding.for_key(Some(&key)).clone() } else { binding };

        let assignments = match &mut self.assignments {
            Some(assignments) => assignments,
            None => {
                let default = self.clone();
                self.assignments.insert(Arc::new(KernelAssignments {
                    default,
                    bindings: BTreeMap::new(),
                    configuration: Vec::new(),
                }))
            }
        };
        let assignments = Arc::make_mut(assignments);
        assignments.bindings.insert(key, binding);

        assignments.configuration.clone_from(&self.configuration);
        for (key, binding) in &assignments.bindings {
            append_length_prefixed_pair(&mut assignments.configuration, key.as_bytes(), binding.configuration());
        }
        Ok(self)
    }

    /// Returns the binding for `definition`, using the default when the definition has no exact key or no assignment. A
    /// failure in the selected compiler propagates to the caller without trying another compiler.
    pub fn for_kernel<Extension: PortableKernelExtension>(&self, definition: &KernelDefinition<Extension>) -> &Self {
        if self.assignments.is_none() {
            return self;
        }
        self.for_key(definition.semantic_key().ok().as_deref())
    }

    /// Returns the default compiler's private runtime. The session checks the entire program before using it. A
    /// returned runtime cannot be installed as a session-wide [`RuntimeProvider`].
    #[inline]
    pub fn runtime(&self) -> Option<&KernelRuntime> {
        self.runtime.as_ref()
    }

    /// Returns the default compiler and adapter configuration followed by every assigned semantic key and its
    /// configuration in key order. Use [`Self::for_kernel`] to obtain just the selected compiler's configuration.
    #[inline]
    pub fn configuration(&self) -> &[u8] {
        match &self.assignments {
            Some(assignments) => &assignments.configuration,
            None => &self.configuration,
        }
    }

    /// Returns the host verifier work limit configured for the default compiler.
    #[inline]
    pub fn maximum_programs(&self) -> usize {
        self.maximum_programs
    }

    /// Combines the compiler's [code generation key](ryft_kernels::KernelCompilerConfiguration::code_generation_key)
    /// with the custom call adapter's configuration key. For per-kernel assignments, call this on the binding returned
    /// by [`Self::for_kernel`] for the definition that produced the [report](Self::report). The query uses the recorded
    /// compiler decisions without reconstructing or verifying the kernel. Pass the result to the same report's
    /// [`tuning_key`](KernelCompilerReport::tuning_key) to compare candidates for that kernel. For deployment and
    /// artifact compatibility checks, use [`Self::configuration`].
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] if the binding has per-kernel assignments, the report requests a different schedule,
    /// key construction fails or the compiler or adapter configuration has changed.
    #[inline]
    pub fn code_generation_key(&self, report: &KernelCompilerReport) -> Result<Vec<u8>, KernelCallError> {
        if self.assignments.is_some() {
            return Err(KernelCallError::Invalid {
                message: "select the compiler with `for_kernel` before computing the code generation key".into(),
            });
        }
        (self.code_generation_key)(report)
    }

    /// Checks the live target, compiler and portable body without emitting a custom call or executing the kernel.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] if verification, target compatibility, compiler admission or either configuration
    /// check fails.
    pub fn admit(&self, definition: &KernelDefinition, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
        (self.for_kernel(definition).inspect)(KernelSource::Portable(definition), Inspection::Admit(facts))
    }

    /// Describes compiler decisions for a portable definition. Call [`Self::admit`] to check the installation
    /// and actual execution target.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] if verification or a configuration check fails.
    pub fn report(&self, definition: &KernelDefinition) -> Result<KernelCompilerReport, KernelCallError> {
        let mut report = KernelCompilerReport::default();
        (self.for_kernel(definition).inspect)(KernelSource::Portable(definition), Inspection::Report(&mut report))?;
        Ok(report)
    }

    /// Selects a compiler when the caller has already computed the semantic key.
    pub(super) fn for_key(&self, key: Option<&str>) -> &Self {
        match &self.assignments {
            Some(assignments) => key.and_then(|key| assignments.bindings.get(key)).unwrap_or(&assignments.default),
            None => self,
        }
    }

    /// Verifies the staged body once and uses the same report for diagnostics and the code generation key. The report
    /// is retained even if admission or key construction fails. Compilation independently verifies the body attached to
    /// the staged call.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCallError`] if verification, admission or key construction fails, or if the compiler or custom
    /// call adapter configuration changes during inspection.
    pub(super) fn inspect_candidate(
        &self,
        definition: &KernelDefinition<KernelExtension>,
        facts: &KernelExecutionFacts,
        reports: &mut Vec<KernelCompilerReport>,
    ) -> Result<Vec<u8>, KernelCallError> {
        let mut key = Vec::new();
        (self.inspect)(KernelSource::Staged(definition), Inspection::Candidate { facts, reports, key: &mut key })?;
        Ok(key)
    }

    /// Returns whether this binding's captured configuration matches the given compiler and adapter key components.
    #[inline]
    pub(super) fn matches_configuration_components(
        &self,
        compiler_configuration: &[u8],
        adapter_configuration: &[u8],
    ) -> bool {
        self.assignments.is_none()
            && self.configuration == encode_length_prefixed_pair(compiler_configuration, adapter_configuration)
    }

    /// Returns the assigned bindings without their cached encoding for equality and hashing.
    fn bindings(&self) -> Option<&BTreeMap<String, Self>> {
        self.assignments.as_ref().map(|assignments| &assignments.bindings)
    }

    /// Verifies the attached body and returns its custom call before placement and source locations. A body without an
    /// exact semantic key bypasses both caches.
    fn compile<'o>(
        &self,
        definition: &KernelDefinition<KernelExtension>,
        facts: &KernelExecutionFacts,
        calls: &'o mut KernelCalls,
        disk: Option<&DiskCache>,
    ) -> Result<Cow<'o, CustomCallOperation>, KernelCallError> {
        let key = definition.semantic_key().ok();
        let binding = self.for_key(key.as_deref());
        let entry =
            key.map(|semantic| calls.compiled.entry(KernelCallKey { semantic, loops: loop_configuration(definition) }));
        let runtime = binding.runtime();

        // A repeated call still needs live admission, but its runtime requirements are already known.
        let cache = match &entry {
            Some(Entry::Occupied(_)) => return (binding.compile)(definition, facts, entry, None),
            Some(Entry::Vacant(_)) => disk.zip(runtime).and_then(|(disk, runtime)| {
                let authentication = calls.authentication.get_or_init(|| CacheKey::load(disk)).as_ref()?;
                Some((disk, authentication, runtime.provider().identifier()))
            }),
            None => None,
        };
        let call = (binding.compile)(definition, facts, entry, cache)?;

        let identifier = runtime.map(|runtime| runtime.provider().identifier());
        if let Some(identifier) = identifier
            && !calls.runtimes.contains_key(identifier)
        {
            calls.runtimes.insert(identifier.to_owned(), runtime.cloned());
        }

        // A private provider applies to the entire invocation. Another adapter cannot use it by naming the same handler
        // or declaring its requirement, regardless of which call we visit first.
        if self.assignments.is_some() {
            let requirements = call
                .runtime_requirements()
                .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
            for name in std::iter::once(call.target_name()).chain(requirements.iter().map(|r| r.identifier())) {
                if Some(name) != identifier {
                    calls.runtimes.insert(name.to_owned(), None);
                }
            }
        }

        Ok(call)
    }
}

impl Debug for KernelCompilerBinding {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KernelCompilerBinding")
            .field("extension_type_id", &self.extension_type_id)
            .field("configuration", &self.configuration())
            .field("maximum_programs", &self.maximum_programs)
            .finish_non_exhaustive()
    }
}

impl PartialEq for KernelCompilerBinding {
    fn eq(&self, other: &Self) -> bool {
        self.extension_type_id == other.extension_type_id
            && self.runtime.is_some() == other.runtime.is_some()
            && self.configuration == other.configuration
            && self.maximum_programs == other.maximum_programs
            && self.peers == other.peers
            && self.bindings() == other.bindings()
    }
}

impl Eq for KernelCompilerBinding {}

impl Hash for KernelCompilerBinding {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.extension_type_id.hash(state);
        self.runtime.is_some().hash(state);
        self.configuration.hash(state);
        self.maximum_programs.hash(state);
        self.peers.hash(state);
        self.bindings().hash(state);
    }
}

/// Single compiler bindings in semantic key order, independent of the order of assignment.
#[derive(Clone)]
struct KernelAssignments {
    /// The original binding without any assignments.
    default: KernelCompilerBinding,

    /// The compiler to use for each explicitly assigned definition.
    bindings: BTreeMap<String, KernelCompilerBinding>,

    /// The default configuration followed by each semantic key and its compiler and adapter configuration.
    configuration: Vec<u8>,
}

/// A caller can inspect a portable definition directly. Staged calls retain their extension operations until inspection
/// or compilation selects a compiler.
enum KernelSource<'o> {
    /// A portable definition supplied directly by the caller.
    Portable(&'o KernelDefinition),

    /// A staged definition whose extension operations must belong to the selected compiler's family.
    Staged(&'o KernelDefinition<KernelExtension>),
}

impl KernelSource<'_> {
    /// Converts the body to the selected compiler's family, rejecting extensions from any other family.
    fn into_definition<Extension>(self) -> Result<KernelDefinition<Extension>, KernelCallError>
    where
        Extension: PortableKernelExtension + TryFrom<KernelExtension, Error = ProgramError>,
    {
        let (operation, body) = match self {
            Self::Portable(definition) => (
                definition.operation(),
                definition.body().map_operations(|operation| Ok(operation.clone().with_extension::<Extension>())),
            ),
            Self::Staged(definition) => (
                definition.operation(),
                definition.body().map_operations(|operation| operation.clone().map_extension(Extension::try_from)),
            ),
        };
        let body = body.map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
        Ok(KernelDefinition::new(operation.clone(), body)?)
    }
}

/// Inspects a kernel using the same compiler and adapter as the bound compilation callback.
type InspectKernel = dyn Fn(KernelSource<'_>, Inspection<'_>) -> Result<(), KernelCallError> + Send + Sync;

/// Derives the combined code generation key from the binding and an existing compiler report.
type ComputeCodeGenerationKey = dyn Fn(&KernelCompilerReport) -> Result<Vec<u8>, KernelCallError> + Send + Sync;

/// Compiles a kernel with the binding's explicitly selected extension family.
type CompileKernel = dyn Send
    + Sync
    + for<'o> Fn(
        &KernelDefinition<KernelExtension>,
        &KernelExecutionFacts,
        Option<Entry<'o, KernelCallKey, CustomCallOperation>>,
        Option<(&DiskCache, &CacheKey, &str)>,
    ) -> Result<Cow<'o, CustomCallOperation>, KernelCallError>;

/// Operations on a verified body that need access to the typed compiler behind a binding.
enum Inspection<'a> {
    /// Checks live target support, compiler availability and body admission.
    Admit(&'a KernelExecutionFacts),

    /// Records the compiler's handling of the requested settings.
    Report(&'a mut KernelCompilerReport),

    /// Performs the three queries for a single call in a candidate region.
    Candidate {
        /// Runtime and device capabilities used for live admission.
        facts: &'a KernelExecutionFacts,

        /// Compiler reports collected in program order, including the first rejected call.
        reports: &'a mut Vec<KernelCompilerReport>,

        /// Code generation key written only after successful admission.
        key: &'a mut Vec<u8>,
    },
}

/// Resources shared by all reachable calls during one selection.
#[derive(Default)]
struct KernelCalls {
    /// Unplaced calls available for reuse.
    compiled: HashMap<KernelCallKey, CustomCallOperation>,

    /// Loaded once, only if a selected binding can use the disk cache.
    authentication: OnceCell<Option<CacheKey>>,

    /// Private providers in identifier order. A conflicting call permanently excludes its identifier.
    runtimes: BTreeMap<String, Option<KernelRuntime>>,
}

/// A program after selection and the private providers authorized for its generated calls.
#[derive(Debug)]
pub(crate) struct SelectedKernels {
    /// The program with reachable kernel calls replaced by XLA custom calls.
    program: FlatProgram<Session>,

    /// Private runtimes available to the generated calls, deduplicated and sorted by provider identifier.
    runtimes: Vec<KernelRuntime>,
}

impl SelectedKernels {
    /// Returns the program after kernel selection.
    pub(crate) fn program(&self) -> &FlatProgram<Session> {
        &self.program
    }

    /// Takes the private runtimes for the invocation, leaving the program available for lowering.
    pub(crate) fn take_runtimes(&mut self) -> Vec<KernelRuntime> {
        std::mem::take(&mut self.runtimes)
    }
}

/// Checks the placement of previously compiled kernel calls, selects reachable kernel calls, discharges their state
/// proven local, and extracts the remaining region closure. A program that needs no replacements returns [`None`].
/// Dormant transform rule regions retain their unselected carriers until a transform makes them executable. A kernel
/// operation outside a selected call is rejected only in a region that `lowering_rules` emit for `target_platforms`,
/// `target_platforms` must be non-empty.
pub(crate) fn select_kernels(
    program: &FlatProgram<Session>,
    binding: Option<&KernelCompilerBinding>,
    target_platforms: &[String],
    lowering_rules: &LoweringRules,
    disk_cache: Option<&DiskCache>,
    execution_facts: impl FnOnce() -> Result<KernelExecutionFacts, KernelCallError>,
) -> Result<Option<SelectedKernels>, KernelCallError> {
    /// Manual axes common to every executable path to each region, keyed by region identifier and axis name.
    type ExecutableRegions = HashMap<RegionId, BTreeMap<String, LogicalMesh>>;

    /// Rejects any kernel operation remaining in a region that `lowering_rules` emit for `platform`.
    fn validate_no_emitted_kernels(
        program: &FlatProgram<Session>,
        platform: &str,
        lowering_rules: &LoweringRules,
    ) -> Result<(), KernelCallError> {
        // Only the regions that lowering emits for `platform` must be free of kernel operations,
        // as lowering never emits the others.
        for region in program.entry_region_ref().emitted_regions(Some(platform), lowering_rules, CallTraversal::Enter) {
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
    ) -> Result<(ExecutableRegions, bool, bool), KernelCallError> {
        // A selected call owns its entire body. Do not separately select descendants that its compiler consumes.
        // Ordinary computation edges remain visible, omitted bodies and dormant rule edges are skipped without being
        // compiled, and stray kernel operations are tracked so programs without any kernel call still reject them.
        let mut executable_regions = ExecutableRegions::new();
        let mut pending: Vec<(RegionId, BTreeMap<String, LogicalMesh>)> = vec![(program.entry(), BTreeMap::new())];
        let mut has_kernel = false;
        let mut has_unselected_kernel = false;
        while let Some((id, mut bound_axes)) = pending.pop() {
            if let Some(previous) = executable_regions.get(&id) {
                // A shared region must be safe under every executable caller, including an unbound caller or one
                // with a different mesh topology.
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
                    Operation::Array(ArrayOperation::CustomCall(call)) | Operation::CustomCall(call)
                        if call.attributes().iter().any(|(name, _)| {
                            name == PEER_COUNTERS_ATTRIBUTE || name == PEER_COLLECTIVE_OUTPUTS_ATTRIBUTE
                        }) =>
                    {
                        // Only selection can attach a peer allocation after checking all enclosing regions.
                        return Err(KernelCallError::Invalid {
                            message: "native peer allocations require a checked kernel binding".to_owned(),
                        });
                    }
                    Operation::Array(ArrayOperation::CustomCall(call)) | Operation::CustomCall(call)
                        if call.has_kernel_attribute() =>
                    {
                        // A previously compiled kernel can be bound directly without a compiler binding. It still
                        // consumes local shards, so check its actual inputs under every enclosing manual region.
                        for (index, input) in instruction.inputs().iter().enumerate() {
                            if let Type::Array(r#type) = region.atoms()[input.index()].r#type().as_ref()
                                && let Some(sharding) = r#type.sharding()
                            {
                                validate_kernel_input_sharding(index, sharding, &bound_axes)?;
                            }
                        }
                        continue;
                    }
                    Operation::Kernel(KernelOperation { operation: PortableKernelOperation::Call(_), .. }) => {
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

        Ok((executable_regions, has_kernel, has_unselected_kernel))
    }

    /// Merges executable-region reachability across `target_platforms`, intersecting enclosing manual mesh axes when
    /// a region is reachable on multiple platforms and OR-ing kernel discovery flags across all platforms.
    fn collect_executable_regions_for_platforms(
        program: &FlatProgram<Session>,
        target_platforms: &[String],
        lowering_rules: &LoweringRules,
    ) -> Result<(ExecutableRegions, bool, bool), KernelCallError> {
        let mut executable_regions = ExecutableRegions::new();
        let mut has_kernel = false;
        let mut has_unselected_kernel = false;
        for target_platform in target_platforms {
            let (platform_regions, platform_has_kernel, platform_has_unselected_kernel) =
                collect_executable_regions(program, target_platform, lowering_rules)?;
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
        Ok((executable_regions, has_kernel, has_unselected_kernel))
    }

    if target_platforms.is_empty() {
        return Err(KernelCallError::Invalid {
            message: "kernel selection requires at least one target platform".to_owned(),
        });
    }

    let (executable_regions, has_kernel, has_unselected_kernel) =
        collect_executable_regions_for_platforms(program, target_platforms, lowering_rules)?;
    if !has_kernel && !has_unselected_kernel {
        return Ok(None);
    }

    if !has_kernel {
        for platform in target_platforms {
            validate_no_emitted_kernels(program, platform, lowering_rules)?;
        }
        return Ok(None);
    }

    let binding = binding.ok_or_else(|| KernelCallError::Invalid {
        message: "kernel call has no explicitly enabled XLA compiler binding".to_owned(),
    })?;

    let facts = execution_facts()?;
    let mut calls = KernelCalls::default();
    let mut peer_call = false;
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
                        && let Operation::Kernel(KernelOperation {
                            operation: PortableKernelOperation::Call(operation),
                            peers,
                        }) = instruction.operation()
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
                        let output_types = operation.output_types_for(&actual_input_types)?;

                        // Kernel parameter types omit placement. Validate the placement of the values that the call
                        // receives, preserving original input indices for diagnostics.
                        for (input_index, r#type) in actual_input_types.iter().enumerate() {
                            if let Type::Array(r#type) = r#type
                                && let Some(sharding) = r#type.sharding()
                            {
                                validate_kernel_input_sharding(input_index, sharding, bound_axes)?;
                            }
                        }

                        // The compiler sees the per-device kernel. The custom call that replaces the kernel call is
                        // declared for the placement of the values that the call receives and must give its outputs
                        // the types that the kernel call gave them, since the instruction keeps its output atoms.
                        let selected = binding.for_kernel(&definition);
                        if peers != &selected.peers {
                            let message = if peers.is_some() {
                                "native peer call requires its original compiler binding"
                            } else {
                                "native peer compiler accepts only its own staged call"
                            };
                            return Err(KernelCallError::Invalid { message: message.to_owned() });
                        }

                        if let Some(peers) = peers {
                            if peer_call {
                                return Err(KernelCallError::Invalid {
                                    message: "only one native peer call per executable is supported".to_owned(),
                                });
                            }
                            peers.validate(program, RegionId::new(index), &definition, &facts, &actual_input_types)?;
                            peer_call = true;
                        }

                        let compiled = binding.compile(&definition, &facts, &mut calls, disk_cache)?;
                        let mut compiled = placed_custom_call(&compiled, &actual_input_types, &output_types)?;
                        if let Some(peers) = peers {
                            compiled = compiled.with_attribute(PEER_COUNTERS_ATTRIBUTE, peers.counters);
                            if !peers.collective_outputs.is_empty() {
                                let outputs = peers.collective_outputs.clone();
                                compiled = compiled.with_attribute(PEER_COLLECTIVE_OUTPUTS_ATTRIBUTE, outputs);
                            }
                        }

                        // Keep the call site and the kernel body in MLIR locations. Adding them to the handler's
                        // attributes would change the persistent compilation key when a source line moves.
                        let origins = definition
                            .body()
                            .regions()
                            .iter()
                            .flat_map(|region| region.instructions())
                            .map(|instruction| instruction.provenance().clone());
                        let provenance =
                            Provenance::fused(std::iter::once(instruction.provenance().clone()).chain(origins));

                        return Ok(Instruction::new(
                            compiled.into(),
                            instruction.inputs().to_vec(),
                            instruction.outputs().to_vec(),
                            vec![],
                        )
                        .with_provenance(provenance));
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

    // Release the unplaced images and their keys before `to_program` copies the reachable regions.
    drop(calls.compiled);

    let arena =
        RegionArena::from_regions(regions).map_err(|error| KernelCallError::Invalid { message: error.to_string() })?;
    let selected = RegionRef::new(&arena, program.entry())
        .map_err(|error| KernelCallError::Invalid { message: error.to_string() })?
        .to_program();

    for platform in target_platforms {
        validate_no_emitted_kernels(&selected, platform, lowering_rules)?;
    }

    Ok(Some(SelectedKernels { program: selected, runtimes: calls.runtimes.into_values().flatten().collect() }))
}

/// Builds the ordinary functional primal region shared by canonical composite carriers, which applies `definition` to
/// inputs of `input_types`. These are its declared input types up to their shardings (e.g., the local shards of a
/// manual region).
pub(super) fn kernel_program<Extension: PortableKernelExtension + Into<KernelExtension>>(
    definition: &KernelDefinition<Extension>,
    input_types: Vec<Type>,
) -> Result<FlatProgram<Session>, ProgramError> {
    let mut builder = ProgramBuilder::new();
    let input_count = input_types.len();
    let inputs = input_types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
    let (operation, body) = Operation::stage_kernel_call(definition)?;
    let body_region = builder.import_program(body);
    let outputs = builder.add_instruction(operation, vec![body_region], inputs, None)?.to_vec();
    builder.build(
        outputs,
        vec![Placeholder; input_count],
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

    /// Forwards [`PortableKernelExtension::read_condition_input`].
    fn erased_read_condition_input(&self) -> Option<usize>;

    /// Forwards [`PortableKernelExtension::reference_slice`].
    fn erased_reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice>;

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

    /// Forwards [`CoreOperation::allows_reference_access_through_region_input`].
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
    #[inline]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[inline]
    fn erased_eq(&self, other: &dyn Any) -> bool {
        other.downcast_ref::<Self>().is_some_and(|other| self == other)
    }

    #[inline]
    fn erased_hash(&self, mut state: &mut dyn Hasher) {
        // Operations of different families may hash their payloads alike, so the family is part of the hash.
        TypeId::of::<Self>().hash(&mut state);
        self.hash(&mut state);
    }

    #[inline]
    fn erased_base_input_count(&self) -> usize {
        self.base_input_count()
    }

    #[inline]
    fn erased_reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        self.reference_access_descriptor(input_index)
    }

    #[inline]
    fn erased_with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<KernelExtension, ProgramError> {
        self.with_reference_access_transforms(input_index, transforms).map(KernelExtension::new)
    }

    #[inline]
    fn erased_semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        self.semantic_key(identity)
    }

    #[inline]
    fn erased_memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        self.memory_semantics()
    }

    #[inline]
    fn erased_read_condition_input(&self) -> Option<usize> {
        self.read_condition_input()
    }

    #[inline]
    fn erased_reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
        self.reference_slice(input_index)
    }

    #[inline]
    fn erased_replay_cost(&self) -> Option<usize> {
        self.replay_cost()
    }

    #[inline]
    fn erased_name(&self) -> &'static str {
        self.name()
    }

    #[inline]
    fn erased_defined_type_identities(&self) -> Cow<'_, [<Type as CoreType>::Identity]> {
        self.defined_type_identities()
    }

    #[inline]
    fn erased_region_slots(&self) -> &'static [RegionSlot] {
        self.region_slots()
    }

    #[inline]
    fn erased_validate_region_interfaces(
        &self,
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<(), ProgramError> {
        self.validate_region_interfaces(region_interfaces)
    }

    #[inline]
    fn erased_infer_region_input_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Option<Vec<Type>>>, TypeError> {
        self.infer_region_input_types(input_types, region_interfaces)
    }

    #[inline]
    fn erased_infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        self.infer_output_types(input_types, region_interfaces)
    }

    #[inline]
    fn erased_fold(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Option<Vec<OperationFoldOutput>>, TypeError> {
        self.fold(input_types, region_interfaces)
    }

    #[inline]
    fn erased_input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
        self.input_region_provenance(region_index, input_index)
    }

    #[inline]
    fn erased_output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
        self.output_region_provenance(output_index)
    }

    #[inline]
    fn erased_region_data_flow(&self) -> RegionDataFlow<'_> {
        self.region_data_flow()
    }

    #[inline]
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

    #[inline]
    fn erased_is_zero(&self, output_index: usize) -> bool {
        self.is_zero(output_index)
    }

    #[inline]
    fn erased_region_capture_input_count(&self, region_index: usize) -> Option<usize> {
        self.region_capture_input_count(region_index)
    }

    #[inline]
    fn erased_reference_output_identity_input(&self, output_index: usize) -> Option<usize> {
        self.reference_output_identity_input(output_index)
    }

    #[inline]
    fn erased_allows_reference_access_through_region_input(
        &self,
        region_index: usize,
        mode: ReferenceAccessMode,
    ) -> bool {
        self.allows_reference_access_through_region_input(region_index, mode)
    }

    #[inline]
    fn erased_defers_reference_discharge(&self) -> bool {
        self.defers_reference_discharge()
    }

    #[inline]
    fn erased_requires_fresh_storage(&self) -> bool {
        self.requires_fresh_storage()
    }

    #[inline]
    fn erased_effects(&self) -> Cow<'_, Effects> {
        self.effects()
    }

    #[inline]
    fn erased_render(&self, formatter: &mut Formatter<'_>, indentation: usize) -> std::fmt::Result {
        self.render(formatter, indentation)
    }

    #[inline]
    fn erased_rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<KernelExtension, TypeError> {
        self.rename_type_identities(renaming).map(KernelExtension::new)
    }
}

/// Restores the attached body for the core verifier. Fold the array constants that
/// [`KernelCallOperationFamily::stage_kernel_call`] materialized back into literal atoms and keep explicit kernel
/// constant instructions intact. Retained operation metadata is never a body proof.
pub(super) fn definition_from_body(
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
                                operation.operation.clone(),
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

/// Returns the error for a kernel call that has no automatic derivative because of `error`.
fn unsupported_derivative<E: Into<KernelTransformError>>(error: E) -> DifferentiationError {
    let reason = match error.into() {
        KernelTransformError::Unsupported { message } => message,
        error => error.to_string(),
    };

    ProgramError::UnsupportedOperation {
        message: format!("{reason} (use an explicit kernel derivative or a pure fallback instead)"),
    }
    .into()
}

/// Converts a `cotangent` that a transposed kernel call returned to `target`, which is the cotangent type of the input
/// that it belongs to. All outputs of a kernel call vary over every manual axis that any of its inputs varies over, and
/// they carry no other placement.
fn place_cotangent(
    context: &TracingContext<Constant, Operation>,
    mut cotangent: Tracer<TracingContext<Constant, Operation>>,
    target: &Type,
) -> Result<Tracer<TracingContext<Constant, Operation>>, DifferentiationError> {
    let target = <&ArrayType>::try_from(target)?;

    // Each shard along an axis over which the input does not vary holds one contribution to its cotangent. The
    // transposition rule of `CallOperation` sums the cotangents of its inputs in the same way.
    let sharding = <&ArrayType>::try_from(cotangent.r#type().as_ref())?.sharding().cloned();
    if let Some(sharding) = sharding {
        for axis in sharding.varying_manual_axes() {
            if !target.sharding().is_some_and(|target| target.varying_manual_axes().contains(axis)) {
                let sum =
                    ParallelReduceOperation::new(ReductionKind::Sum, axis.clone()).with_mesh(sharding.mesh().clone());
                cotangent = context.bind(ArrayOperation::from(sum), vec![], &[cotangent])?.remove(0);
            }
        }
    }

    let cotangent = ValueProjection::<ArrayType>::into_projected(cotangent)?;
    Ok(cotangent.unalign_cotangent(target)?.into_value())
}

/// Encodes a pair of binary key components with little-endian 64-bit length prefixes so that distinct partitions
/// never collide.
fn encode_length_prefixed_pair(first: &[u8], second: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 * size_of::<u64>() + first.len() + second.len());
    append_length_prefixed_pair(&mut bytes, first, second);
    bytes
}

/// Appends two components to an existing configuration without copying earlier components.
fn append_length_prefixed_pair(bytes: &mut Vec<u8>, first: &[u8], second: &[u8]) {
    for component in [first, second] {
        bytes.extend_from_slice(&(component.len() as u64).to_le_bytes());
        bytes.extend_from_slice(component);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::error::Error as _;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{io, iter};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    use ryft_core::{
        ADD_OPERATION_NAME, AddOperation, Array as CoreArray, ArrayIrOperation, ArrayReference,
        ArrayReferenceDischarge, AssertOperation, BatchedProgram, BatchingLevelExtent, Broadcast, CallOperation,
        CompilationCacheDomain, CompilationDomain, CompilationTracer, CompositeKey, Condition, ConditionOperation,
        CotangentDestinationKind, CustomRuleDefinition, CustomRuleRegistration, Device, DimensionBounds,
        DimensionFromScalarOperation, DimensionType, Dot, DotDimensionNumbers, EffectClasses, EmptyRegionDriver,
        Error as CoreError, InstructionId, Layout, LiftedCustomRules, MUL_OPERATION_NAME, Memory, MeshAxis, Mul,
        MulOperation, NamedComposite, NothingSavable, PARALLEL_PERMUTE_OPERATION_NAME, ParameterProjection,
        PartialEvaluation, PartitionedProgram, PrintOperation, ProgramBatchingOutputAxesPolicy, ProvenanceScope,
        RecursiveReferenceDischargeDriver, Reduce, ReferenceAddUpdate, ReferenceAtomicAddUpdate,
        ReferenceDischargeTarget, ReferenceNewOperation, ReferenceRead, ReferenceReadOperation, ReferenceRoot,
        ReferenceSource, ReferenceType, ReferenceWrite, ReferenceWriteOperation, RegionDriver, RematerializeOperation,
        ReshapeOperation, ResidualPolicyReference, ReverseModeDifferentiate, SCAN_OPERATION_NAME, ScanOperation,
        ShardMapOptions, Sin, StagedFunction, StagedProgram, TiledLayout, TransferToMemoryOperation,
        Value as CoreValue, WhileOperation, composite, differentiate_in_parent_at, shard_map,
    };
    use ryft_kernels::{
        BlockMapping, BoundaryPolicy, DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, Grid, GridAxis,
        KERNEL_CALL_OPERATION_NAME, KernelCompilationError, KernelCompilerConfiguration, KernelContextExtension,
        KernelInitializationError, KernelParameter, MappingExpression, ParameterWindow, PeerReduction, PeerSignal,
        PeerStep, PeerWindow, TileLoadOperation, VerifiedKernel,
    };
    use ryft_macros::kernel;
    use ryft_pjrt::extensions::ffi::{
        FfiBufferType, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput, FfiTypeId,
        XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };

    use crate::kernels::tests::{
        FixtureAdapter as Adapter, FixtureCompiler as Compiler, FixtureTarget, ImageAdapter, binding, cpu_binding,
        definition, interpreting_binding, loop_definition, mapping_assertion_definition,
    };
    use crate::kernels::{KERNEL_SCHEMA_ATTRIBUTE, KERNEL_SEMANTIC_ATTRIBUTE, configuration_digest};
    use crate::lowering::programs::ProgramLoweringAnalysisExtension;
    use crate::lowering::rules::tests::DefaultLoweringRule;
    use crate::lowering::tests::test_manual_mesh;
    use crate::operations::composites::tests::SquareLoweringRule;
    use crate::sessions::targets::tests::target;
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
    };
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, ArrayTracer, CompilationOptions, CompositeReplacement,
        ExtentBucketing, FromPjrt, InputExtentBucketing, LoweringOptions, LoweringRule, LoweringRuleContext,
        ORDERED_IO_RUNTIME_IDENTIFIER, PlacementOptions, ProgramLoweringExtension, Reference,
        SessionCompilationOptions, Value, compile, jit, ordered_io_runtime_provider, trace_with_context,
    };

    use super::*;

    /// Builds programs in the XLA operation family.
    type TestBuilder = ProgramBuilder<Constant, Operation>;

    /// Builds portable kernel bodies before staging into the XLA operation family.
    type KernelBuilder = ProgramBuilder<ArrayIrValue<CoreArray>, PortableKernelOperation>;

    impl KernelCompilerBinding {
        /// Counts entries into the binding's body verifier, independently of the compilation callback.
        pub(crate) fn with_inspection_count(mut self, count: Arc<AtomicUsize>) -> Self {
            let inspect = self.inspect;
            self.inspect = Arc::new(move |definition, action| {
                count.fetch_add(1, Ordering::Relaxed);
                inspect(definition, action)
            });
            self
        }
    }

    impl SelectedKernels {
        /// Returns the private runtimes of the selected calls in provider identifier order.
        fn runtimes(&self) -> &[KernelRuntime] {
            &self.runtimes
        }

        /// Consumes a selection when a test needs only the program.
        fn into_program(self) -> FlatProgram<Session> {
            self.program
        }
    }

    /// Traces XLA programs without an execution session.
    type TestContext = TracingContext<Constant, Operation>;

    /// A value traced by [`TestContext`].
    type TestTracer = Tracer<TestContext>;

    /// Pure kernel extension family whose one operation returns its input unchanged and carries an opaque `key`.
    /// `FAMILY` distinguishes otherwise identical families, so that tests can stage the operations of one family
    /// and select a compiler for another. The largest key instead declares a read condition and a slice.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct FixtureExtension<const FAMILY: usize> {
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
        fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
            let _ = identity;
            if self.key == 0 {
                return Err(TypeError::invalid("fixture extension has no semantic key"));
            }
            let mut key = b"ryft-xla.test.fixture\0v1\0".to_vec();
            key.extend_from_slice(&(FAMILY as u64).to_le_bytes());
            key.extend_from_slice(&self.key.to_le_bytes());
            Ok(key)
        }

        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            Ok(KernelExtensionMemorySemantics::Synchronous)
        }

        fn read_condition_input(&self) -> Option<usize> {
            (self.key == u32::MAX).then_some(2)
        }

        fn reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
            (self.key == u32::MAX && input_index == 1).then(|| KernelReferenceSlice::new(0, 4, 8))
        }

        fn replay_cost(&self) -> Option<usize> {
            Some(1)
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

    /// Returns deterministic PJRT facts for the fixture compiler.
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

    /// Describes a GPU with device attributes distinct from those of its client.
    fn gpu_device() -> KernelDeviceFacts {
        KernelDeviceFacts::new(
            "gpu",
            BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("9.0".to_owned()))]),
        )
    }

    /// Describes an offline client with two devices in mesh order.
    fn gpu_facts() -> KernelExecutionFacts {
        KernelExecutionFacts::new(
            "cuda",
            "12.8",
            PjrtVersion { major: 0, minor: 115 },
            true,
            BTreeMap::from([("driver".to_owned(), PjrtValue::I64(570))]),
            vec![gpu_device(), KernelDeviceFacts::new("other", BTreeMap::new())],
        )
    }

    /// Returns a call over a single read-write scalar.
    fn scalar_call() -> KernelCallOperation {
        KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap()
    }

    /// Traces a scalar identity through a typed operation of the fixture compiler. A zero key models an extension
    /// without a semantic encoding.
    pub(crate) fn extended_definition(key: u32) -> KernelDefinition<FixtureExtension<0>> {
        KernelDefinition::trace(scalar_call(), |(references, _)| {
            let input = references[0].read()?;
            let output = references[0].context().bind(
                PortableKernelOperation::Extension(FixtureExtension::<0> { key }),
                vec![],
                &[input],
            )?;
            references[0].write(&output[0])
        })
        .unwrap()
    }

    /// Returns an identity kernel whose native body stays opaque to derivative construction.
    fn differentiable_definition() -> KernelDefinition {
        KernelDefinition::trace(scalar_call(), |(references, _)| references[0].write(&references[0].read()?)).unwrap()
    }

    /// A scalar floating-point square kernel matching [`SquareLoweringRule`].
    fn square_definition() -> KernelDefinition {
        KernelDefinition::trace(scalar_call(), |(references, _)| {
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
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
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

    /// Creates a single-device CPU session that lowers kernels to the registered add-one custom call.
    fn add_one_session() -> (Session, DeviceMesh) {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client).unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap();
        let cpu_binding = cpu_binding(&[1], ADD_ONE_CUSTOM_CALL_TARGET, 1);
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

    /// Creates a CPU session over all devices of `mesh` that compiles kernels with `binding`.
    fn kernel_session(mesh: LogicalMesh, binding: KernelCompilerBinding) -> Session {
        let client = cpu_client(mesh.device_count());
        let devices = client.addressable_devices().unwrap();
        let devices = devices.into_iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        Session::builder()
            .client(client)
            .compilation_options(SessionCompilationOptions::new().with_kernel_compiler_binding(binding))
            .build()
            .unwrap()
            .with_device_mesh(DeviceMesh::new(mesh, devices).unwrap())
    }

    /// Runs `program` eagerly in `session` on `f32` arrays with the elements `inputs` and returns the output elements.
    fn interpret_elements(session: &Session, program: &FlatProgram<Session>, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
        assert_eq!(inputs.len(), program.input_count());
        let inputs = inputs
            .iter()
            .zip(program.input_types().iter())
            .map(|(elements, r#type)| {
                let r#type = <&ArrayType>::try_from(r#type).unwrap().clone();
                let bytes = elements.iter().copied().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
                Value::Array(Array::from_host_buffer(session, r#type, None, None, bytes).unwrap())
            })
            .collect();
        program
            .interpret_in_context(session, inputs)
            .unwrap()
            .into_iter()
            .map(|output| {
                let Value::Array(output) = output else { panic!("expected an array") };
                output.copy_to_host().unwrap().elements::<f32>().unwrap()
            })
            .collect()
    }

    /// Compiles `program` for `session` and runs it on `f32` arrays with the elements `inputs`.
    fn execute_elements(session: &Session, program: &FlatProgram<Session>, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
        let function = jit::<_, Vec<ArrayType>, Vec<ArrayType>, _>(
            |(), inputs: Vec<ArrayCompilationTracer>| {
                let inputs = inputs.into_iter().map(ValueProjection::<ArrayType>::from_projected);
                let inputs = inputs.collect::<Vec<CompilationTracer<Session>>>();
                let context = inputs[0].context().clone();
                let outputs = program.interpret_in_context(&context, inputs)?.into_iter();
                Ok(outputs.map(ValueProjection::<ArrayType>::into_projected).collect::<Result<Vec<_>, _>>()?)
            },
            session,
            CompilationOptions::new(session.device_mesh().unwrap().clone()),
        );
        let types = program.input_types();
        let arrays = types.iter().zip(inputs).map(|(r#type, elements)| {
            let r#type = <&ArrayType>::try_from(r#type).unwrap().clone();
            let bytes = elements.iter().copied().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
            Array::from_host_buffer(session, r#type, None, None, bytes).unwrap()
        });
        let outputs = function.execute((), arrays.collect()).unwrap();
        outputs.iter().map(|output| output.copy_to_host().unwrap().elements::<f32>().unwrap()).collect()
    }

    /// Returns the semantic keys of the kernel calls in the entry region of `program`, in program order.
    fn kernel_keys(program: &FlatProgram<Session>) -> Vec<String> {
        program
            .instructions()
            .iter()
            .filter_map(|instruction| {
                let Operation::Kernel(operation) = instruction.operation() else { return None };
                let PortableKernelOperation::Call(call) = operation.operation() else { return None };
                let body = program.region_ref(instruction.regions()[0]).unwrap();
                Some(definition_from_body(call, body).unwrap().semantic_key().unwrap())
            })
            .collect()
    }

    /// Returns the types of a left matrix with `size` rows, a right matrix with `size` columns and a weight for each of
    /// these columns.
    fn weighted_product_types(size: usize, depth: usize) -> [ArrayType; 3] {
        [vec![size, depth], vec![depth, size], vec![size]].map(|shape| ArrayType::new_static(DataType::F32, shape))
    }

    /// Returns the gradient of the sum of the squares of a matrix product whose columns are scaled by weights. If
    /// `is_native`, then kernels compute the product and the scaling. Every grid point of the product shares its
    /// windows with other ones, and all grid points of the scaling share the weights.
    fn weighted_product_gradient(size: usize, depth: usize, is_native: bool) -> FlatProgram<Session> {
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0]))]
        fn scaled(
            #[input(data_type = F32, rank = 1)] scale: &Array,
            #[input(data_type = F32, rank = 2, block = [1, x.shape()[1]], index = [i, 0])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0], x.shape()[1]], block = [1, x.shape()[1]], index = [i, 0])]
            y: &mut Array,
        ) {
            y.store(x.load() * scale.load().broadcast([1, x.shape()[1]], [1]));
        }

        let [left, right, scale] = weighted_product_types(size, depth);
        trace_with_context(
            |_, inputs: (ArrayTracer, ArrayTracer, ArrayTracer)| {
                let (_, gradient) = differentiate_in_parent_at(inputs).value_and_gradient(|(left, right, scale)| {
                    let output = if is_native {
                        scaled(&scale, &matrix_product(&left, &right)?)?
                    } else {
                        let product = left.dot(&right, &DotDimensionNumbers::matmul())?;
                        product * scale.broadcast_to([size, size])?
                    };
                    (&output * &output).sum(&[0, 1])
                })?;
                Ok(gradient)
            },
            (left, right, scale),
        )
        .unwrap()
        .into_flat_program()
    }

    /// Returns `count` small integers.
    fn small_integers(count: usize, seed: usize) -> Vec<f32> {
        (0..count).map(|index| ((index * 7 + seed) % 5) as f32 - 2.).collect()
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
        assert_eq!(inputs.len(), program.input_count());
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
                let output = value.copy_to_host().unwrap();
                let [result]: [f32; 1] = output.elements::<f32>().unwrap().try_into().unwrap();
                result
            })
            .collect()
    }

    /// Creates an ordinary XLA graph with a real attached scalar kernel body.
    fn program() -> FlatProgram<Session> {
        let definition = definition();
        TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().call_kernel(&definition, &inputs),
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
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap(),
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
        batch_packed(definition, vec![(packed, Some(0)), (accumulator, None)], axis_sharding, Vec::new()).unwrap()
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
        batch_packed(definition, vec![(packed, Some(1))], ShardingDimension::Replicated, bound_axes)
    }

    /// Batches `definition` like [`batch_sharded`] over a packed input in `memory`, in a trace without enclosing
    /// manual regions.
    fn batch_sharded_with_memory(
        definition: &KernelDefinition,
        sharding: Sharding,
        memory: Memory,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let packed = ArrayType::new_static(DataType::F32, [3, 4]).with_memory(memory).with_sharding(sharding).unwrap();
        batch_packed(definition, vec![(packed, Some(1))], ShardingDimension::Replicated, Vec::new())
    }

    /// Batches four items of `definition` over the given packed inputs and batch axes, in a fresh trace whose
    /// enclosing manual regions bind `bound_axes`. Returns the staged program and the batch axis of every output.
    fn batch_packed(
        definition: &KernelDefinition,
        packed: Vec<(ArrayType, Option<usize>)>,
        axis_sharding: ShardingDimension,
        bound_axes: Vec<(String, NamedAxis)>,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let (_, body) = Operation::stage_kernel_call(definition).unwrap();
        let callees = [Arc::new(body)];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let (types, axes): (Vec<_>, Vec<_>) =
            packed.into_iter().map(|(input, axis)| (Type::Array(input), axis)).unzip();
        let mut result = None;
        let (_, program) = TestContext::trace_with_named_axes(
            |inputs: Vec<TestTracer>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent)
                    .with_axis_sharding(axis_sharding);
                let inputs = inputs
                    .into_iter()
                    .zip(axes)
                    .map(|(input, axis)| ArrayIrBatch::new(input, BatchAxis::from_optional_position(axis)))
                    .collect::<Result<Vec<_>, _>>()?;
                let outputs = KernelOperation::call(definition.operation().clone()).batch(&context, &driver, &inputs);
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
            types,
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
            vec![KernelParameter::whole_array(item, KernelParameterAccess::ReadWrite).unwrap()]
        } else {
            vec![
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item, KernelParameterAccess::WriteOnly).unwrap(),
            ]
        };
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| references[references.len() - 1].write(&references[0].read()?))
            .unwrap()
    }

    /// Returns an addition instruction that belongs to a kernel body.
    fn kernel_add() -> KernelOperation {
        KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::<
            ArrayType,
        >::new())))
    }

    /// Returns a kernel that stores the first scalar prefetch value in its only output.
    fn prefetch_definition(names: &[&str]) -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, ArrayIrOperation<CoreArray>>::new();
        for &name in names {
            builder.add_input(DimensionType::new(name, DimensionBounds::non_negative(Some(4)).unwrap()).into());
        }
        let mapping = builder.build(vec![], vec![Placeholder; names.len()], vec![]).unwrap();
        let mapping = BlockMapping::new(mapping, vec![], BoundaryPolicy::InBounds).unwrap();
        let parameter = KernelParameter::new(scalar.clone(), KernelParameterAccess::WriteOnly, mapping).unwrap();
        let call =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![parameter], vec![scalar; names.len()]).unwrap();
        KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0])).unwrap()
    }

    /// Returns a program that forwards each input unchanged, in order.
    fn identity_program(types: Vec<Type>) -> FlatProgram<Session> {
        let mut builder = TestBuilder::new();
        let count = types.len();
        let inputs = types.into_iter().map(|r#type| builder.add_input(r#type)).collect();
        builder.build(inputs, vec![Placeholder; count], vec![Placeholder; count]).unwrap()
    }

    /// Passes a floating-point scalar through the native kernel.
    #[kernel(crate = "ryft_kernels")]
    fn identity(#[inout(data_type = F32, rank = 0)] x: &mut Array) {
        x.store(x.load());
    }

    /// Passes through one integer and one float.
    #[kernel(crate = "ryft_kernels")]
    fn pair(#[inout(data_type = I32, rank = 0)] index: &mut Array, #[inout(data_type = F32, rank = 0)] x: &mut Array) {
        index.store(index.load());
        x.store(x.load());
    }

    /// Adds two scalars.
    #[kernel(crate = "ryft_kernels")]
    fn add(
        #[input(data_type = F32, rank = 0)] x: &Array,
        #[input(data_type = F32, rank = 0)] y: &Array,
        #[output(data_type = F32, shape = [])] z: &mut Array,
    ) {
        z.store(x.load() + y.load());
    }

    /// Multiplies two vectors of two elements.
    #[kernel(crate = "ryft_kernels")]
    fn product(
        #[input(data_type = F32, rank = 1)] x: &Array,
        #[input(data_type = F32, rank = 1)] y: &Array,
        #[output(data_type = F32, shape = [2])] z: &mut Array,
    ) {
        z.store(x.load() * y.load());
    }

    /// Computes each element of a matrix product at its own grid point.
    #[kernel(crate = "ryft_kernels", grid(i = left.shape()[0], j = right.shape()[1]))]
    fn matrix_product(
        #[input(data_type = F32, rank = 2, block = [1, left.shape()[1]], index = [i, 0])] left: &Array,
        #[input(data_type = F32, rank = 2, block = [right.shape()[0], 1], index = [0, j])] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], block = [1, 1], index = [i, j])]
        y: &mut Array,
    ) {
        y.store(left.load().dot(right.load()));
    }

    /// Accumulates the products of tiles along `k`. The last tiles along all three axes are partial.
    #[kernel(
        crate = "ryft_kernels",
        grid(
            i = left.shape()[0].div_ceil(2),
            j = right.shape()[1].div_ceil(2),
            k = sequential(left.shape()[1].div_ceil(2)),
        )
    )]
    fn tiled_product(
        #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] left: &Array,
        #[input(data_type = F32, rank = 2, block = [2, 2], index = [k, j], boundary = masked)] right: &Array,
        #[output(
            data_type = F32,
            shape = [left.shape()[0], right.shape()[1]],
            block = [2, 2],
            index = [i, j],
            boundary = masked,
        )]
        output: &mut Array,
    ) {
        if k == 0 {
            output.store(zeros::<f32>([2, 2]));
        }
        output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
    }

    /// Produces a constant.
    #[kernel(crate = "ryft_kernels")]
    fn one(#[output(data_type = F32, shape = [])] output: &mut Array) {
        output.store(ones::<f32>([]));
    }

    /// Stages one scalar call with a user-supplied rule program in the input's trace.
    fn trace_identity(
        stage: impl FnOnce(&TestContext, &KernelDefinition, ArrayTracer) -> Result<Vec<TestTracer>, ProgramError>,
    ) -> Result<FlatProgram<Session>, ProgramError> {
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = identity::definition(&scalar).unwrap();
        let (_, program) = TestContext::trace(
            |x: TestTracer| {
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                stage(x.value().context(), &definition, x.clone())
            },
            Type::Array(scalar),
        )?;
        Ok(program.into_flat_program())
    }

    /// Batches a program over two elements, threading the extent as a leading dimension.
    fn batch(
        program: &FlatProgram<Session>,
        axes: &[BatchAxis],
    ) -> Result<(FlatProgram<Session>, Vec<BatchAxis>), BatchingError> {
        let batched = program.batched_with_threaded_extent(
            DimensionValue::constant(2).unwrap().r#type().into_owned(),
            ShardingDimension::replicated(),
            axes,
            ProgramBatchingOutputAxesPolicy::Natural,
        )?;
        Ok(batched.into_parts())
    }

    /// Stages a kernel and its fallback with the caller's actual input types, including any placement.
    fn trace_fallback(
        definition: &KernelDefinition,
        fallback: &FlatProgram<Session>,
        types: Vec<Type>,
    ) -> Result<FlatProgram<Session>, ProgramError> {
        let (_, program) = TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| context.stage_kernel_with_fallback(definition, fallback, &inputs),
            types,
            Vec::new(),
        )?;
        Ok(program)
    }

    /// Stages a kernel call whose outputs are all unused by the enclosing computation.
    fn unused_kernel_program(definition: &KernelDefinition) -> FlatProgram<Session> {
        TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().call_kernel(definition, &inputs)?;
                Ok(Vec::<TestTracer>::new())
            },
            definition.operation().input_types(),
        )
        .unwrap()
        .1
    }

    /// Returns a mesh with one configurable axis and one manual axis.
    fn batch_mesh(x: MeshAxisType) -> LogicalMesh {
        LogicalMesh::new(vec![MeshAxis::new("x", 2, x).unwrap(), MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap()])
            .unwrap()
    }

    /// Places the batch dimension on `axes` and replicates the item dimension.
    fn batch_sharding(mesh: LogicalMesh, axes: &[&str]) -> Sharding {
        Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(axes.iter().copied())])
            .unwrap()
    }

    /// Batches an in-place copy inside manual regions that bind the given mesh axes.
    fn batch_on_mesh(
        sharding: Sharding,
        bound: &[&str],
        checks_manual_variation: bool,
    ) -> Result<(FlatProgram<Session>, Vec<Option<usize>>), BatchingError> {
        let bound_axes = bound
            .iter()
            .map(|name| {
                let mesh = sharding.mesh().clone();
                let axis = mesh.axis_index(name).unwrap();
                (name.to_string(), NamedAxis::Mesh { mesh, axis, size: 2, checks_manual_variation })
            })
            .collect();
        batch_sharded(&item_copy_definition(true), sharding, bound_axes)
    }

    /// Creates the input used by eager and compiled add-one calls.
    fn add_one_input(session: &Session) -> Array {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let bytes = [1.5f32, 2.5].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        Array::from_host_buffer(session, vector, None, None, bytes).unwrap()
    }

    /// Admits only extensions from `FAMILY` while keeping all other compiler inputs fixed.
    pub(crate) fn extension_binding<const FAMILY: usize>(target: &'static str) -> KernelCompilerBinding {
        KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<FAMILY>>(
            Compiler,
            FixtureTarget::Available,
            1,
            KernelSchedule::default(),
            Adapter::new(target),
            1,
        )
        .unwrap()
    }

    /// Binds the inert image adapter to its private test runtime for authenticated disk cache lookups.
    fn image_binding(target: FixtureTarget, options: u32, adapter: &Arc<ImageAdapter>) -> KernelCompilerBinding {
        let mut binding =
            KernelCompilerBinding::new(Compiler, target, options, KernelSchedule::default(), Arc::clone(adapter), 1)
                .unwrap();

        // SAFETY: This fixture only checks kernel selection. It never submits the synthetic call for execution.
        binding.runtime =
            Some(unsafe { KernelRuntime::new::<Compiler, ImageAdapter>(ordered_io_runtime_provider(["fixture"])) });
        binding
    }

    /// Reconstructs the portable identity from its staged body, as selection does before compilation.
    fn restored_definition() -> KernelDefinition<KernelExtension> {
        let portable = definition();
        let (_, staged) = Operation::stage_kernel_call(&portable).unwrap();
        definition_from_body(portable.operation(), staged.entry_region_ref()).unwrap()
    }

    /// Selects the fixture compiler's custom calls for a program with reachable kernels.
    fn select_program(program: &FlatProgram<Session>) -> FlatProgram<Session> {
        select_kernels(program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
            .unwrap()
            .unwrap()
            .into_program()
    }

    /// Stages a peer call over one vector input that supplies two elements per device.
    fn trace_peer_kernel(kernel: &PeerKernel) -> Result<FlatProgram<Session>, ProgramError> {
        trace_peer_call(kernel, |context, inputs| context.stage_peer_kernel(kernel, "device", inputs))
    }

    /// Stages any use of a peer kernel that returns its outputs in [`PeerKernel::interpret`] order.
    fn trace_peer_call(
        kernel: &PeerKernel,
        stage: impl Fn(&TestContext, &[TestTracer]) -> Result<Vec<TestTracer>, ProgramError>,
    ) -> Result<FlatProgram<Session>, ProgramError> {
        let ranks = kernel.ranks();
        let mesh = test_manual_mesh("device", ranks);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let global = ArrayType::new_static(DataType::I32, [2 * ranks]).with_sharding(sharded.clone()).unwrap();
        let outputs = if kernel.gathered_input().is_some() {
            vec![replicated, sharded.clone()]
        } else if kernel.multicast_output().is_some() {
            vec![replicated]
        } else {
            vec![sharded.clone()]
        };

        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let outputs = shard_map(
                    |local: ArrayTracer| {
                        stage(local.value().context(), std::slice::from_ref(local.value()))?
                            .project_parameters::<ArrayType>()
                    },
                    input,
                    mesh,
                    sharded,
                    outputs,
                    ShardMapOptions::new(),
                )?;
                outputs.lift_parameters::<TestTracer>()
            },
            vec![Type::Array(global)],
        )?;
        Ok(program)
    }

    /// Creates a CPU session whose local kernel copies the last input inside the XLA collectives.
    fn peer_copy_session(ranks: usize) -> Result<(Session, CompilationOptions), Error> {
        const TARGET: &str = "ryft.test.peer_copy";
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        /// Copies the last local vector into the result after checking the declared CPU signature.
        unsafe extern "C" fn copy_last(raw: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns the frame and the CPU buffers for this callback. The input and output checks establish
            // their element type and equal, non-zero storage sizes before either pointer is used.
            unsafe {
                FfiHandler::dispatch(raw, FfiTypeId::default(), |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    let input_index = match (frame.input_count(), frame.output_count()) {
                        (1, 1) => 0,
                        (2, 1) => 1,
                        (3, 2) => {
                            // A read from the peer followed by a write back to that peer is a local copy. Check and
                            // dirty the private counter buffer to expose stale state on the next run.
                            let FfiInput::Buffer { buffer: input } = frame.input(2)?;
                            let FfiOutput::Buffer { buffer: output } = frame.output(1)?;
                            input.validate_type_and_shape(FfiBufferType::U32, &[3], "counters")?;
                            output.validate_type_and_shape(FfiBufferType::U32, &[3], "counters")?;
                            if input.data().is_null() || input.data() != output.data() {
                                return Err(FfiError::internal("expected aliased counters"));
                            }
                            let counters = output.data().cast::<u32>();
                            for index in 0..3 {
                                if counters.add(index).read_unaligned() != 0 {
                                    return Err(FfiError::internal("expected zeroed counters"));
                                }
                                counters.add(index).write_unaligned(1);
                            }
                            1
                        }
                        _ => return Err(FfiError::invalid_argument("unexpected peer copy signature")),
                    };
                    let FfiInput::Buffer { buffer: input } = frame.input(input_index)?;
                    let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
                    let count = input.element_count()?;
                    if !(2..=8).contains(&count) {
                        return Err(FfiError::invalid_argument("expected two to eight elements"));
                    }
                    let element = input.element_type();
                    if !matches!(element, FfiBufferType::I32 | FfiBufferType::F32) {
                        return Err(FfiError::invalid_argument("expected i32 or f32 elements"));
                    }
                    input.validate_type_and_shape(element, &[count], "input")?;
                    output.validate_type_and_shape(element, &[count], "output")?;

                    let source = input.data().cast::<u8>();
                    let destination = output.data().cast::<u8>();
                    if source.is_null() || destination.is_null() {
                        return Err(FfiError::internal("null data pointer in the peer copy handler"));
                    }
                    std::ptr::copy(source, destination, count * size_of::<i32>());
                    Ok(())
                })
            }
        }

        let client = cpu_client(ranks);
        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    TARGET,
                    client.platform_name().unwrap(),
                    FfiHandler::from(copy_last as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });

        let devices = client.addressable_devices()?;
        let mesh = DeviceMesh::new(
            test_manual_mesh("device", ranks),
            devices.iter().map(Device::from_pjrt).collect::<Result<_, _>>()?,
        )?;
        let session = Session::builder().client(client).build()?;
        let options = CompilationOptions::new(mesh).with_kernel_compiler_binding(cpu_binding(&[1], TARGET, 8));
        Ok((session, options))
    }

    /// Reuse the same executable with different rank data so a retained address or stale intermediate cannot satisfy
    /// the second comparison.
    fn check_peer_copy(kernel: &PeerKernel, cases: [(&[i32], &[&[i32]]); 2]) -> Result<(), Error> {
        let (session, options) = peer_copy_session(kernel.ranks())?;
        let mesh = options.mesh().clone();
        let program = trace_peer_kernel(kernel)?;
        let restored: PeerKernel = serde_json::from_slice(&serde_json::to_vec(kernel).unwrap()).unwrap();
        assert_eq!(trace_peer_kernel(&restored)?.to_string(), program.to_string());

        let lowered = session.lower_program(&program, 0, &options)?;
        let compiled = session.compile_program(&lowered)?;
        let bytes = session.serialize_program(&compiled)?.unwrap();
        drop(compiled);
        let compiled = session.deserialize_program(&lowered, &bytes)?.unwrap();
        assert_eq!(compiled.invocation().mesh(), &mesh);

        let input_type = <&ArrayType>::try_from(&program.input_types()[0])?.clone();
        for (values, expected) in cases {
            let values = CoreArray::vector(values.to_vec())?;
            let input =
                Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, values.logical_bytes())?;
            let execution = session.execute_async_using_arrays(&compiled, vec![input])?;
            execution.fence().block_until_ready()?;
            let outputs = execution.into_output();
            assert_eq!(outputs.len(), expected.len());
            for (output, &elements) in outputs.iter().zip(expected) {
                assert_eq!(output.copy_to_host()?.elements::<i32>()?, elements);
            }
        }
        Ok(())
    }

    /// Returns the local kernel body and its enclosing manual `shard_map`. A reshape, when present, requests
    /// replicated sharding if `reshape == Some(true)`. A local reference keeps the reshaped result alive without
    /// writing a sharded value into the unsharded parameter.
    fn shard_map_program(reshape: Option<bool>) -> (FlatProgram<Session>, FlatProgram<Session>) {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Sharded(vec!["device".to_owned()])]).unwrap();
        let global = ArrayType::new_static(DataType::I32, [4]).with_sharding(sharding.clone()).unwrap();
        let local = ArrayType::new_static(DataType::I32, [2])
            .with_sharding(sharding.clone().with_varying_manual_axes(["device"]).unwrap())
            .unwrap();
        let parameter_type = ArrayType::new_static(DataType::I32, [2]);
        let definition: KernelDefinition = KernelDefinition::trace(
            KernelCallOperation::new(
                Grid::empty(),
                vec![KernelParameter::whole_array(parameter_type.clone(), KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap(),
            |(references, _)| {
                if let Some(request) = reshape {
                    let shape = parameter_type.shape().clone();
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
        let mut builder = TestBuilder::new();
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
    }

    /// Applies `primal` to a single scan carry on each iteration.
    fn scan_program(primal: &FlatProgram<Session>, length: usize) -> FlatProgram<Session> {
        let scalar = primal.input_types()[0].clone();
        let mut body = TestBuilder::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = body.add_input(scalar.clone());
        let outputs = body.splice_program(primal, &[carry]).unwrap();
        let body = body
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let mut builder = TestBuilder::new();
        let carry = builder.add_input(scalar);
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, length)), vec![region], vec![carry], None)
            .unwrap()
            .to_vec();
        builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    /// Reads the input reference, applies `body`, and writes its first result back before returning all results.
    fn through_reference(body: &FlatProgram<Session>) -> FlatProgram<Session> {
        let Type::Array(scalar) = body.input_types()[0].clone() else {
            panic!("expected an array");
        };
        let reference_type = Type::Reference(ReferenceType::new(scalar));
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(reference_type);
        let value = builder
            .add_instruction(
                ReferenceReadOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference],
                None,
            )
            .unwrap()[0];
        let outputs = builder.splice_program(body, &[value]).unwrap();
        builder
            .add_instruction(
                ReferenceWriteOperation::<ArrayType, Type, ArrayReferenceTransform>::new(),
                vec![],
                vec![reference, outputs[0]],
                None,
            )
            .unwrap();
        builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; body.output_count()])
            .unwrap()
    }

    /// Returns the single-device CPU mesh shared by the lowering and execution tests.
    fn cpu_mesh() -> DeviceMesh {
        let client = cpu_client(1);
        DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap()
    }

    /// Sessions that replace the named square on CPU, with optional and required replacements respectively.
    fn square_sessions() -> [Session; 2] {
        /// Requires the replacement whenever the CPU square rule accepts the call.
        struct RequiredSquareLoweringRule;

        impl LoweringRule for RequiredSquareLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                SquareLoweringRule { platform: "cpu" }.lower(context)
            }

            fn replacement(
                &self,
                key: &CompositeKey,
                input_types: &[Type],
                output_types: &[Type],
                target_platform: Option<&str>,
            ) -> Result<CompositeReplacement, Error> {
                let _ = (input_types, output_types);
                if key.version() == 1 && target_platform == Some("cpu") {
                    Ok(CompositeReplacement::Required)
                } else {
                    Ok(CompositeReplacement::None)
                }
            }
        }

        let client = cpu_client(1);
        [
            Session::builder()
                .client(client)
                .named_composite_lowering_rule("ryft.test.square", SquareLoweringRule { platform: "cpu" })
                .build()
                .unwrap(),
            Session::builder()
                .client(client)
                .named_composite_lowering_rule("ryft.test.square", RequiredSquareLoweringRule)
                .build()
                .unwrap(),
        ]
    }

    /// Attaches the supplied scalar fallback to a named square so selection can omit or enter it.
    fn square_composite(fallback: FlatProgram<Session>) -> FlatProgram<Session> {
        let named = NamedComposite::new(
            CompositeKey::new("ryft.test.square".to_owned(), 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone() * inputs[0].clone()]),
        );
        let composite_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::new("square").with_named_composite(named));
        let mut builder = TestBuilder::new();
        let input = builder.add_input(fallback.input_types()[0].clone());
        let fallback_region = builder.intern_callee(&Arc::new(fallback), None).unwrap();
        let output = builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(composite_rules.reference())),
                vec![fallback_region],
                vec![input],
                None,
            )
            .unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    /// A square whose inner composite takes a local reference by identity. Reference discharge fails if it
    /// enters the inner call, so this body distinguishes omitted regions from executable ones.
    fn nested_reference_square() -> FlatProgram<Session> {
        let scalar = ArrayType::scalar(DataType::F32);
        let mut builder = TestBuilder::new();
        let input = builder.add_input(Type::Array(scalar.clone()));
        let output =
            builder.add_instruction(MulOperation::<ArrayType>::new(), vec![], vec![input, input], None).unwrap()[0];
        let square = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let nested_body = Arc::new(through_reference(&square));
        let nested_rules = CustomRuleRegistration::new(CustomRuleDefinition::new("nested_ref_square"));

        let mut builder = TestBuilder::new();
        let input = builder.add_input(Type::Array(scalar));
        let local_reference = builder
            .add_instruction(Operation::ReferenceNew(ReferenceNewOperation::new()), vec![], vec![input], None)
            .unwrap()[0];
        let nested_region = builder.intern_callee(&nested_body, None).unwrap();
        let output = builder
            .add_instruction(
                Operation::Composite(
                    CompositeOperation::new(nested_rules.reference()).with_non_differentiated_count(1).unwrap(),
                ),
                vec![nested_region],
                vec![local_reference],
                None,
            )
            .unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Checks both the public square result and the write through the discharged input reference.
    fn check_stateful_square(session: &Session, program: &FlatProgram<Session>, options: &CompilationOptions) {
        let scalar = ArrayType::scalar(DataType::F32);
        let lowered = session.lower_program(program, 0, options).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.multiply").count(), 1);
        assert!(!lowered.stable_hlo().contains("custom_call"));
        assert!(lowered.invocation().kernel_execution_key().is_none());
        assert_eq!(lowered.invocation().reference_states().len(), 1);
        assert_eq!(lowered.invocation().reference_states()[0].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(lowered.invocation().reference_states()[0].output_index(), Some(1));
        let compiled = session.compile_program(&lowered).unwrap();
        let reference = ArrayReference::new(
            Array::from_host_buffer(session, scalar, options.mesh().clone(), None, 3.0f32.to_ne_bytes()).unwrap(),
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

    /// Rendered result of selecting the scalar integer identity with `binding(1)`.
    const SELECTED_IDENTITY: &str = indoc! {"
        lambda %0:i32[] .
        let %1:i32[] = custom_call [
            target=ryft.test.aot,
            ryft.kernel.schema=1,
            ryft.kernel.semantic=\"df366bd1073543ef8740eb80bd806db9f6b5cdf1967693cf7b6edbf01196cd0d\",
            ryft.kernel.configuration=\"515ef62b84d55eb9cf36a09e7cd9bbbc71b81d00380ee8324af729c3e7766e27\",
            input_output_alias=0->0,
        ] %0
        in (%1)"};

    #[test]
    fn test_kernel_extension_new() {
        let extension = KernelExtension::new(FixtureExtension::<0> { key: 1 });
        let different_family = KernelExtension::new(FixtureExtension::<1> { key: 1 });
        assert_eq!(extension.name(), "fixture.identity");
        assert_eq!(extension.to_string(), "fixture.identity[family=0, key=1]");
        assert_eq!(different_family.to_string(), "fixture.identity[family=1, key=1]");
        assert_eq!(format!("{extension:?}"), "KernelExtension(FixtureExtension { key: 1 })");
    }

    #[test]
    fn test_kernel_extension_downcast() {
        let extension = KernelExtension::new(FixtureExtension::<0> { key: 1 });
        let same = KernelExtension::from(FixtureExtension::<0> { key: 1 });
        assert_eq!(extension.downcast::<FixtureExtension<0>>(), Ok(FixtureExtension::<0> { key: 1 }));
        assert_eq!(FixtureExtension::<0>::try_from(same), Ok(FixtureExtension::<0> { key: 1 }));
        assert_eq!(
            extension.downcast::<FixtureExtension<1>>(),
            Err(ProgramError::UnsupportedOperation {
                message: "kernel extension operation `fixture.identity` does not belong to the family of the selected \
                          compiler"
                    .to_owned(),
            }),
        );
        assert_eq!(
            NoKernelExtension::try_from(extension),
            Err(ProgramError::UnsupportedOperation {
                message: "portable kernel compiler binding cannot consume kernel extension operation \
                          `fixture.identity`"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_extension_equality_and_hashing() {
        let extension = KernelExtension::new(FixtureExtension::<0> { key: 1 });
        let same = KernelExtension::from(FixtureExtension::<0> { key: 1 });
        let different_operation = KernelExtension::new(FixtureExtension::<0> { key: 2 });
        let different_family = KernelExtension::new(FixtureExtension::<1> { key: 1 });
        assert_eq!(extension, same);
        assert_eq!(hash_of(&extension), hash_of(&same));
        assert_ne!(extension, different_operation);
        assert_ne!(extension, different_family);
        let indices = HashMap::from([(extension.clone(), 0), (different_operation.clone(), 1)]);
        assert_eq!(indices.get(&same), Some(&0));
        assert_eq!(indices.get(&different_operation), Some(&1));
        assert_eq!(indices.get(&different_family), None);
    }

    #[test]
    fn test_kernel_extension_reference_access() {
        let extension = KernelExtension::new(FixtureExtension::<0> { key: 1 });
        assert_eq!(extension.base_input_count(), 1);
        assert!(extension.reference_access_descriptor(0).is_none());
        assert_eq!(
            extension.with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation { message: "fixture extension has no reference inputs".to_owned() }),
        );
    }

    #[test]
    fn test_kernel_extension_memory_semantics_and_cost() {
        let inner = FixtureExtension::<0> { key: 1 };
        let extension = KernelExtension::new(inner.clone());
        assert_eq!(extension.semantic_key(&mut |_| 0), inner.semantic_key(&mut |_| 0));
        assert_eq!(extension.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        assert_eq!(extension.read_condition_input(), None);
        assert_eq!(extension.reference_slice(1), None);
        assert_eq!(extension.replay_cost(), Some(1));

        // The trait defaults return `None`, so only an extension that declares both shows that they are forwarded.
        let extension = KernelExtension::new(FixtureExtension::<0> { key: u32::MAX });
        assert_eq!(extension.read_condition_input(), Some(2));
        assert_eq!(extension.reference_slice(0), None);
        assert_eq!(extension.reference_slice(1), Some(KernelReferenceSlice::new(0, 4, 8)));
    }

    #[test]
    fn test_kernel_extension_operation() {
        /// An identity operation has no attached regions to query when pruning its boundary.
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
        let extension = KernelExtension::new(inner.clone());
        let scalar = vec![Type::Array(ArrayType::scalar(DataType::F32))];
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
    }

    #[test]
    fn test_kernel_operation_new() {
        let definition = definition();
        let carrier =
            KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Call(definition.operation().clone()));
        assert_eq!(carrier, KernelOperation::call(definition.operation().clone()));

        let extended = KernelOperation::new(PortableKernelOperation::Extension(FixtureExtension::<0> { key: 7 }));
        assert_eq!(extended.name(), "fixture.identity");
        assert_eq!(extended.to_string(), "fixture.identity[family=0, key=7]");
    }

    #[test]
    fn test_kernel_operation_operation() {
        let definition = definition();
        let carrier = KernelOperation::call(definition.operation().clone());
        assert_eq!(carrier.operation(), &PortableKernelOperation::Call(definition.operation().clone()));
        assert_eq!(carrier.name(), definition.operation().name());
        assert_eq!(carrier.region_slots(), definition.operation().region_slots());
        assert_eq!(carrier.input_region_provenance(0, 0), InputRegionProvenance::Local);
    }

    #[test]
    fn test_kernel_operation_region_data_flow() {
        let definition = definition();
        let call = KernelOperation::call(definition.operation().clone());
        assert!(matches!(call.region_data_flow(), RegionDataFlow::Atomic));
        let ordinary = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::from(
            ArrayOperation::Condition(ConditionOperation::new()),
        ));
        assert!(matches!(ordinary.region_data_flow(), RegionDataFlow::Provenance));

        let recurrent = KernelOperation::new(PortableKernelOperation::<NoKernelExtension>::Portable(
            ArrayIrOperation::<CoreArray>::from(ArrayOperation::Scan(ScanOperation::new(2, 3usize))),
        ));
        let RegionDataFlow::Custom(expected) = recurrent.operation().region_data_flow() else {
            panic!("a scan must declare its custom region data flow");
        };
        let RegionDataFlow::Custom(forwarded) = recurrent.region_data_flow() else {
            panic!("the XLA kernel carrier must retain custom region data flow");
        };
        assert!(std::ptr::eq(forwarded, expected));
    }

    #[test]
    fn test_kernel_operation_discharge_references() {
        let definition = differentiable_definition();
        let scalar = ArrayType::scalar(DataType::F32);

        // A dormant VJP rule retains the kernel's private references for differentiation and compiler selection.
        let forward = kernel_primal(&definition).unwrap();
        let backward = identity_program(vec![Type::Array(scalar.clone())]);
        let (_, composite_program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_vjp(&definition, &forward, &backward, &inputs)
            },
            vec![Type::Array(scalar.clone())],
        )
        .unwrap();
        let mut builder = TestBuilder::new();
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
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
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
    fn test_kernel_operation_discharge_references_rejects_body_instruction() {
        let context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(TestContext::new());
        assert_eq!(
            kernel_add().discharge_references(&context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "unselected kernel operation `{ADD_OPERATION_NAME}` requires owner reference discharge",
            ))),
        );
    }

    #[test]
    fn test_kernel_operation_discharge_references_invalid_call() {
        let definition = differentiable_definition();
        let scalar = ArrayType::scalar(DataType::F32);
        let outer = TestContext::new();
        let discharge_context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer.clone());
        let call_carrier = KernelOperation::call(definition.operation().clone());
        assert_eq!(
            call_carrier.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            ))),
        );
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let callees = [Arc::new(body)];
        let attached = AttachedRegions::Callees(&callees);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);
        let reference = discharge_context
            .bind_discharged(ReferenceType::new(scalar.clone()), outer.input(scalar.clone().into()))
            .unwrap();
        let expected_reference_error = format!(
            "reference discharge expected a value input 0 of `{KERNEL_CALL_OPERATION_NAME}` but received {reference}"
        );
        assert_eq!(
            call_carrier.discharge_references(&discharge_context, &driver, &[ReferenceDischargeValue::from(reference)]),
            Err(ProgramError::MalformedProgram(expected_reference_error)),
        );
    }

    #[test]
    fn test_kernel_operation_interpret() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let call = KernelOperation::call(differentiable_definition().operation().clone());
        for (operation, name) in [(call, KERNEL_CALL_OPERATION_NAME), (kernel_add(), ADD_OPERATION_NAME)] {
            assert_eq!(
                operation.interpret(&session, &EmptyRegionDriver, &[]).map(|_| ()),
                Err(ProgramError::MalformedProgram(format!(
                    "unselected kernel operation `{name}` requires XLA compiler selection before interpretation",
                ))),
            );
        }
    }

    #[test]
    fn test_kernel_operation_partially_evaluate() {
        // An ordinary `kernel_call` without prefetch residualizes for unknown inputs and folds into the staging known
        // side for known inputs, which leaves no residual work.
        let definition = differentiable_definition();
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let program = kernel_primal(&definition).unwrap();
        let outer = TestContext::new();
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
        assert_eq!(
            residual_from_known.program().to_string(),
            indoc! {"
                lambda  .
                in ()
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_partially_evaluate_known_coefficient() {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn update(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] input: &Array,
            #[inout(data_type = F32, rank = 1, block = [1], index = [i])] state: &mut Array,
        ) {
            state.accumulate(input.load());
        }

        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn scatter(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] input: &Array,
            #[inout(data_type = F32, rank = 1, block = [1], index = [0])] state: &mut Array,
        ) {
            state.atomic_accumulate(input.load());
        }

        // Two linear products share the result of a kernel whose inputs are both known.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let update = update::definition(&vector, &vector).unwrap();
        let scatter = scatter::definition(&vector, &vector).unwrap();
        let [disjoint, overlapping] = [update, scatter].map(|definition| {
            TestContext::trace(
                |inputs: Vec<TestTracer>| {
                    let coefficient = inputs[0].context().call_kernel(&definition, &inputs[..2])?.remove(0);
                    Ok(vec![coefficient.mul(&inputs[2])?, coefficient.mul(&inputs[3])?])
                },
                vec![Type::Array(vector.clone()); 4],
            )
            .unwrap()
            .1
        });

        // Disjoint updates can replay the entire grid once. Only the original inputs cross the residual boundary.
        let policy = ResidualPolicyReference::new(NothingSavable);
        let known = [true, true, false, false];
        let replay = disjoint.partition_with_residual_policy(&known, &policy).unwrap();
        assert_eq!(replay.known_program().output_ids(), replay.known_program().input_ids());
        let pullback = disjoint.transpose_with_respect_to(&[2, 3], &[]).unwrap();
        for program in [replay.residual_program(), &pullback] {
            let names = program.instructions().iter().map(|instruction| instruction.operation().name());
            assert_eq!(
                names.collect::<Vec<_>>(),
                vec![KERNEL_CALL_OPERATION_NAME, MUL_OPERATION_NAME, MUL_OPERATION_NAME],
            );
        }

        // The order of the overlapping floating-point additions can change, so the coefficient itself must be saved.
        let saved = overlapping.partition_with_residual_policy(&known, &policy).unwrap();
        let producer = &saved.known_program().instructions()[0];
        assert_eq!(producer.operation().name(), KERNEL_CALL_OPERATION_NAME);
        assert_eq!(saved.known_program().output_ids(), producer.outputs());
        let names = saved.residual_program().instructions().iter().map(|instruction| instruction.operation().name());
        assert_eq!(names.collect::<Vec<_>>(), vec![MUL_OPERATION_NAME, MUL_OPERATION_NAME]);
    }

    #[test]
    fn test_kernel_operation_partially_evaluate_body_instruction() {
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let outer = TestContext::new();
        let mut builder = TestBuilder::new();
        let left = builder.add_input(scalar.clone());
        let right = builder.add_input(scalar.clone());
        let sum = builder.add_instruction(Operation::Kernel(kernel_add()), vec![], vec![left, right], None).unwrap()[0];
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
    fn test_kernel_operation_partially_evaluate_specialization() {
        // Specialization runs once before the program does, so it must not execute a kernel whose inputs are known,
        // even if effects and copies can fold.
        let executions = Arc::new(AtomicUsize::new(0));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), interpreting_binding(&executions));
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let program = kernel_primal(&product::definition(&vector, &vector).unwrap()).unwrap();
        let known = PartialValue::Known(Value::Array(add_one_input(&session)));
        let residual = program
            .entry_region_ref()
            .partially_evaluate_in_context(&session, &[known.clone(), known], true, true)
            .unwrap();
        assert_eq!(kernel_keys(residual.program()), kernel_keys(&program));
        assert_eq!(executions.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_kernel_operation_partially_evaluate_prefetch() {
        let scalar = ArrayType::scalar(DataType::I32);
        let definition = prefetch_definition(&["prefetched"]);
        let program = kernel_primal(&definition).unwrap();
        let outer = TestContext::new();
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
        let two_prefetch_definition = prefetch_definition(&["first", "second"]);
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

        impl PartialEvaluationDriver<TestContext> for CallBodyDriver<'_> {
            fn partially_evaluate_region(
                &self,
                context: &PartialEvaluationContext<TestContext>,
                index: usize,
                inputs: Vec<PartialEvaluationValue<TestTracer>>,
            ) -> Result<Vec<PartialEvaluationValue<TestTracer>>, ProgramError> {
                let _ = (context, index, inputs);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partially_evaluate_program(
                &self,
                context: &PartialEvaluationContext<TestContext>,
                region: RegionRef<'_, Constant, Operation>,
                knowledge: &[PartialValue<TestTracer>],
            ) -> Result<PartialEvaluation<TestContext>, ProgramError> {
                let _ = (context, region, knowledge);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partition_program(
                &self,
                context: &PartialEvaluationContext<TestContext>,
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
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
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
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let driver = CallBodyDriver { body: &body };
        let operation = KernelOperation::call(definition.operation().clone());
        let outer = TestContext::new();
        let evaluate = |input_specs: &[(bool, &ArrayType)]| {
            let context = PartialEvaluationContext::new(outer.clone());
            let inputs = input_specs
                .iter()
                .enumerate()
                .map(|(index, &(known, r#type))| {
                    if known {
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
        for input_specs in [
            &[][..],
            &[(true, &prefetch_type)],
            &[(false, &prefetch_type)],
            &[(true, &data_type)],
            &[(false, &data_type), (false, &data_type), (true, &prefetch_type)],
            &[(false, &data_type), (true, &i64_type)],
            &[(false, &data_type), (false, &i64_type)],
            &[(true, &prefetch_type), (false, &data_type)],
        ] {
            assert_eq!(evaluate(input_specs).map(|_| ()), Err(mismatch.clone()), "{input_specs:?}");
        }

        // A known prefetch value must be specialized on the host instead, whether the data input is known or not.
        let unspecialized = ProgramError::UnsupportedOperation {
            message: "scalar prefetched inputs of XLA kernels must be specialized on the host before partial \
                      evaluation"
                .to_owned(),
        };
        for known in [false, true] {
            assert_eq!(
                evaluate(&[(known, &data_type), (true, &prefetch_type)]).map(|_| ()),
                Err(unspecialized.clone())
            );
        }

        // An unknown prefetch value leaves the original call and its complete input list residual.
        let residual = evaluate(&[(false, &data_type), (false, &prefetch_type)]).unwrap();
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
        let residual = evaluate(&[(true, &data_type), (false, &prefetch_type)]).unwrap();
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
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let callees = [Arc::new(body)];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let vector = Type::Array(ArrayType::new_static(DataType::F32, [3]));
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                let outputs = KernelOperation::call(definition.operation().clone()).batch(
                    &context,
                    &driver,
                    &[ArrayIrBatch::new(inputs[0].clone(), Some(0))?],
                )?;
                assert_eq!(outputs.iter().map(ArrayIrBatch::batch_axis_position).collect::<Vec<_>>(), vec![Some(0)]);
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
        let Operation::Kernel(KernelOperation { operation: PortableKernelOperation::Call(call), peers: None }) =
            program.instructions()[0].operation()
        else {
            panic!("expected a batched kernel call");
        };
        let body = program.region_ref(program.instructions()[0].regions()[0]).unwrap();
        assert_eq!(definition_from_body(call, body).unwrap().operation().input_types(), program.input_types().as_ref());
    }

    #[test]
    fn test_kernel_operation_batch_rejects_body_instruction() {
        let parent = TestContext::new();
        let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
        let batch_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        assert_eq!(
            kernel_add().batch(&batch_context, &EmptyRegionDriver, &[]).map(|_| ()),
            Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "kernel operation `{ADD_OPERATION_NAME}` must be batched through its complete kernel call"
                ),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_replicated_symbolic_extent() {
        // A positive symbolic batch extent needs no batch grid axis when every input is replicated, so the unbatched
        // call is staged once and its result is replicated.
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let copy: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let (_, body) = Operation::stage_kernel_call(&copy).unwrap();
        let callees = [Arc::new(body)];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let items = DimensionType::new("n", DimensionBounds::new(1, Some(9)).unwrap());
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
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
    fn test_kernel_operation_batch_replicated_empty_extent() {
        let definition = differentiable_definition();
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let callees = [Arc::new(body)];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let operation = KernelOperation::call(definition.operation().clone());
        let parent = TestContext::new();
        let input = ArrayIrBatch::replicated(parent.input(Type::Array(ArrayType::scalar(DataType::F32))));

        // A symbolic extent that includes zero cannot safely run the unbatched call once.
        let items = DimensionType::new("n", DimensionBounds::non_negative(Some(9)).unwrap());
        let extent = parent.input(Type::Dimension(items));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
        assert_eq!(
            operation.batch(&context, &driver, std::slice::from_ref(&input)).map(|_| ()),
            Err(BatchingError::UnsupportedOperation {
                message: "kernel batching requires a static extent for the batch grid axis".to_owned(),
            }),
        );

        // A known empty batch gives the mutable input an empty physical batch axis.
        let zero = parent.constant(Constant::Dimension(DimensionValue::constant(0).unwrap()));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, zero);
        let outputs = operation.batch(&context, &driver, &[input]).unwrap();
        let [output] = outputs.as_slice() else { panic!("expected one batched output") };
        assert_eq!(output.batch_axis_position(), Some(0));
        assert_eq!(output.value().r#type().as_ref(), &Type::Array(ArrayType::new_static(DataType::F32, [0])));
    }

    #[test]
    fn test_kernel_operation_batch_invalid_region_count() {
        let definition = differentiable_definition();
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let body = Arc::new(body);
        let callees = [body.clone(), body];
        let regions = AttachedRegions::Callees(&callees);
        let driver = RecursiveBatchingDriver::new(&regions);
        let parent = TestContext::new();
        let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
        let value = parent.input(Type::Array(ArrayType::new_static(DataType::F32, [3])));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let operation = KernelOperation::call(definition.operation().clone());
        let input = ArrayIrBatch::new(value, Some(0)).unwrap();
        assert_eq!(
            operation.batch(&context, &EmptyRegionDriver, std::slice::from_ref(&input)).map(|_| ()),
            Err(BatchingError::Program(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            )))),
        );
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
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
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
        // A caller that types `x` as explicit receives outputs typed over its own mesh. The body applies the local
        // kernel to the shard, and the write-only output gains the batch as its leading dimension, which the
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
            select_kernels(&manual, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .program()
                .to_string(),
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
            select_kernels(
                &stage(MeshAxisType::Explicit, true),
                Some(&binding),
                &["fixture".to_owned()],
                LoweringRules::builtin(),
                None,
                facts,
            )
                .unwrap()
                .unwrap()
                .program()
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
    fn test_kernel_operation_batch_bound_batch_axes() {
        // A batch that is placed on mesh axes that an enclosing manual region binds is the local batch of that region,
        // so the kernel is batched in place, whether or not the region tracks manual variation, and a write-only
        // output retains both the batch-axis sharding and the manual variation of the input.
        let local = batch_sharding(batch_mesh(MeshAxisType::Manual), &["x"]);
        let local_varying = local.clone().with_varying_manual_axes(["x"]).unwrap();
        let (local_varying_program, local_varying_axes) = batch_on_mesh(local_varying.clone(), &["x"], true).unwrap();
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
        let (local_program, local_axes) = batch_on_mesh(local, &["x"], false).unwrap();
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
    }

    #[test]
    fn test_kernel_operation_batch_global_batch_axes() {
        // A global batch is wrapped in a `shard_map` over the axes that it is placed on, including when an enclosing
        // manual region binds another axis.
        let (two_axis_program, two_axis_axes) =
            batch_on_mesh(batch_sharding(batch_mesh(MeshAxisType::Manual), &["x", "y"]), &[], true).unwrap();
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
            batch_on_mesh(batch_sharding(batch_mesh(MeshAxisType::Manual), &["x"]), &["y"], true).unwrap();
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
    }

    #[test]
    fn test_kernel_operation_batch_sharded_item_axis() {
        // The item dimension is placed on `y`, which the map over the batch axis `x` does not make manual. One device
        // would hold only a part of each item, unless an enclosing manual region binds `y` with the same mesh
        // topology. When `y` is bound, a read-write output preserves its `{'y'}` sharding alongside `{'x'}`.
        let split = Sharding::new(
            batch_mesh(MeshAxisType::Manual),
            vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        assert!(matches!(
            batch_on_mesh(split.clone(), &[], true),
            Err(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(0, "y"),
        ));
        let (split_program, split_axes) = batch_on_mesh(split.clone(), &["y"], true).unwrap();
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
    }

    #[test]
    fn test_kernel_operation_batch_rejects_mixed_batch_axes() {
        assert!(matches!(
            batch_on_mesh(batch_sharding(batch_mesh(MeshAxisType::Manual), &["x", "y"]), &["x"], true),
            Err(BatchingError::UnsupportedOperation { message })
                if message == "kernel batch axis is placed on `{'x', 'y'}`, of which an enclosing manual region binds \
                               only a part",
        ));
        assert!(matches!(
            batch_on_mesh(batch_sharding(batch_mesh(MeshAxisType::Explicit), &["x", "y"]), &[], true),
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
            batch_packed(&item_copy_definition(false), vec![(packed, Some(1))], ShardingDimension::Replicated, vec![])
                .map(|_| ()),
            Err(BatchingError::MismatchedBatchSizes { expected: 4, actual: 6 }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_sharded_input_validation() {
        let mesh = batch_mesh(MeshAxisType::Manual);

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
        let varying = batch_sharding(mesh.clone(), &["x"]).with_varying_manual_axes(["y"]).unwrap();
        assert!(matches!(
            batch_sharded(&item_copy_definition(true), varying, Vec::new()),
            Err(BatchingError::UnsupportedOperation { message }) if message == unbound_kernel_axis_message(0, "y"),
        ));

        // Inputs carrying pending reductions (`unreduced_axes` or `reduced_axes`) are rejected by `kernel_call`
        // signature validation before `shard_map` batching.
        let base = batch_sharding(mesh.clone(), &["x"]);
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
    }

    #[test]
    fn test_kernel_operation_batch_rejects_sharded_replicated_input() {
        // Splitting the unmapped input along `x` would leave each device with only part of the array.
        let mesh = batch_mesh(MeshAxisType::Manual);
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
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
        let (_, body) = Operation::stage_kernel_call(&definition).unwrap();
        let callees = [Arc::new(body)];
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
        let parent = TestContext::new();
        let extent = parent.constant(Constant::Dimension(DimensionValue::constant(4).unwrap()));
        let inputs = [
            ArrayIrBatch::new(parent.input(Type::Array(mapped_type)), Some(0)).unwrap(),
            ArrayIrBatch::replicated(parent.input(Type::Array(replicated_sharded))),
        ];
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent, extent);
        let operation = KernelOperation::call(definition.operation().clone());
        assert_eq!(
            operation.batch(&context, &driver, &inputs).map(|_| ()),
            Err(BatchingError::UnsupportedOperation { message: unbound_kernel_axis_message(1, "x") }),
        );
    }

    #[test]
    fn test_kernel_operation_batch_sharded_constant_store() {
        // Each device stores the same constant into the window of each batch item. Both the constant and the
        // per-device kernel parameter have unsharded types.
        let item = ArrayType::new_static(DataType::F32, [3]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(item.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut body = KernelBuilder::new();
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
                Grid::empty(),
                vec![KernelParameter::whole_array(item, KernelParameterAccess::ReadWrite).unwrap()],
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
        assert_eq!(
            error,
            BatchingError::from(TypeError::invalid(format!(
                "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
            )))
        );
    }

    #[test]
    fn test_kernel_operation_batch_mapped_prefetch() {
        let definition = prefetch_definition(&["offset"]);
        let packed = ArrayType::new_static(DataType::I32, [4]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded = packed.clone().with_sharding(sharding).unwrap();

        // Each item retains its own scalar and the associated bounds check. A sharded input runs the scan over
        // only the two local items and reassembles the global stack at the original placement.
        for (input, count) in [(packed, 4usize), (sharded, 2)] {
            let (program, axes) =
                batch_packed(&definition, vec![(input.clone(), Some(0))], ShardingDimension::Replicated, vec![])
                    .unwrap();
            assert_eq!(axes, [Some(0)]);
            assert_eq!(program.output_types().as_ref(), &[Type::Array(input)]);
            let entry = program.entry_region_ref();
            let region = if count == 2 {
                let [map] = entry.instructions() else { panic!("expected one shard map") };
                assert!(matches!(map.operation(), Operation::ShardMap(_)));
                program.region_ref(map.regions()[0]).unwrap()
            } else {
                entry
            };
            let [instruction] = region.instructions() else { panic!("expected one scan") };
            let Operation::Scan(scan) = instruction.operation() else { panic!("expected a scan") };
            assert_eq!(scan.iteration_count(), &count.into());
            let body = program.region_ref(instruction.regions()[0]).unwrap();
            let [call] = body.instructions() else { panic!("expected one kernel call") };
            assert_eq!(call.operation().name(), KERNEL_CALL_OPERATION_NAME);
            assert!(body.effects().classes().contains(EffectClass::OrderedAssertion));
        }
    }

    #[test]
    fn test_kernel_operation_batch_sharded_prefetch() {
        let scalar = ArrayType::scalar(DataType::I32);
        let parameter = ArrayType::new_static(DataType::I32, [3]);
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::Prefetch(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(parameter, KernelParameterAccess::ReadWrite, window)],
            vec![scalar.clone()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            references[0].write(&references[0].read()?)
        })
        .unwrap();

        // A shared index keeps the batch dimension of the read-write parameter. An index per item stacks
        // the outputs along the leading axis instead, moving the placement with it.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let batch = ShardingDimension::sharded(["x"]);
        let replicated = ShardingDimension::Replicated;
        let input = ArrayType::new_static(DataType::I32, [3, 4])
            .with_sharding(Sharding::new(mesh.clone(), vec![replicated.clone(), batch.clone()]).unwrap())
            .unwrap();
        let indices = ArrayType::new_static(DataType::I32, [4])
            .with_sharding(Sharding::new(mesh.clone(), vec![batch.clone()]).unwrap())
            .unwrap();
        let stacked = ArrayType::new_static(DataType::I32, [4, 3])
            .with_sharding(Sharding::new(mesh, vec![batch, replicated]).unwrap())
            .unwrap();
        for (index, output, axis) in [((scalar, None), input.clone(), 1), ((indices, Some(0)), stacked, 0)] {
            let packed = vec![(input.clone(), Some(1)), index];
            let (program, axes) = batch_packed(&definition, packed, ShardingDimension::Replicated, Vec::new()).unwrap();
            assert_eq!(axes, [Some(axis)]);
            assert_eq!(program.output_types().as_ref(), &[Type::Array(output)]);
        }
    }

    #[test]
    fn test_kernel_operation_jvp() {
        #[kernel(crate = "ryft_kernels")]
        fn scale(
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[input(data_type = F32, rank = 0)] factor: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[output(data_type = F32, shape = [])] product: &mut Array,
        ) {
            saved.store(index.load());
            product.store(x.load() * factor.load());
        }

        // Only the factor has a tangent input. The integer output occupies no tangent slot.
        let integer = ArrayType::scalar(DataType::I32);
        let scalar = ArrayType::scalar(DataType::F32);
        let program = kernel_primal(&scale::definition(&integer, &scalar, &scalar).unwrap()).unwrap();
        let jvp = program.jvp_with_respect_to(&[2]).unwrap();
        let entry = jvp.entry_region_ref();
        let [instruction] = entry.instructions() else { panic!("expected one fused kernel call") };
        let Operation::Kernel(operation) = instruction.operation() else { panic!("expected a kernel") };
        let PortableKernelOperation::Call(call) = operation.operation() else { panic!("expected a call") };
        let definition = definition_from_body(call, jvp.region_ref(instruction.regions()[0]).unwrap()).unwrap();
        definition.verify().unwrap();
        assert_eq!(instruction.inputs(), entry.input_ids());
        assert_eq!(instruction.outputs(), entry.output_ids());
        assert_eq!(jvp.input_count(), 4);
        assert_eq!(
            jvp.output_types().as_ref(),
            &[Type::Array(integer), Type::Array(scalar.clone()), Type::Array(scalar)]
        );

        // At `x = 2` and `factor = 3`, a tangent of 5 for the factor gives `2 × 5`. For `x` it would give `3 × 5`.
        let portable = KernelDefinition::new(
            definition.operation().clone(),
            definition
                .body()
                .map_operations(|operation| operation.clone().map_extension(NoKernelExtension::try_from))
                .unwrap(),
        )
        .unwrap();
        let inputs = [2f32, 3., 5.].map(|value| CoreArray::scalar(value).unwrap());
        let outputs = portable.interpret([CoreArray::scalar(1i32).unwrap()].into_iter().chain(inputs).collect(), 1);
        assert_eq!(
            outputs,
            Ok(vec![
                CoreArray::scalar(1i32).unwrap(),
                CoreArray::scalar(6f32).unwrap(),
                CoreArray::scalar(10f32).unwrap(),
            ]),
        );
    }

    #[test]
    fn test_kernel_operation_jvp_pushforward() {
        // The body checks that each position is in the table.
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0]))]
        fn scaled(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] positions: &Array,
            #[input(data_type = F32, rank = 1)] table: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let tiles = table.tiles([1]);
            let position = (positions.load() as i32).reshape([]);
            y.store(x.load() * x.load() * tiles.load([position]));
        }

        // The body checks its positions too, but its integer output has no tangent.
        #[kernel(crate = "ryft_kernels", grid(i = positions.shape()[0]))]
        fn truncated(
            #[input(data_type = F32, rank = 1)] table: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] positions: &Array,
            #[output(data_type = I32, shape = [positions.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let tiles = table.tiles([1]);
            let position = (positions.load() as i32).reshape([]);
            y.store(tiles.load([position]) as i32);
        }

        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);

        // One launch initializes and accumulates both the product and its tangent, including on partial tiles.
        let [left, right, _] = weighted_product_types(3, 5);
        let definition = tiled_product::definition(&left, &right).unwrap();
        let program = kernel_primal(&definition).unwrap();
        let jvp = program.jvp().unwrap();
        let fused = definition.verify().unwrap().jvp(&[0, 1]).unwrap();
        assert_eq!(kernel_keys(&jvp), [fused.semantic_key().unwrap()]);

        let array = trace_with_context(
            |_, (left, right): (ArrayTracer, ArrayTracer)| left.dot(&right, &DotDimensionNumbers::matmul()),
            (left, right),
        );
        let array = array.unwrap().into_flat_program().jvp().unwrap();
        let inputs = [1, 3, 2, 4].map(|seed| small_integers(15, seed));
        let inputs = inputs.each_ref().map(Vec::as_slice);
        let expected = interpret_elements(&session, &array, &inputs);
        assert_eq!(interpret_elements(&session, &jvp, &inputs), expected);
        assert_eq!(execute_elements(&session, &jvp, &inputs), expected);

        // An assertion needs separate launches. The compiler binding of this session cannot run an assertion.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let definition = scaled::definition(&vector, &vector, &vector).unwrap();
        assert!(definition.effects().classes().contains(EffectClass::OrderedAssertion));
        let jvp = kernel_primal(&definition).unwrap().jvp_with_respect_to(&[0]).unwrap();
        let pushforward = definition.verify().unwrap().pushforward(&[0]).unwrap();
        assert_eq!(kernel_keys(&jvp), [&definition, &pushforward].map(|kernel| kernel.semantic_key().unwrap()));

        // The original call is enough if no output has a tangent.
        let program = kernel_primal(&truncated::definition(&vector, &vector).unwrap()).unwrap();
        assert_eq!(kernel_keys(&program.jvp().unwrap()), kernel_keys(&program));
    }

    #[test]
    fn test_kernel_operation_jvp_rejects_body_instruction() {
        let context = DifferentiationContext::fused(TestContext::new());
        assert_eq!(
            kernel_add().jvp(&context, &EmptyRegionDriver, &[]).map(|_| ()),
            Err(DifferentiationError::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "kernel operation `{ADD_OPERATION_NAME}` must be differentiated through its complete call",
                ),
            })),
        );
    }

    #[test]
    fn test_kernel_operation_jvp_requires_verification() {
        // A reversed copy has no affine proof, so verification enumerates its grid. Staging accepts a grid beyond the
        // default budget and a dynamic grid, since their calls declare an assertion. Neither can be differentiated.
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(5)).unwrap());
        for (axis, size, error) in [
            (GridAxis::parallel(maximum), maximum, None),
            (
                GridAxis::parallel(maximum + 1),
                maximum + 1,
                Some(KernelInitializationError::QualificationLimit { programs: maximum + 1, maximum }),
            ),
            (
                GridAxis::parallel(count),
                4,
                Some(KernelInitializationError::UnsupportedLaunch { boundary: "grid extents" }),
            ),
        ] {
            let window = ParameterWindow::ElementStarts {
                block_shape: vec![1],
                boundary: BoundaryPolicy::InBounds,
                starts: vec![MappingExpression::Constant(size - 1) - MappingExpression::GridCoordinate(0)],
            };
            let vector = ArrayType::new_static(DataType::F32, [size]);
            let call = KernelCallOperation::from_windows(
                Grid::new(vec![axis]).unwrap(),
                vec![
                    (vector.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                    (vector, KernelParameterAccess::WriteOnly, window),
                ],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition =
                KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
            definition.validate_for_staging().unwrap();
            assert_eq!(
                kernel_primal(&definition).unwrap().jvp().map(|_| ()),
                match error {
                    Some(error) => Err(DifferentiationError::from(ProgramError::UnsupportedOperation {
                        message: format!("{error} (use an explicit kernel derivative or a pure fallback instead)"),
                    })),
                    None => Ok(()),
                },
            );
        }
    }

    #[test]
    fn test_kernel_operation_jvp_rejects_aliases() {
        let program = kernel_primal(&differentiable_definition()).unwrap();
        let error = DifferentiationError::from(ProgramError::UnsupportedOperation {
            message: "kernel differentiation does not support read-write parameters (use an explicit kernel \
                      derivative or a pure fallback instead)"
                .to_owned(),
        });
        assert_eq!(program.jvp().unwrap_err(), error);
        assert_eq!(program.linearize().unwrap_err(), error);
    }

    #[test]
    fn test_kernel_operation_jvp_linearize() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let program = kernel_primal(&product::definition(&vector, &vector).unwrap()).unwrap();
        let linearization = program.linearize_with_respect_to(&[1]).unwrap();

        // The primal program runs the original kernel and saves only its inputs.
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[2] .
                let %2:f32[2] = kernel_call [
                    grid=[],
                    parameter_0=read-only f32[2] [2] InBounds,
                    mapping_0={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_1=read-only f32[2] [2] InBounds,
                    mapping_1={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_2=write-only f32[2] [2] InBounds,
                    mapping_2={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]> .
                        let %3:f32[2] = reference_read %0
                            %4:f32[2] = reference_read %1
                            %5:f32[2] = mul %3 %4
                            () = reference_write %2 %5
                        in ()
                    },
                ]
                in (%2, %0, %1)
            "}
            .trim_end(),
        );

        // The derived kernel takes the saved inputs and the tangent of the selected input, and it returns no primal.
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[2], %2:f32[2] .
                let %3:f32[2] = kernel_call [
                    grid=[],
                    parameter_0=read-only f32[2] [2] InBounds,
                    mapping_0={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_1=read-only f32[2] [2] InBounds,
                    mapping_1={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_2=read-only f32[2] [2] InBounds,
                    mapping_2={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                    parameter_3=write-only f32[2] [2] InBounds,
                    mapping_3={
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    },
                ] %1 %2 %0 [
                    body={
                        lambda %0:ref<f32[2]>, %1:ref<f32[2]>, %2:ref<f32[2]>, %3:ref<f32[2]> .
                        let %4:f32[2] = reference_read %0
                            %5:f32[2] = reference_read %2
                            %6:f32[2] = mul %4 %5
                            () = reference_write %3 %6
                        in ()
                    },
                ]
                in (%3)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_operation_jvp_linearize_inactive() {
        #[kernel(crate = "ryft_kernels")]
        fn position(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(x.load().argmax(0));
        }

        // The aliased call has no automatic derivative, and it does not need one because `w` has no tangent.
        let scalar = ArrayType::scalar(DataType::F32);
        let program = trace_with_context(
            |_, (x, w): (ArrayTracer, ArrayTracer)| Ok(x * identity(&w)?),
            (scalar.clone(), scalar.clone()),
        )
        .unwrap()
        .into_flat_program();
        let linearization = program.linearize_with_respect_to(&[0]).unwrap();
        assert_eq!(kernel_keys(linearization.primal()), kernel_keys(&program));
        assert_eq!(kernel_keys(linearization.tangent()), Vec::<String>::new());

        // An integer output has no tangent either.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let program = kernel_primal(&position::definition(&vector).unwrap()).unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(kernel_keys(linearization.primal()), kernel_keys(&program));
        assert_eq!(kernel_keys(linearization.tangent()), Vec::<String>::new());
    }

    #[test]
    fn test_kernel_operation_jvp_linearize_unsupported() {
        // Each step of the sequential axis compares its input with the maximum of the previous steps.
        #[kernel(crate = "ryft_kernels", grid(i = sequential(x.shape()[0])))]
        fn largest(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[output(data_type = F32, shape = [1])] result: &mut Array,
        ) {
            if i == 0 {
                result.store(x.load());
            } else {
                result.store(result.load().maximum(x.load()));
            }
        }

        // With masked blocks, the last step compares the previous maximum with a partially padded block.
        #[kernel(crate = "ryft_kernels", grid(i = sequential(x.shape()[0].div_ceil(2))))]
        fn largest_masked(
            #[input(data_type = F32, rank = 1, block = [2], index = [i], boundary = masked)] x: &Array,
            #[output(data_type = F32, shape = [2])] result: &mut Array,
        ) {
            if i == 0 {
                result.store(x.load_or(0.0));
            } else {
                result.store(result.load().maximum(x.load_or(0.0)));
            }
        }

        let error = DifferentiationError::from(ProgramError::UnsupportedOperation {
            message: "kernel pushforwards and transposes require that the steps of grid axis 0 after the first one \
                      only add to output 0 (e.g., with `accumulate`) and do not use its contents in another way, and \
                      that any loop that adds to it is unrolled with `#[unroll]` (use an explicit kernel derivative or \
                      a pure fallback instead)"
                .to_owned(),
        });

        // Both kernels can carry the tangent of the maximum in a single launch. Linearization requires additive steps.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let program = kernel_primal(&largest::definition(&vector).unwrap()).unwrap();
        assert_eq!(kernel_keys(&program.jvp().unwrap()).len(), 1);
        let program = kernel_primal(&largest_masked::definition(&vector).unwrap()).unwrap();
        assert_eq!(kernel_keys(&program.jvp().unwrap()).len(), 1);
        assert_eq!(program.linearize().unwrap_err(), error);

        // An eager session reports the error before it runs the primal kernel.
        let executions = Arc::new(AtomicUsize::new(0));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), interpreting_binding(&executions));
        assert_eq!(
            differentiate_in_parent_at(add_one_input(&session))
                .linearize(|x| largest(&x))
                .map(|_| ())
                .unwrap_err(),
            error,
        );
        assert_eq!(executions.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_kernel_operation_jvp_vjp() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let definition = product::definition(&vector, &vector).unwrap();
        let pullback = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();

        // The derived pullback has the same identity as the definition that a caller builds, so it uses the compiler
        // that is assigned to that definition. The primal call uses the default compiler.
        let executions = [(); 2].map(|()| Arc::new(AtomicUsize::new(0)));
        let binding = interpreting_binding(&executions[0])
            .with_kernel(&pullback.definitions()[0], interpreting_binding(&executions[1]))
            .unwrap();
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        let place = |array: CoreArray| session.place(array, PlacementOptions::default()).unwrap();
        let differentiate = |is_native: bool, x: [f32; 2], seeds: &[f32]| {
            let inputs = [x, [5., 7.]].map(|elements| place(CoreArray::vector(elements.to_vec()).unwrap()));
            let (loss, pullback) = differentiate_in_parent_at(<(Array, Array)>::from(inputs))
                .vjp(|(x, w)| {
                    let input = x.sin()?;
                    let output = if is_native { product(&input, &w)? } else { &input * &w };
                    (output * x).sum(&[0])
                })
                .unwrap();
            let mut outputs = vec![loss.copy_to_host().unwrap()];
            for &seed in seeds {
                let (x, w) = pullback.apply_materialized(place(CoreArray::scalar(seed).unwrap())).unwrap();
                outputs.extend([x.copy_to_host().unwrap(), w.copy_to_host().unwrap()]);
            }
            outputs
        };

        // One linearization runs the primal kernel once, however often its pullback is applied.
        for (x, seeds, counts) in [([2., 3.], &[1., -4.][..], [1, 2]), ([0.5, -1.], &[1.], [2, 3])] {
            assert_eq!(differentiate(true, x, seeds), differentiate(false, x, seeds));
            assert_eq!(executions.each_ref().map(|count| count.load(Ordering::Relaxed)), counts);
        }
    }

    #[test]
    fn test_kernel_operation_jvp_second_order() {
        #[kernel(crate = "ryft_kernels")]
        fn cube(
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            output.store(x.load() * x.load() * x.load());
        }

        // The pullback of `x³` is `3x² · c`, and its tangent is `6x · dx · c + 3x² · dc`.
        let program = kernel_primal(&cube::definition(&ArrayType::scalar(DataType::F32)).unwrap()).unwrap();
        let pullback = program.linearize().unwrap().pullback().unwrap().into_program();
        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        assert_eq!(
            interpret_elements(&session, &pullback.jvp().unwrap(), &[&[5.], &[2.], &[7.], &[3.]]),
            vec![vec![60.], vec![264.]],
        );
    }

    #[test]
    fn test_kernel_operation_jvp_rematerialize() {
        // The body computes `x w²` with two calls of the same kernel.
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let definition = product::definition(&vector, &vector).unwrap();
        let types = vec![Type::Array(vector); 2];
        let body = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let context = inputs[0].context();
                let product = context.call_kernel(&definition, &inputs)?.remove(0);
                context.call_kernel(&definition, &[product, inputs[1].clone()])
            },
            types.clone(),
        )
        .unwrap()
        .1;
        let mut builder = TestBuilder::new();
        let inputs = types.into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let region = builder.import_program(body);
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable));
        let output =
            builder.add_instruction(Operation::Rematerialize(operation), vec![region], inputs, None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        // Plain forward mode replaces each call in the body with one call.
        let jvp = program.jvp().unwrap();
        let [instruction] = jvp.instructions() else { panic!("expected one rematerialized body") };
        let body = jvp.region_ref(instruction.regions()[0]).unwrap();
        let names = body.instructions().iter().map(|instruction| instruction.operation().name());
        assert_eq!(names.collect::<Vec<_>>(), vec![KERNEL_CALL_OPERATION_NAME; 2]);

        // Reverse mode derives a body with separate primal and tangent calls. The second primal call does not depend on
        // the tangent call of the first one, so the body can be divided. The same holds for the calls of the pullback.
        let differentiate = |program: &FlatProgram<Session>| {
            let context = TestContext::new();
            let inputs = program.input_types().iter().map(|r#type| context.input(r#type.clone())).collect::<Vec<_>>();
            let destinations = vec![CotangentDestinationKind::Return; inputs.len()];
            let (_, pullback) = context
                .vjp(|inputs: Vec<_>, ()| program.interpret_in_context(inputs[0].context(), inputs.clone()), inputs, ())
                .unwrap();
            pullback.transposed_program(&destinations).unwrap().into_program()
        };
        let pullback = differentiate(&program);
        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        assert_eq!(
            interpret_elements(&session, &pullback, &[&[1., 10.], &[2., 3.], &[5., 7.]]),
            vec![vec![25., 490.], vec![20., 420.]],
        );

        // The pullback `(c, x, w) ↦ (c w², 2 c x w)` has the pullback `(a, b, x, w, c) ↦ (a w² + 2 b x w, 2 b c w,
        // 2 a c w + 2 b c x)`, whose inputs after the cotangents are in the order in which the body uses them.
        assert_eq!(
            interpret_elements(
                &session,
                &differentiate(&pullback),
                &[&[1., 2.], &[3., -1.], &[2., 3.], &[5., 7.], &[1., 10.]],
            ),
            vec![vec![85., 56.], vec![30., -140.], vec![22., 220.]],
        );

        // Linearization derives the body in one context as forward mode does, and its fused calls cannot be divided.
        assert_eq!(
            program.linearize().unwrap_err(),
            DifferentiationError::from(ProgramError::UnsupportedOperation {
                message: "`rematerialize` cannot divide the derivative of its body into a primal and a tangent part \
                          because an operation computes both together or their effects are ordered (differentiate \
                          the body without `rematerialize` instead)"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_transpose() {
        // The call is linear in `x` and `y` together for a known `scale`.
        #[kernel(crate = "ryft_kernels")]
        fn combine(
            #[input(data_type = F32, rank = 1)] scale: &Array,
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] y: &Array,
            #[output(data_type = F32, shape = [2])] sum: &mut Array,
            #[output(data_type = F32, shape = [2])] copy: &mut Array,
        ) {
            sum.store(scale.load() * x.load() + y.load());
            copy.store(x.load());
        }

        let vector = ArrayType::new_static(DataType::F32, [2]);
        let definition = combine::definition(&vector, &vector, &vector).unwrap();
        let verified = definition.verify().unwrap();
        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);

        let program = kernel_primal(&definition).unwrap();
        let transposed = program.transpose_with_respect_to(&[1, 2], &[]).unwrap();
        let key = verified.transpose(&[1, 2], &[0, 1]).unwrap().definitions()[0].semantic_key().unwrap();
        assert_eq!(kernel_keys(&transposed), vec![key.clone()]);
        assert_eq!(
            interpret_elements(&session, &transposed, &[&[1., 10.], &[4., 6.], &[2., 3.]]),
            vec![vec![6., 36.], vec![1., 10.]],
        );

        // Ignoring one cotangent keeps the call, which must still be linear in both inputs. Ignoring both removes it.
        let [returned, ignored] = [CotangentDestinationKind::Return, CotangentDestinationKind::Ignore];
        let transposed = program.transpose_with_respect_to(&[1, 2], &[returned, ignored]).unwrap();
        assert_eq!((kernel_keys(&transposed), transposed.output_count()), (vec![key], 1));
        let transposed = program.transpose_with_respect_to(&[1, 2], &[ignored, ignored]).unwrap();
        assert_eq!((transposed.instructions().len(), transposed.output_count()), (0, 0));

        // The unused `copy` has a zero cotangent and no slot in the transposed call. The repeated input accumulates
        // the cotangents of both positions.
        let vector = Type::Array(vector);
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let [scale, x] = inputs.as_slice() else { panic!("expected two inputs") };
                let mut outputs = scale.context().call_kernel(&definition, &[scale.clone(), x.clone(), x.clone()])?;
                outputs.truncate(1);
                Ok(outputs)
            },
            vec![vector.clone(), vector],
        )
        .unwrap();
        let transposed = program.transpose_with_respect_to(&[1], &[]).unwrap();
        let key = verified.transpose(&[1, 2], &[0]).unwrap().definitions()[0].semantic_key().unwrap();
        assert_eq!(kernel_keys(&transposed), vec![key]);
        assert_eq!(interpret_elements(&session, &transposed, &[&[1., 10.], &[2., 3.]]), vec![vec![3., 40.]]);
    }

    #[test]
    fn test_kernel_operation_transpose_loop() {
        #[kernel(crate = "ryft_kernels")]
        fn scaled_sum(
            #[input(data_type = F32, rank = 0)] factor: &Array,
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [])] sum: &mut Array,
            #[output(data_type = F32, shape = [])] scaled: &mut Array,
        ) {
            let tiles = x.tiles([1]).pad(0.0);
            let mut step = 0u32;
            let mut total = 0.0f32;
            #[bound(2)]
            while step < 2u32 {
                total += tiles.load([step]).reshape([]);
                step += 1u32;
            }
            sum.store(total);
            scaled.store(factor.load() * total);
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let definition = scaled_sum::definition(&scalar, &vector).unwrap();
        let verified = definition.verify().unwrap();

        // Dropping the sum supplies a structural zero for its cotangent. The pushforward takes `dx` before `dfactor`,
        // so the transposed call returns the vector cotangent before the scalar one.
        let pushforward = verified.pushforward(&[1, 0]).unwrap();
        let program = kernel_primal(&pushforward).unwrap().with_outputs(&[1]).unwrap();
        let transpose = program.transpose_with_respect_to(&[2, 3], &[]).unwrap();
        let pullback = verified.pullback(&[1, 0], &[1]).unwrap();
        let [kernel] = pullback.definitions() else { panic!("expected one pullback kernel") };
        assert_eq!(kernel_keys(&transpose), [kernel.semantic_key().unwrap()]);

        // Batch before and after differentiation. Each item runs the same scalar loop and adds to its own cotangent of
        // `x`. Remove the leading batch extent that both programs forward unchanged.
        let axis = BatchAxis::new(0);
        let primal = kernel_primal(&definition).unwrap().with_outputs(&[1]).unwrap();
        let (batched, axes) = batch(&primal, &[axis; 2]).unwrap();
        assert_eq!(axes, [axis]);
        let batched = batched.with_boundary(&[1, 2], &[1]).unwrap();
        let before = batched.linearize_with_respect_to(&[1, 0]).unwrap().pullback().unwrap().into_program();
        let (after, axes) = batch(&transpose, &[axis; 3]).unwrap();
        assert_eq!(axes, [axis; 2]);
        let after = after.with_boundary(&[1, 2, 3], &[1, 2]).unwrap();

        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        let inputs: [&[f32]; 3] = [&[7., -2.], &[2., 4.], &[3., 5., -1., 6.]];
        let expected = vec![vec![14., 14., -8., -8.], vec![56., -10.]];
        assert_eq!(interpret_elements(&session, &before, &inputs), expected);
        assert_eq!(execute_elements(&session, &after, &inputs), expected);
    }

    #[test]
    fn test_kernel_operation_transpose_unused_cotangents_preserve_assertions() {
        let predicate = ArrayType::scalar(DataType::Boolean);
        let scalar = ArrayType::scalar(DataType::F32);
        let parameters = vec![
            KernelParameter::whole_array(predicate, KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(scalar, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let predicate = references[0].read()?;
            references[0].context().bind(AssertOperation::<Type>::new("check"), vec![], &[predicate])?;
            references[2].write(&references[1].read()?)
        })
        .unwrap();

        // Ignoring the input cotangent and discarding the output both leave the same check on the known predicate.
        let program = kernel_primal(&definition).unwrap();
        let ignored = program.transpose_with_respect_to(&[1], &[CotangentDestinationKind::Ignore]).unwrap();
        let unused = unused_kernel_program(&definition).transpose_with_respect_to(&[1], &[]).unwrap();
        let checks = definition.verify().unwrap().transpose(&[1], &[]).unwrap();
        let key = checks.definitions()[0].semantic_key().unwrap();
        for transposed in [ignored, unused] {
            assert!(transposed.effects().classes().contains(EffectClass::OrderedAssertion));
            assert_eq!(kernel_keys(&transposed), vec![key.clone()]);
        }
    }

    #[test]
    fn test_kernel_operation_transpose_invalid() {
        // Each grid point stores the cotangent of its window of `x`, which overlaps the window of the next one.
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0] - 1))]
        fn difference(
            #[input(data_type = F32, rank = 1, block = [2], start = [i])] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0] - 1], block = [1], index = [i])] output: &mut Array,
        ) {
            output.store(x.slice([1..2]).load() - x.slice([0..1]).load());
        }

        // The integer selects a value that the transposed call would need.
        #[kernel(crate = "ryft_kernels")]
        fn select(
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[input(data_type = F32, rank = 0)] x: &Array,
            #[output(data_type = I32, shape = [])] saved: &mut Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            saved.store(index.load());
            output.store(x.load());
        }

        let [two, six] = [2, 6].map(|size| ArrayType::new_static(DataType::F32, [size]));
        let [integer, scalar] = [DataType::I32, DataType::F32].map(ArrayType::scalar);
        for (definition, inputs, message) in [
            (
                product::definition(&two, &two).unwrap(),
                &[0, 1][..],
                "operation `mul` does not support transposition for input pattern [left = linear, right = linear] \
                 (use an explicit kernel derivative or a pure fallback instead)",
            ),
            (
                difference::definition(&six).unwrap(),
                &[0],
                "a kernel cannot be transposed with respect to input 0 of type `f32[6]` because the grid points along \
                 the axes [0] with extents [5] may share elements of it, and a separate cotangent of 24 bytes for each \
                 of them would exceed the 44 bytes of all arrays of the transpose, so load the parts of an \
                 overlapping window as separate tiles to avoid this (use an explicit kernel derivative or a pure \
                 fallback instead)",
            ),
            (
                select::definition(&integer, &scalar).unwrap(),
                &[0, 1],
                "kernel call cannot be transposed because input 0 of type `i32[]` is unknown and has no cotangent, so \
                 transpose the program only with respect to inputs that this value does not depend on",
            ),
            (
                differentiable_definition(),
                &[0],
                "kernel differentiation does not support read-write parameters (use an explicit kernel derivative or \
                 a pure fallback instead)",
            ),
        ] {
            assert_eq!(
                kernel_primal(&definition).unwrap().transpose_with_respect_to(inputs, &[]).unwrap_err(),
                DifferentiationError::from(ProgramError::UnsupportedOperation { message: message.to_owned() }),
            );
        }
    }

    #[test]
    fn test_kernel_operation_transpose_placement() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let explicit = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = Sharding::new(explicit.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let manual = test_manual_mesh("x", 2);
        let varying = Sharding::replicated(manual.clone(), 1).with_varying_manual_axes(["x"]).unwrap();
        for (x, y) in [
            (&sharded, Some(sharded.clone())),
            (&sharded, Some(Sharding::replicated(explicit, 1))),
            (&sharded, None),
            (&varying, Some(varying.clone())),
            (&varying, Some(Sharding::replicated(manual, 1))),
            (&varying, None),
        ] {
            let types = (vector.clone().with_sharding(x.clone()).unwrap(), vector.clone().with_sharding(y).unwrap());
            let [kernel, array] = [true, false].map(|is_native| {
                trace_with_context(
                    |_, (x, y): (ArrayTracer, ArrayTracer)| if is_native { product(&x, &y) } else { Ok(x * y) },
                    types.clone(),
                )
                .unwrap()
                .into_flat_program()
                .linearize()
                .unwrap()
                .pullback()
                .unwrap()
                .into_program()
            });
            assert_eq!(kernel.output_types(), array.output_types());
        }
    }

    #[test]
    fn test_kernel_operation_transpose_shared_windows() {
        // A compiler can be selected for each kernel of the transpose of the matrix product.
        let types = weighted_product_types(8, 4);
        let definition = matrix_product::definition(&types[0], &types[1]).unwrap();
        let transpose = definition.verify().unwrap().pullback(&[0, 1], &[0]).unwrap();
        let [left_transpose, right_transpose] = transpose.definitions() else { panic!("expected two kernels") };
        let executions = [(); 3].map(|()| Arc::new(AtomicUsize::new(0)));
        let binding = interpreting_binding(&executions[0])
            .with_kernel(left_transpose, interpreting_binding(&executions[1]))
            .unwrap()
            .with_kernel(right_transpose, interpreting_binding(&executions[2]))
            .unwrap();
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        let inputs = [small_integers(32, 1), small_integers(32, 3), small_integers(8, 0)];
        let inputs = inputs.each_ref().map(Vec::as_slice);
        let [kernel, array] = [true, false]
            .map(|is_native| interpret_elements(&session, &weighted_product_gradient(8, 4, is_native), &inputs));
        assert_eq!(kernel, array);
        assert_eq!(executions.each_ref().map(|count| count.load(Ordering::Relaxed)), [3, 1, 1]);
    }

    #[test]
    fn test_kernel_operation_transpose_carry_axis() {
        // The first program returns the gradient of the sum of the squares of the product, and the second one the
        // gradient of the sum of the squares of that gradient.
        let [left, right, _] = weighted_product_types(3, 5);
        let programs = |is_native: bool| {
            // The two programs call this with different types of tracers, so it cannot be a single closure.
            macro_rules! squared_sum {
                () => {
                    |(left, right)| {
                        let output = if is_native {
                            tiled_product(&left, &right)?
                        } else {
                            left.dot(&right, &DotDimensionNumbers::matmul())?
                        };
                        (&output * &output).sum(&[0, 1])
                    }
                };
            }

            let first = trace_with_context(
                |_, inputs: (ArrayTracer, ArrayTracer)| {
                    Ok(differentiate_in_parent_at(inputs).value_and_gradient(squared_sum!())?.1)
                },
                (left.clone(), right.clone()),
            );
            let second = trace_with_context(
                |_, inputs: (ArrayTracer, ArrayTracer)| {
                    let (_, gradient) = differentiate_in_parent_at(inputs).value_and_gradient(|inputs| {
                        let (_, (left, right)) =
                            differentiate_in_parent_at(inputs).value_and_gradient(squared_sum!())?;
                        Ok((&left * &left).sum(&[0, 1])? + (&right * &right).sum(&[0, 1])?)
                    })?;
                    Ok(gradient)
                },
                (left.clone(), right.clone()),
            );
            [first.unwrap().into_flat_program(), second.unwrap().into_flat_program()]
        };

        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        let inputs = [small_integers(15, 1), small_integers(15, 3)];
        let inputs = inputs.each_ref().map(Vec::as_slice);
        for (kernel, array) in programs(true).iter().zip(&programs(false)) {
            let expected = interpret_elements(&session, array, &inputs);
            assert_eq!(interpret_elements(&session, kernel, &inputs), expected);
            assert_eq!(execute_elements(&session, kernel, &inputs), expected);
        }
    }

    #[test]
    fn test_kernel_operation_transpose_shared_windows_batched() {
        // Batch the gradient over the left matrix and the scale.
        let axes = [BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::new(0)];
        let [left, right, scale] = [small_integers(64, 1), small_integers(32, 3), small_integers(16, 0)];
        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(LogicalMesh::new(vec![]).unwrap(), binding);
        let [kernel, array] = [true, false].map(|is_native| {
            let (program, axes) = batch(&weighted_product_gradient(8, 4, is_native), &axes).unwrap();
            assert_eq!(axes, vec![BatchAxis::new(0); 3]);
            let extent = Value::Dimension(crate::Dimension::new(DimensionValue::constant(2).unwrap(), session.clone()));
            let types = program.input_types();
            let arrays = types[1..].iter().zip([&left, &right, &scale]).map(|(r#type, elements)| {
                let r#type = <&ArrayType>::try_from(r#type).unwrap().clone();
                let bytes = elements.iter().copied().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
                Value::Array(Array::from_host_buffer(&session, r#type, None, None, bytes).unwrap())
            });
            let outputs = program.interpret_in_context(&session, iter::once(extent).chain(arrays).collect()).unwrap();
            let outputs = outputs.into_iter().filter_map(|output| match output {
                Value::Array(output) => Some(output.copy_to_host().unwrap().elements::<f32>().unwrap()),
                _ => None,
            });
            outputs.collect::<Vec<_>>()
        });
        assert_eq!(kernel, array);
    }

    #[test]
    fn test_kernel_operation_transpose_manual_axes() {
        // All grid points read the first element of `weight` and none reads the second one.
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0]))]
        fn scaled(
            #[input(data_type = F32, rank = 1, block = [1], index = [i])] x: &Array,
            #[input(data_type = F32, rank = 1, block = [1], index = [0])] weight: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            y.store(x.load() * weight.load());
        }

        // Each device multiplies its own part of `x` by the same `w`, whose cotangent sums over both devices.
        let mesh = test_manual_mesh("device", 2);
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let binding = interpreting_binding(&Arc::new(AtomicUsize::new(0)));
        let session = kernel_session(mesh.clone(), binding);
        let place = |elements: &[f32], sharding: &Sharding| {
            let r#type =
                ArrayType::new_static(DataType::F32, [elements.len()]).with_sharding(sharding.clone()).unwrap();
            let bytes = elements.iter().copied().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
            Array::from_host_buffer(&session, r#type, None, None, bytes).unwrap()
        };
        for (function, x_cotangent, w_cotangent) in [
            ("array", [5., 70., 500., 7000.], [402., 6030.]),
            ("product", [5., 70., 500., 7000.], [402., 6030.]),
            ("scaled", [5., 50., 500., 5000.], [6432., 0.]),
        ] {
            let inputs = (place(&[2., 3., 4., 6.], &sharded), place(&[5., 7.], &replicated));
            let (_, pullback) = differentiate_in_parent_at(inputs)
                .vjp(|inputs| {
                    Ok(shard_map(
                        |(x, w): (ArrayTracer, ArrayTracer)| match function {
                            "product" => product(&x, &w),
                            "scaled" => scaled(&x, &w),
                            _ => Ok(x * w),
                        },
                        inputs,
                        mesh.clone(),
                        (sharded.clone(), replicated.clone()),
                        sharded.clone(),
                        ShardMapOptions::new(),
                    )?)
                })
                .unwrap();
            let (x, w) = pullback.apply_materialized(place(&[1., 10., 100., 1000.], &sharded)).unwrap();
            assert_eq!(x.copy_to_host().unwrap().elements::<f32>(), Ok(x_cotangent.to_vec()));
            assert_eq!(w.copy_to_host().unwrap().elements::<f32>(), Ok(w_cotangent.to_vec()));
        }
    }

    #[test]
    fn test_kernel_operation_lower() {
        // An empty-parameter kernel call has no reference state, so lowering without pruning reaches
        // `KernelOperation::lower` directly.
        let empty_call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let empty_definition: KernelDefinition = KernelDefinition::trace(empty_call, |_| Ok(())).unwrap();
        let empty_program = kernel_program(&empty_definition, vec![]).unwrap();
        assert!(matches!(
            empty_program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == KERNEL_CALL_OPERATION_NAME
                    && reason == "unselected kernel operation requires an explicit XLA compiler binding",
        ));

        // Non-call kernel operations likewise fail lowering when left unselected.
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar);
        let sum =
            builder.add_instruction(Operation::Kernel(kernel_add()), vec![], vec![input, input], None).unwrap()[0];
        let non_call = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            non_call.to_rendered_mlir("main", &LoweringOptions::new()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == ADD_OPERATION_NAME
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
                let second = context.call_projected_kernel(&definition, &[first])?.remove(0);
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
    fn test_operation_stage_kernel_call_body() {
        let definition = definition();
        let (Operation::Kernel(operation), body) = Operation::stage_kernel_call(&definition).unwrap() else {
            panic!("expected a kernel call")
        };
        assert_eq!(operation, KernelOperation::call(definition.operation().clone()));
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
        assert_eq!(body.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
    }

    #[test]
    fn test_operation_stage_kernel_call_materializes_array_literals() {
        let operation = definition().operation().clone();
        let mut builder = KernelBuilder::new();
        let reference = builder.add_input(operation.body_input_types()[0].clone());
        let explicit = builder
            .add_instruction(
                PortableKernelOperation::from(ArrayOperation::Constant(ConstantOperation::new(
                    CoreArray::scalar(2i32).unwrap(),
                ))),
                vec![],
                vec![],
                None,
            )
            .unwrap()[0];
        let literal = builder.add_constant(ArrayIrValue::Array(CoreArray::scalar(40i32).unwrap()));
        let sum = builder
            .add_instruction(AddOperation::<ArrayType>::new(), vec![], vec![literal, explicit], None)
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
        let (_, staged) = Operation::stage_kernel_call(&definition).unwrap();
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
    fn test_array_call_kernel() {
        let (session, _) = add_one_session();
        let definition = add_one_definition();
        let outputs = Array::call_kernel(&definition, &[add_one_input(&session)]).unwrap();
        let [output] = outputs.as_slice() else { panic!("expected one output") };
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
    }

    #[test]
    fn test_array_call_kernel_with_static_input_extent_bucketing() {
        // The kernel accepts only two elements. Bucketing pads the single element of the call to that static extent.
        let (session, mesh) = add_one_session();
        let bucketing = InputExtentBucketing::every_axis(ExtentBucketing::Boundaries([2].into())).with_static_shapes();
        let function = jit::<_, ArrayType, ArrayType, _>(
            |(), input: ArrayCompilationTracer| {
                Ok(ArrayCompilationTracer::call_kernel(&add_one_definition(), &[input])?.remove(0))
            },
            &session,
            CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(bucketing),
        );
        let input_type = ArrayType::new_static(DataType::F32, [1]);
        let input = Array::from_host_buffer(&session, input_type, mesh, None, 1.5f32.to_ne_bytes()).unwrap();
        let output = function.execute((), input).unwrap();
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 1.0]);
    }

    #[test]
    fn test_array_call_kernel_requires_input() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert_eq!(
            Array::call_kernel(&definition, &[]).map(|_| ()),
            Err(ProgramError::Type(TypeError::invalid(
                "zero-input XLA kernel calls require an explicit context via `KernelCallContext::call_kernel`",
            ))),
        );
    }

    #[test]
    fn test_array_call_kernel_rejects_explicit_ordered_state() {
        let (session, _) = add_one_session();
        let definition = add_one_definition();
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let input = add_one_input(&session);
        let mut opaque_body = KernelBuilder::new();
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
    fn test_kernel_call_projected_vjp() {
        let function = composite(|x: ArrayTracer| identity(&x)).with_vjp(
            |x| Ok((x.clone(), (x.clone(), vec![x]))),
            |(first, rest), dy| {
                assert_eq!(rest.len(), 1);
                Ok((first - rest[0].clone()) * dy.clone() + dy)
            },
        );
        let program = trace_with_context(|_, x| function.call(x), ArrayType::scalar(DataType::F32))
            .unwrap()
            .into_flat_program();
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let context = TestContext::new();
        let (_, pullback) = context
            .vjp(
                |input, ()| program.interpret_in_context(input.context(), vec![input.clone()]),
                context.input(scalar.clone()),
                (),
            )
            .unwrap();
        let backward = pullback.transposed_program(&[CotangentDestinationKind::Return]).unwrap().into_program();
        assert_eq!(backward.output_types().as_ref(), &[scalar]);
        assert_eq!(
            backward.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = sub %1 %1
                    %3:f32[] = mul %2 %0
                    %4:f32[] = add %3 %0
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.jvp().unwrap_err(),
            DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "cannot apply forward mode differentiation to a `composite` call that has only reverse mode \
                          rules; it supports only reverse mode differentiation (e.g., `vjp`, `value_and_gradient`, or \
                          `jacobian_reverse`)"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_call_projected_batching() {
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| add(&x, &y))
            .with_name("kernel_batch")
            .with_batching(|(x, y), axes, extent| {
                assert_eq!(axes, (BatchAxis::new(0), BatchAxis::replicated()));
                assert!(matches!(extent, BatchingLevelExtent::Dynamic(_)));
                Ok((x + y, BatchAxis::new(0)))
            });
        let scalar = ArrayType::scalar(DataType::F32);
        let program = trace_with_context(|_, inputs| function.call(inputs), (scalar.clone(), scalar)).unwrap();
        let (batched, axes) =
            batch(&program.into_flat_program(), &[BatchAxis::new(0), BatchAxis::replicated()]).unwrap();
        assert_eq!(axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {r#"
                lambda %0:dimension<2>, %1:f32[2], %2:f32[] .
                let %3:f32[2] = composite [
                    name="kernel_batch",
                    non_differentiated_count=1,
                    batching=[(extent=dimension<2>, input_axes=[axis 0, replicated], output_axes=[axis 0])],
                ] %0 %1 %2 [
                    primal={
                        lambda %0:dimension<2>, %1:f32[2], %2:f32[] .
                        let %3:f32[2] = add %1 %2
                        in (%3)
                    },
                ]
                in (%0, %3)
            "#}
            .trim_end(),
        );
    }

    #[test]
    fn test_kernel_call_projected_batching_invalid_axes() {
        let function =
            composite(|x: ArrayTracer| Ok(vec![identity(&x)?])).with_batching(|x, _, _| Ok((vec![x], vec![])));
        let program = trace_with_context(|_, x| function.call(x), ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(
            batch(&program.into_flat_program(), &[BatchAxis::new(0)]).unwrap_err(),
            BatchingError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`composite` batching rule output axis structure mismatch: expected {:?} but got {:?}",
                [Placeholder],
                Vec::<Placeholder>::new(),
            )))),
        );
    }

    #[test]
    fn test_session_call_kernel() {
        let (session, _) = add_one_session();
        let definition = add_one_definition();
        let input = add_one_input(&session);
        let session_outputs = session.call_kernel(&definition, &[Value::Array(input)]).unwrap();
        let [Value::Array(session_output)] = session_outputs.as_slice() else {
            panic!("expected one array output from session kernel call");
        };
        assert_eq!(session_output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
    }

    /// Matches the CPU add-one fixture used by [`add_one_session`].
    #[ryft_macros::kernel(crate = "ryft_kernels")]
    fn add_one(#[input(data_type = F32, rank = 1)] x: &Array, #[output(data_type = F32, shape = [2])] y: &mut Array) {
        y.store(x.load() + ones::<f32>([2]));
    }

    #[test]
    fn test_session_call_composite_projected_inputs() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let function = composite(|x: ArrayTracer| add_one(&x)).with_jvp(|x, dx| Ok((add_one(&x)?, dx)));
        let program = trace_with_context(|_, x| function.call(x), vector).unwrap().into_flat_program();
        let execute =
            |session: &Session| program.interpret_in_context(session, vec![Value::Array(add_one_input(session))]);
        let (session, mesh) = add_one_session();
        let outputs = execute(&session).unwrap();
        let [Value::Array(actual)] = outputs.as_slice() else { panic!("expected one array") };
        let expected = add_one(&CoreArray::vector(vec![1.5f32, 2.5]).unwrap()).unwrap();
        assert_eq!(actual.copy_to_host().unwrap().elements::<f32>().unwrap(), expected.elements::<f32>().unwrap());

        // The derivative never acts as an execution fallback when the session lacks a native compiler.
        let unbound = Session::builder().client(cpu_client(1)).build().unwrap().with_device_mesh(mesh);
        let direct = add_one(&add_one_input(&unbound)).unwrap_err();
        assert_eq!(execute(&unbound).unwrap_err(), direct);
    }

    #[test]
    fn test_array_compilation_tracer_call_kernel() {
        let (session, mesh) = add_one_session();
        let definition = add_one_definition();
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let input = add_one_input(&session);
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
    fn test_kernel_call_context_call_kernel() {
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
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        assert!(!program.effects().has_explicit_ordered_state());
    }

    #[test]
    fn test_kernel_call_context_call_kernel_rejects_unqualified_definition() {
        // A write-only output that the body never writes fails qualification. Its call declares no effect, so staging
        // reports the failure instead of staging a call that simplification could delete.
        let unwritten = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let unwritten: KernelDefinition = KernelDefinition::trace(unwritten, |_| Ok(())).unwrap();
        let incomplete = ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 });
        assert_eq!(Operation::stage_kernel_call(&unwritten).unwrap_err(), incomplete);
        assert_eq!(TestContext::new().call_kernel(&unwritten, &[]).unwrap_err(), incomplete);
        assert_eq!(kernel_program(&unwritten, vec![]).unwrap_err(), incomplete);
    }

    #[test]
    fn test_kernel_call_context_call_kernel_unused_outputs_are_pruned_for_lowering() {
        // The body reads and writes the parameters of the call, so simplification keeps the unused call.
        // Nothing outside the call sees those references, so lowering drops it and needs no compiler binding.
        let program = unused_kernel_program(&differentiable_definition());
        assert_eq!(program.clone().into_simplified().unwrap().to_string(), program.to_string());
        assert_eq!(
            program.pruned_for_lowering(None, LoweringRules::builtin()).unwrap().to_string(),
            indoc! {"
                lambda %0:f32[] .
                in ()"},
        );

        // A call whose mapping carries an assertion stays, because its failure is observable.
        let program = unused_kernel_program(&mapping_assertion_definition());
        assert_eq!(
            program.pruned_for_lowering(None, LoweringRules::builtin()).unwrap().to_string(),
            program.to_string()
        );
    }

    #[test]
    fn test_kernel_call_context_call_kernel_unused_outputs_preserve_assertions() {
        let logical = definition().operation().clone();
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
        let program = unused_kernel_program(&definition);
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
    fn test_kernel_call_context_call_kernel_unused_outputs_preserve_mapping_assertions() {
        let program = unused_kernel_program(&mapping_assertion_definition());
        assert!(program.effects().classes().contains(EffectClass::OrderedAssertion));
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.to_string(), program.to_string());

        // Selection requires a compiler that preserves the assertion of the mapping.
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            1,
            KernelSchedule::default(),
            Adapter::new("ryft.test.aot"),
            2,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts),
            Err(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedAssertion }),
        ));
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel() {
        let definition = extended_definition(1);
        let scalar = ArrayType::scalar(DataType::F32);
        let projected = trace_with_context(
            |context, input: ArrayTracer| context.call_projected_kernel(&definition, &[input]),
            scalar.clone(),
        )
        .unwrap()
        .into_flat_program();
        let (_, ordinary) = TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().call_kernel(&definition, &inputs),
            definition.operation().input_types(),
        )
        .unwrap();
        assert_eq!(projected.output_types().as_ref(), &[Type::Array(scalar)]);
        assert_eq!(projected.to_string(), ordinary.to_string());
        let body = projected.instructions()[0].regions()[0];
        let restored = definition_from_body(definition.operation(), projected.region_ref(body).unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
    }

    #[test]
    fn test_kernel_call_context_call_projected_kernel_no_inputs() {
        assert_eq!(
            one::<ArrayTracer>().unwrap_err(),
            ProgramError::Type(TypeError::invalid(
                "symbolic zero-input kernel calls require an explicit context and definition binding",
            )),
        );
        let context = TestContext::new();
        let definition = one::definition().unwrap();
        let outputs = context.call_projected_kernel(&definition, &[]).unwrap();
        assert_eq!(outputs[0].r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        let copy = identity::definition(&outputs[0].r#type()).unwrap();
        assert_eq!(
            TestContext::new().call_projected_kernel(&copy, &outputs).unwrap_err(),
            ProgramError::MismatchedProgramBuilders,
        );
        let program =
            trace_identity(|context, definition, x| context.call_kernel(definition, &[x.into_value()])).unwrap();
        let direct = trace_with_context(|_, x| identity(&x), ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(program.to_string(), direct.to_string());
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn gather(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(gather = local, chunk_elements = 1, block = [2], index = [i])] gathered: &Array,
            #[output(data_type = I32, shape = [4], block = [2], index = [i])] out: &mut Array,
        ) {
            out.store(gathered.load());
        }

        let kernel = gather::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        check_peer_copy(
            &kernel,
            [
                (&[1, 2, 3, 4], &[&[1, 2, 3, 4], &[1, 2, 3, 4, 1, 2, 3, 4]]),
                (&[7, 4, 8, 0], &[&[7, 4, 8, 0], &[7, 4, 8, 0, 7, 4, 8, 0]]),
            ],
        )?;

        let program = trace_peer_kernel(&kernel)?;
        assert_eq!(
            select_kernels(&program, None, &["fixture".to_owned()], LoweringRules::builtin(), None, facts).unwrap_err(),
            KernelCallError::Invalid { message: "kernel call has no explicitly enabled XLA compiler binding".into() },
        );

        let axis = BatchAxis::new(0);
        let (batched, axes) = batch(&program, &[axis]).unwrap();
        assert_eq!(axes, vec![axis, axis]);
        assert_eq!(select_program(&batched).output_types(), batched.output_types());

        let unknown = PartialValue::Unknown(program.input_types()[0].clone());
        let residual = program.partially_evaluate_in_context(&TestContext::new(), &[unknown]).unwrap();
        assert_eq!(select_program(residual.program()).output_types(), program.output_types());

        // The logical gather keeps the source's explicit row-major layout while removing variation over the group.
        let mesh = test_manual_mesh("device", 2);
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["device"]).unwrap();
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let local = ArrayType::new_static(DataType::I32, [2]).with_layout(layout);
        let kernel = gather::definition(&local).unwrap();
        let (types, _) = TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| context.stage_peer_kernel(&kernel, "device", &inputs),
            vec![Type::Array(local.clone().with_sharding(varying).unwrap())],
            vec![("device".to_owned(), NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true })],
        )?;
        let gathered = PeerKernel::gathered_type(&local).unwrap().with_sharding(replicated).unwrap();
        assert_eq!(types[0], Type::Array(gathered));
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel_ring() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn exchange(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(peer = local, chunk_elements = 1, block = [1], index = [i])] remote: &Array,
            #[output(data_type = I32, shape = [2], block = [1], index = [i])] out: &mut Array,
        ) {
            out.store(remote.load());
        }

        #[kernel(crate = "ryft_kernels")]
        fn send(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(peer, data_type = I32, shape = [2])] remote: &mut Array,
        ) {
            remote.store(local.load());
        }

        let local = ArrayType::new_static(DataType::I32, [2]);
        let staged = exchange::definition(&local).unwrap();
        let direct =
            PeerKernel::new(staged.definition().clone(), vec![PeerBinding::Input { parameter: 1, source: 0 }]).unwrap();
        assert_eq!(trace_peer_kernel(&staged)?.to_string(), trace_peer_kernel(&direct)?.to_string());
        let send = send::definition(&local).unwrap();
        for kernel in [direct, send] {
            check_peer_copy(&kernel, [(&[1, 2, 3, 4], &[&[3, 4, 1, 2]]), (&[7, 4, 8, 0], &[&[8, 0, 7, 4]])])?;

            // Three ranks distinguish the direction. Whether the exchange precedes or follows the local copy,
            // rank zero receives the last rank's elements and rank one receives rank zero's.
            let ring = PeerKernel::new_with_ranks(kernel.definition().clone(), kernel.peers().to_vec(), 3)?;
            check_peer_copy(
                &ring,
                [(&[1, 2, 3, 4, 5, 6], &[&[5, 6, 1, 2, 3, 4]]), (&[7, 4, 8, 0, 9, 3], &[&[9, 3, 7, 4, 8, 0]])],
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel_with_extensions() -> Result<(), Error> {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let parameters = vec![
            KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let operation = PortableKernelOperation::Extension(FixtureExtension::<0> { key: 7 });
            let result = references[0].context().bind(operation, vec![], &[references[0].read()?])?;
            references[1].write(&result[0])
        })
        .unwrap();
        let kernel = PeerKernel::new(definition, vec![PeerBinding::Output { parameter: 1 }]).unwrap();

        let mesh = test_manual_mesh("device", 2);
        let varying = Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["device"]).unwrap();
        let input = vector.with_sharding(varying).unwrap();
        let (_, program) = TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| context.stage_peer_kernel(&kernel, "device", &inputs),
            vec![Type::Array(input)],
            vec![("device".to_owned(), NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true })],
        )?;

        let expected = indoc! {r#"
            lambda %0:i32[2][sharding={mesh<['device'=2:manual]>, [{}], varying_manual={'device'}}] .
            let %1:i32[2][sharding={mesh<['device'=2:manual]>, [{}], varying_manual={'device'}}] = kernel_call [
                grid=[],
                parameter_0=read-only i32[2] [2] InBounds,
                mapping_0={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
                parameter_1=write-only i32[2] [2] InBounds,
                mapping_1={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
            ] %0 [
                body={
                    lambda %0:ref<i32[2]>, %1:ref<i32[2]> .
                    let %2:i32[2] = reference_read %0
                        %3:i32[2] = fixture.identity[family=0, key=7] %2
                        () = reference_write %1 %3
                    in ()
                },
            ]
                %2:i32[2][sharding={mesh<['device'=2:manual]>, [{}], varying_manual={'device'}}] = parallel_permute [
                    axes="device",
                    axis_size=2,
                    source_target_pairs=[(0, 1), (1, 0)],
                    mesh=['device'=2:manual],
                ] %1
            in (%2)
        "#};
        assert_eq!(program.to_string(), expected.trim_end());
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel_shared_input() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn neighbors(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(peer = local, block = [1], index = [0])] first: &Array,
            #[input(peer = local, chunk_elements = 1, block = [1], index = [i])] current: &Array,
            #[output(data_type = I32, shape = [2], block = [1], index = [i])] output: &mut Array,
        ) {
            output.store(first.load() + current.load());
        }

        let kernel = neighbors::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let program = trace_peer_kernel(&kernel)?;
        let body = program.region_ref(program.instructions()[0].regions()[0]).unwrap();
        let [exchange, call] = body.instructions() else { panic!("expected one exchange and one kernel call") };
        assert_eq!(exchange.operation().name(), PARALLEL_PERMUTE_OPERATION_NAME);
        assert_eq!(call.operation().name(), KERNEL_CALL_OPERATION_NAME);
        assert_eq!(call.inputs(), &[body.input_ids()[0], exchange.outputs()[0], exchange.outputs()[0]]);
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel_group() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(sum = local, ranks = 3)] total: &Array,
            #[output(data_type = I32, shape = [2])] output: &mut Array,
        ) {
            output.store(total.load());
        }

        #[kernel(crate = "ryft_kernels")]
        fn publish(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(multicast, ranks = 3, data_type = I32, shape = [2])] result: &mut Array,
        ) {
            result.store(local.load());
        }

        let local = ArrayType::new_static(DataType::I32, [2]);
        let sum = sum::definition(&local).unwrap();
        let overflow = [i32::MIN, i32::MAX, i32::MIN, i32::MAX, i32::MIN, i32::MAX];
        check_peer_copy(
            &sum,
            [(&[i32::MAX, i32::MIN, 1, 0, 0, -1], &[&overflow]), (&[1, 2, 3, 4, 5, 6], &[&[9, 12, 9, 12, 9, 12]])],
        )?;
        let publish = publish::definition(&local).unwrap();
        check_peer_copy(
            &publish,
            [(&[1, 2, 3, 4, 5, 6], &[&[1, 2, 3, 4, 5, 6]]), (&[7, 4, 8, 0, 9, 3], &[&[7, 4, 8, 0, 9, 3]])],
        )
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_kernel_invalid_bindings() {
        let kernel = PeerKernel::new(add_one_definition(), vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let axis = |size, checks_manual_variation| NamedAxis::Mesh {
            mesh: test_manual_mesh("device", size),
            axis: 0,
            size,
            checks_manual_variation,
        };
        let error = ProgramError::Type(TypeError::invalid(
            "peer kernel requires a checked manual axis `device` with 2 participants",
        ));
        assert_eq!(TestContext::new().stage_peer_kernel(&kernel, "device", &[]).unwrap_err(), error);
        for axis in [NamedAxis::Batched { size: Some(2) }, axis(3, true), axis(2, false)] {
            let result = TestContext::trace_with_context_and_named_axes(
                |context, inputs: Vec<TestTracer>| context.stage_peer_kernel(&kernel, "device", &inputs),
                kernel.definition().operation().input_types(),
                vec![("device".to_owned(), axis)],
            );
            assert_eq!(result.unwrap_err(), error);
        }

        TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| {
                assert_eq!(
                    context.stage_peer_kernel(&kernel, "device", &[]).unwrap_err(),
                    ProgramError::InvalidInputCount { expected: 1, actual: 0 },
                );
                let other = TestContext::new().input(inputs[0].r#type().into_owned());
                assert_eq!(
                    context.stage_peer_kernel(&kernel, "device", &[other]).unwrap_err(),
                    ProgramError::MismatchedProgramBuilders,
                );
                Ok(inputs)
            },
            kernel.definition().operation().input_types(),
            vec![("device".to_owned(), axis(2, true))],
        )
        .unwrap();
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_protocol() -> Result<(), Error> {
        let (session, options) = peer_copy_session(3)?;
        let mesh = options.mesh();
        let logical = mesh.logical_mesh();
        let sharded = Sharding::new(logical.clone(), vec![ShardingDimension::sharded(["device"])]).unwrap();
        let global = ArrayType::new_static(DataType::F32, [6]);
        let local = ArrayType::new_static(DataType::F32, [2]);
        let parameters = vec![
            KernelParameter::whole_array(global.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(local.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(local, KernelParameterAccess::WriteOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[2].write(&references[1].read()?)).unwrap();
        let gather = PeerBinding::GatheredInput { parameter: 0, source: 1, chunk_elements: None };
        let kernel = PeerKernel::new_with_ranks(definition, vec![gather], 3).unwrap();
        let global = global.with_sharding(sharded.clone()).unwrap();

        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 3 };
        let others = [PeerStep::Run, publish, ready];
        let reduce = PeerStep::LoadReduce {
            source: PeerWindow::new(2, 0),
            destination: PeerWindow::new(2, 1),
            elements: 1,
            reduction: PeerReduction::Sum,
        };
        let first = [PeerStep::Run, publish, ready, reduce];

        // The last rank replaces its second element by the first one of the input of rank one. An input needs no
        // synchronization. Its index among the local inputs differs from its parameter index.
        let source = PeerWindow::new(1, 0);
        let load = PeerStep::Load { rank: 1, source, destination: PeerWindow::new(2, 1), elements: 1 };
        let last = [PeerStep::Run, publish, ready, load];
        let protocol = kernel.verify_protocol(mesh, [&first, &others, &last])?;
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                let output = shard_map(
                    |local: ArrayTracer| {
                        let inputs = std::slice::from_ref(local.value());
                        let outputs = local.value().context().stage_peer_protocol(&protocol, inputs)?;
                        ValueProjection::<ArrayType>::into_projected(outputs[1].clone()).map_err(ProgramError::from)
                    },
                    input,
                    logical.clone(),
                    sharded.clone(),
                    sharded.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok(vec![output.into_value()])
            },
            vec![Type::Array(global.clone())],
        )?;

        // Adding one to 2²⁴ rounds away the unit before cancellation. Summing the two large values first would write
        // one instead. The gathered input in output slot zero is never a transfer destination.
        let lowered = session.lower_program(&program, 0, &options)?;
        let compiled = session.compile_program(&lowered)?;
        let values = CoreArray::vector(vec![16_777_216f32, 3.0, 1.0, 4.0, -16_777_216.0, 5.0])?;
        let input = Array::from_host_buffer(&session, global, mesh.clone(), None, values.logical_bytes())?;
        let execution = session.execute_async_using_arrays(&compiled, vec![input])?;
        execution.fence().block_until_ready()?;
        let output = execution.into_output();
        assert_eq!(output[0].copy_to_host()?.elements::<f32>()?, [16_777_216.0, 0.0, 1.0, 4.0, -16_777_216.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_protocol_store() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels")]
        fn send(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(peer, data_type = I32, shape = [2])] received: &mut Array,
        ) {
            received.store(local.load());
        }

        // Rank zero runs on the second device. Rank one waits for rank zero's output before running its own body.
        let (session, options) = peer_copy_session(2)?;
        let logical = options.mesh().logical_mesh().clone();
        let devices = options.mesh().devices().iter().rev().cloned().collect();
        let mesh = DeviceMesh::new(logical, devices)?;
        let options = CompilationOptions::new(mesh.clone())
            .with_kernel_compiler_binding(options.kernel_compiler_binding().unwrap().clone());
        let kernel = send::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let [low, high] = [0, 1].map(|offset| PeerWindow::new(1, offset));
        let signal_first = PeerStep::Signal(&[PeerSignal::Single { rank: 0, semaphore: 0, count: 1 }]);
        let signal_second = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 0, count: 1 }]);
        let wait = PeerStep::Wait { semaphore: 0, count: 1 };

        // Rank one then copies the stored element within its own output.
        let first = [
            PeerStep::Run,
            signal_second,
            wait,
            PeerStep::Store { rank: 1, source: low, destination: high, elements: 1 },
            signal_second,
        ];
        let second = [
            wait,
            PeerStep::Run,
            signal_first,
            wait,
            PeerStep::Load { rank: 1, source: high, destination: low, elements: 1 },
        ];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second])?;
        let inputs = [[1i32, 2], [3, 4]].map(|values| [CoreArray::vector(values.to_vec()).unwrap()]);
        let expected = [[3i32, 4], [3, 3]].map(|values| vec![CoreArray::vector(values.to_vec()).unwrap()]);
        assert_eq!(protocol.interpret([&inputs[0], &inputs[1]], 1)?, expected);

        let program = trace_peer_call(&kernel, |context, inputs| context.stage_peer_protocol(&protocol, inputs))?;
        let lowered = session.lower_program(&program, 0, &options)?;
        let compiled = session.compile_program(&lowered)?;
        let input_type = <&ArrayType>::try_from(&program.input_types()[0])?.clone();
        let bytes = CoreArray::vector(vec![1i32, 2, 3, 4])?.logical_bytes();
        let input = Array::from_host_buffer(&session, input_type, mesh, None, bytes)?;
        let execution = session.execute_async_using_arrays(&compiled, vec![input])?;
        execution.fence().block_until_ready()?;
        let outputs = execution.into_output();
        assert_eq!(outputs[0].copy_to_host()?.elements::<i32>()?, [3, 4, 3, 3]);
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_protocol_multicast() -> Result<(), Error> {
        #[kernel(crate = "ryft_kernels")]
        fn publish(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(multicast, data_type = I32, shape = [2])] combined: &mut Array,
            #[output(data_type = I32, shape = [2])] copy: &mut Array,
        ) {
            combined.store(local.load());
            copy.store(local.load());
        }

        let logical = test_manual_mesh("device", 2);
        let mesh = DeviceMesh::new(logical.clone(), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap();
        let replicated = Sharding::replicated(logical.clone(), 1);
        let varying = replicated.clone().with_varying_manual_axes(["device"]).unwrap();
        let local = ArrayType::new_static(DataType::I32, [2]);
        let kernel = publish::definition(&local).unwrap();

        // Only rank zero sends its varying local copy. Both ranks receive those same two elements across the boundary
        // between the two shards of the combined output.
        let ready = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let wait = PeerStep::Wait { semaphore: 0, count: 2 };
        let store =
            PeerStep::MulticastStore { source: PeerWindow::new(2, 0), destination: PeerWindow::new(1, 1), elements: 2 };
        let done = PeerStep::Signal(&[PeerSignal::Single { rank: 1, semaphore: 1, count: 1 }]);
        let first = [PeerStep::Run, ready, wait, store, done];
        let second = [PeerStep::Run, ready, wait, PeerStep::Wait { semaphore: 1, count: 1 }];
        let protocol = kernel.verify_protocol(&mesh, [&first, &second])?;
        let axis = NamedAxis::Mesh { mesh: logical, axis: 0, size: 2, checks_manual_variation: true };
        let input = Type::Array(local.with_sharding(varying)?);
        let (types, program) = TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| context.stage_peer_protocol(&protocol, &inputs),
            vec![input.clone()],
            vec![("device".to_owned(), axis)],
        )?;
        let combined = Type::Array(ArrayType::new_static(DataType::I32, [4]).with_sharding(replicated)?);
        assert_eq!(types, vec![combined, input]);
        let varying = "[sharding={mesh<['device'=2:manual]>, [{}], varying_manual={'device'}}]";
        let replicated = "[sharding={mesh<['device'=2:manual]>, [{}]}]";
        let rows = "[sharding={mesh<['device'=2:manual]>, [{}, {}]}]";
        assert_eq!(
            program.to_string(),
            formatdoc! {r#"
                lambda %0:i32[2]{varying} .
                let %1:i32[2]{varying}, %2:i32[2]{varying} = kernel_call [
                    grid=[],
                    parameter_0=read-only i32[2] [2] InBounds,
                    mapping_0={{
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    }},
                    parameter_1=write-only i32[2] [2] InBounds,
                    mapping_1={{
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    }},
                    parameter_2=write-only i32[2] [2] InBounds,
                    mapping_2={{
                        lambda  .
                        let %0:dimension<0> = const 0
                        in (%0)
                    }},
                ] %0 [
                    body={{
                        lambda %0:ref<i32[2]>, %1:ref<i32[2]>, %2:ref<i32[2]> .
                        let %3:i32[2] = reference_read %0
                            () = reference_write %1 %3
                            %4:i32[2] = reference_read %0
                            () = reference_write %2 %4
                        in ()
                    }},
                ]
                    %3:dimension<2> = constant [value=2]
                    %4:dimension<2> = constant [value=2]
                    %5:dimension<4> = dimension_mul %3 %4
                    %6:i32[4]{replicated} = parallel_all_gather [
                        axes="device",
                        axis_size=2,
                        concatenation_axis=0,
                        options=Tiled,
                        output_variance=Invariant,
                        mesh=['device'=2:manual],
                    ] %1 %5
                    %7:dimension<2> = constant [value=2]
                    %8:dimension<2> = constant [value=2]
                    %9:i32[2, 2]{rows} = parallel_all_gather [
                        axes="device",
                        axis_size=2,
                        concatenation_axis=0,
                        options=Untiled,
                        output_variance=Invariant,
                        mesh=['device'=2:manual],
                    ] %2 %8 %7
                    %10:i32[1, 2]{rows} = slice [start_indices=[0, 0], limits=[1, 2]] %9
                    %11:i32[2]{replicated} = reshape [shape=[2]] %10
                    %12:u64[] = constant [value=1]
                    %13:i32[4]{replicated} = dynamic_update_slice %6 %11 %12
                in (%13, %2)
            "#}
            .trim_end(),
        );
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_peer_protocol_invalid() {
        let kernel = PeerKernel::new(add_one_definition(), vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let mesh = DeviceMesh::new(test_manual_mesh("device", 2), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap();
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let ready = PeerStep::Wait { semaphore: 0, count: 2 };
        let steps = [PeerStep::Run, publish, ready];
        let context = TestContext::new();

        // SAFETY: The same steps pass verification below and are never submitted for execution.
        let unchecked = unsafe { kernel.unverified_protocol(&mesh, [&steps, &steps]) }.unwrap();
        assert_eq!(
            context.stage_peer_protocol(&unchecked, &[]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("XLA requires a verified peer protocol")),
        );

        let checked = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
        assert_eq!(
            context.stage_peer_protocol(&checked, &[]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("XLA peer protocol requires mesh `['device'=2:manual]`")),
        );

        // A second axis leaves the rank order ambiguous, even when it has only one device.
        let axes = [("device", 2), ("host", 1)];
        let axes = axes.map(|(name, size)| MeshAxis::new(name, size, MeshAxisType::Manual).unwrap());
        let mesh = DeviceMesh::new(LogicalMesh::new(axes.to_vec()).unwrap(), mesh.devices().to_vec()).unwrap();
        let checked = kernel.verify_protocol(&mesh, [&steps, &steps]).unwrap();
        assert_eq!(
            context.stage_peer_protocol(&checked, &[]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("XLA peer protocols require one manual mesh axis")),
        );
    }

    /// Pairs a kernel that reads the other device's input and writes it back with the CPU handler of
    /// [`peer_copy_session`]. Every device receives its own input again.
    fn native_round_trip(
        options: &CompilationOptions,
        collective_outputs: &[usize],
    ) -> Result<(PeerKernel, PeerKernelBinding<NoKernelExtension>), Error> {
        #[kernel(crate = "ryft_kernels")]
        fn round_trip(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[input(peer = local)] remote: &Array,
            #[output(peer, data_type = I32, shape = [2])] out: &mut Array,
        ) {
            out.store(remote.load());
        }

        // Each rank returns the output that its peer writes, so both must observe the other's publication first.
        let kernel = round_trip::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let steps = [PeerStep::Run, publish, PeerStep::Wait { semaphore: 0, count: 2 }];
        let protocol = kernel.verify_protocol(options.mesh(), [&steps, &steps])?;
        let compiler = options.kernel_compiler_binding().unwrap().clone();

        // SAFETY: This CPU handler implements the round trip with one local copy and three private counters.
        let native = unsafe { PeerKernelBinding::new(&protocol, compiler, 3, collective_outputs) }.unwrap();
        Ok((kernel, native))
    }

    #[test]
    fn test_peer_kernel_binding_new_invalid() -> Result<(), Error> {
        let (_, options) = peer_copy_session(2)?;
        let compiler = options.kernel_compiler_binding().unwrap();
        let publish = PeerStep::Signal(&[PeerSignal::Multicast { semaphore: 0, count: 1 }]);
        let steps = [PeerStep::Run, publish, PeerStep::Wait { semaphore: 0, count: 2 }];
        let check = |protocol: &PeerProtocol<'_, 2>, compiler: &KernelCompilerBinding, counters, expected: &str| {
            // SAFETY: Construction must fail, so no compiler or handler can receive this protocol.
            let result = unsafe { PeerKernelBinding::new(protocol, compiler.clone(), counters, &[]) };
            let Err(KernelCallError::Invalid { message }) = result else {
                panic!("expected an invalid native peer binding");
            };
            assert_eq!(message, expected);
        };

        let kernel = PeerKernel::new(add_one_definition(), vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let protocol = kernel.verify_protocol(options.mesh(), [&steps, &steps])?;
        let message = "native peer binding requires a verified protocol, one compiler and private counters";
        check(&protocol, compiler, 0, message);

        // A binding that already belongs to one protocol cannot serve another.
        let (_, native) = native_round_trip(&options, &[])?;
        check(&protocol, native.binding(), 3, message);

        // SAFETY: The same steps pass verification above and are never submitted for execution.
        let unverified = unsafe { kernel.unverified_protocol(options.mesh(), [&steps, &steps]) }?;
        check(&unverified, compiler, 3, message);

        // The devices can belong to several processes, but the handler requires consecutive identifiers.
        let devices = vec![Device::new(0, 0), Device::new(1, 1)];
        let shared = DeviceMesh::new(options.mesh().logical_mesh().clone(), devices)?;
        let protocol = kernel.verify_protocol(&shared, [&steps, &steps])?;
        // SAFETY: Nothing submits this protocol for execution.
        assert!(unsafe { PeerKernelBinding::new(&protocol, compiler.clone(), 3, &[0, 1]) }.is_ok());
        let devices = options.mesh().devices().iter().rev().cloned().collect();
        let reversed = DeviceMesh::new(options.mesh().logical_mesh().clone(), devices)?;
        let protocol = kernel.verify_protocol(&reversed, [&steps, &steps])?;
        let message = "native peers require one manual axis in contiguous device order";
        check(&protocol, compiler, 3, message);

        #[kernel(crate = "ryft_kernels")]
        fn publish_shard(
            #[input(data_type = I32, rank = 1)] local: &Array,
            #[output(multicast, data_type = I32, shape = [2])] combined: &mut Array,
        ) {
            combined.store(local.load());
        }

        let kernel = publish_shard::definition(&ArrayType::new_static(DataType::I32, [2])).unwrap();
        let protocol = kernel.verify_protocol(options.mesh(), [&steps, &steps])?;
        check(&protocol, compiler, 3, "native peer calls support only direct input and output bindings");

        // The kernel has one output followed by the counters, so index 2 is out of range.
        let kernel = PeerKernel::new(add_one_definition(), vec![PeerBinding::Output { parameter: 1 }]).unwrap();
        let protocol = kernel.verify_protocol(options.mesh(), [&steps, &steps])?;
        for outputs in [&[2][..], &[0, 0]] {
            // SAFETY: Construction must fail, so no compiler or handler can receive this protocol.
            let result = unsafe { PeerKernelBinding::new(&protocol, compiler.clone(), 3, outputs) };
            assert!(matches!(
                result.map(|_| ()),
                Err(KernelCallError::Invalid { message })
                    if message == "native peer calls require increasing indices of collective outputs within range",
            ));
        }
        Ok(())
    }

    #[test]
    fn test_peer_kernel_binding_stage() -> Result<(), Error> {
        let (session, options) = peer_copy_session(2)?;
        let (kernel, native) = native_round_trip(&options, &[])?;
        let program = trace_peer_call(&kernel, |context, inputs| native.stage(context, inputs))?;
        assert!(program.to_string().contains("= peer[mesh=['device'=2:manual], counters=3] kernel_call ["));
        let mesh = options.mesh().clone();
        let options = options.with_kernel_compiler_binding(native.binding().clone());
        let lowered = session.lower_program(&program, 0, &options)?;
        let compiled = session.compile_program(&lowered)?;
        assert!(compiled.invocation().has_native_peer_call());
        let input_type = <&ArrayType>::try_from(&program.input_types()[0])?.clone();
        for values in [[1i32, 2, 3, 4], [5, -6, 7, -8]] {
            let bytes = CoreArray::vector(values.to_vec())?.logical_bytes();
            let input = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, bytes)?;
            let execution = session.execute_async_using_arrays(&compiled, vec![input])?;
            execution.fence().block_until_ready()?;
            let outputs = execution.into_output();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].copy_to_host()?.elements::<i32>()?, values.as_slice());
        }
        Ok(())
    }

    #[test]
    fn test_peer_kernel_binding_stage_collective_outputs() -> Result<(), Error> {
        let (session, options) = peer_copy_session(2)?;
        for outputs in [&[][..], &[0], &[0, 1]] {
            let (kernel, native) = native_round_trip(&options, outputs)?;
            let program = trace_peer_call(&kernel, |context, inputs| native.stage(context, inputs))?;
            let options = options.clone().with_kernel_compiler_binding(native.binding().clone());
            let lowered = session.lower_program(&program, 0, &options)?;
            let module = lowered.stable_hlo();
            assert_eq!(module.contains("results_memory_spaces"), !outputs.is_empty());
            assert_eq!(module.contains("operands_memory_spaces"), outputs.contains(&1));
            assert!(!lowered.stable_hlo().contains("ryft.kernel.peer"));
        }
        Ok(())
    }

    #[test]
    fn test_peer_kernel_binding_stage_invalid_mesh() -> Result<(), Error> {
        let (_, options) = peer_copy_session(2)?;
        let (_, native) = native_round_trip(&options, &[])?;
        let message = "native peer call requires checked manual mesh `['device'=2:manual]`";
        let expected = ProgramError::Type(TypeError::invalid(message));
        assert_eq!(native.stage(&TestContext::new(), &[]).unwrap_err(), expected);

        // Without variation checks, an output that differs between the ranks could be declared invariant.
        let mesh = options.mesh().logical_mesh().clone();
        let result = TestContext::trace_with_context_and_named_axes(
            |context, inputs: Vec<TestTracer>| native.stage(context, &inputs),
            vec![Type::Array(ArrayType::new_static(DataType::I32, [2]))],
            vec![("device".to_owned(), NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: false })],
        );
        assert_eq!(result.unwrap_err(), expected);
        Ok(())
    }

    #[test]
    fn test_peer_kernel_binding_stage_invalid_calls() -> Result<(), Error> {
        let (session, options) = peer_copy_session(2)?;
        let (kernel, native) = native_round_trip(&options, &[])?;
        let program = trace_peer_call(&kernel, |context, inputs| native.stage(context, inputs))?;
        let paired = options.clone().with_kernel_compiler_binding(native.binding().clone());
        let check = |program: &FlatProgram<Session>, options: &CompilationOptions, expected: &str| {
            let Err(Error::KernelCall(KernelCallError::Invalid { message })) =
                session.lower_program(program, 0, options)
            else {
                panic!("expected an invalid native peer call");
            };
            assert_eq!(message, expected);
        };

        // An ordinary compiler has no peer addresses. An ordinary call has no remote inputs for the peer compiler.
        check(&program, &options, "native peer call requires its original compiler binding");
        check(&trace_peer_kernel(&kernel)?, &paired, "native peer compiler accepts only its own staged call");

        // Reversing the devices would exchange the ranks after the protocol was verified.
        let devices = options.mesh().devices().iter().rev().cloned().collect();
        let reversed = DeviceMesh::new(options.mesh().logical_mesh().clone(), devices)?;
        let reversed = CompilationOptions::new(reversed).with_kernel_compiler_binding(native.binding().clone());
        check(&program, &reversed, "native peer call requires its original kernel and participating device mesh");

        // Two calls in one executable could rendezvous in different orders.
        let twice = trace_peer_call(&kernel, |context, inputs| {
            let first = native.stage(context, inputs)?;
            native.stage(context, &first)
        })?;
        check(&twice, &paired, "only one native peer call per executable is supported");

        // A condition could make one device skip the call that the other one is waiting for.
        let conditional = trace_peer_call(&kernel, |context, inputs| {
            let predicate = context.lift(Constant::Boolean(true))?;
            let output = predicate.condition(
                |input| Ok(native.stage(input.context(), std::slice::from_ref(&input))?.remove(0)),
                Ok,
                inputs[0].clone(),
            )?;
            Ok(vec![output])
        })?;
        check(&conditional, &paired, "native peer call must be directly inside a shard map");

        // Control flow around the whole shard map could also make the devices disagree on the number of calls.
        let nested = scan_program(&program, 1);
        check(&nested, &paired, "native peer call requires one top-level checked manual shard map");

        // The outputs take their variation from the inputs, so an invariant input would hide rank-specific writes.
        let invariant = trace_peer_call(&kernel, |context, inputs| {
            let input = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
            let input = input.domain().fill(&ArrayType::new_static(DataType::I32, [2]), 1i32)?;
            native.stage(context, &[input.into_value()])
        })?;
        check(&invariant, &paired, "native peer call requires an input varying over its manual axis");

        // Batching would replace the kernel that the protocol was verified for.
        assert_eq!(
            batch(&program, &[BatchAxis::new(0)]).unwrap_err(),
            BatchingError::UnsupportedOperation {
                message: "batching would change the kernel verified by the native peer protocol".to_owned(),
            },
        );

        // Differentiating the call would drop its protocol.
        let map = &program.instructions()[0];
        let body = program.region_ref(map.regions()[0]).unwrap();
        let [call] = body.instructions() else { panic!("expected one native peer call") };
        let Operation::Kernel(operation) = call.operation() else { panic!("expected a kernel") };
        let context = DifferentiationContext::fused(TestContext::new());
        assert_eq!(
            operation.jvp(&context, &EmptyRegionDriver, &[]).map(|_| ()),
            Err(DifferentiationError::from(ProgramError::UnsupportedOperation {
                message: "native peer calls require an explicit kernel derivative".to_owned(),
            })),
        );

        // Only selection can request private counters or collective memory, after checking the regions around the call.
        let output = ArrayType::new_static(DataType::I32, [2]);
        let operation = CustomCallOperation::new("ryft.test.forged", vec![output.clone()]);
        for forged in [
            operation.clone().with_attribute(PEER_COUNTERS_ATTRIBUTE, 3u32),
            operation.with_attribute(PEER_COLLECTIVE_OUTPUTS_ATTRIBUTE, vec![0u64]),
        ] {
            let (_, forged) = TestContext::trace(
                |inputs: Vec<TestTracer>| inputs[0].context().bind(Operation::CustomCall(forged), vec![], &inputs),
                vec![Type::Array(output.clone())],
            )?;
            check(&forged, &paired, "native peer allocations require a checked kernel binding");
        }
        Ok(())
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_jvp() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut builder = TestBuilder::new();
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
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().stage_kernel_with_jvp(&definition, &rule, &inputs),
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
        let typed = trace_with_context(
            |context, x: ArrayTracer| {
                let jvp = context.trace_projected_jvp(&x, |x, dx| Ok((x, dx.clone() + dx)))?;
                context
                    .stage_kernel_with_jvp(&definition, &jvp, &[x.into_value()])?
                    .project_parameters::<ArrayType>()
            },
            ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(typed.to_string(), program.to_string());
        for program in [program, typed.into_flat_program()] {
            assert_eq!(execute_derivative(&program.jvp().unwrap(), &[3.0, 4.0]), vec![3.0, 8.0]);
        }
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_jvp_sharded_prefetch() {
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let index = ArrayType::scalar(DataType::I32);
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::Prefetch(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(vector.clone(), KernelParameterAccess::ReadWrite, window)],
            vec![index.clone()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            references[0].write(&references[0].read()?)
        })
        .unwrap();

        // The rule replaces the unspecialized call, but batching the composite over devices still batches its primal.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let place = |r#type: ArrayType| {
            let sharding = Sharding::replicated(mesh.clone(), r#type.rank());
            Type::Array(r#type.with_sharding(sharding).unwrap())
        };
        let types = vec![place(vector), place(index)];
        let mut builder = TestBuilder::new();
        let inputs = types
            .iter()
            .cloned()
            .chain(types.iter().map(|r#type| r#type.tangent().unwrap()))
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let rule = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![inputs[0], inputs[2]],
                vec![Placeholder; 4],
                vec![Placeholder; 2],
            )
            .unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().stage_kernel_with_jvp(&definition, &rule, &inputs),
            types,
        )
        .unwrap();
        let (batched, _) = program
            .batched_with_threaded_extent(
                DimensionValue::constant(4).unwrap().r#type().into_owned(),
                ShardingDimension::sharded(["x"]),
                &[BatchAxis::new(0); 2],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert!(batched.to_string().contains(KERNEL_CALL_OPERATION_NAME));
        assert!(!batched.jvp().unwrap().to_string().contains(KERNEL_CALL_OPERATION_NAME));
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_vjp() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let forward = identity_program(vec![scalar.clone()]);
        let mut backward = TestBuilder::new();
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
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_vjp(&definition, &forward, &backward, &inputs)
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
        let typed = trace_with_context(
            |context, x: ArrayTracer| {
                let (forward, backward) = context.trace_projected_vjp(
                    &x,
                    definition.operation().parameter_output_types().count(),
                    |x| Ok((x, ())),
                    |(), dy| Ok(dy.clone() + dy.clone() + dy),
                )?;
                context
                    .stage_kernel_with_vjp(&definition, &forward, &backward, &[x.into_value()])?
                    .project_parameters::<ArrayType>()
            },
            ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(typed.to_string(), program.to_string());
        for program in [program, typed.into_flat_program()] {
            let context = TestContext::new();
            let input = context.input(program.input_types()[0].clone());
            let (_, pullback) = context
                .vjp(|input, ()| program.interpret_in_context(input.context(), vec![input.clone()]), input, ())
                .unwrap();
            let backward = pullback.transposed_program(&[CotangentDestinationKind::Return]).unwrap().into_program();
            assert_eq!(execute_derivative(&backward, &[2.0]), vec![6.0]);
        }
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_vjp_verification_limit() {
        // Only an enumeration of the grid can prove that no two grid points load the same tile.
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0]))]
        fn reversed(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [1], index = [i])] y: &mut Array,
        ) {
            let tiles = x.tiles([1]);
            y.store(tiles.load([x.shape()[0] - 1 - i]));
        }

        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        let count = maximum + 1;
        let vector = ArrayType::new_static(DataType::F32, [count]);
        let definition = reversed::definition(&vector).unwrap();
        let primal = kernel_primal(&definition).unwrap();
        assert_eq!(
            primal.transpose().unwrap_err(),
            DifferentiationError::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "a kernel cannot be transposed with respect to input 0 of type `f32[{count}]` because verification \
                     must compare the windows of its cotangent at all {count} grid points, which exceeds the limit of \
                     {maximum} that `KernelDefinition::verify_with_limit` can raise (use an explicit kernel derivative \
                     or a pure fallback instead)",
                ),
            }),
        );

        // The kernel is linear, so its backward program needs only the cotangent.
        let transpose = definition.verify_with_limit(count).unwrap().transpose(&[0], &[0]).unwrap();
        let types = vec![Type::Array(vector)];
        let (_, backward) = TestContext::trace(
            |cotangents: Vec<TestTracer>| {
                let context = cotangents[0].context();
                transpose.apply(context, &cotangents, |definition, inputs| context.call_kernel(definition, inputs))
            },
            types.clone(),
        )
        .unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_vjp(&definition, &primal, &backward, &inputs)
            },
            types.clone(),
        )
        .unwrap();
        let context = TestContext::new();
        let input = context.input(types[0].clone());
        let (_, pullback) = context
            .vjp(|input, ()| program.interpret_in_context(input.context(), vec![input.clone()]), input, ())
            .unwrap();
        let pullback = pullback.transposed_program(&[CotangentDestinationKind::Return]).unwrap().into_program();
        assert_eq!(kernel_keys(&pullback), vec![transpose.definitions()[0].semantic_key().unwrap()]);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_rules() {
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
        let (_, native_program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_rules(&definition, native.reference(), &inputs)
            },
            vec![scalar.clone()],
        )
        .unwrap();
        let (_, member_program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_rules(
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
        let typed = trace_with_context(
            |context, x: ArrayTracer| {
                context
                    .stage_kernel_with_rules(&definition, native.reference(), &[x.into_value()])?
                    .project_parameters::<ArrayType>()
            },
            ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(typed.to_string(), native_program.to_string());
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
    fn test_kernel_staging_context_stage_kernel_with_rules_no_inputs() {
        // An explicit context stages the primal. The threaded batch extent supplies the fresh rule context.
        let calls = Arc::new(AtomicUsize::new(0));
        let definition = one::definition().unwrap();
        let rules =
            CustomRuleDefinition::<Constant, Operation>::new("one").with_batching_support().with_batching_rule({
                let calls = calls.clone();
                let definition = definition.clone();
                move |inputs, axes, _, boundary| {
                    assert!(inputs.is_empty());
                    assert!(axes.is_empty());
                    calls.fetch_add(1, Ordering::SeqCst);
                    let outputs = boundary[0].context().call_kernel(&definition, &[])?;
                    Ok((outputs, vec![BatchAxis::replicated()]))
                }
            });
        let registration = CustomRuleRegistration::new(rules);
        let program = trace_with_context(
            |context, ()| {
                context
                    .stage_kernel_with_rules(&definition, registration.reference(), &[])?
                    .project_parameters::<ArrayType>()
            },
            (),
        )
        .unwrap()
        .into_flat_program();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let (_, axes) = batch(&program, &[]).unwrap();
        assert_eq!(axes, vec![BatchAxis::replicated()]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_rules_projected_jvp() {
        let source = CustomRuleDefinition::<Constant, Operation>::new("identity")
            .with_jvp(|x, dx| Ok((x.to_vec(), dx.to_vec())));
        let registration = CustomRuleRegistration::new(source);
        let program = trace_identity(|context, definition, x| {
            context.stage_kernel_with_rules(definition, registration.reference(), &[x.into_value()])
        })
        .unwrap();
        let direct = trace_identity(|context, definition, x| {
            let jvp = context.trace_projected_jvp(&x, |x, dx| Ok((x, dx)))?;
            context.stage_kernel_with_jvp(definition, &jvp, &[x.into_value()])
        })
        .unwrap();
        assert_eq!(program.jvp().unwrap().to_string(), direct.jvp().unwrap().to_string());
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let fallback = identity_program(vec![scalar.clone()]);
        let program = trace_fallback(&definition, &fallback, vec![scalar]).unwrap();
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
        let typed = trace_with_context(
            |context, x: ArrayTracer| {
                let fallback = context.trace_projected(&x, |_, x| Ok(x))?;
                context
                    .stage_kernel_with_fallback(&definition, &fallback, &[x.into_value()])?
                    .project_parameters::<ArrayType>()
            },
            ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(typed.to_string(), program.to_string());
        for program in [program, typed.into_flat_program()] {
            assert_eq!(execute_derivative(&program.jvp().unwrap(), &[3.0, 4.0]), vec![3.0, 4.0]);
        }
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_projected_jvp() {
        let scalar = ArrayType::scalar(DataType::F32);
        let inputs = (ArrayType::scalar(DataType::I32), scalar.clone());
        let function = composite(|(i, x): (ArrayTracer, ArrayTracer)| pair(&i, &x)).with_jvp(|inputs, tangents| {
            assert_eq!(tangents.0.r#type().as_ref(), &ArrayType::scalar(DataType::Zero));
            Ok((inputs, tangents))
        });
        let staged = trace_with_context(|_, inputs| function.call(inputs), inputs.clone()).unwrap();
        let other = trace_with_context(
            |context, (i, x)| {
                let (definition, inputs, finish) = pair::prepare(&i, &x)?;
                let fallback = context.trace_projected(&inputs, |_, inputs| Ok(inputs))?;
                let (i, x) = inputs;
                let values =
                    context.stage_kernel_with_fallback(&definition, &fallback, &[i.into_value(), x.into_value()])?;
                finish(values.project_parameters::<ArrayType>()?)
            },
            inputs.clone(),
        )
        .unwrap();
        let derivative = staged.into_flat_program().jvp().unwrap().into_simplified().unwrap();
        let derived = other.into_flat_program().jvp().unwrap().into_simplified().unwrap();
        assert_eq!(derivative.to_string(), derived.to_string());
        let expected = [Type::Array(inputs.0), Type::Array(inputs.1), Type::Array(scalar)];
        assert_eq!(derivative.input_types().as_ref(), &expected);
        assert_eq!(derivative.output_types().as_ref(), &expected);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_projected_jvp_inactive_input() {
        let scalar = ArrayType::scalar(DataType::F32);
        let inputs = (scalar.clone(), scalar.clone());
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| add(&x, &y))
            .with_jvp(|(x, y), (dx, dy)| Ok((x + y, dx + dy)));
        let program = trace_with_context(|_, inputs| function.call(inputs), inputs.clone()).unwrap();
        let other = trace_with_context(
            |context, (x, y)| {
                let (definition, inputs, finish) = add::prepare(&x, &y)?;
                let fallback = context.trace_projected(&inputs, |_, (x, y)| Ok(x + y))?;
                let (x, y) = inputs;
                let values =
                    context.stage_kernel_with_fallback(&definition, &fallback, &[x.into_value(), y.into_value()])?;
                finish(values.project_parameters::<ArrayType>()?)
            },
            inputs,
        )
        .unwrap();
        let (program, other) = (program.into_flat_program(), other.into_flat_program());
        for index in [0, 1] {
            let derivative = program.jvp_with_respect_to(&[index]).unwrap();
            let derived = other.jvp_with_respect_to(&[index]).unwrap();
            assert_eq!(derivative.to_string(), derived.to_string());
            assert_eq!(derivative.input_types().as_ref(), vec![Type::Array(scalar.clone()); 3]);
        }
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_projected_inputs() {
        let program = trace_identity(|context, definition, x| {
            let fallback = context.trace_projected(&x, |_, x| Ok(x))?;
            context.stage_kernel_with_fallback(definition, &fallback, &[x.into_value()])
        })
        .unwrap();
        let context = TestContext::new();
        let unknown = PartialValue::Unknown(program.input_types()[0].clone());
        let residual = program.partially_evaluate_in_context(&context, &[unknown]).unwrap();
        assert_eq!(residual.program().to_string(), program.to_string());

        let axis = BatchAxis::new(0);
        let (batched, axes) = batch(&program, &[axis]).unwrap();
        assert_eq!(axes, vec![axis]);
        let (derivative, axes) = batch(&program.jvp().unwrap(), &[axis, axis]).unwrap();
        assert_eq!(axes, vec![axis, axis]);
        assert_eq!(batched.jvp().unwrap().to_string(), derivative.to_string());
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_projected_inputs_invalid_signature() {
        let program = trace_identity(|context, definition, x| {
            let fallback = context.trace_projected(&x, |_, x| Ok((x.clone(), x)))?;
            context.stage_kernel_with_fallback(definition, &fallback, &[x.into_value()])
        });
        assert_eq!(
            program.unwrap_err(),
            ProgramError::Type(TypeError::invalid("pure kernel fallback must preserve the complete signature")),
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_placed_inputs() {
        // The input is replicated on a mesh. Ordinary staging accepts it, and so does the fallback staging, which
        // stages the fallback and its derivative rule for the placed type. The output has the type of the input.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let fallback = identity_program(vec![scalar]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed = ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh, 0)).unwrap();
        let placed = Type::Array(placed);
        let (staged_outputs, staged_program) = TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().call_kernel(&definition, &inputs),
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
        let fallback_program = trace_fallback(&definition, &fallback, vec![placed.clone()]).unwrap();
        let Type::Array(array) = placed.clone() else { unreachable!() };
        let typed = trace_with_context(
            |context, x: ArrayTracer| {
                let fallback = context.trace_projected(&x, |_, x| Ok(x))?;
                context
                    .stage_kernel_with_fallback(&definition, &fallback, &[x.into_value()])?
                    .project_parameters::<ArrayType>()
            },
            array,
        )
        .unwrap();
        assert_eq!(typed.to_string(), fallback_program.to_string());
        assert_eq!(fallback_program.output_types().as_ref(), &[placed]);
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
    fn test_kernel_staging_context_stage_kernel_with_fallback_zero_differential_space() {
        // The compact derivative omits integer tangents. The explicit composite rule needs their zero slots.
        let float = ArrayType::scalar(DataType::F32);
        let integer = ArrayType::scalar(DataType::I32);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(integer.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(float.clone(), KernelParameterAccess::ReadWrite).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            references[1].write(&references[1].read()?)
        })
        .unwrap();
        let inputs = vec![Type::Array(integer), Type::Array(float.clone())];
        let fallback = identity_program(inputs.clone());
        let program = trace_fallback(&definition, &fallback, inputs.clone()).unwrap();
        assert_eq!(program.input_types().as_ref(), inputs.as_slice());
        assert_eq!(program.output_types().as_ref(), inputs.as_slice());
        let [instruction] = program.instructions() else { panic!("expected one composite") };
        assert!(matches!(instruction.operation(), Operation::Composite(_)));
        let [_, jvp] = instruction.regions() else { panic!("expected a primal and a JVP rule") };
        let rule = program.region(*jvp).unwrap();
        let mut rule_types = inputs.clone();
        rule_types.extend([Type::Array(ArrayType::scalar(DataType::Zero)), Type::Array(float.clone())]);
        assert_eq!(rule.input_types(), rule_types);
        assert_eq!(rule.output_types(), rule_types);

        let derivative = program.jvp().unwrap();
        let mut compact = inputs;
        compact.push(Type::Array(float));
        assert_eq!(derivative.input_types().as_ref(), compact.as_slice());
        assert_eq!(derivative.output_types().as_ref(), compact.as_slice());
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_zero_inputs() {
        let scalar = ArrayType::scalar(DataType::F32);
        let zero_call = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(scalar.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_definition: KernelDefinition = KernelDefinition::trace(zero_call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(CoreArray::scalar(1.0f32)?))?;
            references[0].write(&value)
        })
        .unwrap();
        let mut zero_fallback = TestBuilder::new();
        let constant = zero_fallback
            .add_instruction(ConstantOperation::new(CoreArray::scalar(1.0f32).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let zero_fallback = zero_fallback
            .build::<Vec<Constant>, Vec<Constant>>(vec![constant], vec![], vec![Placeholder])
            .unwrap();
        let zero_program = trace_fallback(&zero_definition, &zero_fallback, vec![]).unwrap();
        assert_eq!(zero_program.output_types().as_ref(), &[Type::Array(scalar)]);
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
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_invalid_call_inputs() {
        let definition = differentiable_definition();
        let fallback = identity_program(definition.operation().input_types());
        let expected = ProgramError::Type(TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        )));
        assert_eq!(trace_fallback(&definition, &fallback, vec![]).unwrap_err(), expected);
        let wrong_type = Type::Array(ArrayType::scalar(DataType::I32));
        assert_eq!(trace_fallback(&definition, &fallback, vec![wrong_type]).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_qualification_assertion() {
        // The call cannot prove that overlapping windows are safe until verification sees that the body never
        // writes them. A reversed copy has no affine proof, so its assertion survives beyond the verification budget.
        let maximum = DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS;
        let stage = |programs: usize, is_reversed: bool, reads_scratch: bool| {
            let vector = ArrayType::new_static(DataType::F32, [programs + 1]);
            let (block_extent, start) = if is_reversed {
                (1, MappingExpression::Constant(programs) - MappingExpression::GridCoordinate(0))
            } else {
                (2, MappingExpression::GridCoordinate(0))
            };
            let call = KernelCallOperation::from_windows(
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
                    references[0].context().scratch::<f32>([1], 4)?.read()?;
                }
                let block = references[0].read()?;
                if is_reversed { references[0].write(&block) } else { Ok(()) }
            })
            .unwrap();
            assert_eq!(definition.effects().classes().contains(EffectClass::OrderedAssertion), programs > maximum);
            let types = vec![Type::Array(vector)];
            let fallback = identity_program(types.clone());
            trace_fallback(&definition, &fallback, types)
        };
        for (programs, reversed) in [(maximum, false), (maximum + 1, false), (maximum, true)] {
            let program = stage(programs, reversed, false).unwrap();
            let expected = Type::Array(ArrayType::new_static(DataType::F32, [programs + 1]));
            assert_eq!(program.output_types().as_ref(), &[expected]);
            assert_eq!(program.instructions().len(), 1);
        }
        assert_eq!(
            stage(maximum + 1, true, false).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );

        // Reading an uninitialized scratch allocation fails at either budget.
        let uninitialized = ProgramError::custom(KernelInitializationError::UninitializedRead {
            instruction: InstructionId::new(RegionId::new(0), 1),
            root: ReferenceRoot::Allocation { instruction: InstructionId::new(RegionId::new(0), 0), output_index: 0 },
        });
        assert_eq!(stage(maximum, false, true).unwrap_err(), uninitialized);
        assert_eq!(stage(maximum + 1, false, true).unwrap_err(), uninitialized);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_changed_signature() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let expected =
            ProgramError::Type(TypeError::invalid("pure kernel fallback must preserve the complete signature"));
        let wrong_input = identity_program(vec![Type::Array(ArrayType::scalar(DataType::F64))]);
        assert_eq!(trace_fallback(&definition, &wrong_input, vec![scalar.clone()]).unwrap_err(), expected);

        let mut builder = TestBuilder::new();
        builder.add_input(scalar.clone());
        let missing_output = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        assert_eq!(trace_fallback(&definition, &missing_output, vec![scalar]).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_effectful_fallback() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut fallback = TestBuilder::new();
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
        assert_eq!(
            trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_effectful_attached_rule() {
        let definition = differentiable_definition();
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let primal = identity_program(vec![scalar.clone()]);
        let mut rule = TestBuilder::new();
        let input = rule.add_input(scalar.clone());
        let tangent = rule.add_input(scalar.clone());
        rule.add_instruction(PrintOperation::<Type>::new("tangent"), vec![], vec![tangent], None).unwrap();
        let rule = rule.build(vec![input, tangent], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        let (_, fallback) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().bind(
                    CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Explicit, false),
                    vec![primal.clone(), rule.clone()],
                    &inputs,
                )
            },
            vec![scalar.clone()],
        )
        .unwrap();

        // The primal is pure. The print becomes observable only when a caller differentiates the fallback.
        assert!(fallback.effects().classes().is_empty());
        assert_eq!(
            trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_effectful_generated_jvp() {
        let definition = differentiable_definition();
        let scalar = Type::Array(ArrayType::scalar(DataType::F32));
        let primal = identity_program(vec![scalar.clone()]);
        let rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<Constant, Operation>::new("print_tangent").with_jvp(|primals, tangents| {
                let printed = tangents[0].context().bind(PrintOperation::<Type>::new("tangent"), vec![], tangents)?;
                Ok((primals.to_vec(), printed))
            }),
        );
        let (_, fallback) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().bind(CompositeOperation::new(rules.reference()), vec![primal.clone()], &inputs)
            },
            vec![scalar.clone()],
        )
        .unwrap();

        // Only applying the retained callback introduces the print. The entire original program is pure.
        assert!(!fallback.entry_region_ref().has_observable_effects_in_closure());
        assert!(fallback.jvp().unwrap().effects().classes().contains(EffectClass::OrderedIo));
        assert_eq!(
            trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot contain references or observable effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_reference_fallback() {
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
        assert_eq!(trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(), expected);

        // Placed inputs trigger restaging, which must not drop the unused reference atom before validation runs.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed =
            Type::Array(ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh, 0)).unwrap());
        assert_eq!(trace_fallback(&definition, &fallback, vec![placed]).unwrap_err(), expected);
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_external_state() {
        // The body calls an external function that declares state. A pure fallback would replace the primal under
        // differentiation, and that call with it, although only the private reference state of a body may be dropped.
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut body = KernelBuilder::new();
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
        let fallback = identity_program(vec![scalar.clone()]);
        assert_eq!(
            trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_fallible_tile_loads() {
        // The body loads the tile of extent one at start 4 of its `f32[4]` parameter, which lies beyond the parameter
        // and fails when the kernel runs. An identity fallback would drop that failure under differentiation. A load
        // at start 3 is proved valid and leaves the kernel free of observable effects.
        let stage = |start: usize| {
            let vector = ArrayType::new_static(DataType::F32, [4]);
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap()],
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
            let mut body = KernelBuilder::new();
            let reference = body.add_input(input_types[0].clone());
            let start = body.add_constant(ArrayIrValue::Dimension(start));
            let other = body.add_constant(ArrayIrValue::Array(CoreArray::scalar(-1f32).unwrap()));
            body.add_instruction(operation, vec![], vec![reference, start, other], None).unwrap();
            let definition: KernelDefinition =
                KernelDefinition::new(call, body.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            let types = vec![Type::Array(vector)];
            let fallback = identity_program(types.clone());
            let typed = TestContext::trace(
                |input: TestTracer| {
                    let array = ryft_core::ValueProjection::<ArrayType>::into_projected(input)?;
                    let context = array.value().context();
                    let fallback = context.trace_projected(&array, |_, x| Ok(x))?;
                    context.stage_kernel_with_fallback(&definition, &fallback, &[array.value().clone()])?;
                    Ok(())
                },
                types[0].clone(),
            );
            let explicit = trace_fallback(&definition, &fallback, types).map(|_| ());
            assert_eq!(typed.map(|_| ()), explicit);
            explicit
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
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_observable_primal_effects() {
        let definition = differentiable_definition();
        let scalar = definition.operation().input_types()[0].clone();
        let mut body = KernelBuilder::new();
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
        let fallback = identity_program(vec![scalar.clone()]);
        assert_eq!(
            trace_fallback(&definition, &fallback, vec![scalar]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_staging_context_stage_kernel_with_fallback_rejects_mapping_assertions() {
        let definition = mapping_assertion_definition();
        let types = definition.operation().input_types();
        let fallback = identity_program(types.clone());
        assert_eq!(
            trace_fallback(&definition, &fallback, types).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "pure kernel fallback cannot replace observable kernel effects".to_owned(),
            },
        );
    }

    #[test]
    fn test_kernel_device_facts_new() {
        let attributes = BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("9.0".to_owned()))]);
        let device = KernelDeviceFacts::new("gpu", attributes.clone());
        assert_eq!(device, gpu_device());
        assert_ne!(device, KernelDeviceFacts::new("cpu", attributes));
        assert_ne!(device, KernelDeviceFacts::new("gpu", BTreeMap::new()));
    }

    #[test]
    fn test_kernel_device_facts_kind() {
        assert_eq!(gpu_device().kind(), "gpu");
    }

    #[test]
    fn test_kernel_device_facts_attributes() {
        let attributes = BTreeMap::from([("compute_capability".to_owned(), PjrtValue::String("9.0".to_owned()))]);
        assert_eq!(gpu_device().attributes(), &attributes);
    }

    #[test]
    fn test_kernel_execution_facts_new() {
        assert_eq!(
            gpu_facts(),
            KernelExecutionFacts {
                platform_name: "cuda".to_owned(),
                platform_version: "12.8".to_owned(),
                pjrt_version: PjrtVersion { major: 0, minor: 115 },
                has_ffi_extension: true,
                attributes: BTreeMap::from([("driver".to_owned(), PjrtValue::I64(570))]),
                devices: vec![gpu_device(), KernelDeviceFacts::new("other", BTreeMap::new())],
                participating_mesh: None,
            },
        );
    }

    #[test]
    fn test_kernel_execution_facts_from_target() {
        let client = cpu_client(1);
        let devices = client.addressable_devices().unwrap();
        let mesh = cpu_mesh();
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
        assert_eq!(
            KernelExecutionFacts::from_target(&target, &unknown_mesh).unwrap_err(),
            KernelCallError::Invalid {
                message: format!("kernel execution device {} is not visible to the live client", usize::MAX),
            },
        );
    }

    #[test]
    fn test_kernel_execution_facts_from_target_several_processes() {
        let target = target(&[(0, 0, "cpu"), (1, 0, "cpu"), (2, 1, "cpu"), (3, 1, "cpu")]);
        let participating_mesh = |devices: [Device; 2]| {
            let mesh = DeviceMesh::new(test_manual_mesh("device", 2), devices.to_vec()).unwrap();
            let facts = KernelExecutionFacts::from_target(&target, &mesh).unwrap();
            assert!(facts.participating_mesh.as_ref().is_none_or(|participating| participating == &mesh));
            facts.participating_mesh.is_some()
        };
        let [first, second, third, fourth] =
            [(0, 0), (1, 0), (2, 1), (3, 1)].map(|(id, process)| Device::new(id, process));
        assert!(participating_mesh([first, second]));
        assert!(participating_mesh([second, third]));
        assert!(!participating_mesh([third, fourth]));
    }

    #[test]
    fn test_kernel_execution_facts_from_target_omitted_scan_body() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let mesh = cpu_mesh();
        let expected = KernelExecutionFacts::from_target(session.target().unwrap(), &mesh).unwrap();
        let options = CompilationOptions::new(mesh);
        let scalar = ArrayType::scalar(DataType::I32);
        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar.clone().into());
        let kernel =
            CustomCallOperation::new("ryft.test.kernel", vec![scalar]).with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
        let output = builder.add_instruction(kernel, vec![], vec![input], None).unwrap()[0];
        let body = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // Only a custom call emitted by lowering contributes execution facts to the invocation.
        let empty = session.lower_program(&scan_program(&body, 0), 0, &options).unwrap();
        assert_eq!(empty.invocation().kernel_execution_key(), None);
        let once = session.lower_program(&scan_program(&body, 1), 0, &options).unwrap();
        assert_eq!(once.invocation().kernel_execution_key(), Some(&expected.execution_key().unwrap()));
    }

    #[test]
    fn test_kernel_execution_facts_platform_name() {
        assert_eq!(gpu_facts().platform_name(), "cuda");
    }

    #[test]
    fn test_kernel_execution_facts_platform_version() {
        assert_eq!(gpu_facts().platform_version(), "12.8");
    }

    #[test]
    fn test_kernel_execution_facts_pjrt_version() {
        assert_eq!(gpu_facts().pjrt_version(), PjrtVersion { major: 0, minor: 115 });
    }

    #[test]
    fn test_kernel_execution_facts_has_ffi_extension() {
        assert!(gpu_facts().has_ffi_extension());
        let facts =
            KernelExecutionFacts::new("cpu", "1", PjrtVersion { major: 0, minor: 115 }, false, BTreeMap::new(), vec![]);
        assert!(!facts.has_ffi_extension());
    }

    #[test]
    fn test_kernel_execution_facts_attributes() {
        assert_eq!(gpu_facts().attributes(), &BTreeMap::from([("driver".to_owned(), PjrtValue::I64(570))]));
    }

    #[test]
    fn test_kernel_execution_facts_devices() {
        assert_eq!(gpu_facts().devices(), &[gpu_device(), KernelDeviceFacts::new("other", BTreeMap::new())]);
    }

    #[test]
    fn test_kernel_execution_facts_execution_key() {
        assert_eq!(facts().unwrap().execution_key().unwrap().as_bytes(), br#"[1,"fixture","1",0,115,true,[],[]]"#);

        // The key retains attribute tags, exact NaN payloads, and the order and multiplicity of devices.
        let attributes = BTreeMap::from([
            ("text".to_owned(), PjrtValue::String("true".to_owned())),
            ("count".to_owned(), PjrtValue::I64(1)),
            ("list".to_owned(), PjrtValue::I64List(vec![1])),
            ("flag".to_owned(), PjrtValue::Bool(true)),
            ("nan".to_owned(), PjrtValue::F32(f32::from_bits(0x7fc0_0001))),
            ("other_nan".to_owned(), PjrtValue::F32(f32::from_bits(0x7fc0_0002))),
        ]);
        let gpu = KernelDeviceFacts::new("gpu", BTreeMap::from([("zero".to_owned(), PjrtValue::F32(-0.0))]));
        let cpu = KernelDeviceFacts::new("cpu", BTreeMap::new());
        let facts = KernelExecutionFacts::new(
            "cuda",
            "12.8",
            PjrtVersion { major: 1, minor: 116 },
            false,
            attributes,
            vec![gpu.clone(), cpu, gpu],
        );
        let expected = concat!(
            r#"[1,"cuda","12.8",1,116,false,["#,
            r#"["count",["i64",1]],["flag",["bool",true]],["list",["i64_list",[1]]],"#,
            r#"["nan",["f32",2143289345]],["other_nan",["f32",2143289346]],["text",["string","true"]]],"#,
            r#"[["gpu",[["zero",["f32",2147483648]]]],["cpu",[]],["gpu",[["zero",["f32",2147483648]]]]]]"#,
        );
        let key = facts.execution_key().unwrap();
        assert_eq!(key.as_bytes(), expected.as_bytes());
        assert_eq!(facts.clone().execution_key().unwrap(), key);
    }

    #[test]
    fn test_kernel_compiler_binding_new() {
        let portable = binding(1);
        let same = binding(1);
        let different = binding(2);
        let different_budget = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            1,
            KernelSchedule::default(),
            Adapter::new("ryft.test.aot"),
            2,
        )
        .unwrap();
        assert_eq!(portable, same);
        assert_eq!(hash_of(&portable), hash_of(&same));
        assert_ne!(portable, different);
        assert_eq!(portable.configuration(), different_budget.configuration());
        assert_ne!(portable, different_budget);

        assert_eq!(
            format!("{portable:?}"),
            format!(
                "KernelCompilerBinding {{ extension_type_id: {:?}, configuration: {:?}, maximum_programs: 1, .. }}",
                TypeId::of::<NoKernelExtension>(),
                portable.configuration(),
            ),
        );
    }

    #[test]
    fn test_kernel_compiler_binding_new_with_extensions() {
        let definition = extended_definition(1);
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| inputs[0].context().call_kernel(&definition, &inputs),
            definition.operation().input_types(),
        )
        .unwrap();
        let body_id = program.instructions()[0].regions()[0];
        assert_eq!(
            program.to_string(),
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
                            %2:f32[] = fixture.identity[family=0, key=1] %1
                            () = reference_write %0 %2
                        in ()
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let restored = definition_from_body(definition.operation(), program.region_ref(body_id).unwrap()).unwrap();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());

        let portable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            1,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            1,
        )
        .unwrap();
        assert_eq!(
            select_kernels(&program, Some(&portable), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::Invalid {
                message:
                    "portable kernel compiler binding cannot consume kernel extension operation `fixture.identity`"
                        .into(),
            },
        );

        // Identical compiler configuration never bypasses the current body's family admission.
        let binding = extension_binding::<0>("fixture");
        assert_eq!(portable.configuration(), binding.configuration());
        let binding = portable.with_kernel(&definition, binding).unwrap();
        let compiler = binding.for_kernel(&restored);
        let mut reports = Vec::new();
        let key = compiler.inspect_candidate(&restored, &facts().unwrap(), &mut reports).unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(compiler.code_generation_key(&reports[0]), Ok(key));

        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
        let compiler_configuration =
            Compiler.configuration_key(&FixtureTarget::Available, &1, &KernelSchedule::default()).unwrap();
        let producer =
            encode_length_prefixed_pair(&compiler_configuration, facts().unwrap().execution_key().unwrap().as_bytes());
        let semantic = hex::encode(Sha256::digest(definition.semantic_key().unwrap().as_bytes()));
        let configuration = configuration_digest(&definition, &producer, b"fixture");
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
        assert_eq!(selected.effects().classes(), EffectClasses::NONE);
        assert_eq!(selected.regions().len(), 1);

        let other = extension_binding::<1>("fixture");
        assert_eq!(
            select_kernels(&program, Some(&other), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::Invalid {
                message: "kernel extension operation `fixture.identity` does not belong to the family of the selected \
                          compiler"
                    .into(),
            },
        );
    }

    #[test]
    fn test_kernel_compiler_binding_new_with_extensions_distinguishes_families() {
        let portable = binding(1);
        let first = extension_binding::<0>("ryft.test.aot");
        let second = extension_binding::<1>("ryft.test.aot");
        assert_eq!(portable.configuration(), first.configuration());
        assert_eq!(first.configuration(), second.configuration());
        assert_eq!(portable.maximum_programs(), first.maximum_programs());
        assert_ne!(portable, first);
        assert_ne!(first, second);
        assert_ne!(portable, second);

        let bindings = HashMap::from([(portable, "portable"), (first, "family-0")]);
        assert_eq!(bindings.get(&binding(1)), Some(&"portable"));
        assert_eq!(bindings.get(&extension_binding::<0>("ryft.test.aot")), Some(&"family-0"));
        assert_eq!(bindings.get(&second), None);
    }

    #[test]
    fn test_kernel_compiler_binding_with_kernel() {
        let copy = differentiable_definition();
        let square = square_definition();
        let first = binding(1).with_kernel(&copy, binding(2)).unwrap().with_kernel(&square, binding(3)).unwrap();
        let second = binding(1).with_kernel(&square, binding(3)).unwrap().with_kernel(&copy, binding(2)).unwrap();
        let bindings = HashMap::from([(first.clone(), "original")]);
        assert_eq!(first, second);
        assert_eq!(bindings.get(&second), Some(&"original"));
        assert_eq!(first.configuration(), second.configuration());
        assert_eq!(first.for_kernel(&definition()), &binding(1));
        assert_eq!(first.for_kernel(&copy), &binding(2));
        assert_eq!(first.for_kernel(&square), &binding(3));

        // Replacing an assignment leaves the original binding intact. Only the selected compiler transfers.
        let changed = second.with_kernel(&copy, binding(3)).unwrap();
        assert_ne!(first, changed);
        assert_eq!(bindings.get(&changed), None);
        assert_ne!(first.configuration(), changed.configuration());
        assert_eq!(changed.with_kernel(&copy, first.clone()).unwrap(), first);
        assert_eq!(binding(1).with_kernel(&copy, first).unwrap().for_kernel(&square), &binding(1));

        // The configuration describes the artifact. Equality also distinguishes the accepted extension family.
        let extended = extended_definition(1);
        let portable = binding(1).with_kernel(&extended, binding(1)).unwrap();
        let other = binding(1).with_kernel(&extended, extension_binding::<0>("ryft.test.aot")).unwrap();
        assert_eq!(portable.configuration(), other.configuration());
        assert_ne!(portable, other);
        assert_ne!(hash_of(&portable), hash_of(&other));

        assert_eq!(
            binding(1).with_kernel(&extended_definition(0), binding(2)),
            Err(KernelCallError::Type(TypeError::invalid("fixture extension has no semantic key"))),
        );
    }

    #[test]
    fn test_kernel_compiler_binding_configuration() {
        let expected = [&5u64.to_le_bytes()[..], &[1, 2, 0, 0, 0], &13u64.to_le_bytes(), b"ryft.test.aot"].concat();
        assert_eq!(binding(2).configuration(), expected);
    }

    #[test]
    fn test_kernel_compiler_binding_maximum_programs() {
        assert_eq!(binding(1).maximum_programs(), 1);
        assert_eq!(cpu_binding(b"cpu", ADD_ONE_CUSTOM_CALL_TARGET, 17).maximum_programs(), 17);
    }

    #[test]
    fn test_kernel_compiler_binding_matches_configuration_components() {
        let binding = binding(1);
        let compiler_configuration =
            Compiler.configuration_key(&FixtureTarget::Available, &1, &KernelSchedule::default()).unwrap();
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
    fn test_kernel_compiler_binding_admit() {
        let definition = definition();
        let facts = facts().unwrap();
        // This compiler fails during emission, which a live admission must never invoke.
        assert_eq!(binding(u32::MAX).admit(&definition, &facts), Ok(()));
        let unavailable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Unavailable,
            1,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            1,
        )
        .unwrap();
        let unavailable = binding(1).with_kernel(&definition, unavailable).unwrap();
        assert!(matches!(unavailable.admit(&definition, &facts), Err(KernelCallError::Compiler(_))));
        let changed = KernelExecutionFacts { platform_name: "other".into(), ..facts };
        assert_eq!(
            binding(1).admit(&definition, &changed),
            Err(KernelCallError::Invalid { message: "fixture execution platform mismatch".into() }),
        );
    }

    #[test]
    fn test_kernel_compiler_binding_report() {
        let definition = definition();
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(0);
        let assigned = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            u32::MAX,
            schedule,
            Adapter::new("fixture"),
            1,
        )
        .unwrap();
        let binding = binding(1).with_kernel(&definition, assigned).unwrap();
        let report = binding.report(&definition).unwrap();
        assert_eq!(report.requested_schedule(), schedule);
        assert!(report.require_applied("maximum_scratch_bytes").is_err());
    }

    #[test]
    fn test_kernel_compiler_binding_code_generation_key() {
        let definition = definition();
        let inspections = Arc::new(AtomicUsize::new(0));
        let first = binding(1).with_inspection_count(inspections.clone());
        let second = binding(2);
        let combined = second.clone().with_kernel(&definition, first).unwrap();
        let report = combined.report(&definition).unwrap();
        assert_eq!(
            combined.code_generation_key(&report),
            Err(KernelCallError::Invalid {
                message: "select the compiler with `for_kernel` before computing the code generation key".into(),
            }),
        );

        let first = combined.for_kernel(&definition);
        let other_report = second.report(&definition).unwrap();
        drop(definition);

        let key = first.code_generation_key(&report).unwrap();
        assert_eq!(key, first.configuration());
        assert_ne!(key, second.code_generation_key(&other_report).unwrap());
        assert_eq!(inspections.load(Ordering::Relaxed), 1);

        let other = KernelSchedule::new().with_maximum_scratch_bytes(0);
        assert_eq!(
            first.code_generation_key(&KernelCompilerReport::new(other, other)),
            Err(KernelCallError::Invalid { message: "compiler report does not match the bound schedule".into() }),
        );
    }

    #[test]
    fn test_kernel_compiler_binding_inspect_candidate() {
        let facts = facts().unwrap();
        let compiler = binding(u32::MAX);
        let mut reports = Vec::new();
        let report = compiler.report(&definition()).unwrap();
        let definition = restored_definition();
        assert_eq!(
            compiler.inspect_candidate(&definition, &facts, &mut reports),
            compiler.code_generation_key(&report),
        );
        assert_eq!(reports, vec![report]);

        let changed = KernelExecutionFacts { platform_name: "other".into(), ..facts };
        assert_eq!(
            compiler.inspect_candidate(&definition, &changed, &mut reports),
            Err(KernelCallError::Invalid { message: "fixture execution platform mismatch".into() }),
        );
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[1], reports[0]);
    }

    #[test]
    fn test_kernel_compiler_binding_compile() {
        let binding = binding(1);
        let portable = definition();
        let definition = restored_definition();
        let first_facts = facts().unwrap();
        let mut calls = KernelCalls::default();
        let first = binding.compile(&definition, &first_facts, &mut calls, None).unwrap();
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
        let verified = portable.verify().unwrap();
        let compiler_configuration =
            Compiler.configuration_key(&FixtureTarget::Available, &1, &KernelSchedule::default()).unwrap();
        let producer =
            encode_length_prefixed_pair(&compiler_configuration, first_facts.execution_key().unwrap().as_bytes());
        assert_eq!(first.validate_kernel_identity(&verified, Some((&producer, b"ryft.test.aot"))), Ok(()));
        let changed_version = KernelExecutionFacts { platform_version: "2".into(), ..first_facts.clone() };
        let mut calls = KernelCalls::default();
        let second = binding.compile(&definition, &changed_version, &mut calls, None).unwrap();
        assert_eq!(
            second.validate_kernel_identity(&verified, Some((&producer, b"ryft.test.aot"))),
            Err(KernelCallError::Invalid {
                message: "kernel configuration digest differs from the expected binding".into(),
            }),
        );
        assert_ne!(first.attributes(), second.attributes());
    }

    #[test]
    fn test_kernel_compiler_binding_compile_authenticated_cache() {
        let directory = tempdir().unwrap();
        let cache = DiskCache::open(directory.path()).unwrap();
        let adapter = Arc::new(ImageAdapter::default());
        let definition = restored_definition();
        let facts = facts().unwrap();

        let mut calls = KernelCalls::default();
        let first = image_binding(FixtureTarget::Available, 1, &adapter)
            .compile(&definition, &facts, &mut calls, Some(&cache))
            .unwrap();
        assert_eq!(adapter.builds(), 1);

        // Reopen the disk and construct another binding. A fresh compiler must see the identical call and alias map.
        let reopened = DiskCache::open(directory.path()).unwrap();
        let storage = Some(&reopened);
        let binding = image_binding(FixtureTarget::Available, 1, &adapter);
        assert_eq!(binding.compile(&definition, &facts, &mut KernelCalls::default(), storage), Ok(first.clone()));
        assert_eq!(adapter.builds(), 1);

        // Matching configuration bytes do not authorize a caller without the private runtime.
        let mut explicit = binding.clone();
        explicit.runtime = None;
        assert_eq!(explicit.compile(&definition, &facts, &mut KernelCalls::default(), storage), Ok(first.clone()));
        assert_eq!(adapter.builds(), 2);

        let changed = KernelExecutionFacts { platform_version: "2".into(), ..facts.clone() };
        assert_ne!(binding.compile(&definition, &changed, &mut KernelCalls::default(), storage).unwrap(), first);
        let other = image_binding(FixtureTarget::Available, 2, &adapter);
        assert_ne!(other.compile(&definition, &facts, &mut KernelCalls::default(), storage).unwrap(), first);
        assert_eq!(adapter.builds(), 4);
    }

    #[test]
    fn test_kernel_compiler_binding_compile_validates_platform_before_admission() {
        let definition = restored_definition();
        let changed_platform = KernelExecutionFacts { platform_name: "other".into(), ..facts().unwrap() };
        let unavailable = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Unavailable,
            1,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            1,
        )
        .unwrap();
        for binding in [binding(1), unavailable] {
            assert_eq!(
                binding.compile(&definition, &changed_platform, &mut KernelCalls::default(), None).unwrap_err(),
                KernelCallError::Invalid { message: "fixture execution platform mismatch".into() },
            );
        }
    }

    #[test]
    fn test_kernel_compiler_binding_compile_rejects_changed_adapter() {
        /// Adapter with externally mutable configuration to exercise the immutable binding contract.
        struct MutableAdapter {
            /// Configuration shared with the caller after the binding is created.
            configuration: Arc<AtomicUsize>,
            /// Whether the callback itself changes the key while producing its result.
            change_during_compilation: bool,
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
                if self.change_during_compilation {
                    self.configuration.store(1, Ordering::SeqCst);
                }
                Adapter::new("fixture").custom_call(kernel, output)
            }
        }

        let portable = definition();
        let definition = restored_definition();
        let facts = facts().unwrap();
        let configuration = Arc::new(AtomicUsize::new(0));
        let bind = |change_during_compilation| {
            KernelCompilerBinding::new(
                Compiler,
                FixtureTarget::Available,
                1,
                KernelSchedule::default(),
                MutableAdapter { configuration: Arc::clone(&configuration), change_during_compilation },
                1,
            )
            .unwrap()
        };
        let binding = bind(false);
        let report = binding.report(&portable).unwrap();
        let mut calls = KernelCalls::default();
        assert_eq!(binding.compile(&definition, &facts, &mut calls, None).unwrap().target_name(), "fixture");
        configuration.store(1, Ordering::SeqCst);
        let error = KernelCallError::Invalid {
            message: "selected kernel custom call adapter configuration changed after binding".into(),
        };
        assert_eq!(binding.code_generation_key(&report).unwrap_err(), error);
        assert_eq!(binding.compile(&definition, &facts, &mut calls, None).unwrap_err(), error);

        configuration.store(0, Ordering::SeqCst);
        assert_eq!(
            bind(true).compile(&definition, &facts, &mut KernelCalls::default(), None).unwrap_err(),
            KernelCallError::Invalid {
                message: "kernel custom call adapter configuration changed during compilation".into(),
            },
        );
    }

    #[test]
    fn test_kernel_compiler_binding_compile_rejects_changed_compiler() {
        /// Compiler with externally mutable configuration to exercise the immutable binding contract.
        struct MutableCompiler {
            /// Configuration shared with the caller after the binding is created.
            configuration: Arc<AtomicUsize>,
            /// Whether the callback itself changes the key while producing its result.
            change_during_compilation: bool,
        }

        impl KernelCompilerConfiguration for MutableCompiler {
            type Target = FixtureTarget;
            type Options = u32;
            type Error = io::Error;

            fn configuration_key(
                &self,
                target: &FixtureTarget,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<io::Error>> {
                let _ = (target, options, schedule);
                Ok(self.configuration.load(Ordering::SeqCst).to_le_bytes().to_vec())
            }
        }

        impl KernelCompiler for MutableCompiler {
            type Output = ();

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

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &FixtureTarget,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<io::Error>> {
                let _ = (kernel, target, options, schedule);
                if self.change_during_compilation {
                    self.configuration.store(1, Ordering::SeqCst);
                }
                Ok(())
            }
        }

        let portable = definition();
        let definition = restored_definition();
        let facts = facts().unwrap();
        let configuration = Arc::new(AtomicUsize::new(0));
        let bind = |change_during_compilation| {
            KernelCompilerBinding::new(
                MutableCompiler { configuration: Arc::clone(&configuration), change_during_compilation },
                FixtureTarget::Available,
                1,
                KernelSchedule::default(),
                Adapter::new("fixture"),
                1,
            )
            .unwrap()
        };
        let binding = bind(false);
        let report = binding.report(&portable).unwrap();
        let mut calls = KernelCalls::default();
        assert_eq!(binding.compile(&definition, &facts, &mut calls, None).unwrap().target_name(), "fixture");
        configuration.store(1, Ordering::SeqCst);
        let error =
            KernelCallError::Invalid { message: "selected kernel compiler configuration changed after binding".into() };
        assert_eq!(binding.code_generation_key(&report).unwrap_err(), error);
        assert_eq!(binding.compile(&definition, &facts, &mut calls, None).unwrap_err(), error);

        configuration.store(0, Ordering::SeqCst);
        assert_eq!(
            bind(true).compile(&definition, &facts, &mut KernelCalls::default(), None).unwrap_err(),
            KernelCallError::Invalid { message: "kernel compiler configuration changed during compilation".into() },
        );
    }

    #[test]
    fn test_select_kernels() {
        let program = program();
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
        let selected = select_program(&program);
        assert_eq!(selected.to_string(), SELECTED_IDENTITY);
        assert!(selected.effects().classes().is_empty());
        assert_eq!(selected.regions().len(), 1);
    }

    #[test]
    fn test_select_kernels_compiles_each_distinct_kernel_once() {
        let copy: KernelDefinition = KernelDefinition::trace(scalar_call(), |(references, _)| {
            references[0].context().invoke_with_provenance_scope(ProvenanceScope::new("copy"), || {
                references[0].write(&references[0].read()?)
            })
        })
        .unwrap();

        let scalar = ArrayType::scalar(DataType::F32);
        let replicated = Sharding::replicated(test_manual_mesh("device", 2), 0);
        let placed = scalar.clone().with_sharding(replicated).unwrap();
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let context = inputs[0].context();
                let first = context.call_kernel(&copy, &inputs[..1])?;
                let squared = context.call_kernel(&square_definition(), &first)?;
                let last = context.call_kernel(&differentiable_definition(), &inputs[1..])?;
                Ok(vec![squared[0].clone(), last[0].clone()])
            },
            vec![Type::Array(scalar.clone()), Type::Array(placed.clone())],
        )
        .unwrap();

        let admissions = Arc::new(AtomicUsize::new(0));
        let compilations = Arc::new(AtomicUsize::new(0));
        let target =
            FixtureTarget::Counting { admissions: Arc::clone(&admissions), compilations: Arc::clone(&compilations) };
        let adapter = Arc::new(ImageAdapter::default());
        let binding = image_binding(target, 1, &adapter);
        let select = |cache| {
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), cache, facts)
                .unwrap()
                .unwrap()
                .into_program()
        };

        // The compiler must admit all three calls, even though both copies use the same code.
        let selected = select(None);
        assert_eq!(admissions.load(Ordering::Relaxed), 3);
        assert_eq!(compilations.load(Ordering::Relaxed), 2);

        // Only the first copy has a source location and only the last has a placed input.
        let [first, squared, last] = selected.instructions() else { panic!("expected three calls") };
        assert_eq!(first.provenance().to_string(), "copy");
        assert!(last.provenance().is_unknown());
        let (Operation::CustomCall(first), Operation::CustomCall(squared), Operation::CustomCall(last)) =
            (first.operation(), squared.operation(), last.operation())
        else {
            panic!("expected three custom calls");
        };
        assert_eq!(first.output_types(), &[scalar]);
        assert_eq!(last.output_types(), &[placed]);
        assert_eq!(first.input_output_aliases(), last.input_output_aliases());
        assert_eq!(first.attributes(), last.attributes());
        assert_ne!(squared.attributes(), last.attributes());

        // A new selection starts empty. With a disk cache only the first selection needs the compiler.
        let expected = selected.to_string();
        assert_eq!(select(None).to_string(), expected);
        assert_eq!(compilations.load(Ordering::Relaxed), 4);

        let directory = tempdir().unwrap();
        let cache = DiskCache::open(directory.path()).unwrap();
        assert_eq!(select(Some(&cache)).to_string(), expected);
        assert_eq!(compilations.load(Ordering::Relaxed), 6);

        // A warm selection loads each image once. The second copy reuses the already validated image.
        let validations = adapter.validations();
        assert_eq!(select(Some(&cache)).to_string(), expected);
        assert_eq!(adapter.validations() - validations, 2);
        assert_eq!(compilations.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn test_select_kernels_specialized_launches() {
        let count = DimensionVariable::new("count", DimensionBounds::non_negative(Some(3)).unwrap());
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Prefetch(0)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(count)]).unwrap(),
            vec![(vector.clone(), KernelParameterAccess::ReadWrite, window)],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(CoreArray::vector(vec![7i32])?))?;
            references[0].write(&value)
        })
        .unwrap();

        // Grid bounds and scalar prefetch values known on the host specialize each item's launch before selection.
        // Neither is an input of the resulting native call. Changing either must select a distinct kernel.
        let launches = [(1, 0i32, [7i32, 2, 3, 4]), (2, 0, [7, 7, 3, 4]), (2, 1, [1, 7, 7, 4])];
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let mut outputs = Vec::new();
                for (input, (extent, offset, expected)) in inputs.iter().zip(launches) {
                    let item = definition
                        .specialize_grid(&[extent])
                        .unwrap()
                        .specialize_prefetch(&[CoreArray::scalar(offset).unwrap()])
                        .unwrap();
                    let initial = CoreArray::vector(vec![1i32, 2, 3, 4]).unwrap();
                    assert_eq!(
                        item.interpret(vec![initial], 2),
                        Ok(vec![CoreArray::vector(expected.to_vec()).unwrap()])
                    );
                    outputs.extend(input.context().call_kernel(&item, std::slice::from_ref(input))?);
                }
                Ok(outputs)
            },
            vec![Type::Array(vector.clone()); launches.len()],
        )
        .unwrap();
        let binding = cpu_binding(b"write", "write", 2);
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
        let mut attributes = Vec::new();
        assert_eq!(selected.instructions().len(), launches.len());
        for instruction in selected.instructions() {
            let Operation::CustomCall(call) = instruction.operation() else { panic!("expected a custom call") };
            assert_eq!(instruction.inputs().len(), 1);
            assert_eq!(call.output_types(), std::slice::from_ref(&vector));
            assert!(!attributes.contains(&call.attributes()));
            attributes.push(call.attributes());
        }
    }

    #[test]
    fn test_select_kernels_loop_pipeline_stages() {
        let first = loop_definition::<1>();
        let second = loop_definition::<3>();
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let context = inputs[0].context();
                let outputs = context.call_kernel(&first, &inputs)?;
                context.call_kernel(&second, &outputs)
            },
            first.operation().input_types(),
        )
        .unwrap();

        // Both calls select the same compiler but require separate entries in both caches.
        let adapter = Arc::new(ImageAdapter::default());
        let image = image_binding(FixtureTarget::Available, 1, &adapter);
        let binding = cpu_binding(b"copy", "copy", 1).with_kernel(&first, image).unwrap();
        let directory = tempdir().unwrap();
        let cache = DiskCache::open(directory.path()).unwrap();
        for _ in 0..2 {
            let selected = select_kernels(
                &program,
                Some(&binding),
                &["fixture".to_owned()],
                LoweringRules::builtin(),
                Some(&cache),
                facts,
            )
            .unwrap()
            .unwrap();
            let [left, right] = selected.program().instructions() else { panic!("expected two calls") };
            assert_ne!(left.operation(), right.operation());
            assert_eq!(adapter.builds(), 2);
        }
    }

    #[test]
    fn test_select_kernels_per_kernel_bindings() {
        let copy = differentiable_definition();
        let square = square_definition();
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let context = inputs[0].context();
                let first = context.call_kernel(&copy, &inputs)?;
                context.call_kernel(&square, &first)
            },
            copy.operation().input_types(),
        )
        .unwrap();

        let directory = tempdir().unwrap();
        let cache = DiskCache::open(directory.path()).unwrap();
        let select = |binding: &KernelCompilerBinding| {
            select_kernels(
                &program,
                Some(binding),
                &["fixture".to_owned()],
                LoweringRules::builtin(),
                Some(&cache),
                facts,
            )
            .unwrap()
            .unwrap()
        };

        // Only the square uses the image compiler. Its disk entry survives a change to the default compiler.
        let adapter = Arc::new(ImageAdapter::default());
        let image = image_binding(FixtureTarget::Available, 1, &adapter);
        let mixed = cpu_binding(b"copy", "copy", 1).with_kernel(&square, image.clone()).unwrap();
        let selected = select(&mixed);
        assert_eq!(selected.runtimes().len(), 1);

        let targets = selected.program().instructions().iter().map(|instruction| {
            let Operation::CustomCall(call) = instruction.operation() else { panic!("expected a custom call") };
            call.target_name()
        });
        assert_eq!(targets.collect::<Vec<_>>(), ["copy", ORDERED_IO_RUNTIME_IDENTIFIER]);
        assert_eq!(adapter.builds(), 1);

        let other = image_binding(FixtureTarget::Available, 2, &adapter);
        let shared = other.with_kernel(&square, image.clone()).unwrap();
        let selected = select(&shared);
        assert_eq!(selected.runtimes().len(), 1);
        assert_eq!(adapter.builds(), 2);
        assert_eq!(select(&shared).program().to_string(), selected.program().to_string());
        assert_eq!(adapter.builds(), 2);

        // An unselected assignment grants no runtime. A call that names the same handler requires an explicit provider,
        // whichever call occurs first.
        let unused = binding(1).with_kernel(&definition(), image.clone()).unwrap();
        assert!(select(&unused).runtimes().is_empty());

        let explicit = cpu_binding(b"explicit", ORDERED_IO_RUNTIME_IDENTIFIER, 1);
        let first = explicit.clone().with_kernel(&copy, image.clone()).unwrap();
        let last = explicit.with_kernel(&square, image).unwrap();
        assert!(select(&first).runtimes().is_empty());
        assert!(select(&last).runtimes().is_empty());
    }

    #[test]
    fn test_select_kernels_without_semantic_key() {
        let definition = extended_definition(0);
        let (_, program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                let context = inputs[0].context();
                let first = context.call_kernel(&definition, &inputs)?;
                context.call_kernel(&definition, &first)
            },
            definition.operation().input_types(),
        )
        .unwrap();

        let compilations = Arc::new(AtomicUsize::new(0));
        let default = KernelCompilerBinding::new_with_extensions::<_, _, FixtureExtension<0>>(
            Compiler,
            FixtureTarget::Counting { admissions: Arc::default(), compilations: Arc::clone(&compilations) },
            1,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            1,
        )
        .unwrap();

        let binding = default.with_kernel(&extended_definition(1), binding(2)).unwrap();
        let selected =
            select_kernels(&program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
        assert_eq!(compilations.load(Ordering::Relaxed), 2);

        // Execution still recognizes the kernel, but a consumer cannot recover a reusable artifact from the call.
        let Operation::CustomCall(call) = selected.instructions()[0].operation() else {
            panic!("expected a custom call");
        };
        assert!(call.has_kernel_attribute());
        assert!(!call.attributes().iter().any(|(name, _)| name == KERNEL_SEMANTIC_ATTRIBUTE));
        assert_eq!(
            call.validate_kernel_identity(&definition.verify().unwrap(), None),
            Err(KernelCallError::Invalid { message: "incomplete or mistyped kernel identity annotations".into() }),
        );
    }

    #[test]
    fn test_select_kernels_preserves_verification_error() {
        let definition = mapping_assertion_definition();
        let program = kernel_program(&definition, definition.operation().input_types()).unwrap();
        assert_eq!(
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::Verification(Box::new(KernelInitializationError::QualificationLimit {
                programs: 2,
                maximum: 1,
            })),
        );
    }

    #[test]
    fn test_select_kernels_in_shard_map() {
        let (body, program) = shard_map_program(None);
        let selected = select_program(&program);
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
        assert_eq!(
            select_kernels(&body, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "device") },
        );
        assert_eq!(select_program(&shard_map_program(None).1).to_string(), selected.to_string());
    }

    #[test]
    fn test_select_kernels_shard_map_output_sharding_changes_semantic_key() {
        let select = |reshape| select_program(&shard_map_program(reshape).1).to_string();
        let requested = select(Some(true));
        let inferred = select(Some(false));
        assert_eq!(select(Some(true)), requested);
        assert_ne!(inferred, requested);
        assert_ne!(inferred, select(None));
    }

    #[test]
    fn test_select_kernels_validates_preselected_custom_call_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("device", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh, 1);
        let varying = replicated.clone().with_varying_manual_axes(["device"]).unwrap();
        let select = |sharding| {
            let mut builder = TestBuilder::new();
            let input_type = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding).unwrap();
            let input = builder.add_input(input_type.into());
            let kernel = CustomCallOperation::new("ryft.test.kernel", vec![ArrayType::new_static(DataType::I32, [2])])
                .with_attribute(KERNEL_SCHEMA_ATTRIBUTE, 1i64);
            let output = builder.add_instruction(kernel, vec![], vec![input], None).unwrap()[0];
            let program = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
            select_kernels(&program, None, &["fixture".to_owned()], LoweringRules::builtin(), None, || {
                unreachable!("a preselected kernel needs no execution facts")
            })
        };
        assert_eq!(
            select(varying).unwrap_err(),
            KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "device") },
        );
        assert!(select(replicated).unwrap().is_none());
    }

    #[test]
    fn test_select_kernels_rejects_shared_region_called_outside_shard_map() {
        let (body, mapped) = shard_map_program(None);
        let shard_map = mapped.instructions()[0].operation().clone();
        for call_first in [false, true] {
            let mut builder = TestBuilder::new();
            let global = builder.add_input(mapped.input_types()[0].clone());
            let local = builder.add_input(body.input_types()[0].clone());
            let shared = builder.import_region(body.entry_region_ref());
            let mut calls = [(shard_map.clone(), global), (Operation::Call(CallOperation::new(0)), local)];
            if call_first {
                calls.reverse();
            }
            let outputs = calls
                .into_iter()
                .map(|(op, input)| builder.add_instruction(op, vec![shared], vec![input], None).unwrap()[0])
                .collect::<Vec<_>>();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap();
            assert_eq!(
                select_kernels(
                    &program,
                    Some(&binding(1)),
                    &["fixture".to_owned()],
                    LoweringRules::builtin(),
                    None,
                    facts
                )
                .unwrap_err(),
                KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "device") },
            );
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
        let (inner, _) = shard_map_program(None);
        let Type::Array(other_local) = inner.input_types()[0].clone() else {
            panic!("expected a local array");
        };

        let mut body_builder = TestBuilder::new();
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
        let mut builder = TestBuilder::new();
        let input = builder.add_input(global.into());
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::ShardMap(Box::new(shard_map)), vec![region], vec![input], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::Invalid { message: unbound_kernel_axis_message(0, "device") },
        );
    }

    #[test]
    fn test_select_kernels_preserves_call_and_rematerialization_regions() {
        let definition = differentiable_definition();
        let body = kernel_primal(&definition).unwrap();
        let scalar = body.input_types()[0].clone();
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
            let mut builder = TestBuilder::new();
            let input = builder.add_input(scalar.clone());
            let body = builder.import_region(body.entry_region_ref());
            let outputs = builder.add_instruction(operation, vec![body], vec![input], None).unwrap().to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder])
                .unwrap();
            assert_eq!(select_program(&program).to_string(), expected.trim_end());
        }
    }

    #[test]
    fn test_select_kernels_preserves_shared_condition_branches() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = body.input_types()[0].clone();
        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar);
        let region = builder.import_region(body.entry_region_ref());
        let choice = builder
            .add_instruction(ConstantOperation::new(CoreArray::scalar(true).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let outputs = builder
            .add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![region, region],
                vec![choice, input],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder.build(outputs, vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            select_program(&program).to_string(),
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
            "}.trim_end(),
        );
    }

    #[test]
    fn test_select_kernels_preserves_while_regions() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = body.input_types()[0].clone();
        let mut predicate = TestBuilder::new();
        predicate.add_input(scalar.clone());
        let result = predicate
            .add_instruction(ConstantOperation::new(CoreArray::scalar(true).unwrap()), vec![], vec![], None)
            .unwrap()[0];
        let predicate = predicate
            .build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar);
        let condition = builder.import_region(predicate.entry_region_ref());
        let body = builder.import_region(body.entry_region_ref());
        let operation = Operation::While(WhileOperation::new().with_iteration_bound(2).unwrap());
        let outputs = builder.add_instruction(operation, vec![condition, body], vec![input], None).unwrap().to_vec();
        let program = builder.build(outputs, vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            select_program(&program).to_string(),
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
            "}.trim_end(),
        );
    }

    #[test]
    fn test_select_kernels_preserves_scan_region() {
        let primal = kernel_primal(&differentiable_definition()).unwrap();
        let selected = select_program(&scan_program(&primal, 3));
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
        let program = scan_program(&primal, 0);
        assert!(
            select_kernels(&program, None, &["fixture".to_owned()], LoweringRules::builtin(), None, || unreachable!(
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
            select_kernels(&program, Some(&binding(1)), &["fixture".to_owned()], &custom_scan_rules, None, facts)
                .unwrap()
                .unwrap()
                .into_program();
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
    fn test_select_kernels_skips_replaced_composite_fallback() {
        let program = square_composite(kernel_primal(&square_definition()).unwrap());
        let scalar = ArrayType::scalar(DataType::F32);
        let mesh = cpu_mesh();
        for session in &square_sessions() {
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            assert_eq!(lowered.stable_hlo().matches("stablehlo.multiply").count(), 1);
            assert!(!lowered.stable_hlo().contains("custom_call"));
            assert!(lowered.invocation().kernel_execution_key().is_none());
            let compiled = session.compile_program(&lowered).unwrap();
            let input =
                Array::from_host_buffer(session, scalar.clone(), mesh.clone(), None, 3.0f32.to_ne_bytes()).unwrap();
            let outputs = session.execute(&compiled, vec![Value::Array(input)]).unwrap();
            assert_eq!(outputs.len(), 1);
            let Value::Array(output) = &outputs[0] else {
                panic!("expected an array output");
            };
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![9.0f32]);
        }
    }

    #[test]
    fn test_select_kernels_preserves_composite_replacement_across_reference_discharge() {
        let program = through_reference(&square_composite(kernel_primal(&square_definition()).unwrap()));
        let options = CompilationOptions::new(cpu_mesh());
        let binding = cpu_binding(&[1], "ryft.test.identity", 1);
        let bound = options.clone().with_kernel_compiler_binding(binding);
        for session in &square_sessions() {
            check_stateful_square(session, &program, &options);
            check_stateful_square(session, &program, &bound);
        }
    }

    #[test]
    fn test_select_kernels_skips_reference_discharge_in_replaced_composite_fallback() {
        let program = through_reference(&square_composite(nested_reference_square()));
        let options = CompilationOptions::new(cpu_mesh());
        for session in &square_sessions() {
            check_stateful_square(session, &program, &options);
        }

        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        assert!(matches!(
            session.lower_program(&program, 0, &options),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if message == "`composite` `nested_ref_square` cannot discharge the reference state of its input \
                        0, because its rules receive non-differentiated reference inputs by identity and cannot \
                        thread their state explicitly; pass reference-free inputs or discharge external references \
                        first",
            ),
        ));
    }

    #[test]
    fn test_select_kernels_skips_reference_discharge_in_zero_iteration_scan_body() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let scalar = ArrayType::scalar(DataType::F32);
        let mesh = cpu_mesh();
        let mut builder = TestBuilder::new();
        builder.add_input(Type::Array(ArrayType::scalar(DataType::I64)));
        let carry = builder.add_input(Type::Array(scalar.clone()));
        let squared = builder.splice_program(&nested_reference_square(), &[carry]).unwrap()[0];
        let body = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![squared, squared], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let mut builder = TestBuilder::new();
        let input = builder.add_input(Type::Array(scalar.clone()));
        let region = builder.import_region(body.entry_region_ref());
        let outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, 0usize)), vec![region], vec![input], None)
            .unwrap()
            .to_vec();
        let scan = builder.build(outputs, vec![Placeholder], vec![Placeholder; 2]).unwrap();
        let program = through_reference(&scan);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.invocation().reference_states().len(), 1);
        assert_eq!(lowered.invocation().reference_states()[0].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(lowered.invocation().reference_states()[0].output_index(), Some(2));
        let compiled = session.compile_program(&lowered).unwrap();
        let reference =
            ArrayReference::new(Array::from_host_buffer(&session, scalar, mesh, None, 3.0f32.to_ne_bytes()).unwrap());
        let outputs = session
            .execute(&compiled, vec![Value::Reference(Reference::new(reference.clone(), session.clone()))])
            .unwrap();
        assert_eq!(outputs.len(), 2);
        let Value::Array(carry) = &outputs[0] else {
            panic!("expected an array carry output");
        };
        let Value::Array(stacked) = &outputs[1] else {
            panic!("expected an array stacked output");
        };
        assert_eq!(carry.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0f32]);
        assert_eq!(stacked.r#type().data_type(), DataType::F32);
        assert_eq!(stacked.r#type().static_dimensions().unwrap(), vec![0]);
        assert!(stacked.copy_to_host().unwrap().elements::<f32>().unwrap().is_empty());
        assert_eq!(reference.read().unwrap().copy_to_host().unwrap().elements::<f32>().unwrap(), vec![3.0f32]);
    }

    #[test]
    fn test_select_kernels_uses_each_target_platform_for_composite_replacement() {
        /// Replaces a square even for an unspecified platform. Only an explicit CPU target needs its fallback.
        struct NonCpuSquareLoweringRule;

        impl LoweringRule for NonCpuSquareLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                SquareLoweringRule { platform: "cuda" }.lower(context)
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

        let program = square_composite(kernel_primal(&square_definition()).unwrap());
        let binding = cpu_binding(&[1], "ryft.test.identity", 1);
        let mesh = cpu_mesh();
        let session = Session::builder()
            .client(cpu_client(1))
            .named_composite_lowering_rule("ryft.test.square", NonCpuSquareLoweringRule)
            .build()
            .unwrap();
        let select = |platforms: &[String]| {
            select_kernels(&program, Some(&binding), platforms, session.lowering_rules(), None, || {
                KernelExecutionFacts::from_target(session.target().unwrap(), &mesh)
            })
            .unwrap()
            .unwrap()
            .into_program()
        };
        let cpu = select(&["cpu".to_owned()]);
        let both = select(&["cpu".to_owned(), "cuda".to_owned()]);
        assert_eq!(both.to_string(), cpu.to_string());
        assert_eq!(cpu.effects().classes(), EffectClasses::NONE);
        assert!(
            select_kernels(&program, None, &["cuda".to_owned()], session.lowering_rules(), None, || {
                unreachable!("a replaced fallback needs no execution facts")
            })
            .unwrap()
            .is_none(),
        );
    }

    #[test]
    fn test_select_kernels_skips_dormant_vjp_forward_region_during_reference_discharge() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let definition = differentiable_definition();
        let forward = kernel_primal(&definition).unwrap();
        let backward = identity_program(forward.output_types().into_owned());
        let (_, vjp_program) = TestContext::trace(
            |inputs: Vec<TestTracer>| {
                inputs[0].context().stage_kernel_with_vjp(&definition, &forward, &backward, &inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap();
        let program = through_reference(&vjp_program);
        let binding = cpu_binding(&[1], "ryft.test.identity", 1);
        let options = CompilationOptions::new(cpu_mesh()).with_kernel_compiler_binding(binding);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        assert_eq!(lowered.stable_hlo().matches("@ryft.test.identity").count(), 1);
        assert_eq!(lowered.invocation().reference_states().len(), 1);
        assert_eq!(lowered.invocation().reference_states()[0].source(), ReferenceSource::Input { index: 0 });
        assert_eq!(lowered.invocation().reference_states()[0].output_index(), Some(1));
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
        let mesh = cpu_mesh();
        let session = Session::builder()
            .client(client)
            .named_composite_lowering_rule(composite_name, SquareLoweringRule { platform: "cuda" })
            .build()
            .unwrap();
        let staged = StagedProgram::<Session>::stage(
            |_, _, inputs| {
                Ok(inputs[0].context().stage_kernel_with_rules(&definition, composite_rules.reference(), &inputs)?)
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
            select_kernels(&program, Some(&binding(1)), &[], &rules, None, || unreachable!(
                "execution facts should not be queried without target platforms",
            )),
            Err(KernelCallError::Invalid { message })
                if message == "kernel selection requires at least one target platform",
        ));

        // Targeting only `"cuda"` skips the fallback kernel without requiring a binding or querying execution facts,
        // even when lowered on a CPU session with no kernel compiler binding.
        assert!(
            select_kernels(&program, None, &cuda_only, &rules, None, || unreachable!(
                "execution facts should not be queried",
            ))
            .unwrap()
            .is_none(),
        );
        let lowered_cuda = session.lower_staged_program(&staged, Some(&cuda_only)).unwrap();
        assert!(lowered_cuda.stable_hlo().contains("stablehlo.multiply"));
        assert!(!lowered_cuda.stable_hlo().contains("custom_call"));
        assert!(lowered_cuda.invocation().kernel_execution_key().is_none());

        // Targeting both `"cpu"` and `"cuda"` still needs the fallback kernel on `"cpu"`, so selection demands a
        // compiler binding and selects the fallback kernel once one is provided.
        assert!(matches!(
            select_kernels(&program, None, &cpu_and_cuda, &rules, None, || unreachable!(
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
        let selected = select_kernels(&program, Some(&binding(1)), &cpu_and_cuda, &rules, None, facts)
            .unwrap()
            .unwrap()
            .into_program();
        let region = selected.instructions()[0].regions()[0];
        let body = selected.region_ref(region).unwrap();
        let [call] = body.instructions() else {
            panic!("expected one selected kernel in the composite fallback");
        };
        let Operation::CustomCall(call) = call.operation() else {
            panic!("expected a custom call");
        };
        assert_eq!(call.target_name(), "ryft.test.aot");
    }

    #[test]
    fn test_select_kernels_preserves_external_reference_order() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let selected = select_program(&through_reference(&body));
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
        assert_eq!(selected.effects().classes(), EffectClasses::single(EffectClass::OrderedState));
    }

    #[test]
    fn test_select_kernels_preserves_memory_transfers() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let Type::Array(scalar) = body.input_types()[0].clone() else {
            panic!("expected an array");
        };
        let host = scalar.with_memory(Memory::Host { pinned: true });
        let mut builder = TestBuilder::new();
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
        let selected = select_program(&program);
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
            select_kernels(&program(), None, &["fixture".to_owned()], LoweringRules::builtin(), None, facts),
            Err(KernelCallError::Invalid { message })
                if message == "kernel call has no explicitly enabled XLA compiler binding",
        ));
    }

    #[test]
    fn test_select_kernels_rejects_unselected_kernel_operation() {
        let body = kernel_primal(&differentiable_definition()).unwrap();
        let scalar = body.input_types()[0].clone();
        let add = PortableKernelOperation::<NoKernelExtension>::from(AddOperation::<ArrayType>::new());
        let add = Operation::Kernel(KernelOperation::new(add));
        let expected = KernelCallError::Invalid {
            message: format!("kernel operation `{ADD_OPERATION_NAME}` remains outside a selected kernel call"),
        };
        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar.clone());
        let doubled = builder.add_instruction(add.clone(), vec![], vec![input, input], None).unwrap()[0];
        let stray = builder.build(vec![doubled], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            select_kernels(&stray, None, &["fixture".to_owned()], LoweringRules::builtin(), None, facts).unwrap_err(),
            expected,
        );

        let mut builder = TestBuilder::new();
        let input = builder.add_input(scalar);
        let output = builder.splice_program(&body, &[input]).unwrap()[0];
        let doubled = builder.add_instruction(add, vec![], vec![output, output], None).unwrap()[0];
        let program = builder.build(vec![doubled], vec![Placeholder], vec![Placeholder]).unwrap();
        let binding = binding(1);
        let select = |program: &FlatProgram<Session>| {
            select_kernels(program, Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
        };
        assert_eq!(select(&program).unwrap_err(), expected);
        assert_eq!(select(&scan_program(&program, 1)).unwrap_err(), expected);
        assert!(
            select_kernels(
                &scan_program(&program, 0),
                None,
                &["fixture".to_owned()],
                LoweringRules::builtin(),
                None,
                || { unreachable!("an omitted scan body needs no execution facts") }
            )
            .unwrap()
            .is_none(),
        );
    }

    #[test]
    fn test_select_kernels_admission_failure() {
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Unavailable,
            1,
            KernelSchedule::default(),
            Adapter::new("ryft.test.selected"),
            1,
        )
        .unwrap();
        assert!(matches!(
            select_kernels(&program(), Some(&binding), &["fixture".to_owned()], LoweringRules::builtin(), None, facts),
            Err(KernelCallError::Compiler(error))
                if error.to_string() == "kernel compiler is unavailable: fixture target unavailable",
        ));
    }

    /// Returns the same operation as the direct call in [`repeated_roots`] through two inline helpers.
    #[ryft_macros::kernel(crate = "ryft_kernels", inline)]
    fn inner_root(value: &Array) -> Array {
        value.sqrt()
    }

    /// Provides a second call site for the diagnostic to retain.
    #[ryft_macros::kernel(crate = "ryft_kernels", inline)]
    fn outer_root(value: &Array) -> Array {
        inner_root(value)
    }

    /// The fixture compiler admits the direct square root and rejects the second one.
    #[ryft_macros::kernel(crate = "ryft_kernels")]
    fn repeated_roots(
        #[input(data_type = F32, rank = 0)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let first = input.load().sqrt();
        let second = outer_root(first);
        output.store(second);
    }

    #[test]
    fn test_select_kernels_instruction_location() {
        let definition = repeated_roots::definition(&ArrayType::scalar(DataType::F32)).unwrap();
        let batched = definition.batched(2, &[Some(0), Some(0)], 2).unwrap();
        let binding = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            Compiler::REJECT_INSTRUCTION,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            2,
        )
        .unwrap();
        for definition in [&definition, &batched] {
            let body = definition.body().entry_region_ref();
            let id = InstructionId::new(body.id(), 2);
            let expected = body.instructions()[2].provenance();
            assert_ne!(expected, body.instructions()[1].provenance());
            let program = kernel_primal(definition).unwrap();
            let error = select_kernels(
                &program,
                Some(&binding),
                &["fixture".to_owned()],
                LoweringRules::builtin(),
                None,
                facts,
            )
            .unwrap_err();
            let KernelCallError::Compiler(cause) = &error else { panic!("{error:?}") };
            let Some(KernelCompilationError::Unsupported {
                owner,
                operation: "sqrt",
                requested,
                capability,
                location: Some(location),
                source: Some(source),
            }) = cause.downcast_ref::<KernelCompilationError<io::Error>>()
            else {
                panic!("{cause:?}")
            };
            assert_eq!(owner, "fixture");
            assert_eq!(requested, "exact arithmetic");
            assert_eq!(capability, "native arithmetic");
            assert_eq!(location.instruction(), id);
            assert_eq!(location.provenance(), expected);
            assert_eq!(source.to_string(), "fixture instruction rejected");
            assert_eq!(error.source().unwrap().source().unwrap().to_string(), source.to_string());
            assert!(error.to_string().contains(&expected.to_string()));
            assert_eq!(expected.to_string().matches(file!()).count(), 3);
        }
    }

    #[test]
    fn test_select_kernels_compiler_failure_does_not_poison_later_selection() {
        let program = program();
        let original = program.to_string();
        let failing = KernelCompilerBinding::new(
            Compiler,
            FixtureTarget::Available,
            u32::MAX,
            KernelSchedule::default(),
            Adapter::new("fixture"),
            1,
        )
        .unwrap();
        let successful = binding(1);
        let failure =
            select_kernels(&program, Some(&failing), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err();
        assert!(matches!(&failure, KernelCallError::Compiler(error) if error.to_string() == "fixture compiler failed"));
        assert_eq!(failure.source().unwrap().to_string(), "fixture compiler failed");
        assert_eq!(program.to_string(), original);
        let first =
            select_kernels(&program, Some(&successful), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
        let second =
            select_kernels(&program, Some(&successful), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap()
                .unwrap()
                .into_program();
        assert_eq!(first.to_string(), SELECTED_IDENTITY);
        assert_eq!(second.to_string(), first.to_string());
        assert!(first.effects().classes().is_empty());
    }

    #[test]
    fn test_select_kernels_revalidates_current_body_effects() {
        let program = program();
        let body = program.instructions()[0].regions()[0];
        let regions = program
            .regions()
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let mut instructions = region.instructions().to_vec();
                if RegionId::new(index) == body {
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
        assert_eq!(
            select_kernels(&changed, Some(&binding(1)), &["fixture".to_owned()], LoweringRules::builtin(), None, facts)
                .unwrap_err(),
            KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo },
        );
    }

    #[test]
    fn test_definition_from_body() {
        let definition = definition();
        let restored = restored_definition();
        assert_eq!(restored.semantic_key().unwrap(), definition.semantic_key().unwrap());
        assert_eq!(restored.body().to_string(), definition.body().to_string());
        assert_eq!(restored.body().effects().classes(), definition.body().effects().classes());
    }

    #[test]
    fn test_definition_from_body_rejects_unreconstructible_operations() {
        let definition = definition();
        let mut builder = TestBuilder::new();
        let reference = builder.add_input(definition.operation().body_input_types()[0].clone());
        let read = PortableKernelOperation::<NoKernelExtension>::from(ReferenceReadOperation::<
            ArrayType,
            Type,
            ArrayReferenceTransform,
        >::new());
        let value = builder
            .add_instruction(Operation::Kernel(KernelOperation::new(read)), vec![], vec![reference], None)
            .unwrap()[0];
        let sum = builder
            .add_instruction(ArrayOperation::Add(AddOperation::<ArrayType>::new()), vec![], vec![value, value], None)
            .unwrap()[0];
        let write = PortableKernelOperation::<NoKernelExtension>::from(ReferenceWriteOperation::<
            ArrayType,
            Type,
            ArrayReferenceTransform,
        >::new());
        builder
            .add_instruction(Operation::Kernel(KernelOperation::new(write)), vec![], vec![reference, sum], None)
            .unwrap();
        let body = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![]).unwrap();
        assert_eq!(
            definition_from_body(definition.operation(), body.entry_region_ref()).unwrap_err(),
            KernelError::Program(ProgramError::MalformedProgram(format!(
                "operation `{ADD_OPERATION_NAME}` of the XLA family has no kernel reconstruction",
            ))),
        );
    }
}
