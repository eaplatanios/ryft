use std::collections::BTreeSet;
use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::types::dimensions::{DimensionComparison, DimensionRefinementFact};
use crate::arrays::{
    Array, ArrayAddressing, ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrBatch,
    ArrayIrBatchingPolicy, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayType, ArrayTypeRefinements, Dimension,
    DimensionMemberType, DimensionRefinements, DimensionType, DimensionValue, Layout, LinearResiduals, MeshAxisType,
    SerializedArrayType, Shape, Sharding, ShardingDimension, StridedLayout, TiledLayout,
};
use crate::axes::Axis;
use crate::batching::{BatchAxis, BatchableOperation, BatchingContext, BatchingDriver, BatchingError};
use crate::contexts::{Context, ContextProjection, Domain, StagingContext};
use crate::differentiation::elementwise::{reduce_broadcast_cotangent, unalign_broadcast_cotangent};
use crate::differentiation::{
    DifferentiableType, DifferentiationDual, DifferentiationError, TransposableOperation, TranspositionContext,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{check_count, impl_differentiable_operation, impl_reference_dischargeable_operation};
use crate::operations::Capability;
use crate::operations::arithmetic::AddOperation;
use crate::operations::collectives::parallel_reduce::ParallelReduceOperation;
use crate::operations::collectives::parallel_vary::ParallelVaryOperation;
use crate::operations::constants::constant::{ConstantOperation, DimensionConstant};
use crate::operations::constants::zero::ZeroOperation;
use crate::operations::constants::zero_like::ZeroLikeOperation;
use crate::operations::differentiation::linear_call::LinearCallOperation;
use crate::operations::dimensions::dimension_size::{DimensionSize, DimensionSizeOperation};
use crate::operations::manipulation::conversions::{ConvertElementType, ConvertElementTypeOperation};
use crate::operations::manipulation::reshaping::{DynamicReshapeOperation, Reshape, ReshapeOperation};
use crate::operations::manipulation::transposition::{Transpose, TransposeOperation};
use crate::operations::reductions::{Reduce, ReduceOperation, ReductionKind};
use crate::operations::sharding::reshard::{Reshard, ReshardOperation};
use crate::partial::{
    PartialEvaluationContext, PartialEvaluationDriver, PartialEvaluationValue, PartiallyEvaluatableOperation,
};
use crate::programs::serialization::{
    SerializationDecoder, SerializationEncoder, SerializationError, deserialize_bounded_records,
};
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, OperationProjection, OperationProvider, ProgramError, RegionInterface,
    Type, TypeError, TypeIdentityPosition, TypeIdentityRenaming, Typed, Value, ValueDomainDispatch, ValueProjection,
};
use crate::tracing::{NestedTracingContext, Tracer, TracingContext};

/// Canonical operation name shared by [`BroadcastOperation`] and [`DynamicBroadcastOperation`].
pub const BROADCAST_OPERATION_NAME: &str = "broadcast";

/// [`Operation`] that performs general N-dimensional broadcasting over the homogeneous array language.
///
/// This is the member-family broadcast primitive: the complete output shape is carried by the [`ArrayType`] metadata
/// stored in the operation payload, so the operation has exactly one input and no explicit extent edges. It and
/// [`ReshapeOperation`] form the homogeneous baseline that [`ProjectedContext`](crate::ProjectedContext) serves,
/// which is why transform rules for mixed operations can delegate to them once input shapes are resolved.
/// Refer to the documentation of [`Broadcast`] for the underlying resolved-shape contract.
///
/// Programs that need first-class dynamic extents stage [`DynamicBroadcastOperation`] instead, which takes one explicit
/// first-class dimension input per output axis.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BroadcastOperation {
    /// Output [`ArrayType`].
    output_type: ArrayType,

    /// Vector that contains, for each input axis `i`, the output axis that it maps to.
    output_axes: Vec<usize>,
}

impl BroadcastOperation {
    /// Creates a new [`BroadcastOperation`] with the supplied output type and output axes.
    #[inline]
    pub fn new(output_type: ArrayType, output_axes: Vec<usize>) -> Self {
        Self { output_type, output_axes }
    }

    /// Returns the output [`ArrayType`] of this [`BroadcastOperation`].
    #[inline]
    pub fn output_type(&self) -> &ArrayType {
        &self.output_type
    }

    /// Returns the output axes of this [`BroadcastOperation`]. The resulting slice contains, for each input axis, the
    /// output axis that it maps to.
    #[inline]
    pub fn output_axes(&self) -> &[usize] {
        self.output_axes.as_slice()
    }

    /// Encodes this [`BroadcastOperation`] into its [`SerializedBroadcastOperation`] wire representation using
    /// `encoder`.
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedBroadcastOperation, SerializationError> {
        encoder.reserve_records(self.output_axes.len())?;
        Ok(SerializedBroadcastOperation {
            output_type: Box::new(self.output_type.encode(encoder)?),
            output_axes: self.output_axes.clone(),
        })
    }

    /// Reconstructs and validates a [`BroadcastOperation`] from its `wire` representation using `decoder`.
    pub(crate) fn decode(
        wire: SerializedBroadcastOperation,
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        decoder.reserve_records(wire.output_axes.len())?;
        Ok(Self::new(ArrayType::decode(*wire.output_type, decoder)?, wire.output_axes))
    }
}

impl Display for BroadcastOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for BroadcastOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        BROADCAST_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        match input_types[0].broadcast(self.output_type.clone(), self.output_axes.as_slice()) {
            Ok(output_type) => Ok(vec![output_type]),
            Err(ProgramError::Type(error)) => Err(error),
            Err(error) => Err(TypeError::invalid(error.to_string())),
        }
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<ArrayType as Type>::Identity>,
    ) -> Result<Self, TypeError> {
        Ok(Self { output_type: self.output_type.rename_identities(renaming)?, output_axes: self.output_axes.clone() })
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("output_type", &self.output_type)?;
            operation.field("output_axes", format_args!("{:?}", self.output_axes))
        })
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for BroadcastOperation
where
    C::Value: Broadcast,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        // In a validated homogeneous broadcast, every dynamic output axis maps the identical input dimension.
        // Replay may refine that input to a concrete extent (including one), so recover that extent without
        // inventing a replication count for an unmapped axis or changing a still-symbolic input.
        check_count!("input", inputs, 1, ProgramError);
        let input_type = inputs[0].r#type();
        let mut dimensions = self.output_type.shape().dimensions().to_vec();
        for (input_axis, &output_axis) in self.output_axes().iter().enumerate() {
            if let (Some(Dimension::Static(extent)), Some(dimension @ Dimension::Dynamic(_))) =
                (input_type.shape().dimensions().get(input_axis), dimensions.get_mut(output_axis))
            {
                *dimension = Dimension::Static(*extent);
            }
        }
        let output_type = self.output_type.clone().with_shape(Shape::new(dimensions));
        let mut refinements = DimensionRefinements::default();
        ArrayTypeRefinements::refinement_facts(&self.output_type, &output_type, DimensionComparison::Refinement)
            .try_for_each(|refinement_fact| match refinement_fact? {
                DimensionRefinementFact::Declared(variable, extent) => {
                    refinements.record_declared_extent(variable, extent)
                }
                DimensionRefinementFact::Actual(..) | DimensionRefinementFact::Correspondence(..) => Ok(()),
            })?;
        Ok(vec![inputs[0].broadcast(output_type, self.output_axes())?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<BroadcastOperation>>> PartiallyEvaluatableOperation<C>
    for BroadcastOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for BroadcastOperation
where
    C::Value: Broadcast,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        _context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        check_count!("input", inputs, 1, ProgramError);
        self.infer_output_types(&[inputs[0].unbatched_type()], &[])?;
        match inputs[0].batch_axis_position() {
            None => {
                // A replicated input has no mapped axis to lift, so the original broadcast remains replicated.
                let output_value = inputs[0].value().broadcast(self.output_type().clone(), self.output_axes())?;
                Ok(vec![ArrayBatch::replicated(output_value)])
            }
            Some(batch_axis) => {
                // Insert the mapped axis at the same physical output position and shift every existing broadcast-axis
                // mapping at or after that position around it. Inserting the dimension drops an explicit layout, so
                // an explicit output layout is lifted across the new axis separately.
                let axis_size = inputs[0].batch_size()?.unwrap();
                let mut output_type =
                    self.output_type().with_inserted_dimension(batch_axis, Dimension::Static(axis_size))?;
                if let Some(layout) = self.output_type().layout() {
                    output_type = output_type.with_layout(lift_broadcast_output_layout(
                        layout,
                        self.output_type(),
                        batch_axis,
                        axis_size,
                    )?);
                }
                let mut output_axes = self
                    .output_axes()
                    .iter()
                    .map(|&output_axis| if output_axis >= batch_axis { output_axis + 1 } else { output_axis })
                    .collect::<Vec<_>>();
                output_axes.insert(batch_axis, batch_axis);
                let axis_sharding = ArrayBatch::sharding_for_inputs(inputs)?;
                let output_sharding = self.output_type().sharding().cloned();
                let input_mesh = inputs[0].r#type().sharding().map(|sharding| sharding.mesh().clone());
                let output_sharding = match (output_sharding, input_mesh) {
                    (Some(sharding), _) => Some(sharding),
                    (None, Some(mesh)) if !matches!(&axis_sharding, ShardingDimension::Replicated) => {
                        Some(Sharding::replicated(mesh, self.output_type().rank()))
                    }
                    (None, _) => None,
                };
                let output_sharding =
                    output_sharding.map(|sharding| sharding.batched(batch_axis, axis_sharding)).transpose()?;
                output_type = output_type
                    .with_sharding(output_sharding)
                    .map_err(|error| TypeError::invalid(error.to_string()))?;
                Ok(vec![ArrayBatch::new(
                    inputs[0].value().broadcast(output_type, output_axes.as_slice())?,
                    BatchAxis::from_position(batch_axis),
                )?])
            }
        }
    }
}

impl_differentiable_operation! {
    BroadcastOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType, Operation: From<BroadcastOperation>>,
        C::Value: Broadcast,
    {
        |operation, _context, _driver, inputs| {
            // Forward mode differentiation rule for `BroadcastOperation`. Broadcasting is structural-linear, and so the
            // tangent follows the same axis mapping as the primal. A structural-zero input tangent remains structural
            // and acquires the primal output's tangent type.
            check_count!("input", inputs, 1, ProgramError);
            let primal =
                inputs[0].primal().broadcast(operation.output_type().clone(), operation.output_axes())?;
            let tangent_type = primal.r#type().tangent()?;
            let tangent = match inputs[0].tangent() {
                MaybeZero::Zero(_) => MaybeZero::Zero(tangent_type),
                MaybeZero::Value(tangent) => {
                    MaybeZero::Value(tangent.broadcast(tangent_type, operation.output_axes())?)
                }
            };
            Ok(vec![DifferentiationDual::new(primal, tangent)?])
        }
    },
    transpose<V, O>
    where
        V: Value<Type = ArrayType>,
        O: Operation<Type = ArrayType>
            + From<ZeroOperation<ArrayType>>
            + From<ZeroLikeOperation<ArrayType>>
            + From<AddOperation<ArrayType>>
            + From<ConvertElementTypeOperation<ArrayType>>
            + From<TransposeOperation>
            + From<ReshapeOperation>
            + From<BroadcastOperation>
            + From<ReduceOperation>
            + From<ReshardOperation>
            + OperationProvider<ArrayType, BroadcastOperation, Operation = O>
            + OperationProvider<ArrayType, ParallelReduceOperation, Operation = O>
            + OperationProvider<ArrayType, ParallelVaryOperation, Operation = O>,
    {
        |operation, context, _driver, inputs, outputs, accumulators| {
            // Transposition rule for `BroadcastOperation`. The pullback of a broadcast is a sum reduction over the
            // output axis the input was replicated along (i.e., the axes of the target type that are not named in
            // `output_axes`, plus the mapped axes whose input extent is `1` stretched to a larger target extent).
            // After the reduction, the surviving axes are reordered into input-axis order when `output_axes` is not
            // monotonically increasing, and stretched unit axes are restored with a reshape so the cotangent matches
            // the input type exactly. A broadcast that places an invariant input along a manual mesh axis additionally
            // sums the contributions of the devices along that axis. Symbolic-zero cotangents propagate unchanged, and
            // an input with no cotangent space receives the structural zero of that space.
            check_count!("input", inputs, 1, ProgramError);
            check_count!("output", outputs, 1, ProgramError);
            check_count!("accumulator", accumulators, 1, DifferentiationError);
            let input_cotangent_type = inputs[0].r#type().cotangent()?;
            if input_cotangent_type.is_zero_space() {
                return Ok(());
            }
            let MaybeZero::Value(cotangent) = &outputs[0] else {
                return Ok(());
            };
            let contribution = MaybeZero::Value(transpose_broadcast_cotangent(
                context,
                cotangent,
                &input_cotangent_type,
                operation.output_axes(),
            )?);
            accumulators[0].accumulate(context, contribution)?;
            Ok(())
        }
    },
}

// Any operation family that contains `BroadcastOperation` can provide it on request. Families that cannot stage a
// broadcast override this with an implementation that returns `ProgramError::UnsupportedOperation`. The `ParallelVary`
// capability requests broadcasts this way to attach a mesh placement to unsharded inputs.
impl<O: Operation<Type = ArrayType> + From<BroadcastOperation>> OperationProvider<ArrayType, BroadcastOperation> for O {
    type Operation = Self;

    #[inline]
    fn provide(request: BroadcastOperation, input_types: &[&ArrayType]) -> Result<Self, ProgramError> {
        check_count!("input", input_types, 1, ProgramError);
        Ok(Self::from(request))
    }
}

/// Wire representation of a [`BroadcastOperation`]. [`BroadcastOperation`] uses [`SerializedBroadcastOperation`]
/// rather than deriving [`Serialize`] and [`Deserialize`] directly because its [`ArrayType`] output resolves symbolic
/// [`DimensionVariable`](crate::DimensionVariable)s through the shared [`SerializationEncoder`] and
/// [`SerializationDecoder`] identity table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedBroadcastOperation {
    /// Serialized output [`ArrayType`].
    output_type: Box<SerializedArrayType>,

    /// Output axis of each input axis.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    output_axes: Vec<usize>,
}

/// Replicates an array along new axes or expands axes of size one to a requested output shape. Input axis `i` maps to
/// output axis `output_axes[i]`. The axes need not stay in increasing order, but each input axis must map to a distinct
/// output axis. A mapped extent must equal its input extent or expand a static size-one axis to a static size. New axes
/// must have static sizes. An existing dynamic extent can pass through unchanged; replication into a dynamic extent
/// requires [`DynamicBroadcast`] so that its size is available as a value.
///
/// Broadcasting preserves the element [`DataType`](crate::DataType) and [`Memory`](crate::Memory) space. The primitive
/// accepts the complete output [`ArrayType`], including its [`Layout`] and [`Sharding`]. The convenience functions
/// infer output sharding from the input axis mapping and clear the physical layout when the shape changes, since
/// replication does not determine an output storage layout. An identity broadcast with unchanged metadata passes
/// the input through unchanged.
///
/// [`Broadcast`] fills the same role for [`BroadcastOperation`] that [`std::ops::Add`] and [`std::ops::Neg`] fill for
/// their corresponding arithmetic [`Operation`]s. It also operates on [`ArrayType`] to validate output shapes without
/// computing array values. The output shape is stored in the operation rather than supplied through dimension inputs,
/// allowing mixed-operation transform rules to use this capability once their input extents have been resolved.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Examples
///
/// ```rust
/// # use ryft_core::{Array, Broadcast, ProgramError, StaticShape};
/// # fn main() -> Result<(), ProgramError> {
/// // Shapes: input [3] -> output [2, 3] for both broadcast calls below.
/// let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
/// let output = input.broadcast_to(StaticShape::new(vec![2, 3]))?;
/// assert_eq!(output.to_f64s(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
/// assert_eq!(input.broadcast_leading([2])?, output);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Broadcast<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Replicates or reorders the axes of `self` into the supplied output type. Mapped axes must have equal extents,
    /// except that a static input extent of one may expand to any static output extent, including zero. Unmapped output
    /// axes replicate the entire input and must have static extents. Invalid mappings, incompatible extents, or a
    /// change of element type or memory space yield a [`TypeError`].
    ///
    /// # Parameters
    ///
    ///   - `output_type`: Complete result type, including shape, layout, sharding, and memory space. Its element type
    ///     and memory space must match the input. Use [`Broadcast::broadcast_to`] to infer this metadata from a shape.
    ///   - `output_axes`: Output axis receiving each input axis, in input-axis order. There must be exactly one entry
    ///     per input axis, with distinct values in `0..output_type.rank()`. Axes absent from this mapping are new axes.
    fn broadcast(&self, output_type: ArrayType, output_axes: &[usize]) -> Result<Self, ProgramError>;

    /// Broadcasts `self` to a shape by aligning input axes with the trailing output axes. Each aligned extent must
    /// match or expand a static size-one input extent. A smaller output rank or an incompatible extent yields a
    /// [`TypeError`]. Element type and memory space are preserved; input sharding follows the aligned axes and new
    /// leading axes are replicated. An unchanged shape returns the input with its existing layout.
    ///
    /// # Parameters
    ///
    ///   - `output_shape`: Desired result shape. For example, broadcasting `[3]` to `[2, 3]` repeats the input as two
    ///     rows. Dynamic extents may only preserve identical input extents; use
    ///     [`DynamicBroadcast::dynamic_broadcast_to`] when a replication count is supplied by a dimension value.
    #[inline]
    fn broadcast_to<S: Into<Shape>>(&self, output_shape: S) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        self.broadcast_to_with_output_sharding(output_shape, None)
    }

    /// Broadcasts to `output_shape` with trailing-axis alignment and an optional complete output sharding. Shape,
    /// element type, memory, and layout behavior follow [`Self::broadcast_to`]. An explicit sharding is applied even
    /// when the shape is unchanged. Invalid sharding ranks return a [`TypeError`].
    ///
    /// # Parameters
    ///
    ///   - `output_shape`: Desired result shape, including unchanged trailing input dimensions.
    ///   - `output_sharding`: Requested result [`Sharding`]. `None` maps the input sharding onto the aligned axes and
    ///     replicates new axes; it does not remove existing sharding. `Some(sharding)` replaces that inferred result.
    fn broadcast_to_with_output_sharding<S: Into<Shape>>(
        &self,
        output_shape: S,
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        let input_type = self.r#type();
        let input_type = input_type.as_array_type()?;
        let output_shape = output_shape.into();
        let offset = output_shape.rank().checked_sub(input_type.rank()).ok_or_else(|| {
            TypeError::invalid(format!(
                "cannot broadcast rank-{} input to {} output dimensions",
                input_type.rank(),
                output_shape.rank(),
            ))
        })?;
        let output_axes = (offset..output_shape.rank()).collect::<Vec<_>>();
        let output_sharding = match output_sharding {
            Some(sharding) => Some(sharding),
            None => input_type
                .sharding()
                .map(|sharding| sharding.with_broadcasted_dimensions(output_shape.rank(), &output_axes))
                .transpose()
                .map_err(|error| TypeError::invalid(error.to_string()))?,
        };
        let output_type = if input_type.shape() == &output_shape {
            input_type.clone()
        } else {
            ArrayType::new(input_type.data_type(), output_shape).with_memory(input_type.memory())
        }
        .with_sharding(output_sharding)
        .map_err(|error| TypeError::invalid(error.to_string()))?;
        self.broadcast(output_type, &output_axes)
    }

    /// Replicates `self` along new leading axes, preserving all existing axes and their extents. This is equivalent to
    /// [`Broadcast::broadcast_to`] with the leading shape followed by the input shape. An empty leading shape leaves
    /// the input unchanged. New axes have replicated sharding; existing sharding follows the shifted axes.
    ///
    /// # Parameters
    ///
    ///   - `leading_shape`: Sizes of the axes to prepend, in output-axis order. For example, prepending `[2, 4]` to a
    ///     vector of size three produces shape `[2, 4, 3]`. These sizes must be static; use
    ///     [`DynamicBroadcast::dynamic_broadcast_leading`] for leading dimensions supplied as values.
    #[inline]
    fn broadcast_leading<S: Into<Vec<usize>>>(&self, leading_shape: S) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        self.broadcast_leading_with_output_sharding(leading_shape, None)
    }

    /// Prepends static replication axes with an optional complete output sharding. Existing extents remain unchanged,
    /// and an empty leading shape can still change the sharding. Other semantics follow [`Self::broadcast_leading`].
    ///
    /// # Parameters
    ///
    ///   - `leading_shape`: Sizes of the new leading axes, in output-axis order.
    ///   - `output_sharding`: Distribution for the full result rank, including existing axes. `None` preserves mapped
    ///     input sharding and replicates the new axes, as in [`Self::broadcast_to_with_output_sharding`].
    fn broadcast_leading_with_output_sharding<S: Into<Vec<usize>>>(
        &self,
        leading_shape: S,
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        let mut dimensions = leading_shape.into().into_iter().map(Dimension::Static).collect::<Vec<_>>();
        dimensions.extend_from_slice(self.r#type().as_array_type()?.shape().dimensions());
        self.broadcast_to_with_output_sharding(Shape::new(dimensions), output_sharding)
    }

    /// Broadcasts every input to their common shape, preserving input order and each input's element type and memory
    /// space. Only shapes are combined: this function performs no numeric promotion. Each result's layout and sharding
    /// follow [`Self::broadcast_to`]. Empty input returns an empty vector, and incompatible shapes return a
    /// [`TypeError`].
    ///
    /// # Example
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayType, Broadcast, DataType, ProgramError};
    /// // Shapes: inputs [2, 1] and [3] -> outputs [2, 3] and [2, 3].
    /// let inputs = [
    ///     Array::from_elements(ArrayType::new_static(DataType::I32, [2, 1]), &[1_i32, 2])?,
    ///     Array::from_elements(ArrayType::new_static(DataType::F32, [3]), &[3_f32, 4.0, 5.0])?,
    /// ];
    /// let outputs = Array::broadcast_arrays(&inputs)?;
    /// assert_eq!(outputs[0].elements::<i32>()?, vec![1, 1, 1, 2, 2, 2]);
    /// assert_eq!(outputs[1].elements::<f32>()?, vec![3.0, 4.0, 5.0, 3.0, 4.0, 5.0]);
    /// # Ok::<(), ProgramError>(())
    /// ```
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Values to align by their trailing axes. Dimension sizes must match or expand a size-one axis. Use
    ///     [`DynamicBroadcast::dynamic_broadcast_arrays`] when replication needs runtime dimension values.
    fn broadcast_arrays(inputs: &[Self]) -> Result<Vec<Self>, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let shapes = inputs
            .iter()
            .map(|input| Ok(input.r#type().as_array_type()?.shape().clone()))
            .collect::<Result<Vec<_>, TypeError>>()?;
        let output_shape: Shape = crate::arrays::Broadcastable::broadcasted(&shapes)
            .map_err(|error| TypeError::invalid(error.to_string()))?;
        inputs.iter().map(|input| input.broadcast_to(output_shape.clone())).collect()
    }
}

impl Broadcast for ArrayType {
    fn broadcast(&self, output_type: ArrayType, output_axes: &[usize]) -> Result<ArrayType, ProgramError> {
        if self.data_type() != output_type.data_type() {
            return Err(TypeError::invalid(format!(
                "broadcasting input data type `{}` does not match output data type `{}`",
                self.data_type(),
                output_type.data_type(),
            ))
            .into());
        }

        if self.memory() != output_type.memory() {
            return Err(TypeError::invalid(format!(
                "broadcasting input memory {} does not match output memory {}",
                self.memory(),
                output_type.memory(),
            ))
            .into());
        }

        // Global dimension placement can introduce variation through physical ownership. A variation transition
        // without a placement change requires its own operation so transposition sees its collective adjoint.
        validate_broadcast_manual_state(self.sharding(), output_type.sharding())?;

        let input_rank = self.rank();
        let output_rank = output_type.rank();
        let seen = validate_broadcast_output_axes(input_rank, output_rank, output_axes)?;
        for (input_axis, &output_axis) in output_axes.iter().enumerate() {
            let input_dimension = self.dimension(input_axis);
            let output_dimension = output_type.dimension(output_axis);
            match (input_dimension, output_dimension.clone()) {
                (input_dimension, output_dimension) if input_dimension == output_dimension => {
                    // Identical sizes always map through, including identical dynamic sizes.
                }
                (Dimension::Static(size), Dimension::Dynamic(variable))
                | (Dimension::Dynamic(variable), Dimension::Static(size))
                    if variable.bounds() == Dimension::Static(size).bounds() =>
                {
                    // A singleton dynamic bound proves the same extent in either direction, including when the
                    // transpose restores the original static input type from an exact dynamic output dimension.
                }
                (Dimension::Static(1), Dimension::Static(_)) => {
                    // A static size-1 input dimension is replicated to match any static output extent.
                }
                (Dimension::Static(1), Dimension::Dynamic(_)) => {
                    // Expanding a static size-1 input dimension into a dynamic output dimension is unsupported
                    // because the replication count is unknown.
                    return Err(TypeError::invalid(format!(
                        "broadcasting cannot expand input axis {} of size 1 into dynamic output size {}",
                        input_axis, output_dimension,
                    ))
                    .into());
                }
                (Dimension::Static(input_size), Dimension::Static(output_size)) => {
                    return Err(TypeError::invalid(format!(
                        "broadcasting input axis {} has size {}, which is neither {} nor 1",
                        input_axis, input_size, output_size,
                    ))
                    .into());
                }
                (input_dimension, output_dimension) => {
                    // All remaining combinations pair a dynamic size with a mismatched size on the other side.
                    return Err(TypeError::invalid(format!(
                        "broadcasting input axis {input_axis} has size {input_dimension} but the output has size \
                            {output_dimension}; a dynamic dimension only broadcasts to an identical dynamic dimension",
                    ))
                    .into());
                }
            }
        }

        // Output axes that no input axis maps to replicate the input along that axis, which requires a known
        // replication count and is therefore unsupported for dynamic output dimensions.
        for (output_axis, mapped) in seen.iter().enumerate() {
            let output_dimension = output_type.dimension(output_axis);
            if !mapped && matches!(output_dimension, Dimension::Dynamic(_)) {
                return Err(TypeError::invalid(format!(
                    "broadcasting cannot replicate the input into unmapped dynamic output axis {} of size {}",
                    output_axis, output_dimension,
                ))
                .into());
            }
        }

        // A layout describes each shard of the output, so it is validated against the shards that its sharding
        // determines, as every type rule that requests or keeps a layout validates it.
        if let Some(layout) = output_type.layout() {
            output_type.validate_shard_layout(layout, output_type.sharding(), false)?;
        }

        Ok(output_type)
    }
}

impl Broadcast for Array {
    fn broadcast(&self, output_type: ArrayType, output_axes: &[usize]) -> Result<Self, ProgramError> {
        let r#type = self.r#type().broadcast(output_type, output_axes)?;
        let Some(target_shape) = r#type.static_shape() else {
            return Err(TypeError::invalid(format!(
                "cannot materialize a value of dynamically sized type `{}`",
                r#type
            ))
            .into());
        };

        if &r#type == self.r#type().as_ref() && output_axes.iter().copied().eq(0..r#type.rank()) {
            return Ok(self.clone());
        }

        let input_shape = self.r#type().static_shape().unwrap();
        let input_rank = input_shape.rank();
        let target_rank = target_shape.rank();
        let output_count = Self::element_count(&r#type)?;
        let input_addressing = ArrayAddressing::new(self.r#type().into_owned())?;
        let output_addressing = ArrayAddressing::new(r#type.clone())?;
        let mut bytes = output_addressing.allocate_storage()?;

        // Structural-zero elements need no storage, regardless of the logical replication count.
        if bytes.is_empty() {
            return Ok(Self::new_unchecked(r#type, Arc::new(bytes)));
        }

        // Traverse output coordinates in logical order. Singleton input axes always read coordinate zero, while
        // every other input axis reads its mapped output coordinate. Addressing handles both physical layouts, and
        // byte copies preserve exact encodings even for complex and low-precision elements.
        let mut target_index = vec![0usize; target_rank];
        let mut input_index = vec![0usize; input_rank];
        for output_flat in 0..output_count {
            for input_axis in 0..input_rank {
                let target_axis = output_axes[input_axis];
                input_index[input_axis] = if input_shape[input_axis] == 1 { 0 } else { target_index[target_axis] };
            }
            bytes[output_addressing.byte_range_for_flat_index(output_flat)]
                .copy_from_slice(&self.storage_bytes()[input_addressing.byte_range_unchecked(&input_index)]);
            output_addressing.advance_index(&mut target_index);
        }

        Ok(Self::new_unchecked(r#type, Arc::new(bytes)))
    }
}

impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Type = ArrayType, Operation: From<BroadcastOperation>>,
        >,
> Broadcast<ArrayType> for V
{
    #[inline]
    fn broadcast(&self, output_type: ArrayType, output_axes: &[usize]) -> Result<Self, ProgramError> {
        let output_type = self.r#type().broadcast(output_type, output_axes)?;
        if self.r#type().as_ref() == &output_type && output_axes.iter().copied().eq(0..output_type.rank()) {
            return Ok(self.clone());
        }
        let mut outputs = self.domain().bind(
            BroadcastOperation::new(output_type, output_axes.to_vec()),
            Vec::new(),
            std::slice::from_ref(self),
        )?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Canonical operation name for [`BroadcastLikeOperation`].
pub const BROADCAST_LIKE_OPERATION_NAME: &str = "broadcast_like";

/// [`Operation`] that broadcasts its first input to the shape of its second input, which is the exemplar. It is the
/// counterpart of [`BroadcastOperation`] for output shapes that are only known when the program runs. The exemplar
/// stays an input, so the extents of its dynamic dimensions are read at execution time and the broadcast may replicate
/// its first input along them, while the element values of the exemplar never affect the result. Refer to
/// [`BroadcastLike`] for the value-level contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BroadcastLikeOperation {
    /// Vector that contains, for each axis of the broadcast input, the axis of the exemplar that it maps to.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    output_axes: Vec<usize>,
}

impl BroadcastLikeOperation {
    /// Creates a new [`BroadcastLikeOperation`] with the supplied output axes.
    #[inline]
    pub fn new(output_axes: Vec<usize>) -> Self {
        Self { output_axes }
    }

    /// Returns the output axes of this [`BroadcastLikeOperation`]. The resulting slice contains, for each axis of the
    /// broadcast input, the axis of the exemplar that it maps to.
    #[inline]
    pub fn output_axes(&self) -> &[usize] {
        self.output_axes.as_slice()
    }
}

impl Display for BroadcastLikeOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for BroadcastLikeOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        BROADCAST_LIKE_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 2, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        Ok(vec![infer_broadcast_like_output_type(&input_types[0], &input_types[1], self.output_axes())?])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?
            .bracketed(|operation| operation.field("output_axes", format_args!("{:?}", self.output_axes)))
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for BroadcastLikeOperation
where
    C::Value: BroadcastLike,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 2, ProgramError);
        Ok(vec![inputs[0].broadcast_like(&inputs[1], self.output_axes())?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<BroadcastLikeOperation>>> PartiallyEvaluatableOperation<C>
    for BroadcastLikeOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for BroadcastLikeOperation
where
    C::Value: BroadcastLike,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        check_count!("input", inputs, 2, ProgramError);
        let (value, exemplar) = (&inputs[0], &inputs[1]);
        self.infer_output_types(&[value.unbatched_type(), exemplar.unbatched_type()], &[])?;
        if value.batch_axis().is_replicated() && exemplar.batch_axis().is_replicated() {
            // Neither input has a mapped axis to lift, so the original broadcast remains replicated.
            let output = value.value().broadcast_like(exemplar.value(), self.output_axes())?;
            return Ok(vec![ArrayBatch::replicated(output)]);
        }

        // The output is mapped at the batch axis of the exemplar, which supplies the output shape. A replicated
        // exemplar next to a mapped broadcast input has no such axis, so it is materialized across the mapped extent
        // at the leading position.
        let exemplar = match exemplar.batch_axis_position() {
            Some(_) => exemplar.clone(),
            None => P::match_axis(context, exemplar, Axis::from(0))?,
        };
        let batch_axis = exemplar.batch_axis_position().unwrap();

        // Every existing mapping at or after the mapped axis shifts around it. A mapped broadcast input additionally
        // maps its own batch axis to the batch axis of the exemplar, while a replicated one is replicated along it.
        let mut output_axes = self
            .output_axes()
            .iter()
            .map(|&output_axis| if output_axis >= batch_axis { output_axis + 1 } else { output_axis })
            .collect::<Vec<_>>();
        if let Some(value_batch_axis) = value.batch_axis_position() {
            output_axes.insert(value_batch_axis, batch_axis);
        }
        Ok(vec![ArrayBatch::new(
            value.value().broadcast_like(exemplar.value(), output_axes.as_slice())?,
            BatchAxis::from_position(batch_axis),
        )?])
    }
}

impl_differentiable_operation! {
    BroadcastLikeOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType, Operation: From<BroadcastLikeOperation>>,
    {
        |operation, context, _driver, inputs| {
            // Forward mode differentiation rule for `BroadcastLikeOperation`. For a fixed exemplar shape, the
            // broadcast is linear in its first input, so the tangent follows the same axis mapping as the primal.
            // The exemplar only supplies the output shape, so its own tangent is ignored. The tangent broadcast uses
            // the primal output as its exemplar, which has the same shape and makes the result have the tangent
            // type of that output even when the tangent element data type is wider than the primal one (the layout
            // rule of the operation then matches the layout rule of tangent types). A structural zero input tangent
            // remains structural and acquires the tangent type of the primal output.
            check_count!("input", inputs, 2, ProgramError);
            let (value, exemplar) = (&inputs[0], &inputs[1]);
            let mut primal = context.primal().bind(
                operation.clone(),
                Vec::new(),
                &[value.primal().clone(), exemplar.primal().clone()],
            )?;
            check_count!("output", primal, 1, ProgramError);
            let primal = primal.remove(0);
            let tangent = match value.tangent() {
                MaybeZero::Zero(_) => MaybeZero::Zero(primal.r#type().tangent()?),
                MaybeZero::Value(tangent) => {
                    let exemplar = context.primal_to_tangent(primal.clone())?;
                    let mut tangent =
                        context.tangent().bind(operation.clone(), Vec::new(), &[tangent.clone(), exemplar])?;
                    check_count!("output", tangent, 1, ProgramError);
                    MaybeZero::Value(tangent.remove(0))
                }
            };
            Ok(vec![DifferentiationDual::new(primal, tangent)?])
        }
    },
    transpose<V, O>
    where
        V: Value<Type = ArrayType>,
        O: Operation<Type = ArrayType>
            + From<ZeroOperation<ArrayType>>
            + From<ZeroLikeOperation<ArrayType>>
            + From<AddOperation<ArrayType>>
            + From<ConvertElementTypeOperation<ArrayType>>
            + From<TransposeOperation>
            + From<ReshapeOperation>
            + From<BroadcastOperation>
            + From<ReduceOperation>
            + From<ReshardOperation>
            + OperationProvider<ArrayType, ParallelReduceOperation, Operation = O>
            + OperationProvider<ArrayType, ParallelVaryOperation, Operation = O>
            + OperationProvider<ArrayType, BroadcastOperation, Operation = O>,
    {
        |operation, context, _driver, inputs, outputs, accumulators| {
            // Transposition rule for `BroadcastLikeOperation`. The pullback of the broadcast input is a sum reduction
            // over the exemplar axes that it was replicated along, exactly as for `BroadcastOperation` (including the
            // sum over the devices of a manual mesh axis that the broadcast places an invariant input along), and the
            // reduction reads no runtime extent. The values of the exemplar never affect the output, so the exemplar
            // receives a structural zero cotangent whether it is a known or a linear input. Symbolic zero cotangents
            // propagate unchanged, and an input with no cotangent space receives the structural zero of that space.
            check_count!("input", inputs, 2, ProgramError);
            check_count!("output", outputs, 1, ProgramError);
            check_count!("accumulator", accumulators, 2, DifferentiationError);
            let input_cotangent_type = inputs[0].r#type().cotangent()?;
            if input_cotangent_type.is_zero_space() {
                return Ok(());
            }
            let MaybeZero::Value(cotangent) = &outputs[0] else {
                return Ok(());
            };
            let contribution = MaybeZero::Value(transpose_broadcast_cotangent(
                context,
                cotangent,
                &input_cotangent_type,
                operation.output_axes(),
            )?);
            accumulators[0].accumulate(context, contribution)?;
            Ok(())
        }
    },
}

/// Replicates an array along new axes or expands axes of size one so that it has the shape of an exemplar. Input axis
/// `i` maps to exemplar axis `output_axes[i]`, with the same mapping rules as [`Broadcast`]. Unlike [`Broadcast`],
/// the output shape comes from the exemplar rather than from an [`ArrayType`], so a new axis or an expanded size-one
/// axis may have a dynamic extent, which is read from the exemplar when the program runs. A mapped extent must equal
/// its input extent or expand a static size-one axis.
///
/// The result has the exemplar's type with the element [`DataType`](crate::DataType) of the broadcast input (i.e.,
/// the exemplar's runtime shape, memory placement, and sharding). It also has the exemplar's [`Layout`] when the two
/// element data types are equal and the default layout otherwise, because byte strides do not carry across element
/// widths. Both inputs must be in the same [`Memory`](crate::Memory) space. The element values of the exemplar have
/// no effect on the result, so differentiation ignores its tangent and returns zero for its cotangent, while the
/// tangent of the broadcast input is broadcast the same way and its cotangent sums the contributions of the
/// replicated axes.
///
/// A staged call binds [`BroadcastOperation`] when [`Broadcast`] accepts the output type (i.e., when every dynamic
/// output extent passes through from an identical extent of the broadcast input), which has no data dependence on the
/// exemplar. Otherwise, a staged call binds [`BroadcastLikeOperation`], which retains the exemplar as an input so
/// that dynamic extents are read at execution time. Eager calls always use the exemplar, whose runtime placement may
/// be more specific than its type.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, BroadcastLike};
/// let exemplar = Array::matrix(2, 3, vec![0.0f32; 6]).unwrap();
/// let input = Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap();
/// assert_eq!(
///     input.broadcast_like(&exemplar, &[1]),
///     Ok(Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()),
/// );
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait BroadcastLike<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Broadcasts `self` to the runtime shape of `exemplar`.
    ///
    /// # Parameters
    ///
    ///   - `exemplar`: Value whose type and runtime shape the result takes. Its element values are not read.
    ///   - `output_axes`: Contains, for each axis of `self`, the axis of `exemplar` that it maps to.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] when `output_axes` does not map every axis of `self` to a distinct axis of
    /// `exemplar`, when a mapped extent neither equals the exemplar's extent nor is a static one, when the two values
    /// are in different memory spaces, or when they are not unreduced over the same mesh axes.
    fn broadcast_like(&self, exemplar: &Self, output_axes: &[usize]) -> Result<Self, ProgramError>;
}

impl BroadcastLike for Array {
    #[inline]
    fn broadcast_like(&self, exemplar: &Self, output_axes: &[usize]) -> Result<Self, ProgramError> {
        let output_type = infer_broadcast_like_output_type(&self.r#type(), &exemplar.r#type(), output_axes)?;
        self.broadcast(output_type, output_axes)
    }
}

impl<V> BroadcastLike<ArrayType> for V
where
    V: Value<Type = ArrayType, Dispatch = ValueDomainDispatch> + Broadcast,
    V::Domain: Context<Type = ArrayType, Operation: From<BroadcastLikeOperation>>,
{
    fn broadcast_like(&self, exemplar: &Self, output_axes: &[usize]) -> Result<Self, ProgramError> {
        // An output type that the static broadcast accepts is determined without reading the exemplar, so the
        // staged operation is the same broadcast that `Broadcast` stages, which lets dead code elimination drop the
        // exemplar. Eager contexts keep `broadcast_like`, because the runtime placement of an eager value (e.g., of
        // an automatically sharded array) may be more specific than its type.
        let domain = self.domain();
        let output_type = infer_broadcast_like_output_type(&self.r#type(), &exemplar.r#type(), output_axes)?;
        if !domain.is_eager() && self.r#type().broadcast(output_type.clone(), output_axes).is_ok() {
            return self.broadcast(output_type, output_axes);
        }
        let mut outputs = domain.bind(
            BroadcastLikeOperation::new(output_axes.to_vec()),
            Vec::new(),
            &[self.clone(), exemplar.clone()],
        )?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Mixed [`Operation`] that broadcasts one array using one explicit first-class dimension input per output axis.
/// Input zero is the array. Every remaining input describes the corresponding output-axis extent, in order. Exact
/// dimension types produce static axes while non-exact dimension types retain their variables as dynamic axes.
/// `output_axes[input_axis]` names the output axis to which that input axis maps.
/// Refer to [`DynamicBroadcast`] for information on the underlying array broadcasting semantics.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicBroadcastOperation {
    /// Vector that contains, for each input axis, the output axis to which it maps.
    #[serde(deserialize_with = "deserialize_bounded_records")]
    output_axes: Vec<usize>,

    /// Optional requested output [`Sharding`].
    output_sharding: Option<Sharding>,

    /// Optional requested output [`Layout`].
    output_layout: Option<Layout>,
}

impl DynamicBroadcastOperation {
    /// Creates a new [`DynamicBroadcastOperation`] with the supplied input-to-output axis mapping.
    #[inline]
    pub fn new(output_axes: Vec<usize>) -> Self {
        Self { output_axes, output_sharding: None, output_layout: None }
    }

    /// Returns this operation with the provided requested output [`Sharding`].
    #[inline]
    pub fn with_output_sharding<S: Into<Option<Sharding>>>(mut self, sharding: S) -> Self {
        self.output_sharding = sharding.into();
        self
    }

    /// Returns this operation with the provided requested output [`Layout`]`. Layout rank and structure are validated
    /// during type inference. Storage metadata depending on dynamic extents is validated once their runtime values are
    /// available. Without an explicit layout, shape-changing broadcasts use the default layout; identity broadcasts
    /// preserve the input layout. Mapped batching supports tiled layouts by placing the batch axis outside each item's
    /// storage. Explicit strided layouts currently support replicated batching only because a leading batch stride can
    /// depend on runtime output sizes.
    #[inline]
    pub fn with_output_layout<L: Into<Option<Layout>>>(mut self, layout: L) -> Self {
        self.output_layout = layout.into();
        self
    }

    /// Returns the output axes. The resulting slice contains, for each input axis, the output axis to which it maps.
    #[inline]
    pub fn output_axes(&self) -> &[usize] {
        self.output_axes.as_slice()
    }

    /// Returns the requested output [`Sharding`], if any.
    #[inline]
    pub fn output_sharding(&self) -> Option<&Sharding> {
        self.output_sharding.as_ref()
    }

    /// Returns the requested output [`Layout`], if any.
    #[inline]
    pub fn output_layout(&self) -> Option<&Layout> {
        self.output_layout.as_ref()
    }
}

impl Display for DynamicBroadcastOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for DynamicBroadcastOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        BROADCAST_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        check_count!("region", region_interfaces, 0, TypeError);
        let Some((input_type, output_extent_types)) = input_types.split_first() else {
            return Err(TypeError::invalid(format!(
                "`{BROADCAST_OPERATION_NAME}` expects an array followed by its output extents",
            )));
        };
        let input_type = <&ArrayType>::try_from(input_type)?;
        let output_shape = Shape::new(ArrayIrType::extents(output_extent_types)?);
        Ok(vec![infer_explicit_broadcast_output_type(input_type, output_shape, self)?.into()])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, BROADCAST_OPERATION_NAME)?.bracketed(|operation| {
            operation.field("output_axes", format_args!("{:?}", self.output_axes))?;
            if let Some(output_layout) = &self.output_layout {
                operation.field("output_layout", output_layout)?;
            }
            if let Some(output_sharding) = &self.output_sharding {
                operation.field("output_sharding", output_sharding)?;
            }
            Ok(())
        })
    }
}

impl_reference_dischargeable_operation!(@reference_free DynamicBroadcastOperation);

impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for DynamicBroadcastOperation
where
    C::Value: ValueProjection<ArrayType> + ValueProjection<DimensionType, Projected = DimensionValue>,
    <C::Value as ValueProjection<ArrayType>>::Projected: Value<Type = ArrayType> + Broadcast,
{
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        // Resolve dimension inputs before invoking the homogeneous capability (the operation's optional output layout
        // belongs to the complete `ArrayType` accepted by `Broadcast`, while `DynamicBroadcast` exposes inferred layout
        // only).
        let Some((input, output_extents)) = inputs.split_first() else {
            return Err(TypeError::invalid(format!(
                "`{BROADCAST_OPERATION_NAME}` expects an array followed by its output extents",
            ))
            .into());
        };
        let input = <C::Value as ValueProjection<ArrayType>>::into_projected(input.clone())?;
        let output_shape = Shape::new(
            output_extents
                .iter()
                .cloned()
                .map(<C::Value as ValueProjection<DimensionType>>::into_projected)
                .map(|result| Ok(Dimension::Static(result?.extent())))
                .collect::<Result<Vec<_>, ProgramError>>()?,
        );
        let output_type = infer_explicit_broadcast_output_type(input.r#type().as_ref(), output_shape, self)?;
        Ok(vec![<C::Value as ValueProjection<ArrayType>>::from_projected(
            input.broadcast(output_type, self.output_axes())?,
        )])
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<DynamicBroadcastOperation>>> PartiallyEvaluatableOperation<C>
    for DynamicBroadcastOperation
{
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        if self.output_sharding().is_none()
            && driver.region_count() == 0
            && let Some(input) = inputs.first()
            && let Ok(input_type) = <&ArrayType>::try_from(input.r#type().as_ref())
            && input_type.static_shape().is_some()
            && self.output_axes().iter().copied().eq(0..input_type.rank())
            && self
                .infer_output_types(&inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(), &[])?
                == vec![input.r#type().into_owned()]
        {
            // A static identity broadcast cannot observe its exact dimension inputs. Preserve the input directly
            // so an unknown array does not leave a redundant broadcast in the residual program.
            return Ok(vec![input.clone()]);
        }
        context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
    }
}

impl<C: Context<Type = ArrayIrType>> BatchableOperation<C, ArrayIrBatchingPolicy> for DynamicBroadcastOperation
where
    C::Value: ValueProjection<ArrayType>,
    <C::Value as ValueProjection<ArrayType>>::Projected: Transpose + Value<Type = ArrayType>,
    C::Operation: From<DynamicBroadcastOperation> + OperationProjection<ArrayType, Projected: From<TransposeOperation>>,
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        // Explicit output extents are shared shape values. Validate them before aligning the numerical input or
        // materializing any physical axes.
        let Some((input, output_extents)) = inputs.split_first() else {
            return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
        };
        let input_type = input.unbatched_type();
        let input_rank = <&ArrayType>::try_from(&input_type)?.rank();
        let output_rank = output_extents.len();

        // Validate the mapping before shifting its indices for the leading batch axis.
        validate_broadcast_output_axes(input_rank, output_rank, self.output_axes())?;

        // Eager replay can concretize ordinary array dimensions while their dimension inputs retain declared dynamic
        // types. Parent binding validates those runtime extents.
        for extent in output_extents {
            extent.validate_replicated_dimension()?;
        }

        if input.batch_axis().is_replicated() {
            let mut outputs = context.parent().bind(
                self.clone(),
                Vec::new(),
                &inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>(),
            )?;
            check_count!("output", outputs, 1, ProgramError);
            return Ok(vec![ArrayIrBatch::replicated(outputs.remove(0))]);
        }

        if matches!(self.output_layout(), Some(Layout::Strided(_))) {
            return Err(BatchingError::InvalidBatchMetadata {
                message: "mapped dynamic broadcasting with an explicit strided output layout requires a runtime batch \
                          stride, which is not supported"
                    .to_owned(),
            });
        }
        let moved_input = driver.align_batch_axis(context, input.clone(), Axis::from(0))?;

        let mut lifted_output_axes = Vec::with_capacity(self.output_axes().len() + 1);
        lifted_output_axes.push(0);
        lifted_output_axes.extend(self.output_axes().iter().map(|axis| axis + 1));
        let mut operation = Self::new(lifted_output_axes);
        if let Some(Layout::Tiled(layout)) = self.output_layout() {
            // Keep each item's tiled storage together by making the leading batch axis most major.
            let mut minor_to_major = layout.minor_to_major().iter().map(|axis| axis + 1).collect::<Vec<_>>();
            minor_to_major.push(0);
            operation =
                operation.with_output_layout(Layout::Tiled(TiledLayout::new(minor_to_major, layout.tiles().to_vec())));
        }

        if let Some(output_sharding) = self.output_sharding() {
            operation = operation.with_output_sharding(output_sharding.batched(0, context.axis_sharding().clone())?);
        }

        let mut lifted_inputs = Vec::with_capacity(inputs.len() + 1);
        lifted_inputs.push(moved_input.value().clone());
        lifted_inputs.push(context.axis_extent().clone());
        lifted_inputs.extend(output_extents.iter().map(|extent| extent.value().clone()));
        let mut outputs = context.parent().bind(operation, Vec::new(), lifted_inputs.as_slice())?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(vec![ArrayIrBatch::new(outputs.remove(0), BatchAxis::from_position(0))?])
    }
}

impl_differentiable_operation! {
    DynamicBroadcastOperation,
    jvp<C>
    where
        C: ContextProjection<ArrayType, Type = ArrayIrType>,
        C::Operation: From<DynamicBroadcastOperation>
            + From<DimensionSizeOperation>
            + From<LinearCallOperation<ArrayIrType>>
            + From<DynamicReshapeOperation>
            + From<ZeroOperation<ArrayType>>
            + From<ConstantOperation<DimensionValue>>
            + OperationProjection<
                ArrayType,
                Projected: From<BroadcastOperation> + From<ReduceOperation> + From<TransposeOperation>,
            >,
        TracingContext<C::Constant, C::Operation>: StagingContext<
            Type = ArrayIrType,
            Constant = C::Constant,
            Operation = C::Operation,
        >,
{
        |operation, context, _driver, inputs| {
            // The explicit output extents are ordinary non-differentiated shape values. Exact input shapes replay the
            // mixed broadcast directly while dynamic input shapes retain their exact extents so the linear transpose
            // can reduce, reorder, and rebind the input cotangent using first-class dimension residuals.
            let destinations = context;
            if inputs.is_empty() {
                return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
            }
            let primal_inputs = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
            let mut primal_outputs =
                destinations.primal().bind(operation.clone(), Vec::new(), primal_inputs.as_slice())?;
            check_count!("output", primal_outputs, 1, ProgramError);
            let output_primal = primal_outputs.remove(0);
            let tangent_primal = destinations.primal_to_tangent(output_primal.clone())?;
            let tangent_inputs = destinations.dual_primal_to_tangent(inputs)?;

            // Lifting the duals into the tangent space preserves their arity, so the array input is still present.
            let (array, output_extents) = tangent_inputs.split_first().unwrap();
            let tangent_context = destinations.tangent();

            // Tangent promotion can change element width, so derive the layout from the tangent type rather than
            // replaying byte strides captured for the primal.
            let tangent_type = tangent_primal.r#type().tangent()?;
            let tangent_operation =
                operation.clone().with_output_layout(<&ArrayType>::try_from(&tangent_type)?.layout().cloned());
            let tangent = match array.tangent() {
                MaybeZero::Zero(_) => {
                    if tangent_type.identities().any(|(position, _)| position == TypeIdentityPosition::Reference) {
                        let array_tangent_type = <&ArrayType>::try_from(&tangent_type)?.clone();
                        let dynamic_extents = array_tangent_type
                            .shape()
                            .dimensions()
                            .iter()
                            .zip(output_extents)
                            .filter(|(dimension, _)| matches!(dimension, Dimension::Dynamic(_)))
                            .map(|(_, extent)| extent.primal().clone())
                            .collect::<Vec<_>>();
                        let mut outputs = tangent_context.bind(
                            ZeroOperation::new(array_tangent_type),
                            Vec::new(),
                            dynamic_extents.as_slice(),
                        )?;
                        check_count!("output", outputs, 1, ProgramError);
                        MaybeZero::Value(outputs.remove(0))
                    } else {
                        MaybeZero::Zero(tangent_type)
                    }
                }
                MaybeZero::Value(array_tangent) => {
                    let input_cotangent_type = <&ArrayType>::try_from(array.primal().r#type().as_ref())?.cotangent()?;
                    if input_cotangent_type
                        .shape()
                        .dimensions()
                        .iter()
                        .all(|dimension| matches!(dimension, Dimension::Static(_)))
                    {
                        let mut broadcast_tangent_inputs = Vec::with_capacity(tangent_inputs.len());
                        broadcast_tangent_inputs.push(array_tangent.clone());
                        broadcast_tangent_inputs.extend(output_extents.iter().map(|extent| extent.primal().clone()));
                        let mut outputs =
                            tangent_context.bind(tangent_operation, Vec::new(), broadcast_tangent_inputs.as_slice())?;
                        check_count!("output", outputs, 1, ProgramError);
                        MaybeZero::Value(outputs.remove(0))
                    } else {
                        let mut residuals = LinearResiduals::new();
                        let output_extent_residuals =
                            residuals.retain_all(output_extents.iter().map(|extent| extent.primal().clone()));
                        let input_shape = residuals.retain_shape(tangent_context, array.primal())?;
                        let forward_operation = tangent_operation;
                        let forward_output_extents = output_extent_residuals.clone();
                        let transpose_output_axes = operation.output_axes().to_vec();
                        let transpose_target_type = input_cotangent_type.clone();
                        let mut tangent_outputs = LinearCallOperation::stage(
                            tangent_context,
                            residuals.into_values(),
                            vec![array_tangent.clone()],
                            move |residuals, linear_inputs| {
                                let mut broadcast_inputs = Vec::with_capacity(1 + forward_output_extents.len());
                                broadcast_inputs.push(linear_inputs[0].clone());
                                broadcast_inputs
                                    .extend(forward_output_extents.iter().map(|index| residuals[*index].clone()));
                                linear_inputs[0].domain().bind(
                                    forward_operation,
                                    Vec::new(),
                                    broadcast_inputs.as_slice(),
                                )
                            },
                            move |residuals, output_cotangents| {
                                let transpose_context = output_cotangents[0].domain();
                                let cotangent =
                                    <Tracer<NestedTracingContext<C>> as ValueProjection<ArrayType>>::into_projected(
                                        output_cotangents[0].clone(),
                                    )?;
                                let contribution = reduce_broadcast_cotangent(
                                    &cotangent,
                                    &transpose_target_type,
                                    &transpose_output_axes,
                                )?
                                .into_value();
                                let contribution_type = contribution.r#type().into_owned();
                                let contribution_type = <&ArrayType>::try_from(&contribution_type)?;
                                let mut exact_inputs = Vec::with_capacity(transpose_target_type.rank() + 1);
                                exact_inputs.push(contribution);
                                exact_inputs.extend(input_shape.dimensions(&transpose_context, residuals)?);

                                // Keep runtime extents on explicit input edges, including when the shape is unchanged.
                                let mut outputs = if contribution_type.shape() == transpose_target_type.shape() {
                                    transpose_context.bind(
                                        DynamicBroadcastOperation::new((0..transpose_target_type.rank()).collect())
                                            .with_output_sharding(transpose_target_type.sharding().cloned())
                                            .with_output_layout(transpose_target_type.layout().cloned()),
                                        Vec::new(),
                                        exact_inputs.as_slice(),
                                    )?
                                } else {
                                    transpose_context.bind(
                                        DynamicReshapeOperation::new()
                                            .with_output_sharding(transpose_target_type.sharding().cloned()),
                                        Vec::new(),
                                        exact_inputs.as_slice(),
                                    )?
                                };
                                check_count!("output", outputs, 1, ProgramError);
                                let mut contribution =
                                    <Tracer<NestedTracingContext<C>> as ValueProjection<ArrayType>>::into_projected(
                                        outputs.remove(0),
                                    )?;

                                // Optional dynamic-operation metadata means inference, so it cannot clear a layout or
                                // sharding. Once the extents are explicit, pin the complete target type with a
                                // broadcast.
                                if contribution.r#type().as_ref() != &transpose_target_type {
                                    let output_axes = (0..transpose_target_type.rank()).collect::<Vec<_>>();
                                    contribution =
                                        contribution.broadcast(transpose_target_type.clone(), &output_axes)?;
                                }
                                Ok(vec![contribution.into_value()])
                            },
                        )?;

                        check_count!("output", tangent_outputs, 1, ProgramError);
                        MaybeZero::Value(tangent_outputs.remove(0))
                    }
                }
            };

            Ok(vec![DifferentiationDual::new(output_primal, tangent)?])
        }
    },
    transpose<V, O>
    where
        V: Value<Type = ArrayIrType> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        O: Operation<Type = ArrayIrType>
            + OperationProjection<
                ArrayType,
                Projected: From<BroadcastOperation>
                    + TransposableOperation<
                        <V as ValueProjection<ArrayType>>::Projected,
                        <O as OperationProjection<ArrayType>>::Projected,
                    >,
            >,
        TracingContext<
            <V as ValueProjection<ArrayType>>::Projected, <O as OperationProjection<ArrayType>>::Projected,
        >: StagingContext<
            Type = ArrayType,
            Constant = <V as ValueProjection<ArrayType>>::Projected,
            Operation = <O as OperationProjection<ArrayType>>::Projected,
        >,
    {
        |operation, context, _driver, inputs, outputs, accumulators| {
            // Static input shapes delegate to the homogeneous array pullback, while every explicit output
            // extent receives a structural-zero cotangent. Dynamic input shapes require linearization so that
            // `DifferentiableOperation::jvp` can retain its exact extents as residuals.
            check_count!("output", outputs, 1, ProgramError);
            check_count!("accumulator", accumulators, inputs.len(), DifferentiationError);

            let Some((input, _output_extents)) = inputs.split_first() else {
                return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
            };
            let input_cotangent_type = <&ArrayType>::try_from(input.r#type().as_ref())?.cotangent()?;

            // A structural zero needs no reduction or runtime shape residual. Accumulators already hold zeros of their
            // input cotangent types, including the dimension inputs and arrays with no cotangent space.
            if input_cotangent_type.is_zero_space() || outputs[0].is_zero() {
                return Ok(());
            }

            if input_cotangent_type
                .shape()
                .dimensions()
                .iter()
                .any(|dimension| matches!(dimension, Dimension::Dynamic(_)))
            {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "direct transposition of a dynamic `{BROADCAST_OPERATION_NAME}` requires linearization so its \
                         input extents can be retained as residuals",
                    ),
                }
                .into());
            }

            let output_type = match outputs {
                [MaybeZero::Zero(r#type)] => <&ArrayType>::try_from(r#type)?.clone(),
                [MaybeZero::Value(value)] => <&ArrayType>::try_from(value.r#type().as_ref())?.clone(),
                _ => return Err(ProgramError::InvalidOutputCount { expected: 1, actual: outputs.len() }.into()),
            };

            let projected_operation: <O as OperationProjection<ArrayType>>::Projected =
                BroadcastOperation::new(output_type, operation.output_axes().to_vec()).into();

            // Dimension inputs do not receive cotangents. Forward only the array inputs' handles.
            context.transpose_projected_operation(
                &projected_operation,
                std::slice::from_ref(input),
                outputs,
                &accumulators[..1],
            )
        }
    },
}

/// Replicates an array using dimension values to specify its output shape. Input axis `i` maps to output axis
/// `output_axes[i]` and mapped extents must match or expand an input extent of one. Unmapped output axes replicate the
/// entire input. Unlike [`Broadcast`], this capability can replicate into dynamic extents because each output size is
/// supplied as an input, rather than only described by type metadata. The receiver must be an array value and the
/// output sizes must be dimension values, even though both use the same [`ArrayIrType`] value language.
///
/// Exact dimension types describe static axes, while non-exact dimension types identify dynamic axes and their bounds.
/// Both forms bind [`DynamicBroadcastOperation`]. Backend lowering chooses a static, bounded, or dynamic representation
/// from the inferred result type. Broadcasting preserves element type and memory space. By default, sharding follows
/// the input-to-output axis mapping and new axes are replicated; callers may request output sharding explicitly. A
/// changed shape clears the physical layout. An identity broadcast with unchanged metadata passes through its input.
///
/// [`DynamicBroadcast`] fills the same role for [`DynamicBroadcastOperation`] that [`std::ops::Add`] and
/// [`std::ops::Neg`] fill for their corresponding arithmetic [`Operation`]s.
///
/// The parameter `Extent` is the representation of one output extent. It defaults to the implementor, which is what
/// array IR values use, because their extents are their first-class dimension members. Tracers of homogeneous array
/// programs implement this capability for `usize` extents, where it is the ordinary [`Broadcast`] to the static shape
/// that the extents describe, so that code that is generic over the extent representation of its values (refer to
/// [`DimensionSize::Extent`]) can broadcast values of both universes. The functions that construct dimension values
/// are only available for extents that are the implementor.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that array IR values
/// implement this capability for [`ArrayIrType`], whose first-class dimension members supply the dynamic extents, and
/// tracers of homogeneous array programs implement it for [`ArrayType`]. Its provided functions only require views of
/// the receiver's type (e.g., [`ArrayMemberType`]), so that other universes with array and dimension members can
/// implement it as well.
///
/// # Examples
///
/// Exact host sizes can use [`DynamicBroadcast::dynamic_broadcast_to_sizes`]:
///
/// ```rust
/// # use ryft_core::{Array, ArrayIrValue, DynamicBroadcast, ProgramError};
/// #
/// # fn main() -> Result<(), ProgramError> {
/// // Shapes: input [3] -> output [2, 3].
/// let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
/// let output = input.dynamic_broadcast_to_sizes(&[2, 3])?;
/// assert_eq!(
///     output,
///     ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()),
/// );
/// # Ok(())
/// # }
/// ```
///
/// Computed or input dimensions remain ordinary Single Static Assignment (SSA) inputs:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayType, DataType, DimensionBounds, DimensionType,
/// #     DimensionVariable, DynamicBroadcast, ProgramError, StagingContext, TracingContext, Typed,
/// # };
/// #
/// # fn main() -> Result<(), ProgramError> {
/// let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
/// // Shapes: input [] (scalar) -> output [extent], where extent is a symbolic dimension.
/// let scalar = context.input(ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
/// let extent = context.input(ArrayIrType::Dimension(DimensionType::new(
///     "extent",
///     DimensionBounds::new(1, Some(9))?,
/// )));
/// let output = scalar.dynamic_broadcast_to(&[extent])?;
/// assert_eq!(output.r#type().to_string(), "f32[extent]");
/// # Ok(())
/// # }
/// ```
#[capability]
pub trait DynamicBroadcast<Extent = Self, T = <Self as Capability>::Universe>: Capability + Sized {
    /// Replicates or reorders `self` into the shape given by `output_dimensions`. Each mapped input extent must equal
    /// its output extent or be statically one; new axes may have static or dynamic extents. Sharding follows the axis
    /// mapping and new axes are replicated. Invalid value kinds, axis mappings, or incompatible extents yield a
    /// [`TypeError`]. Use [`DynamicBroadcast::dynamic_broadcast_to`] for the usual trailing-axis alignment.
    ///
    /// # Parameters
    ///
    ///   - `output_dimensions`: One extent per output axis, in output-axis order (i.e., first-class dimension values
    ///     for array IR values and host extents for homogeneous tracers). Exact dimension types and host extents yield
    ///     static extents, while other dimension types retain their dynamic identity and bounds in the result.
    ///     Dimension values are inputs of the staged operation, so runtime sizes remain available during execution.
    ///   - `output_axes`: Output axis receiving each input axis, in input-axis order. Its length must equal the input
    ///     rank and its entries must be distinct and less than `output_dimensions.len()`. For a vector, `[1]` maps its
    ///     sole axis to the columns of a matrix; the unmapped row axis repeats that vector.
    #[inline]
    fn dynamic_broadcast(&self, output_dimensions: &[Extent], output_axes: &[usize]) -> Result<Self, ProgramError> {
        self.dynamic_broadcast_with_output_sharding(output_dimensions, output_axes, None)
    }

    /// Broadcasts `self` using explicit output dimensions and an optional output sharding. Shape and axis validation
    /// are the same as for [`DynamicBroadcast::dynamic_broadcast`]. Use this function when the result needs a specified
    /// distribution instead of the distribution inferred by mapping the input sharding onto the output axes.
    /// Broadcasting preserves the input element type and memory space; the requested sharding must match the output
    /// rank. Invalid value kinds, extents, mappings, or sharding yield a [`TypeError`].
    ///
    /// # Parameters
    ///
    ///   - `output_dimensions`: One extent per output axis, in output-axis order (i.e., first-class dimension values
    ///     for array IR values and host extents for homogeneous tracers). These determine the complete output shape,
    ///     including axes corresponding to unchanged input extents. A scalar broadcast into a matrix therefore still
    ///     supplies both row and column dimensions.
    ///   - `output_axes`: Distinct output axis indices, one per input axis. An empty mapping broadcasts a scalar; `[1]`
    ///     broadcasts a vector along a matrix's rows. Mapped extents must match or expand an input extent of one.
    ///   - `output_sharding`: Requested distribution of the output axes. `Some(sharding)` supplies the complete result
    ///     sharding; `None` infers it from the input, preserving its mesh and reduction state, mapping its axis
    ///     entries, and making newly introduced axes replicated. `None` does not remove an existing input sharding.
    fn dynamic_broadcast_with_output_sharding(
        &self,
        output_dimensions: &[Extent],
        output_axes: &[usize],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>;

    /// Broadcasts `self` by aligning its axes with the trailing output axes. For example, an input of shape `[3]`
    /// broadcast to dimensions `[2, 3]` becomes two identical rows. Input extents must match the aligned output extents
    /// or be statically one. A smaller target rank or incompatible extents yield a [`TypeError`]. Sharding is inferred
    /// as in [`DynamicBroadcast::dynamic_broadcast`].
    ///
    /// # Parameters
    ///
    ///   - `output_dimensions`: Extents describing the complete desired shape, including unchanged trailing axes. Use
    ///     [`DynamicBroadcast::dynamic_broadcast_to_sizes`] when the extents are dimension values and every desired
    ///     size is a host integer.
    #[inline]
    fn dynamic_broadcast_to(&self, output_dimensions: &[Extent]) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        self.dynamic_broadcast_to_with_output_sharding(output_dimensions, None)
    }

    /// Broadcasts to explicit extents using trailing-axis alignment and optional output sharding. Dimensions
    /// and validation follow [`Self::dynamic_broadcast_to`]; distribution follows
    /// [`Self::dynamic_broadcast_with_output_sharding`], including when the result shape is unchanged.
    ///
    /// # Parameters
    ///
    ///   - `output_dimensions`: One extent per output axis, including unchanged input axes.
    ///   - `output_sharding`: Complete requested result distribution, or `None` to infer it from the input mapping.
    fn dynamic_broadcast_to_with_output_sharding(
        &self,
        output_dimensions: &[Extent],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>
    where
        Self: Typed<Type: ArrayMemberType>,
    {
        let r#type = self.r#type();
        let input_type = r#type.as_array_type()?;
        let offset = output_dimensions.len().checked_sub(input_type.rank()).ok_or_else(|| {
            TypeError::invalid(format!(
                "cannot broadcast rank-{} input to {} output dimensions",
                input_type.rank(),
                output_dimensions.len(),
            ))
        })?;
        let output_axes = (0..input_type.rank()).map(|axis| axis + offset).collect::<Vec<_>>();
        self.dynamic_broadcast_with_output_sharding(output_dimensions, output_axes.as_slice(), output_sharding)
    }

    /// Replicates `self` along new leading axes while preserving the extents of its existing axes. Existing dynamic
    /// extents are obtained from the input with [`DimensionSize::dimension_size`], so callers only supply the new axes.
    /// For example, prepending dimensions `[2, 4]` to a vector of size three produces shape `[2, 4, 3]`. Existing
    /// sharding follows the shifted axes and new axes are replicated. An empty leading shape preserves the input shape.
    ///
    /// # Parameters
    ///
    ///   - `leading_dimensions`: Dimension values for the new leading axes, in output-axis order. Both exact and
    ///     dynamic dimensions are accepted. These must be dimension values, not scalar array values.
    #[inline]
    fn dynamic_broadcast_leading(&self, leading_dimensions: &[Self]) -> Result<Self, ProgramError>
    where
        Self: Value<Type: ArrayMemberType + DimensionMemberType, Domain: DimensionConstant>
            + DimensionSize<Extent = Self>
            + DynamicBroadcast<Self, T>,
    {
        DynamicBroadcast::<Self, T>::dynamic_broadcast_leading_with_output_sharding(self, leading_dimensions, None)
    }

    /// Prepends dimension-valued replication axes with optional output sharding. Existing dimensions are read from
    /// `self`, including runtime sizes, as in [`Self::dynamic_broadcast_leading`].
    ///
    /// # Parameters
    ///
    ///   - `leading_dimensions`: Dimension values for the new leading axes, in output-axis order.
    ///   - `output_sharding`: Complete result distribution, including existing axes. `None` maps existing input
    ///     sharding and replicates new axes; an explicit distribution is applied even for an empty leading shape.
    fn dynamic_broadcast_leading_with_output_sharding(
        &self,
        leading_dimensions: &[Self],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>
    where
        Self: Value<Type: ArrayMemberType + DimensionMemberType, Domain: DimensionConstant>
            + DimensionSize<Extent = Self>
            + DynamicBroadcast<Self, T>,
    {
        let r#type = self.r#type();
        let input_type = r#type.as_array_type()?;
        if leading_dimensions.is_empty() && output_sharding.is_none() {
            return Ok(self.clone());
        }

        // Validate the leading dimension kinds and the explicit output sharding before staging any dimension reads, so
        // that a rejected request leaves no dead instructions behind and a request that provably changes nothing stages
        // nothing at all.
        let mut output_shape = Vec::with_capacity(leading_dimensions.len() + input_type.rank());
        for dimension in leading_dimensions {
            output_shape.push(dimension.r#type().as_dimension_type()?.simplified_dimension());
        }
        output_shape.extend(input_type.shape().dimensions().iter().cloned());
        let output_axes = (0..input_type.rank()).map(|axis| axis + leading_dimensions.len()).collect::<Vec<_>>();
        let operation =
            DynamicBroadcastOperation::new(output_axes.clone()).with_output_sharding(output_sharding.clone());
        let output_type = infer_explicit_broadcast_output_type(input_type, Shape::new(output_shape), &operation)?;
        if leading_dimensions.is_empty() && &output_type == input_type {
            return Ok(self.clone());
        }
        let mut output_dimensions = Vec::with_capacity(leading_dimensions.len() + input_type.rank());
        output_dimensions.extend_from_slice(leading_dimensions);
        for (axis, dimension) in input_type.shape().dimensions().iter().enumerate() {
            output_dimensions.push(match dimension {
                Dimension::Static(extent) => self.domain().dimension_constant(*extent)?,
                Dimension::Dynamic(_) => self.dimension_size(axis)?,
            });
        }

        DynamicBroadcast::<Self, T>::dynamic_broadcast_with_output_sharding(
            self,
            output_dimensions.as_slice(),
            output_axes.as_slice(),
            output_sharding,
        )
    }

    /// Broadcasts `self` to host-provided sizes using trailing-axis alignment. This creates exact dimension constants
    /// in the receiver's domain and delegates to [`DynamicBroadcast::dynamic_broadcast_to`]. The staged operation
    /// therefore has explicit dimension inputs even though the output shape is statically known. Invalid ranks or
    /// incompatible extents yield a [`TypeError`].
    ///
    /// # Parameters
    ///
    ///   - `output_sizes`: Complete desired shape as non-negative host sizes, including unchanged trailing axes.
    ///     For example, `[2, 3]` repeats a vector of size three into two rows. Zero-sized axes are allowed when
    ///     the corresponding input extent is zero or one, or when the axis is newly introduced.
    #[inline]
    fn dynamic_broadcast_to_sizes(&self, output_sizes: &[usize]) -> Result<Self, ProgramError>
    where
        Self: Value<Type: ArrayMemberType, Domain: DimensionConstant> + DynamicBroadcast<Self, T>,
    {
        let output_dimensions = output_sizes
            .iter()
            .map(|extent| self.domain().dimension_constant(*extent))
            .collect::<Result<Vec<_>, _>>()?;
        DynamicBroadcast::<Self, T>::dynamic_broadcast_to(self, output_dimensions.as_slice())
    }

    /// Replicates `self` along new leading axes whose sizes are known on the host. This creates exact dimension
    /// constants and delegates to [`DynamicBroadcast::dynamic_broadcast_leading`], preserving existing dynamic extents
    /// through dimension-size inputs. Passing an empty slice preserves the input shape.
    ///
    /// # Parameters
    ///
    ///   - `leading_sizes`: Host sizes of the new axes, in output-axis order. For example, `[2]` repeats the whole
    ///     input twice along a new first axis. Existing axes retain their extents and sharding; new axes are
    ///     replicated.
    #[inline]
    fn dynamic_broadcast_leading_sizes(&self, leading_sizes: &[usize]) -> Result<Self, ProgramError>
    where
        Self: Value<Type: ArrayMemberType + DimensionMemberType, Domain: DimensionConstant>
            + DimensionSize<Extent = Self>
            + DynamicBroadcast<Self, T>,
    {
        let context = self.domain();
        let leading_dimensions = leading_sizes
            .iter()
            .map(|extent| context.dimension_constant(*extent))
            .collect::<Result<Vec<_>, _>>()?;
        DynamicBroadcast::<Self, T>::dynamic_broadcast_leading(self, leading_dimensions.as_slice())
    }

    /// Broadcasts array inputs to a common shape while preserving their order and individual element types. Dynamic
    /// result dimensions are read from an input that carries the corresponding dimension identity; static dimensions
    /// become exact dimension constants. No numeric promotion is performed. Empty input returns an empty vector.
    ///
    /// Shape compatibility follows [`Broadcast::broadcast_arrays`]. Invalid array kinds or incompatible shapes return a
    /// [`TypeError`]. The inputs must belong to compatible domains so their dimension values can be shared.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use ryft_core::{Array, ArrayIrValue, ArrayType, DataType, DynamicBroadcast, ProgramError};
    /// // Shapes: inputs [] (scalar) and [2] -> outputs [2] and [2].
    /// let inputs = [
    ///     ArrayIrValue::Array(Array::from_elements(ArrayType::scalar(DataType::I32), &[7i32])?),
    ///     ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[1f32, 2.0])?),
    /// ];
    /// let outputs = ArrayIrValue::dynamic_broadcast_arrays(&inputs)?;
    /// assert_eq!(
    ///     outputs[0],
    ///     ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[7i32, 7])?),
    /// );
    /// # Ok::<(), ProgramError>(())
    /// ```
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Array values to align by trailing axes. Shared dynamic sizes must have identical dimension
    ///     identities; distinct unknown dimensions are not assumed to have equal runtime values.
    fn dynamic_broadcast_arrays(inputs: &[Self]) -> Result<Vec<Self>, ProgramError>
    where
        Self: Value<Type: ArrayMemberType, Domain: DimensionConstant>
            + DimensionSize<Extent = Self>
            + DynamicBroadcast<Self, T>,
    {
        let Some(first) = inputs.first() else {
            return Ok(Vec::new());
        };
        let shapes = inputs
            .iter()
            .map(|input| Ok(input.r#type().as_array_type()?.shape().clone()))
            .collect::<Result<Vec<_>, TypeError>>()?;
        let output_shape: Shape = crate::arrays::Broadcastable::broadcasted(&shapes)
            .map_err(|error| TypeError::invalid(error.to_string()))?;
        let output_dimensions = output_shape
            .dimensions()
            .iter()
            .map(|dimension| match dimension {
                Dimension::Static(extent) => first.domain().dimension_constant(*extent),
                Dimension::Dynamic(_) => {
                    // A common dynamic dimension always originates in at least one input. Read its runtime size
                    // instead of replacing the dimension by a bound or a metadata-only shape.
                    let (input, axis) = inputs
                        .iter()
                        .zip(&shapes)
                        .find_map(|(input, shape)| {
                            shape
                                .dimensions()
                                .iter()
                                .position(|candidate| candidate == dimension)
                                .map(|axis| (input, axis))
                        })
                        .unwrap();
                    input.dimension_size(axis)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        inputs
            .iter()
            .map(|input| DynamicBroadcast::<Self, T>::dynamic_broadcast_to(input, &output_dimensions))
            .collect()
    }
}

impl<A: Value<Type = ArrayType> + Broadcast> DynamicBroadcast<Self, ArrayIrType> for ArrayIrValue<A> {
    fn dynamic_broadcast_with_output_sharding(
        &self,
        output_dimensions: &[Self],
        output_axes: &[usize],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError> {
        let input = <Self as ValueProjection<ArrayType>>::projected(self)?;
        let output_shape = Shape::new(
            output_dimensions
                .iter()
                .map(<Self as ValueProjection<DimensionType>>::projected)
                .map(|result| Ok(Dimension::Static(result?.extent())))
                .collect::<Result<Vec<_>, ProgramError>>()?,
        );
        let operation = DynamicBroadcastOperation::new(output_axes.to_vec()).with_output_sharding(output_sharding);
        let output_type = infer_explicit_broadcast_output_type(input.r#type().as_ref(), output_shape, &operation)?;
        Ok(Self::Array(input.broadcast(output_type, output_axes)?))
    }
}

impl<V: Value<Type = ArrayIrType, Dispatch = ValueDomainDispatch>> DynamicBroadcast<V, ArrayIrType> for V
where
    V::Domain: Context<Type = ArrayIrType, Operation: From<DynamicBroadcastOperation>>,
{
    fn dynamic_broadcast_with_output_sharding(
        &self,
        output_dimensions: &[Self],
        output_axes: &[usize],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError> {
        let input_type = self.r#type();
        let input_type = <&ArrayType>::try_from(input_type.as_ref())?;
        let output_shape =
            Shape::new(ArrayIrType::extents(output_dimensions.iter().map(|dimension| dimension.r#type()))?);
        let operation = DynamicBroadcastOperation::new(output_axes.to_vec()).with_output_sharding(output_sharding);
        let output_type = infer_explicit_broadcast_output_type(input_type, output_shape, &operation)?;
        if input_type == &output_type && output_axes.iter().copied().eq(0..input_type.rank()) {
            return Ok(self.clone());
        }
        let mut inputs = Vec::with_capacity(output_dimensions.len() + 1);
        inputs.push(self.clone());
        inputs.extend_from_slice(output_dimensions);
        let mut outputs = self.domain().bind(operation, Vec::new(), inputs.as_slice())?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl<C: StagingContext<Type = ArrayType>> DynamicBroadcast<usize, ArrayType> for Tracer<C>
where
    Tracer<C>: Broadcast<ArrayType>,
{
    fn dynamic_broadcast_with_output_sharding(
        &self,
        output_dimensions: &[usize],
        output_axes: &[usize],
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError> {
        // Homogeneous array programs have no dimension values, so their extents are host numbers and the broadcast
        // is the ordinary broadcast to the static output type, which is inferred like that of the mixed operation.
        let output_shape = Shape::new(output_dimensions.iter().map(|extent| Dimension::Static(*extent)).collect());
        let operation = DynamicBroadcastOperation::new(output_axes.to_vec()).with_output_sharding(output_sharding);
        let output_type = infer_explicit_broadcast_output_type(self.r#type().as_ref(), output_shape, &operation)?;
        Broadcast::<ArrayType>::broadcast(self, output_type, output_axes)
    }
}

/// Returns the contribution of the output `cotangent` of a broadcast to the cotangent of its broadcast input, whose
/// type is `input_cotangent_type`, where `output_axes` contains, for each input axis, the output axis that it maps to.
/// The local part of the pullback is [`unalign_broadcast_cotangent`]. A broadcast that places
/// an invariant input along a manual mesh axis also makes its output vary along that axis (refer to
/// [`validate_broadcast_manual_state`]), which treats the one shared input as one copy per device, exactly like
/// [`ParallelVaryOperation`]. The adjoint of that implicit transition sums the contributions of the devices, so each
/// such axis is reduced through a mesh-form [`ParallelReduceOperation`], like the transpose of that operation. This
/// holds for a manual axis that places an output axis which the broadcast adds or stretches from a unit axis, because
/// every device then holds a whole copy of the input. A manual axis that places a mapped input dimension partitions
/// that dimension instead, so transposing such a broadcast is rejected.
fn transpose_broadcast_cotangent<V, O>(
    context: &mut TranspositionContext<V, O>,
    cotangent: &Tracer<TracingContext<V, O>>,
    input_cotangent_type: &ArrayType,
    output_axes: &[usize],
) -> Result<Tracer<TracingContext<V, O>>, DifferentiationError>
where
    V: Value<Type = ArrayType>,
    O: Operation<Type = ArrayType> + OperationProvider<ArrayType, ParallelReduceOperation, Operation = O>,
    Tracer<TracingContext<V, O>>: Reduce + Transpose + Reshape + Broadcast + ConvertElementType + Reshard,
    TracingContext<V, O>: StagingContext<Type = ArrayType, Constant = V, Operation = O>,
{
    let cotangent_type = cotangent.r#type();
    let input_varying_axes = input_cotangent_type.sharding().map(Sharding::varying_manual_axes);
    let introduced_axes = cotangent_type
        .sharding()
        .into_iter()
        .flat_map(Sharding::varying_manual_axes)
        .filter(|axis| input_varying_axes.is_none_or(|axes| !axes.contains(*axis)))
        .cloned()
        .collect::<Vec<_>>();
    let Some(sharding) = cotangent_type.sharding().filter(|_| !introduced_axes.is_empty()) else {
        return unalign_broadcast_cotangent(cotangent, input_cotangent_type, output_axes);
    };

    // Summing the contributions of the devices is the adjoint only when every device holds a whole copy of the input,
    // which does not hold along a manual axis that places a mapped input dimension rather than a replicated one.
    let partitioned_axis = output_axes.iter().enumerate().find_map(|(input_axis, &output_axis)| {
        let stretched = input_cotangent_type.dimension(input_axis) == Dimension::Static(1)
            && cotangent_type.dimension(output_axis) != Dimension::Static(1);
        match &sharding.dimensions()[output_axis] {
            ShardingDimension::Sharded(names) if !stretched => {
                names.iter().find(|name| introduced_axes.contains(name)).cloned()
            }
            _ => None,
        }
    });

    if let Some(axis_name) = partitioned_axis {
        return Err(ProgramError::UnsupportedOperation {
            message: format!(
                "transposing a broadcast that places an input dimension along manual mesh axis `{axis_name}` is not \
                 supported, because only added and stretched axes replicate the input on every device",
            ),
        }
        .into());
    }

    // The local contribution of every device still varies along the introduced axes, so it is first unaligned to
    // the input cotangent type with the variation of the output cotangent.
    let local_sharding = input_cotangent_type
        .sharding()
        .cloned()
        .unwrap_or_else(|| Sharding::replicated(sharding.mesh().clone(), input_cotangent_type.rank()))
        .with_varying_manual_axes(sharding.varying_manual_axes().iter().cloned())
        .map_err(|error| TypeError::invalid(error.to_string()))?;
    let local_type = input_cotangent_type
        .clone()
        .with_sharding(local_sharding)
        .map_err(|error| TypeError::invalid(error.to_string()))?;
    let mut contribution = unalign_broadcast_cotangent(cotangent, &local_type, output_axes)?;
    for axis_name in introduced_axes {
        let reduction = O::provide(
            ParallelReduceOperation::new(ReductionKind::Sum, axis_name).with_mesh(sharding.mesh().clone()),
            &[contribution.r#type().as_ref()],
        )?;
        let mut contributions = context.bind(reduction, Vec::new(), std::slice::from_ref(&contribution))?;
        check_count!("output", contributions, 1, ProgramError);
        contribution = contributions.remove(0);
    }

    // The reductions leave the replicated placement on the mesh, which the cotangent type of an input without a
    // sharding does not have, so the contribution is finally pinned to the input cotangent type.
    if contribution.r#type().as_ref() != input_cotangent_type {
        let axes = (0..input_cotangent_type.rank()).collect::<Vec<_>>();
        contribution = unalign_broadcast_cotangent(&contribution, input_cotangent_type, axes.as_slice())?;
    }

    Ok(contribution)
}

/// Returns the output type of broadcasting a value of `value_type` to the shape of an exemplar of `exemplar_type`,
/// where `output_axes` contains, for each axis of the value, the axis of the exemplar that it maps to. The output has
/// the exemplar's type with the value's element data type, and it keeps the exemplar's layout only when the two element
/// data types are equal, because byte strides do not carry across element widths. Unlike the static [`Broadcast`] rule,
/// an unmapped output axis and the expansion of a static size-one axis may have a dynamic extent, because the exemplar
/// supplies that extent when the program runs.
fn infer_broadcast_like_output_type(
    value_type: &ArrayType,
    exemplar_type: &ArrayType,
    output_axes: &[usize],
) -> Result<ArrayType, TypeError> {
    if value_type.memory() != exemplar_type.memory() {
        return Err(TypeError::invalid(format!(
            "`{}` input memory {} does not match exemplar memory {}",
            BROADCAST_LIKE_OPERATION_NAME,
            value_type.memory(),
            exemplar_type.memory(),
        )));
    }

    // A broadcast replicates per-device partial results unchanged, so its output is unreduced over exactly the mesh
    // axes that the broadcast input is unreduced over. The output takes the exemplar's sharding, so the two must
    // agree, or the output would claim partial results that the input does not hold (or drop the ones it holds).
    if value_type.unreduced_axes() != exemplar_type.unreduced_axes()
        || (!value_type.unreduced_axes().is_empty() && value_type.unreduced_kind() != exemplar_type.unreduced_kind())
    {
        return Err(TypeError::invalid(format!(
            "`{BROADCAST_LIKE_OPERATION_NAME}` input type `{value_type}` and exemplar type `{exemplar_type}` are not \
             unreduced over the same mesh axes",
        )));
    }
    let output_type = if value_type.data_type() == exemplar_type.data_type() {
        exemplar_type.clone()
    } else {
        exemplar_type.clone().with_data_type(value_type.data_type()).with_layout(None)
    };

    // A variation transition without a placement change requires its own operation, exactly as for `broadcast`.
    validate_broadcast_manual_state(value_type.sharding(), output_type.sharding())?;
    validate_broadcast_output_axes(value_type.rank(), output_type.rank(), output_axes)?;
    for (input_axis, &output_axis) in output_axes.iter().enumerate() {
        // A mapped axis keeps its extent (including an identical dynamic extent and an extent that singleton bounds
        // prove equal) or expands a static size-one axis to the exemplar's extent.
        let input_dimension = value_type.dimension(input_axis);
        let output_dimension = output_type.dimension(output_axis);
        let same_extent = input_dimension == output_dimension
            || match (&input_dimension, &output_dimension) {
                (Dimension::Static(size), dimension) | (dimension, Dimension::Static(size)) => {
                    dimension.bounds() == Dimension::Static(*size).bounds()
                }
                _ => false,
            };
        if !same_extent && input_dimension != Dimension::Static(1) {
            return Err(TypeError::invalid(format!(
                "`{BROADCAST_LIKE_OPERATION_NAME}` input axis {input_axis} has size {input_dimension}, which is \
                 neither the exemplar size {output_dimension} nor 1",
            )));
        }
    }

    if let Some(layout) = output_type.layout() {
        output_type.validate_shard_layout(layout, output_type.sharding(), false)?;
    }

    Ok(output_type)
}

/// Infers the result of the canonical mixed broadcast from its explicit output extent types.
fn infer_explicit_broadcast_output_type(
    input: &ArrayType,
    output_shape: Shape,
    operation: &DynamicBroadcastOperation,
) -> Result<ArrayType, TypeError> {
    let output_rank = output_shape.rank();
    validate_broadcast_output_axes(input.rank(), output_rank, operation.output_axes())?;
    for (input_axis, &output_axis) in operation.output_axes().iter().enumerate() {
        let input_dimension = input.dimension(input_axis);
        let output_dimension = output_shape.dimensions()[output_axis].clone();
        match (input_dimension, output_dimension) {
            (input_dimension, output_dimension) if input_dimension == output_dimension => {
                // Equal axes preserve their extent, including the identity of an equal dynamic extent.
            }
            (Dimension::Static(size), Dimension::Dynamic(variable))
            | (Dimension::Dynamic(variable), Dimension::Static(size))
                if variable.bounds() == Dimension::Static(size).bounds() =>
            {
                // Explicit dimension inputs canonicalize exact bounds to static extents even when the array's
                // dimension retains its symbolic representation, so both representations describe the same size.
            }
            (Dimension::Static(1), _) => {
                // The explicit output extent input supplies the runtime replication count that the metadata-only
                // homogeneous operation lacks, so a unit input may expand to either a static or dynamic extent.
            }
            (Dimension::Static(input_extent), Dimension::Static(output_extent)) => {
                return Err(TypeError::invalid(format!(
                    "broadcasting input axis {} has size {}, which is neither {} nor 1",
                    input_axis, input_extent, output_extent,
                )));
            }
            (input_dimension, output_dimension) => {
                return Err(TypeError::invalid(format!(
                    "broadcasting input axis {input_axis} has size {input_dimension} but the output has size \
                     {output_dimension}; a dynamic dimension only broadcasts to an identical dynamic dimension",
                )));
            }
        }
    }

    let output_sharding = match operation.output_sharding() {
        Some(sharding) => Some(sharding.clone()),
        None => input
            .sharding()
            .map(|sharding| sharding.with_broadcasted_dimensions(output_rank, operation.output_axes()))
            .transpose()
            .map_err(|error| TypeError::invalid(error.to_string()))?,
    };

    validate_broadcast_manual_state(input.sharding(), output_sharding.as_ref())?;

    let mut output_type =
        if input.shape() == &output_shape && operation.output_axes().iter().copied().eq(0..input.rank()) {
            input.clone()
        } else {
            ArrayType::new(input.data_type(), output_shape).with_memory(input.memory())
        }
        .with_sharding(output_sharding)
        .map_err(|error| TypeError::invalid(error.to_string()))?;

    if let Some(layout) = operation.output_layout() {
        output_type = output_type.with_layout(layout.clone());
    }

    if let Some(layout) = output_type.layout() {
        output_type.validate_shard_layout(layout, output_type.sharding(), false)?;
    }

    Ok(output_type)
}

/// Validates that broadcasting preserves manual state except variation introduced by global dimension placement.
fn validate_broadcast_manual_state(input: Option<&Sharding>, output: Option<&Sharding>) -> Result<(), TypeError> {
    let input_varying = input.map(Sharding::varying_manual_axes).cloned().unwrap_or_default();
    let output_varying = output.map(Sharding::varying_manual_axes).cloned().unwrap_or_default();
    let placed_manual_axes = |sharding: Option<&Sharding>| {
        sharding
            .into_iter()
            .flat_map(|sharding| {
                sharding
                    .dimensions()
                    .iter()
                    .flat_map(|dimension| match dimension {
                        ShardingDimension::Replicated | ShardingDimension::Unconstrained => [].iter(),
                        ShardingDimension::Sharded(names) => names.iter(),
                    })
                    .filter(move |name| sharding.mesh().axis_type(name) == Some(MeshAxisType::Manual))
            })
            .cloned()
            .collect::<BTreeSet<_>>()
    };

    let input_placement = placed_manual_axes(input);
    let output_placement = placed_manual_axes(output);
    let mut allowed_varying = input_varying.clone();
    allowed_varying.extend(output_placement.difference(&input_placement).cloned());

    if !input_varying.is_subset(&output_varying) || !output_varying.is_subset(&allowed_varying) {
        return Err(TypeError::invalid("broadcasting cannot change varying manual axes"));
    }

    let reduction_state = |sharding: Option<&Sharding>| {
        sharding
            .into_iter()
            .flat_map(|sharding| {
                sharding
                    .reduced_axes()
                    .iter()
                    .map(|axis| (axis, false))
                    .chain(sharding.unreduced_axes().iter().map(|axis| (axis, true)))
                    .filter(|(axis, _)| sharding.mesh().axis_type(axis) == Some(MeshAxisType::Manual))
                    .map(|(axis, unreduced)| (axis.clone(), unreduced))
            })
            .collect::<BTreeSet<_>>()
    };

    let input_reduction_state = reduction_state(input);
    let unreduced_kind = |sharding: Option<&Sharding>| sharding.map(Sharding::unreduced_kind).unwrap_or_default();
    if input_reduction_state != reduction_state(output)
        || (input_reduction_state.iter().any(|(_, unreduced)| *unreduced)
            && unreduced_kind(input) != unreduced_kind(output))
    {
        return Err(TypeError::invalid("broadcasting cannot change manual reduction state"));
    }

    Ok(())
}

/// Validates that `output_axes` maps each of the `input_rank` input axes to a distinct output axis below `output_rank`,
/// returning which output axes are mapped. The homogeneous validation, the mixed batching rule, and the explicit mixed
/// inference share this check so that their diagnostics cannot drift apart.
fn validate_broadcast_output_axes(
    input_rank: usize,
    output_rank: usize,
    output_axes: &[usize],
) -> Result<Vec<bool>, TypeError> {
    if output_axes.len() != input_rank {
        return Err(TypeError::invalid(format!(
            "broadcasting output axes has length {} but input has rank {}",
            output_axes.len(),
            input_rank,
        )));
    }
    let mut mapped = vec![false; output_rank];
    for (input_axis, &output_axis) in output_axes.iter().enumerate() {
        if output_axis >= output_rank {
            return Err(TypeError::invalid(format!(
                "broadcasting `output_axes[{}] = {}` is out of bounds for output rank {}",
                input_axis, output_axis, output_rank,
            )));
        }
        if mapped[output_axis] {
            return Err(TypeError::invalid(format!(
                "broadcasting output axes map two input axes to output axis {output_axis}",
            )));
        }
        mapped[output_axis] = true;
    }
    Ok(mapped)
}

/// Lifts an explicit homogeneous broadcast output `layout` across a batch axis of static size `axis_size` inserted at
/// logical position `batch_axis`, keeping each batch item's storage exactly as `item_type` lays it out. A tiled layout
/// gains the batch axis as its most major physical dimension, so items are stored one after another and the tiles
/// keep addressing the same minor dimensions. A strided layout gains a batch stride equal to one item's storage span,
/// which requires the item's extents to be static; dynamic extents have no static span and are rejected.
fn lift_broadcast_output_layout(
    layout: &Layout,
    item_type: &ArrayType,
    batch_axis: usize,
    axis_size: usize,
) -> Result<Layout, TypeError> {
    match layout {
        Layout::Tiled(layout) => {
            let mut minor_to_major = layout
                .minor_to_major()
                .iter()
                .map(|&axis| if axis >= batch_axis { axis + 1 } else { axis })
                .collect::<Vec<_>>();
            minor_to_major.push(batch_axis);
            Ok(Layout::Tiled(TiledLayout::new(minor_to_major, layout.tiles().to_vec())))
        }
        Layout::Strided(layout) => {
            let addressing = ArrayAddressing::new(item_type.clone()).map_err(|error| {
                TypeError::invalid(format!(
                    "mapped batching of a `{BROADCAST_OPERATION_NAME}` with an explicit strided output layout requires \
                     static output extents to derive the batch stride: {error}",
                ))
            })?;
            let batch_stride = isize::try_from(addressing.storage_byte_len()).map_err(|_| {
                TypeError::invalid(format!(
                    "mapped batching of a `{}` with {} items of {} bytes each \
                     overflows the strided layout's byte offsets",
                    BROADCAST_OPERATION_NAME,
                    axis_size,
                    addressing.storage_byte_len(),
                ))
            })?;
            let mut strides = layout.strides().to_vec();
            strides.insert(batch_axis, batch_stride);
            Ok(Layout::Strided(StridedLayout::new(strides)))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::collections::HashMap;
    use std::fmt::Debug;
    use std::marker::PhantomData;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, DataType, DimensionBounds, DimensionError,
        DimensionValue, DimensionVariable, Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType,
        SerializedDimensionVariable, Sharding, ShardingDimension, StridedLayout, Tile, TileDimension, f8e8m0fnu,
    };
    use crate::batching::{BatchAxis, BatchingTracer, batch};
    use crate::contexts::{EagerContext, StagingContext};
    use crate::differentiation::{DifferentiationError, TransposableOperation, TranspositionContext, differentiate_at};
    use crate::macros::{
        check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_transposition, check_operation_type_inference,
    };
    use crate::operations::assertions::GuardOperation;
    use crate::operations::reductions::{Reduce, ReductionKind};
    use crate::parameters::{Parameter, Placeholder};
    use crate::partial::PartialValue;
    use crate::programs::serialization::{
        MAXIMUM_SERIALIZED_RECORDS, SerializableOperation, SerializationDecoder, SerializationEncoder,
        SerializationError,
    };
    use crate::programs::{
        AttachedRegions, EffectClasses, EmptyRegionDriver, ProgramBuilder, ProgramError, Provenance, ProvenanceScope,
        Typed, TypedProgram, ValueDomainDispatch,
    };
    use crate::tracing::TracingContext;

    use super::*;

    /// Value wrapper that dispatches through a deliberately malformed context in either array language.
    #[derive(Clone, Debug)]
    struct DispatchValue<V: Value, O: Clone + Debug> {
        value: V,
        output_count: usize,
        operation: PhantomData<O>,
    }

    impl<V: Value, O: Clone + Debug> Display for DispatchValue<V, O> {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "{}", self.value)
        }
    }

    impl<V: Value, O: Clone + Debug> Parameter for DispatchValue<V, O> {}

    impl<V: Value, O: Clone + Debug> Typed for DispatchValue<V, O> {
        type Type = V::Type;

        fn r#type(&self) -> Cow<'_, Self::Type> {
            self.value.r#type()
        }
    }

    impl<V: Value, O: Debug + Operation<Type = V::Type>> Value for DispatchValue<V, O> {
        type Dispatch = ValueDomainDispatch;
        type Domain = InvalidOutputContext<V, O>;

        fn domain(&self) -> Self::Domain {
            InvalidOutputContext(self.output_count, PhantomData)
        }
    }

    /// Context that accepts valid broadcast inputs but violates the single-output contract.
    #[derive(Clone)]
    struct InvalidOutputContext<V, O>(usize, PhantomData<(V, O)>);

    impl<V: Value, O: Debug + Operation<Type = V::Type>> Domain for InvalidOutputContext<V, O> {
        type Type = V::Type;
        type Value = DispatchValue<V, O>;
        type Constant = V;
        type Operation = O;
    }

    impl<V: Value, O: Debug + Operation<Type = V::Type>> Context for InvalidOutputContext<V, O>
    where
        O: OperationProvider<V::Type, GuardOperation<V::Type>, Operation = O>,
    {
        fn lift(&self, value: V) -> Result<Self::Value, ProgramError> {
            Ok(DispatchValue { value, output_count: self.0, operation: PhantomData })
        }

        fn bind<'r, Operation: Into<O>, R: Into<AttachedRegions<'r, V, O>>>(
            &self,
            _operation: Operation,
            _regions: R,
            inputs: &[Self::Value],
        ) -> Result<Vec<Self::Value>, ProgramError>
        where
            V: 'r,
            O: 'r,
        {
            Ok(vec![inputs[0].clone(); self.0])
        }

        fn is_eager(&self) -> bool {
            true
        }

        fn provenance(&self) -> Provenance {
            Provenance::unknown()
        }

        fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, _origin: Provenance, function: F) -> R {
            function()
        }

        fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, _scope: ProvenanceScope, function: F) -> R {
            function()
        }
    }

    #[test]
    fn test_broadcast() {
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);

        // Operation identity and accessors.
        assert_eq!(operation.name(), BROADCAST_OPERATION_NAME);
        assert_eq!(format!("{operation}"), "broadcast [output_type=f64[2, 3], output_axes=[1]]");
        assert_eq!(*operation.output_type(), output_type);
        assert_eq!(operation, operation.clone());
        assert_ne!(operation, BroadcastOperation::new(output_type.clone(), vec![0]));
        assert_eq!(HashMap::from([(operation.clone(), "broadcast")]).get(&operation), Some(&"broadcast"));
        assert_eq!(
            format!("{operation:?}"),
            format!("BroadcastOperation {{ output_type: {output_type:?}, output_axes: [1] }}"),
        );
        assert_eq!(operation.output_axes(), &[1]);

        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::<Array, BroadcastOperation>::new();
        let program_input = builder.add_input(input_type);
        let program_output =
            builder.add_instruction(operation.clone(), Vec::new(), vec![program_input], None).unwrap()[0];
        let program = builder.build::<Array, Array>(vec![program_output], Placeholder, Placeholder).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[2, 3] = broadcast [output_type=f64[2, 3], output_axes=[1]] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_broadcast_operation_encode() {
        // Dynamic output extents encode as identity table indices, so the encoder registers the variable they
        // reference.
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type, vec![0]);
        let mut encoder = SerializationEncoder::new();
        let wire = operation.encode(&mut encoder).unwrap();
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            serde_json::json!({
                "output_type": {
                    "data_type": "F32",
                    "shape": [{ "Dynamic": 0 }, { "Static": 3 }],
                    "layout": null,
                    "memory": "Device",
                    "sharding": null,
                },
                "output_axes": [0],
            }),
        );
        assert_eq!(encoder.into_variables(), vec![SerializedDimensionVariable::new("rows", 1, Some(8))]);

        // Record budgets account for both `output_axes` and `output_type`'s shape dimensions.
        let static_operation = BroadcastOperation::new(ArrayType::new_static(DataType::F32, [2, 3]), vec![1]);
        let records = static_operation.output_axes().len() + static_operation.output_type().rank();
        let mut budget_encoder = SerializationEncoder::new();
        budget_encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - records).unwrap();
        static_operation.encode(&mut budget_encoder).unwrap();
        assert_eq!(
            budget_encoder.reserve_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_broadcast_operation_decode() {
        // Dynamic output extents resolve through the decoder's identity table, and unknown fields are rejected
        // by serde.
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let wire = serde_json::from_value::<SerializedBroadcastOperation>(serde_json::json!({
            "output_type": {
                "data_type": "F32",
                "shape": [{ "Dynamic": 0 }, { "Static": 3 }],
                "layout": null,
                "memory": "Device",
                "sharding": null,
            },
            "output_axes": [0],
        }))
        .unwrap();
        assert_eq!(
            BroadcastOperation::decode(wire, &SerializationDecoder::new(vec![rows.clone()])),
            Ok(BroadcastOperation::new(
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(3)])),
                vec![0],
            )),
        );
        assert!(
            serde_json::from_str::<SerializedBroadcastOperation>(concat!(
                r#"{"output_type":{"data_type":"F32","shape":[],"layout":null,"memory":"Device","sharding":null},"#,
                r#""output_axes":[],"extra":1}"#,
            ))
            .is_err()
        );

        // Record budgets account for both `output_axes` and `output_type`'s shape dimensions.
        let static_operation = BroadcastOperation::new(ArrayType::new_static(DataType::F32, [2, 3]), vec![1]);
        let records = static_operation.output_axes().len() + static_operation.output_type().rank();
        let static_wire = serde_json::from_value::<SerializedBroadcastOperation>(serde_json::json!({
            "output_type": {
                "data_type": "F32",
                "shape": [{ "Static": 2 }, { "Static": 3 }],
                "layout": null,
                "memory": "Device",
                "sharding": null,
            },
            "output_axes": [1],
        }))
        .unwrap();
        let budget_decoder = SerializationDecoder::new(Vec::new());
        budget_decoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - records).unwrap();
        assert_eq!(BroadcastOperation::decode(static_wire, &budget_decoder), Ok(static_operation));
        assert_eq!(
            budget_decoder.reserve_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_broadcast_type_inference() {
        // Singleton symbolic extents retain their identity when restoring a refined cotangent signature.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(4, Some(5)).unwrap());
        let output = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        assert_eq!(
            BroadcastOperation::new(output.clone(), vec![0])
                .infer_output_types(&[ArrayType::new_static(DataType::F64, [4])], &[]),
            Ok(vec![output]),
        );

        // Broadcasting is regionless even when its input and output metadata are otherwise valid.
        assert_eq!(
            BroadcastOperation::new(ArrayType::scalar(DataType::F32), vec![]).infer_output_types(
                &[ArrayType::scalar(DataType::F32)],
                &[RegionInterface::new(vec![], vec![], EffectClasses::NONE)],
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );
        assert_eq!(
            BroadcastOperation::new(
                ArrayType::new_static(DataType::F32, [3]).with_layout(Layout::Strided(StridedLayout::new(vec![2]))),
                vec![],
            )
            .infer_output_types(&[ArrayType::scalar(DataType::F32)], &[]),
            Err(TypeError::invalid(
                "strided layout stride 2 on axis 0 is smaller than the 4-byte span occupied by more minor axes and \
                 may alias array elements",
            )),
        );
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);

        // Type inference validates the axis mapping and returns the target type.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        check_operation_type_inference!(
            operation = operation.clone(),
            cases = [
                {
                    input_types = [input_type.clone()],
                    output_types = [output_type.clone()],
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
                {
                    input_types = [ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]))],
                    error = "broadcasting input data type `f32` does not match output data type `f64`",
                },
                {
                    input_types = [output_type.clone()],
                    error = "broadcasting output axes has length 1 but input has rank 2",
                },
                {
                    input_types = [ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]))],
                    error = "broadcasting input axis 0 has size 2, which is neither 3 nor 1",
                },
            ],
        );
    }

    #[test]
    fn test_broadcast_type_inference_shard_layouts() {
        // A layout describes each shard, so the byte strides `[8, 4]` of a dense `f32[4, 2]` column shard are valid
        // for an `f32[4, 4]` value that is split into two column shards (e.g., the output of a `place` onto those
        // shards), although they would overlap the rows of the whole value. Every form of broadcasting accepts that
        // type, and rejects strides that overlap the elements of a shard.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns =
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
        let unplaced_type = ArrayType::new_static(DataType::F32, [4, 4]).with_sharding(columns.clone()).unwrap();
        let shard_strides = Layout::Strided(StridedLayout::new(vec![8, 4]));
        let overlapping = Layout::Strided(StridedLayout::new(vec![4, 8]));
        let placed_type = unplaced_type.clone().with_layout(shard_strides.clone());
        let overlap_error = "strided layout stride 8 on axis 1 is smaller than the 16-byte span occupied by more minor \
                             axes and may alias array elements";
        check_operation_type_inference!(
            operation = BroadcastOperation::new(placed_type.clone(), vec![0, 1]),
            cases = [{
                input_types = [placed_type.clone()],
                output_types = [placed_type.clone()],
            }],
        );
        check_operation_type_inference!(
            operation = BroadcastOperation::new(unplaced_type.clone().with_layout(overlapping.clone()), vec![0, 1]),
            cases = [{
                input_types = [placed_type.clone()],
                error = overlap_error,
            }],
        );
        check_operation_type_inference!(
            operation = BroadcastLikeOperation::new(vec![0, 1]),
            cases = [{
                input_types = [unplaced_type.clone(), placed_type.clone()],
                output_types = [placed_type.clone()],
            }],
        );
        let dimension_type = |extent: usize| ArrayIrType::Dimension(DimensionType::from(Dimension::Static(extent)));
        for (layout, expected) in [(shard_strides, Ok(placed_type.clone())), (overlapping, Err(overlap_error))] {
            assert_eq!(
                DynamicBroadcastOperation::new(vec![0, 1])
                    .with_output_sharding(columns.clone())
                    .with_output_layout(layout)
                    .infer_output_types(
                        &[ArrayIrType::Array(unplaced_type.clone()), dimension_type(4), dimension_type(4)],
                        &[],
                    ),
                expected.map(|r#type| vec![ArrayIrType::Array(r#type)]).map_err(TypeError::invalid),
            );
        }
    }

    #[test]
    fn test_broadcast_type_inference_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("devices", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let invariant = ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap();
        let varying = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["devices"]).unwrap())
            .unwrap();
        assert_eq!(Broadcast::broadcast(&varying, varying.clone(), &[]), Ok(varying.clone()));
        let materialized = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["devices"])])
                    .unwrap()
                    .with_varying_manual_axes(["devices"])
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(Broadcast::broadcast(&invariant, materialized.clone(), &[]), Ok(materialized.clone()));
        let materialize_operation =
            DynamicBroadcastOperation::new(Vec::new()).with_output_sharding(materialized.sharding().cloned());
        assert_eq!(
            infer_explicit_broadcast_output_type(&invariant, materialized.shape().clone(), &materialize_operation),
            Ok(materialized.clone()),
        );
        let replicated_vector = ArrayType::new(DataType::F32, materialized.shape().clone())
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        assert_eq!(Broadcast::broadcast(&replicated_vector, materialized.clone(), &[0]), Ok(materialized.clone()),);
        let placed_invariant = materialized
            .clone()
            .with_sharding(
                materialized.sharding().unwrap().clone().with_varying_manual_axes(Vec::<String>::new()).unwrap(),
            )
            .unwrap();
        assert!(matches!(
            Broadcast::broadcast(&placed_invariant, materialized, &[0]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "broadcasting cannot change varying manual axes",
        ));
        assert!(matches!(
            Broadcast::broadcast(&varying, invariant.clone(), &[]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "broadcasting cannot change varying manual axes",
        ));
        assert!(matches!(
            Broadcast::broadcast(&invariant, varying.clone(), &[]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "broadcasting cannot change varying manual axes",
        ));
        let operation = DynamicBroadcastOperation::new(Vec::new()).with_output_sharding(invariant.sharding().cloned());
        assert_eq!(
            infer_explicit_broadcast_output_type(&varying, varying.shape().clone(), &operation),
            Err(TypeError::invalid("broadcasting cannot change varying manual axes")),
        );
        let reduced = invariant
            .clone()
            .with_sharding(Sharding::replicated(mesh.clone(), 0).with_reduced_axes(["devices"]).unwrap())
            .unwrap();
        let unreduced = invariant
            .clone()
            .with_sharding(Sharding::replicated(mesh, 0).with_unreduced_axes(["devices"]).unwrap())
            .unwrap();
        assert_eq!(Broadcast::broadcast(&reduced, reduced.clone(), &[]), Ok(reduced.clone()));
        for input in [reduced, unreduced] {
            assert_eq!(
                infer_explicit_broadcast_output_type(&input, input.shape().clone(), &operation),
                Err(TypeError::invalid("broadcasting cannot change manual reduction state")),
            );
            assert!(matches!(
                Broadcast::broadcast(&input, invariant.clone(), &[]),
                Err(ProgramError::Type(TypeError::Invalid { message }))
                    if message == "broadcasting cannot change manual reduction state",
            ));
        }
    }

    #[test]
    fn test_broadcast_type_inference_identity_instantiation() {
        // The output type stored in the operation names the same dimension identity as the input type, so
        // instantiating the program's identities renames both and the imported broadcast keeps the caller's identity.
        let bounds = DimensionBounds::new(1, Some(9)).unwrap();
        let source = DimensionVariable::new("source", bounds);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(source.clone())]));
        let output_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(source)]));
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(input_type);
        let output = builder
            .add_instruction(BroadcastOperation::new(output_type, vec![1]), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        let target = DimensionVariable::new("target", bounds);
        let target_input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(target.clone())]));
        let target_output_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(target)]));
        let instantiated = program
            .with_instantiated_type_identities(std::slice::from_ref(&target_input_type))
            .unwrap()
            .into_owned();
        assert_eq!(instantiated.output_types(), vec![target_output_type.clone()]);
        assert_eq!(
            instantiated.to_string(),
            indoc! {"
                lambda %0:f64[target] .
                let %1:f64[2, target] = broadcast [output_type=f64[2, target], output_axes=[1]] %0
                in (%1)
            "}
            .trim_end(),
        );

        let mut destination = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let imported_input = destination.add_input(target_input_type);
        let imported_outputs = destination.splice_program(&instantiated, &[imported_input]).unwrap();
        let [instruction] = destination.instructions() else {
            panic!("expected the imported broadcast instruction");
        };
        assert_eq!(instruction.inputs(), &[imported_input]);
        assert_eq!(instruction.outputs(), imported_outputs.as_slice());
        assert_eq!(destination.atoms()[imported_outputs[0].index()].r#type().as_ref(), &target_output_type);
    }

    #[test]
    fn test_broadcast_interpretation() {
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);

        // Interpretation replicates the payload along the added axis.
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        let output = operation
            .interpret(&EagerContext::<Array>::new(), &EmptyRegionDriver, std::slice::from_ref(&input))
            .unwrap();
        assert_eq!(*output[0].r#type(), output_type);
        assert_eq!(output[0].to_f64s(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

        // Invalid interpreter arity reports the exact program error.
        assert_eq!(
            InterpretableOperation::<EagerContext<Array>>::interpret(
                &operation,
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[],
            ),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );
    }

    #[test]
    fn test_broadcast_interpretation_refines_mapped_dynamic_dimensions() {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(3)).unwrap());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into()]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let operation = BroadcastOperation::new(output_type.clone(), vec![0]);
        let context = EagerContext::<Array>::new();
        for elements in [&[1f32][..], &[1f32, 2.][..]] {
            let input = Array::from_elements(ArrayType::new_static(DataType::F32, [elements.len()]), elements).unwrap();
            assert_eq!(
                operation.interpret(&context, &EmptyRegionDriver, &[input]),
                Ok(vec![
                    Array::from_elements(
                        output_type.clone().with_shape(Shape::new(vec![elements.len().into()])),
                        elements,
                    )
                    .unwrap()
                ]),
            );
        }

        // The refined dimensions must respect their declared bounds and repeated-identity equality.
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [3]), &[1f32, 2., 3.]).unwrap();
        assert_eq!(
            operation.interpret(&context, &EmptyRegionDriver, &[input]),
            Err(ProgramError::Type(
                DimensionError::BindingOutOfBounds {
                    variable: "extent".to_string(),
                    value: 3,
                    bounds: extent.bounds(),
                }
                .into()
            )),
        );
        let repeated_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.clone().into(), extent.into()]));
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 2]), &[1f32, 2.]).unwrap();
        assert_eq!(
            BroadcastOperation::new(repeated_type, vec![0, 1]).interpret(&context, &EmptyRegionDriver, &[input]),
            Err(ProgramError::Type(
                DimensionError::InputDimensionMismatch { dimension: "extent".to_string(), expected: 1, actual: 2 }
                    .into()
            )),
        );
    }

    #[test]
    fn test_broadcast_partial_evaluation() {
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);

        // Check standard partial evaluation with known and residual inputs.
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        let expected = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = operation.clone(),
            cases = [
                {
                    inputs = [(@known, input.clone())],
                    outputs = [(@known, expected.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = input.r#type().into_owned(), replay = input.clone()))],
                    outputs = [(@residual, expected)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_broadcast_batching() {
        // Batching preserves replicated inputs and lifts mapped inputs through the explicit output-axis mapping.
        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(
                ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 4.into()])),
                vec![0],
            ),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@replicated, Array::vector(vec![1.0, 2.0, 3.0]).unwrap())],
                    outputs = [(@replicated, Array::matrix(
                        3,
                        4,
                        vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 0), Array::matrix(
                        2,
                        3,
                        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    ).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                        ArrayType::new(
                            DataType::F64,
                            Shape::new(vec![2.into(), 3.into(), 4.into()]),
                        ),
                        &[
                            1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0,
                            3.0, 4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0,
                            6.0, 6.0,
                        ],
                    ).unwrap())],
                },
            ],
        );

        // An explicit output layout is kept for a replicated input and lifted across the inserted batch axis for a
        // mapped input, so every item keeps exactly the storage the operation lays out. A tiled layout gains the batch
        // axis as its most major physical dimension wherever that axis is inserted.
        let tiled_output_type = ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 4.into()]))
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(tiled_output_type.clone(), vec![0]),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@replicated, Array::vector(vec![1.0, 2.0, 3.0]).unwrap())],
                    outputs = [(@replicated, Array::from_elements::<f64>(
                        tiled_output_type.clone(),
                        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 0), Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                        ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into(), 4.into()]))
                            .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 2, 0], vec![]))),
                        &[
                            1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
                            4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0,
                        ],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 1), Array::matrix(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap())],
                    outputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                        ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 2.into(), 4.into()]))
                            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 2, 1], vec![]))),
                        &[
                            1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0, 2.0,
                            5.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 3.0, 6.0, 6.0, 6.0, 6.0,
                        ],
                    ).unwrap())],
                },
            ],
        );

        // A strided layout gains a batch stride equal to one item's storage span at the batch position.
        let strided_output_type = ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 4.into()]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![8, 24])));
        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(strided_output_type.clone(), vec![0]),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@replicated, Array::vector(vec![1.0, 2.0, 3.0]).unwrap())],
                    outputs = [(@replicated, Array::from_elements::<f64>(
                        strided_output_type.clone(),
                        &[1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 0), Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                        ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into(), 4.into()]))
                            .with_layout(Layout::Strided(StridedLayout::new(vec![96, 8, 24]))),
                        &[
                            1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
                            4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0,
                        ],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 1), Array::matrix(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap())],
                    outputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                        ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 2.into(), 4.into()]))
                            .with_layout(Layout::Strided(StridedLayout::new(vec![8, 96, 24]))),
                        &[
                            1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0, 2.0,
                            5.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 3.0, 6.0, 6.0, 6.0, 6.0,
                        ],
                    ).unwrap())],
                },
            ],
        );

        // The packed storage therefore holds each item's own strided storage one after another.
        let context =
            BatchingContext::<_, ArrayBatchingPolicy>::new(EagerContext::<Array, ArrayOperation<Array>>::new(), 2);
        let input =
            ArrayBatch::new(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(), BatchAxis::new(0))
                .unwrap();
        let outputs = BroadcastOperation::new(strided_output_type.clone(), vec![0])
            .batch(&context, &EmptyRegionDriver, &[input])
            .unwrap();
        let first_item =
            Array::vector(vec![1.0, 2.0, 3.0]).unwrap().broadcast(strided_output_type.clone(), &[0]).unwrap();
        let second_item = Array::vector(vec![4.0, 5.0, 6.0]).unwrap().broadcast(strided_output_type, &[0]).unwrap();
        assert_eq!(
            outputs[0].value().storage_bytes(),
            [first_item.storage_bytes(), second_item.storage_bytes()].concat(),
        );

        // A strided layout over dynamic output extents has no static item span from which to derive the batch stride.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(3, Some(4)).unwrap());
        let dynamic_output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let input =
            ArrayBatch::new(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(), BatchAxis::new(0))
                .unwrap();
        assert!(matches!(
            BroadcastOperation::new(dynamic_output_type, vec![0]).batch(&context, &EmptyRegionDriver, &[input]),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == format!(
                    "mapped batching of a `{BROADCAST_OPERATION_NAME}` with an explicit strided output layout requires \
                     static output extents to derive the batch stride: cannot materialize a value of dynamically \
                     sized type `f64[extent][layout=strided{{8}}]`; dynamically shaped values exist only in array \
                     programs over `ArrayIrOperation`",
                ),
        ));
    }

    #[test]
    fn test_broadcast_batching_sharding() {
        // Explicit mapped-axis sharding remains attached to the lifted batch dimension.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let logical_output_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), Dimension::Static(4)]))
                .with_sharding(Sharding::replicated(mesh.clone(), 2))
                .unwrap();
        let expected_output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(2), Dimension::Static(3), Dimension::Static(4)]),
        )
        .with_sharding(
            Sharding::new(
                mesh,
                vec![
                    ShardingDimension::sharded(["x"]),
                    ShardingDimension::replicated(),
                    ShardingDimension::replicated(),
                ],
            )
            .unwrap(),
        )
        .unwrap();

        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(logical_output_type, vec![0]),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                    input_type,
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                ).unwrap())],
                outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(expected_output_type, &[
                        1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
                        4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0,
                    ]).unwrap())],
            }],
        );

        // A mapped physical axis retains its mesh placement even when the logical operation result has no sharding.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let expected_output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(2), Dimension::Static(3), Dimension::Static(4)]),
        )
        .with_sharding(
            Sharding::new(
                mesh,
                vec![
                    ShardingDimension::sharded(["x"]),
                    ShardingDimension::replicated(),
                    ShardingDimension::replicated(),
                ],
            )
            .unwrap(),
        )
        .unwrap();
        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(
                ArrayType::new(DataType::F64, Shape::new(vec![3.into(), 4.into()])),
                vec![0],
            ),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                    input_type,
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                ).unwrap())],
                outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(expected_output_type, &[
                        1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
                        4.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0,
                    ]).unwrap())],
            }],
        );

        // A non-monotonic axis mapping keeps an explicitly sharded mapped axis at the beginning, middle, and end of
        // the physical result, even though the logical output itself has no sharding annotation.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = ShardingDimension::sharded(["x"]);
        let replicated = ShardingDimension::replicated();
        let sharded_type = |dimensions: [usize; 3], sharding: [ShardingDimension; 3]| {
            ArrayType::new_static(DataType::F64, dimensions)
                .with_sharding(Sharding::new(mesh.clone(), sharding.to_vec()).unwrap())
                .unwrap()
        };
        check_operation_batching!(
            @exact,
            operation = BroadcastOperation::new(
                ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)])),
                vec![1, 0],
            ),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                        sharded_type([2, 2, 3], [sharded.clone(), replicated.clone(), replicated.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                        sharded_type([2, 3, 2], [sharded.clone(), replicated.clone(), replicated.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                        sharded_type([2, 2, 3], [replicated.clone(), sharded.clone(), replicated.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                    outputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                        sharded_type([3, 2, 2], [replicated.clone(), sharded.clone(), replicated.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 2), Array::from_elements::<f64>(
                        sharded_type([2, 3, 2], [replicated.clone(), replicated.clone(), sharded.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                    outputs = [(@mapped(axis = 2), Array::from_elements::<f64>(
                        sharded_type([3, 2, 2], [replicated.clone(), replicated.clone(), sharded.clone()]),
                        &[0.0; 12],
                    ).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_broadcast_differentiation() {
        // Broadcasting is structural-linear meaning that its JVP broadcasts both the primal and its tangent.
        check_operation_differentiation!(
            @approx(step = 0.125, epsilon = 1e-9),
            operation = BroadcastOperation::new(
                ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 2.into()])),
                vec![1],
            ),
            cases = [{
                primals = [Array::vector(vec![1.0, 2.0]).unwrap()],
                tangents = [Array::vector(vec![3.0, 4.0]).unwrap()],
                primal_outputs = [Array::matrix(2, 2, vec![1.0, 2.0, 1.0, 2.0]).unwrap()],
                tangent_outputs = [Array::matrix(2, 2, vec![3.0, 4.0, 3.0, 4.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2], %1:f64[2] .
                    let %2:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[1]] %0
                        %3:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[1]] %1
                    in (%2, %3)
                "},
            }],
        );
    }

    #[test]
    fn test_broadcast_differentiation_promoted_tangents() {
        // Differentiation derives the tangent target from the primal output, preserving promoted tangent types.
        let primal_type = ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(2)]));
        let tangent_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]));
        let primal_output_type =
            ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let tangent_output_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let (primal, tangent) = differentiate_at(
            Array::from_elements::<f8e8m0fnu>(
                primal_type,
                &[2.0, 4.0].map(|value| f8e8m0fnu::from_f64(value).unwrap()),
            )
            .unwrap(),
        )
        .jvp(Array::from_elements::<f32>(tangent_type, &[1.0, 3.0]).unwrap(), |value| {
            value.broadcast(primal_output_type.clone(), &[1])
        })
        .unwrap();
        assert_eq!(primal.r#type().as_ref(), &primal_output_type);
        assert_eq!(tangent.r#type().as_ref(), &tangent_output_type);
        assert_eq!(tangent.elements::<f32>(), Ok(vec![1.0, 3.0, 1.0, 3.0]));
    }

    #[test]
    fn test_broadcast_transposition() {
        // The pullback sums the output cotangent over every newly replicated output axis.
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);
        check_operation_transposition!(
            @exact,
            operation = operation,
            cases = [{
                inputs = [(@linear(type = ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![Dimension::Static(3)]),
                )))],
                output_cotangents = [Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()],
                input_cotangents = [Array::vector(vec![5.0, 7.0, 9.0]).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[2, 3] .
                    let %1:f64[3] = reduce [kind=sum, axes=[0]] %0
                    in (%1)
                "},
            }],
        );
    }

    #[test]
    fn test_broadcast_transposition_permuted_axes() {
        // Input axis 0 (size 2) maps to output axis 2 and input axis 1 (size 3) maps to output axis 0, so the pullback
        // must sum over output axis 1 and swap the surviving axes back into input order.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(3), Dimension::Static(4), Dimension::Static(2)]),
        );
        check_operation_transposition!(
            @exact,
            operation = BroadcastOperation::new(output_type.clone(), vec![2, 0]),
            cases = [{
                inputs = [(@linear(type = input_type))],
                output_cotangents = [Array::from_elements::<f64>(
                    output_type,
                    &(0..24).map(|value| value as f64).collect::<Vec<_>>(),
                ).unwrap()],
                input_cotangents = [Array::matrix(2, 3, vec![12.0, 44.0, 76.0, 16.0, 48.0, 80.0]).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[3, 4, 2] .
                    let %1:f64[3, 2] = reduce [kind=sum, axes=[1]] %0
                        %2:f64[2, 3] = transpose [permutation=[1, 0]] %1
                    in (%2)
                "},
            }],
        );
    }

    #[test]
    fn test_broadcast_transposition_expanded_unit_axis() {
        // Input axis 0 has extent 1 stretched to 2 in the target, so the pullback sums over it and restores the unit
        // axis with a reshape.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1), Dimension::Static(3)]));
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        check_operation_transposition!(
            @exact,
            operation = BroadcastOperation::new(output_type, vec![0, 1]),
            cases = [{
                inputs = [(@linear(type = input_type))],
                output_cotangents = [Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()],
                input_cotangents = [Array::matrix(1, 3, vec![5.0, 7.0, 9.0]).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[2, 3] .
                    let %1:f64[3] = reduce [kind=sum, axes=[0]] %0
                        %2:f64[1, 3] = reshape [shape=[1, 3]] %1
                    in (%2)
                "},
            }],
        );
    }

    #[test]
    fn test_broadcast_transposition_manual_placement() {
        // The pullback of one `broadcast` instruction with respect to its input.
        let pullback = |input_type: ArrayType, output_type: ArrayType, output_axes: Vec<usize>| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(input_type);
            let output = builder
                .add_instruction(BroadcastOperation::new(output_type, output_axes), Vec::new(), vec![input], None)
                .unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
                .transpose_with_respect_to(&[0], &[])
                .map(|program| program.to_string())
        };
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let placed = |r#type: ArrayType, dimensions: Vec<ShardingDimension>| {
            r#type
                .with_sharding(
                    Sharding::new(mesh.clone(), dimensions).unwrap().with_varying_manual_axes(["x"]).unwrap(),
                )
                .unwrap()
        };
        let output_type = placed(
            ArrayType::new_static(DataType::F64, [2, 3]),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated],
        );

        // Placing an invariant input along a manual mesh axis makes the output vary along that axis, which treats the
        // shared input as one copy per device, so the pullback also sums the contributions of the devices.
        let input_type = ArrayType::new_static(DataType::F64, [3])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        assert_eq!(
            pullback(input_type, output_type.clone(), vec![1]),
            Ok(indoc! {"
                lambda %0:f64[2, 3][sharding={mesh<['x'=2:manual]>, [{'x'}, {}], varying_manual={'x'}}] .
                let %1:f64[3][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    reduce [kind=sum, axes=[0]] %0
                    %2:f64[3][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        parallel_reduce [kind=sum, axis_name=\"x\", mesh=['x'=2:manual]] %1
                in (%2)
            "}
            .trim_end()
            .to_string()),
        );

        // An input without a sharding has a cotangent without one, so the summed contribution leaves the mesh again.
        let program = pullback(ArrayType::new_static(DataType::F64, [3]), output_type, vec![1]);
        assert_eq!(
            program,
            Ok(indoc! {"
                lambda %0:f64[2, 3][sharding={mesh<['x'=2:manual]>, [{'x'}, {}], varying_manual={'x'}}] .
                let %1:f64[3][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    reduce [kind=sum, axes=[0]] %0
                    %2:f64[3][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        parallel_reduce [kind=sum, axis_name=\"x\", mesh=['x'=2:manual]] %1
                    %3:f64[3] = broadcast [output_type=f64[3], output_axes=[0]] %2
                in (%3)
            "}
            .trim_end()
            .to_string()),
        );

        // A manual axis that places a mapped input dimension partitions that dimension instead of replicating the
        // input, so its devices do not hold copies whose contributions could be summed.
        let input_type = ArrayType::new_static(DataType::F64, [4])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let output_type = placed(ArrayType::new_static(DataType::F64, [4]), vec![ShardingDimension::sharded(["x"])]);
        let program = pullback(input_type, output_type, vec![0]);
        assert_eq!(
            program,
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation {
                message: "transposing a broadcast that places an input dimension along manual mesh axis `x` is not \
                          supported, because only added and stretched axes replicate the input on every device"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_broadcast_transposition_symbolic_zero() {
        // Symbolic-zero cotangents remain symbolic and acquire the input's promoted cotangent type.
        let input_type = ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(3)]));
        let output_type =
            ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);
        let input_cotangent_type = input_type.cotangent().unwrap();
        let output_cotangent_type = output_type.cotangent().unwrap();
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let contributions = {
            let mut rule_context = TranspositionContext::new(context.clone());
            let rule_inputs = &[PartialValue::Unknown(input_type)];
            let accumulators = rule_context.cotangent_accumulators(rule_inputs, &[]).unwrap();
            operation
                .transpose(
                    &mut rule_context,
                    &EmptyRegionDriver,
                    rule_inputs,
                    &[MaybeZero::Zero(output_cotangent_type)],
                    &accumulators,
                )
                .unwrap();
            rule_context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(contributions.len(), 1);
        assert!(contributions[0].is_zero());
        assert_eq!(contributions[0].r#type().as_ref(), &input_cotangent_type);
    }

    #[test]
    fn test_broadcast_transposition_integer_input() {
        // Inputs with no cotangent space receive the structural zero of that space rather than being rejected.
        let input_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(3)]));
        let output_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = BroadcastOperation::new(output_type.clone(), vec![1]);
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let contributions = {
            let mut rule_context = TranspositionContext::new(context.clone());
            let rule_inputs = &[PartialValue::Unknown(input_type.clone())];
            let accumulators = rule_context.cotangent_accumulators(rule_inputs, &[]).unwrap();
            operation
                .transpose(
                    &mut rule_context,
                    &EmptyRegionDriver,
                    rule_inputs,
                    &[MaybeZero::Zero(output_type.cotangent().unwrap())],
                    &accumulators,
                )
                .unwrap();
            rule_context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(contributions.len(), 1);
        assert!(contributions[0].is_zero());
        assert_eq!(contributions[0].r#type().as_ref(), &input_type.cotangent().unwrap());
    }

    #[test]
    fn test_broadcast_broadcast() {
        // The capability stages one homogeneous broadcast that carries the complete output type, while an exact
        // identity passes the input through without staging anything.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input = context.input(input_type.clone());
        assert_eq!(input.broadcast(input_type.clone(), &[0]).unwrap().atom_id(), input.atom_id());
        assert!(context.builder().borrow().instructions().is_empty());
        let output = input.broadcast(output_type.clone(), &[1]).unwrap();
        assert_eq!(output.r#type().as_ref(), &output_type);
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[2, 3] = broadcast [output_type=f64[2, 3], output_axes=[1]] %0
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![Array::vector(vec![1.0, 2.0, 3.0]).unwrap()]),
            Ok(vec![Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()]),
        );

        // A shape-preserving axis permutation is still a real broadcast, so it is staged even though the input and
        // output types are equal.
        let square_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input = context.input(square_type.clone());
        let output = input.broadcast(square_type.clone(), &[1, 0]).unwrap();
        assert_ne!(output.atom_id(), input.atom_id());
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:f64[2, 2] = broadcast [output_type=f64[2, 2], output_axes=[1, 0]] %0
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap()]),
            Ok(vec![Array::matrix(2, 2, vec![1.0, 3.0, 2.0, 4.0]).unwrap()]),
        );

        // Type-level validation rejects an incompatible target before anything is staged.
        assert_eq!(
            input.broadcast(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)])), &[1]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input data type `f64` does not match output data type `f32`",
            ))),
        );
    }

    #[test]
    fn test_broadcast_broadcast_invalid_output_count() {
        let array = Array::from_elements(ArrayType::scalar(DataType::I32), &[7_i32]).unwrap();

        // Exercise both missing and extra results. The context never runs the bound operation.
        for output_count in [0, 2] {
            let context = InvalidOutputContext::<Array, ArrayOperation<Array>>(output_count, PhantomData);
            let input = context.lift(array.clone()).unwrap();
            assert!(matches!(
                input.broadcast(ArrayType::new_static(DataType::I32, [2]), &[]),
                Err(ProgramError::InvalidOutputCount { expected: 1, actual }) if actual == output_count,
            ));
        }
    }

    #[test]
    fn test_broadcast_broadcast_to() {
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            input.broadcast_to(Shape::new(vec![2.into(), 3.into()])),
            Ok(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()),
        );
        assert_eq!(
            Array::scalar(7.0).unwrap().broadcast_to(Shape::new(vec![2.into(), 3.into()])),
            Ok(Array::matrix(2, 3, vec![7.0; 6]).unwrap()),
        );
        assert_eq!(input.broadcast_to(Shape::new(vec![3.into()])), Ok(input.clone()));
        assert_eq!(
            input.broadcast_to(Shape::new(vec![0.into(), 3.into()])),
            Ok(Array::matrix(0, 3, Vec::<f64>::new()).unwrap()),
        );
    }

    #[test]
    fn test_broadcast_broadcast_to_incompatible_shape() {
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            input.broadcast_to(Shape::new(vec![2.into()])),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input axis 0 has size 3, which is neither 2 nor 1",
            ))),
        );
        assert_eq!(
            input.broadcast_to(Shape::new(Vec::new())),
            Err(ProgramError::Type(TypeError::invalid("cannot broadcast rank-1 input to 0 output dimensions"))),
        );
    }

    #[test]
    fn test_broadcast_broadcast_to_metadata() {
        // Shape-preserving calls retain the physical layout; inserted axes project the sharding and retain memory.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![3.into()]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])))
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        let input = Array::from_elements::<f64>(input_type.clone(), &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(input.broadcast_to(Shape::new(vec![3.into()])).unwrap().r#type().as_ref(), &input_type);
        let expected_type = ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()]))
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])]).unwrap(),
            )
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        assert_eq!(input.broadcast_to(Shape::new(vec![2.into(), 3.into()])).unwrap().r#type().as_ref(), &expected_type);
    }

    #[test]
    fn test_broadcast_broadcast_to_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 1);
        let input = ArrayType::new_static(DataType::I32, [2]);
        let expected = input.clone().with_sharding(sharding.clone()).unwrap();
        assert_eq!(
            input.broadcast_to_with_output_sharding(Shape::new(vec![2.into()]), Some(sharding)),
            Ok(expected.clone())
        );
        assert_eq!(expected.broadcast_to_with_output_sharding(Shape::new(vec![2.into()]), None), Ok(expected));
        assert_eq!(
            input.broadcast_to_with_output_sharding(Shape::new(vec![3.into()]), None),
            Err(TypeError::invalid("broadcasting input axis 0 has size 2, which is neither 3 nor 1",).into())
        );
        assert_eq!(
            input.broadcast_to_with_output_sharding(Shape::new(vec![2.into()]), Some(Sharding::replicated(mesh, 2))),
            Err(TypeError::invalid("sharding rank (2) does not match array rank (1)").into()),
        );
    }

    #[test]
    fn test_broadcast_broadcast_to_array_ir() {
        // Array IR valuesbroadcast their array members, and first-class dimensions are rejected.
        let vector = Array::vector(vec![1.0f32, 2.0]).unwrap();
        assert_eq!(
            ArrayIrValue::Array(vector.clone()).broadcast_to([3, 2]),
            Ok(ArrayIrValue::Array(vector.broadcast_to([3, 2]).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap()).broadcast_to([2]),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_broadcast_broadcast_leading() {
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        assert_eq!(input.broadcast_leading([2]), Ok(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()));
        assert_eq!(input.broadcast_leading([0]), Ok(Array::matrix(0, 3, Vec::<f64>::new()).unwrap()));
        assert_eq!(input.broadcast_leading([]), Ok(input));
        assert_eq!(
            Array::scalar(4.0).unwrap().broadcast_leading([2, 2]),
            Ok(Array::matrix(2, 2, vec![4.0; 4]).unwrap())
        );
    }

    #[test]
    fn test_broadcast_broadcast_leading_preserves_dynamic_dimensions() {
        // Leading replication has a static count while the existing input extent keeps its symbolic identity.
        let extent = DimensionVariable::new("extent", DimensionBounds::unbounded());
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input = context.input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent.clone())])));
        let output = input.broadcast_leading([2]).unwrap();
        assert_eq!(
            output.r#type().as_ref(),
            &ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(extent)])),
        );
        assert_eq!(input.broadcast_leading([]).unwrap().atom_id(), input.atom_id());
    }

    #[test]
    fn test_broadcast_broadcast_leading_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap();
        let input = Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[3_i32, 7]).unwrap();
        let output_type = ArrayType::new_static(DataType::I32, [2, 2]).with_sharding(sharding.clone()).unwrap();
        assert_eq!(
            input.broadcast_leading_with_output_sharding([2], Some(sharding)),
            Ok(Array::from_elements(output_type, &[3_i32, 7, 3, 7]).unwrap()),
        );
    }

    #[test]
    fn test_broadcast_broadcast_leading_array_ir() {
        // Array IR valuesprepend axes to their array members, and first-class dimensions are rejected.
        let vector = Array::vector(vec![1.0f32, 2.0]).unwrap();
        assert_eq!(
            ArrayIrValue::Array(vector.clone()).broadcast_leading([3]),
            Ok(ArrayIrValue::Array(vector.broadcast_leading([3]).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap()).broadcast_leading([3]),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_broadcast_broadcast_arrays() {
        // Common shape inference must not promote either payload to the other's element type.
        let integers = Array::from_elements(ArrayType::new_static(DataType::I32, [2, 1]), &[1_i32, 2]).unwrap();
        let floats = Array::from_elements(ArrayType::new_static(DataType::F32, [3]), &[3_f32, 4.0, 5.0]).unwrap();
        assert_eq!(
            Array::broadcast_arrays(&[integers.clone(), floats]),
            Ok(vec![
                Array::from_elements(ArrayType::new_static(DataType::I32, [2, 3]), &[1_i32, 1, 1, 2, 2, 2]).unwrap(),
                Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[3_f32, 4.0, 5.0, 3.0, 4.0, 5.0])
                    .unwrap(),
            ]),
        );
        assert_eq!(Array::broadcast_arrays(&[]), Ok(Vec::new()));
        assert_eq!(Array::broadcast_arrays(std::slice::from_ref(&integers)), Ok(vec![integers]));
        let scalar = Array::from_elements(ArrayType::scalar(DataType::I32), &[7_i32]).unwrap();
        let empty = Array::from_elements(ArrayType::new_static(DataType::F32, [0]), &[] as &[f32]).unwrap();
        assert_eq!(
            Array::broadcast_arrays(&[scalar, empty.clone()]),
            Ok(vec![Array::from_elements(ArrayType::new_static(DataType::I32, [0]), &[] as &[i32]).unwrap(), empty]),
        );
        let shapes = [ArrayType::new_static(DataType::I32, [2]), ArrayType::new_static(DataType::F32, [3])];
        assert_eq!(
            ArrayType::broadcast_arrays(&shapes),
            Err(TypeError::invalid("failed to broadcast shape `[2]` to shape `[3]`").into()),
        );
    }

    #[test]
    fn test_broadcast_broadcast_arrays_array_ir() {
        // Array IR valuesbroadcast their array members to a common shape, and first-class dimensions are rejected.
        let vector = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let scalar = Array::scalar(5.0f32).unwrap();
        assert_eq!(
            ArrayIrValue::broadcast_arrays(&[ArrayIrValue::Array(vector.clone()), ArrayIrValue::Array(scalar.clone())]),
            Ok(Array::broadcast_arrays(&[vector, scalar]).unwrap().into_iter().map(ArrayIrValue::Array).collect()),
        );
        assert_eq!(
            ArrayIrValue::broadcast_arrays(&[ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap())]),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_array_type_broadcast() {
        // Type-level broadcasting validates arbitrary mappings without consuming the input type.
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]));
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        assert_eq!(input_type.broadcast(output_type.clone(), &[1]), Ok(output_type.clone()));
        assert_eq!(
            input_type.broadcast(output_type.clone().with_memory(Memory::Host { pinned: true }), &[1]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input memory Device does not match output memory Host[Pinned]".to_string(),
            ))),
        );
        assert_eq!(
            input_type.broadcast(output_type.clone(), &[2]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting `output_axes[0] = 2` is out of bounds for output rank 2".to_string(),
            ))),
        );
        assert_eq!(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), Dimension::Static(3)]))
                .broadcast(output_type, &[1, 1]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting output axes map two input axes to output axis 1".to_string(),
            ))),
        );

        // A dynamic input dimension maps only to the identical dynamic dimension, while replicated output axes must
        // remain static because their replication counts need to be known.
        let batch = DimensionVariable::new("batch", DimensionBounds::unbounded());
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Static(3)]));
        let output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2), Dimension::Static(3)]),
        );
        assert_eq!(input_type.broadcast(output_type.clone(), &[0, 2]), Ok(output_type));

        let unbounded = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("input", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            unbounded.broadcast(
                ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                        "output",
                        DimensionBounds::non_negative(Some(4)).unwrap(),
                    ))]),
                ),
                &[0],
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input axis 0 has size input but the output has size output; a dynamic dimension \
                    only broadcasts to an identical dynamic dimension"
                    .to_string(),
            ))),
        );
        assert_eq!(
            unbounded.broadcast(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)])), &[0],),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input axis 0 has size input but the output has size 3; a dynamic dimension \
                    only broadcasts to an identical dynamic dimension"
                    .to_string(),
            ))),
        );
        assert_eq!(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1)])).broadcast(unbounded.clone(), &[0]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting cannot expand input axis 0 of size 1 into dynamic output size input".to_string(),
            ))),
        );
        assert_eq!(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)])).broadcast(unbounded, &[0]),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input axis 0 has size 3 but the output has size input; a dynamic dimension \
                    only broadcasts to an identical dynamic dimension"
                    .to_string(),
            ))),
        );
        assert_eq!(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)])).broadcast(
                ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![
                        Dimension::Dynamic(DimensionVariable::new("dynamic", DimensionBounds::unbounded())),
                        Dimension::Static(3),
                    ]),
                ),
                &[1],
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting cannot replicate the input into unmapped dynamic output axis 0 of size dynamic"
                    .to_string(),
            ))),
        );
    }

    #[test]
    fn test_array_broadcast() {
        let vector = Array::vector(vec![1.0, 2.0]).unwrap();
        let output_type = ArrayType::new_static(DataType::F64, [3, 2]);
        let broadcast = vector.broadcast(output_type.clone(), &[1]).unwrap();
        assert_eq!(broadcast.r#type().into_owned(), output_type);
        assert_eq!(broadcast.to_f64s(), vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);

        // Broadcasting reads a reversed input layout and writes the output's requested physical layout,
        // retaining zero in its holes.
        let input_type =
            ArrayType::new_static(DataType::U16, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![-2])));
        let input = Array::from_elements(input_type, &[0x1122u16, 0x3344]).unwrap();
        let output_type =
            ArrayType::new_static(DataType::U16, [2, 2]).with_layout(Layout::Strided(StridedLayout::new(vec![6, 2])));
        let broadcast = input.broadcast(output_type.clone(), &[1]).unwrap();
        assert_eq!(broadcast.r#type().as_ref(), &output_type);
        assert_eq!(broadcast.elements::<u16>(), Ok(vec![0x1122, 0x3344, 0x1122, 0x3344]));
        assert_eq!(broadcast.storage_bytes(), [0x22, 0x11, 0x44, 0x33, 0, 0, 0x22, 0x11, 0x44, 0x33]);

        // Deliberately malformed concrete values with dynamic types fail through the structured materialization
        // diagnostic before either the identity fast path or static-shape payload logic can accept or panic on them.
        let dynamic = DimensionVariable::new("dynamic", DimensionBounds::unbounded());
        let dynamic_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(dynamic.clone()), Dimension::Dynamic(dynamic)]),
        );
        let dynamic = Array::new_unchecked(
            dynamic_type.clone(),
            Arc::new([1.0f64, 2.0, 3.0, 4.0].into_iter().flat_map(f64::to_le_bytes).collect()),
        );
        for output_axes in [vec![0, 1], vec![1, 0]] {
            assert!(matches!(
                dynamic.broadcast(dynamic_type.clone(), output_axes.as_slice()),
                Err(ProgramError::Type(TypeError::Invalid { message }))
                    if message == "cannot materialize a value of dynamically sized type `f64[dynamic, dynamic]`",
            ));
        }
    }

    #[test]
    fn test_array_broadcast_rejects_oversized_storage() {
        let output_type =
            ArrayType::new_static(DataType::U8, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        let scalar = Array::scalar(1u8).unwrap();
        assert_eq!(
            scalar.broadcast(output_type.clone(), &[]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `{output_type}` requires more storage bytes than the host can allocate",
            )))),
        );
    }

    #[test]
    fn test_array_broadcast_axis_mappings_and_metadata() {
        // Arbitrary axis mappings replicate the payload along every unmapped target axis.
        let target = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(2), Dimension::Static(3), Dimension::Static(2)]),
        );
        let output = Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap().broadcast(target, &[0, 2]).unwrap();
        assert_eq!(output.to_f64s(), vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);

        // Static unit axes stretch to the target extent, and empty target dimensions produce empty payloads.
        let target = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let output = Array::matrix(1, 3, vec![1.0, 2.0, 3.0]).unwrap().broadcast(target, &[0, 1]).unwrap();
        assert_eq!(output.to_f64s(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let target = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(0), Dimension::Static(2)]));
        let output = Array::vector(vec![1.0, 2.0]).unwrap().broadcast(target, &[1]).unwrap();
        assert_eq!(output.to_f64s(), Vec::<f64>::new());

        // The eager backend primitive preserves leading and right-aligned axis mappings.
        let output = Array::vector(vec![1.0, 2.0, 3.0])
            .unwrap()
            .broadcast(ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()])), &[1])
            .unwrap();
        assert_eq!(*output.r#type(), ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()])));
        assert_eq!(output.to_f64s(), vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let output = Array::scalar(7.0)
            .unwrap()
            .broadcast(ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()])), &[])
            .unwrap();
        assert_eq!(output.to_f64s(), vec![7.0; 6]);
        assert_eq!(
            Array::scalar(1.0)
                .unwrap()
                .broadcast(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(0)])), &[],),
            Ok(Array::from_elements::<f64>(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(0)])), &[])
                .unwrap()),
        );

        // Explicit output types carry placement metadata; an exact identity preserves the complete type.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![8])))
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        let input = Array::from_elements::<f64>(input_type.clone(), &[1.0, 2.0, 3.0]).unwrap();
        let identity = input.broadcast(input_type.clone(), &[0]).unwrap();
        assert_eq!(*identity.r#type(), input_type);
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()]))
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])])
                    .unwrap(),
            )
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        let output = input.broadcast(output_type, &[1]).unwrap();
        assert_eq!(output.r#type().memory(), Memory::Host { pinned: true });
        assert_eq!(output.r#type().layout(), None);
        assert_eq!(
            output.r#type().sharding(),
            Some(
                &Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],)
                    .unwrap(),
            ),
        );

        // Oversized target shapes fail through checked element-count arithmetic instead of panicking or wrapping.
        assert_eq!(
            Array::scalar(1.0).unwrap().broadcast(
                ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(2)]),),
                &[],
            ),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "shape [{}, 2] element count does not fit in `usize`",
                usize::MAX,
            )))),
        );
    }

    #[test]
    fn test_array_broadcast_structural_zero() {
        let input = Array::new(ArrayType::scalar(DataType::Zero), vec![]).unwrap();
        let output_type = ArrayType::new_static(DataType::Zero, [usize::MAX]);
        let output = input.broadcast(output_type.clone(), &[]).unwrap();
        assert_eq!(output.r#type().as_ref(), &output_type);
        assert!(output.storage_bytes().is_empty());
    }

    #[test]
    fn test_broadcast_like() {
        // Verify the operation's payload and rendering.
        let operation = BroadcastLikeOperation::new(vec![1]);
        assert_eq!(operation.output_axes(), &[1]);
        assert_eq!(operation.to_string(), "broadcast_like [output_axes=[1]]");

        // Verify the operation's textual form when it appears in a program.
        let mut builder = ProgramBuilder::<Array, BroadcastLikeOperation>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
        let exemplar = builder.add_input(ArrayType::new_static(DataType::F32, [2, 3]));
        let output = builder.add_instruction(operation, Vec::new(), vec![input, exemplar], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f32[2, 3] .
                let %2:f64[2, 3] = broadcast_like [output_axes=[1]] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_broadcast_like_operation_serialization() {
        let operation = BroadcastLikeOperation::new(vec![1, 3]);
        let encoded = serde_json::to_value(&operation).unwrap();
        assert_eq!(encoded, serde_json::json!([1, 3]));
        assert_eq!(serde_json::from_value::<BroadcastLikeOperation>(encoded).unwrap(), operation);
    }

    #[test]
    fn test_broadcast_like_type_inference() {
        // The output has the exemplar's type with the element data type of the broadcast input. Unlike `broadcast`,
        // an unmapped output axis and an expanded size-one axis may have a dynamic extent, because the exemplar
        // supplies it.
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(8)).unwrap());
        let r#type =
            |data_type: DataType, dimensions: Vec<Dimension>| ArrayType::new(data_type, Shape::new(dimensions));
        check_operation_type_inference!(
            operation = BroadcastLikeOperation::new(vec![1]),
            cases = [
                {
                    input_types = [
                        ArrayType::new_static(DataType::F64, [3]),
                        ArrayType::new_static(DataType::F32, [2, 3]),
                    ],
                    output_types = [ArrayType::new_static(DataType::F64, [2, 3])],
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F32, [3]),
                        r#type(DataType::F32, vec![Dimension::Dynamic(size.clone()), 3.into()]),
                    ],
                    output_types = [r#type(DataType::F32, vec![Dimension::Dynamic(size.clone()), 3.into()])],
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F32, [1]),
                        r#type(DataType::F32, vec![2.into(), Dimension::Dynamic(size.clone())]),
                    ],
                    output_types = [r#type(DataType::F32, vec![2.into(), Dimension::Dynamic(size.clone())])],
                },
                {
                    input_types = [
                        r#type(DataType::F32, vec![Dimension::Dynamic(size.clone())]),
                        r#type(DataType::F32, vec![2.into(), Dimension::Dynamic(size.clone())]),
                    ],
                    output_types = [r#type(DataType::F32, vec![2.into(), Dimension::Dynamic(size.clone())])],
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F32, [4]),
                        ArrayType::new_static(DataType::F32, [2, 3]),
                    ],
                    error = format!(
                        "`{BROADCAST_LIKE_OPERATION_NAME}` input axis 0 has size 4, which is neither the exemplar \
                         size 3 nor 1",
                    ),
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::F32, [2, 3]),
                        ArrayType::new_static(DataType::F32, [2, 3]),
                    ],
                    error = "broadcasting output axes has length 1 but input has rank 2",
                },
            ],
        );

        // The output keeps the exemplar's layout for an unchanged element data type and takes the default layout
        // otherwise, and both inputs must be in the same memory space.
        let operation = BroadcastLikeOperation::new(vec![0]);
        let exemplar_type =
            ArrayType::new_static(DataType::F32, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        assert_eq!(
            operation.infer_output_types(&[ArrayType::new_static(DataType::F32, [1]), exemplar_type.clone()], &[]),
            Ok(vec![exemplar_type.clone()]),
        );
        assert_eq!(
            operation.infer_output_types(&[ArrayType::new_static(DataType::F64, [1]), exemplar_type.clone()], &[]),
            Ok(vec![ArrayType::new_static(DataType::F64, [2])]),
        );
        let pinned_type = ArrayType::new_static(DataType::F32, [1]).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            operation.infer_output_types(&[pinned_type.clone(), exemplar_type.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{BROADCAST_LIKE_OPERATION_NAME}` input memory {} does not match exemplar memory {}",
                pinned_type.memory(),
                exemplar_type.memory(),
            ))),
        );

        // The output takes the exemplar's sharding. Placing a replicated input along a manual axis makes the output
        // vary along it, as for `broadcast`, while the unreduced mesh axes of the two inputs must agree, because a
        // broadcast replicates per-device partial results unchanged.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated_type = ArrayType::new_static(DataType::F32, [1])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let sharded_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])
                    .unwrap()
                    .with_varying_manual_axes(["x"])
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            operation.infer_output_types(&[replicated_type.clone(), sharded_type.clone()], &[]),
            Ok(vec![sharded_type]),
        );
        let varying_type = ArrayType::new_static(DataType::F32, [1])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let invariant_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        assert_eq!(
            operation.infer_output_types(&[varying_type, invariant_type], &[]),
            Err(TypeError::invalid("broadcasting cannot change varying manual axes")),
        );
        let unreduced_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            operation.infer_output_types(&[unreduced_type.clone(), unreduced_type.clone()], &[]),
            Ok(vec![unreduced_type.clone()]),
        );
        assert_eq!(
            operation.infer_output_types(&[replicated_type.clone(), unreduced_type.clone()], &[]),
            Err(TypeError::invalid(format!(
                "`{BROADCAST_LIKE_OPERATION_NAME}` input type `{replicated_type}` and exemplar type \
                 `{unreduced_type}` are not unreduced over the same mesh axes",
            ))),
        );
    }

    #[test]
    fn test_broadcast_like_interpretation() {
        let exemplar = Array::matrix(2, 3, vec![0.0f32; 6]).unwrap();
        assert_eq!(
            InterpretableOperation::<EagerContext<Array>>::interpret(
                &BroadcastLikeOperation::new(vec![1]),
                &EagerContext::new(),
                &EmptyRegionDriver,
                &[Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap(), exemplar.clone()],
            ),
            Ok(vec![Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()]),
        );

        // A rank-0 input fills the exemplar's shape, a size-one axis expands, and an empty exemplar gives an empty
        // result. The element values of the exemplar are never read.
        assert_eq!(
            Array::scalar(7i32).unwrap().broadcast_like(&exemplar, &[]),
            Ok(Array::matrix(2, 3, vec![7i32; 6]).unwrap()),
        );
        assert_eq!(
            Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap().broadcast_like(&exemplar, &[0, 1]),
            Ok(Array::matrix(2, 3, vec![1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0]).unwrap()),
        );
        let empty = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 3]), &[]).unwrap();
        assert_eq!(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap().broadcast_like(&empty, &[1]), Ok(empty.clone()));

        // The result has the memory and sharding of the exemplar, and its physical layout only for an unchanged
        // element data type.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let memory = Memory::Host { pinned: true };
        let r#type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])))
            .with_memory(memory)
            .with_sharding(Sharding::replicated(mesh, 2))
            .unwrap();
        let placed = Array::from_elements(r#type.clone(), &[0.0f32; 6]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [3]).with_memory(memory);
        assert_eq!(
            Array::from_elements(input_type, &[1.0f32, 2.0, 3.0]).unwrap().broadcast_like(&placed, &[1]),
            Ok(Array::from_elements(r#type.clone(), &[1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()),
        );
        let input_type = ArrayType::new_static(DataType::I32, [3]).with_memory(memory);
        assert_eq!(
            Array::from_elements(input_type, &[1i32, 2, 3]).unwrap().broadcast_like(&placed, &[1]),
            Ok(Array::from_elements(r#type.with_data_type(DataType::I32).with_layout(None), &[1i32, 2, 3, 1, 2, 3],)
                .unwrap()),
        );
        assert_eq!(
            Array::vector(vec![1.0f32, 2.0]).unwrap().broadcast_like(&exemplar, &[1]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{BROADCAST_LIKE_OPERATION_NAME}` input axis 0 has size 2, which is neither \
                 the exemplar size 3 nor 1",
            )))),
        );
    }

    #[test]
    fn test_broadcast_like_interpretation_array_ir() {
        // Array IR values broadcast their array members, and a first-class dimension is not an array.
        let exemplar = ArrayIrValue::Array(Array::matrix(2, 2, vec![0.0f32; 4]).unwrap());
        let input = ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap());
        assert_eq!(
            input.broadcast_like(&exemplar, &[1]),
            Ok(ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0f32, 2.0, 1.0, 2.0]).unwrap())),
        );
        let dimension = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
        assert_eq!(
            input.broadcast_like(&dimension, &[0]),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_broadcast_like_partial_evaluation() {
        // Known inputs fold, and an unknown broadcast input leaves the broadcast in the residual program.
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        let exemplar = Array::matrix(2, 3, vec![0.0; 6]).unwrap();
        let expected = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = BroadcastLikeOperation::new(vec![1]),
            cases = [
                {
                    inputs = [(@known, input.clone()), (@known, exemplar.clone())],
                    outputs = [(@known, expected.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@unknown(type = input.r#type().into_owned(), replay = input.clone())),
                        (@known, exemplar),
                    ],
                    outputs = [(@residual, expected)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_broadcast_like_batching() {
        // The output is mapped at the batch axis of the exemplar. A replicated broadcast input is replicated along
        // that axis, a mapped one maps its own batch axis to it, and a replicated exemplar next to a mapped broadcast
        // input is materialized at the leading axis.
        let rows = |row: &[f64], count: usize| row.repeat(count);
        let array = |dimensions: Vec<usize>, elements: Vec<f64>| {
            Array::from_elements(ArrayType::new_static(DataType::F64, dimensions), elements.as_slice()).unwrap()
        };
        check_operation_batching!(
            @exact,
            operation = BroadcastLikeOperation::new(vec![1]),
            axis_size = 2,
            cases = [
                {
                    inputs = [
                        (@replicated, array(vec![3], vec![1.0, 2.0, 3.0])),
                        (@replicated, array(vec![4, 3], vec![0.0; 12])),
                    ],
                    outputs = [(@replicated, array(vec![4, 3], rows(&[1.0, 2.0, 3.0], 4)))],
                },
                {
                    inputs = [
                        (@replicated, array(vec![3], vec![1.0, 2.0, 3.0])),
                        (@mapped(axis = 0), array(vec![2, 4, 3], vec![0.0; 24])),
                    ],
                    outputs = [(@mapped(axis = 0), array(vec![2, 4, 3], rows(&[1.0, 2.0, 3.0], 8)))],
                },
                {
                    inputs = [
                        (@mapped(axis = 0), array(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
                        (@replicated, array(vec![4, 3], vec![0.0; 12])),
                    ],
                    outputs = [(@mapped(axis = 0), array(
                        vec![2, 4, 3],
                        [rows(&[1.0, 2.0, 3.0], 4), rows(&[4.0, 5.0, 6.0], 4)].concat(),
                    ))],
                },
                {
                    inputs = [
                        (@mapped(axis = 1), array(vec![3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0])),
                        (@mapped(axis = 2), array(vec![4, 3, 2], vec![0.0; 24])),
                    ],
                    outputs = [(@mapped(axis = 2), array(
                        vec![4, 3, 2],
                        rows(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 4),
                    ))],
                },
            ],
        );

        // The staged program of a batch of `broadcast_like` calls along the leading axes of the mapped inputs.
        let stage = |input_type: ArrayType, exemplar_type: ArrayType, batch_axes: (BatchAxis, BatchAxis)| {
            let context = TracingContext::<Array, ArrayOperation<Array>>::new();
            let input = context.input(input_type);
            let exemplar = context.input(exemplar_type);
            let output = batch(
                |(input, exemplar): (_, _)| input.broadcast_like(&exemplar, &[1]),
                (input, exemplar),
                batch_axes,
                BatchAxis::new(0),
                None,
            )
            .unwrap();
            context
                .builder()
                .borrow()
                .clone()
                .build::<Vec<Array>, Vec<Array>>(
                    vec![output.atom_id().unwrap()],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(8)).unwrap());
        let r#type = |dimensions: Vec<Dimension>| ArrayType::new(DataType::F64, Shape::new(dimensions));

        // A replicated exemplar with a dynamic extent next to a mapped broadcast input is materialized across the
        // mapped extent first, and the batched broadcast then reads the dynamic extent from that exemplar.
        let program = stage(
            r#type(vec![2.into(), 3.into()]),
            r#type(vec![Dimension::Dynamic(size.clone()), 3.into()]),
            (BatchAxis::new(0), BatchAxis::replicated()),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[size, 3] .
                let %2:f64[2, size, 3] = broadcast [output_type=f64[2, size, 3], output_axes=[1, 2]] %1
                    %3:f64[2, size, 3] = broadcast_like [output_axes=[0, 2]] %0 %2
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![
                array(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                array(vec![4, 3], vec![0.0; 12]),
            ]),
            Ok(vec![array(vec![2, 4, 3], [rows(&[1.0, 2.0, 3.0], 4), rows(&[4.0, 5.0, 6.0], 4)].concat())]),
        );

        // A mapped exemplar with a dynamic extent keeps its batch axis, along which a replicated broadcast input is
        // replicated.
        let program = stage(
            r#type(vec![3.into()]),
            r#type(vec![2.into(), Dimension::Dynamic(size), 3.into()]),
            (BatchAxis::replicated(), BatchAxis::new(0)),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[2, size, 3] .
                let %2:f64[2, size, 3] = broadcast_like [output_axes=[2]] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![array(vec![3], vec![1.0, 2.0, 3.0]), array(vec![2, 4, 3], vec![0.0; 24])]),
            Ok(vec![array(vec![2, 4, 3], rows(&[1.0, 2.0, 3.0], 8))]),
        );
    }

    #[test]
    fn test_broadcast_like_differentiation() {
        // For a fixed exemplar shape, the broadcast is linear in its first input, so its JVP broadcasts the primal
        // and the tangent of that input, and the tangent of the exemplar has no effect.
        check_operation_differentiation!(
            @approx(step = 0.125, epsilon = 1e-9),
            operation = BroadcastLikeOperation::new(vec![1]),
            cases = [{
                primals = [Array::vector(vec![1.0, 2.0]).unwrap(), Array::matrix(2, 2, vec![9.0; 4]).unwrap()],
                tangents = [Array::vector(vec![3.0, 4.0]).unwrap(), Array::matrix(2, 2, vec![5.0; 4]).unwrap()],
                primal_outputs = [Array::matrix(2, 2, vec![1.0, 2.0, 1.0, 2.0]).unwrap()],
                tangent_outputs = [Array::matrix(2, 2, vec![3.0, 4.0, 3.0, 4.0]).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[2], %1:f64[2, 2], %2:f64[2], %3:f64[2, 2] .
                    let %4:f64[2, 2] = broadcast_like [output_axes=[1]] %0 %1
                        %5:f64[2, 2] = broadcast_like [output_axes=[1]] %2 %4
                    in (%4, %5)
                "},
            }],
        );

        // A broadcast input whose tangent element data type is wider than its own has a tangent of the tangent type
        // of the primal output, which takes the default layout even though the exemplar has an explicit layout and
        // the tangent's element data type.
        let exemplar_type =
            ArrayType::new_static(DataType::F32, [2, 3]).with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])));
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F8E8M0FNU, [3]));
        let exemplar = builder.add_input(exemplar_type);
        let output = builder
            .add_instruction(BroadcastLikeOperation::new(vec![1]), Vec::new(), vec![input, exemplar], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.jvp().unwrap().to_string(),
            indoc! {"
                lambda \
                    %0:f8e8m0fnu[3], %1:f32[2, 3][layout=strided{12,4}], %2:f32[3], %3:f32[2, 3] .
                let %4:f8e8m0fnu[2, 3] = broadcast_like [output_axes=[1]] %0 %1
                    %5:f32[2, 3] = broadcast_like [output_axes=[1]] %2 %4
                in (%4, %5)
            "}
            .trim_end(),
        );

        // A broadcast input without a tangent space has a structurally zero tangent, so the output tangent is
        // structurally zero too, whatever the tangent of the exemplar is, and the staged JVP has no tangent output.
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(8)).unwrap());
        let exemplar_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(size), 3.into()]));
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::I32, [3]));
        let exemplar = builder.add_input(exemplar_type.clone());
        let output = builder
            .add_instruction(BroadcastLikeOperation::new(vec![1]), Vec::new(), vec![input, exemplar], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[3], %1:f64[size, 3], %2:f64[size, 3] .
                let %3:i32[size, 3] = broadcast_like [output_axes=[1]] %0 %1
                in (%3)
            "}
            .trim_end(),
        );

        // Linearization keeps the primal output as the residual that gives the tangent and the pullback their shape.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F64, [3]));
        let exemplar = builder.add_input(exemplar_type);
        let output = builder
            .add_instruction(BroadcastLikeOperation::new(vec![1]), Vec::new(), vec![input, exemplar], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[size, 3] .
                let %2:f64[size, 3] = broadcast_like [output_axes=[1]] %0 %1
                in (%2, %2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[size, 3], %2:f64[size, 3] .
                let %3:f64[size, 3] = broadcast_like [output_axes=[1]] %0 %2
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.pullback().unwrap().program().to_string(),
            indoc! {"
                lambda %0:f64[size, 3], %1:f64[size, 3] .
                let %2:f64[3] = reduce [kind=sum, axes=[0]] %0
                in (%2)
            "}
            .trim_end(),
        );

        // Reverse mode sums the cotangent of the broadcast input over the replicated axis and gives the exemplar a
        // zero gradient.
        let input = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        let exemplar = Array::matrix(2, 3, vec![9.0; 6]).unwrap();
        assert_eq!(
            differentiate_at((input, exemplar)).gradient(|(input, exemplar)| input
                .broadcast_like(&exemplar, &[1])?
                .reduce(&[0, 1], ReductionKind::Sum)),
            Ok((Array::vector(vec![2.0, 2.0, 2.0]).unwrap(), Array::matrix(2, 3, vec![0.0; 6]).unwrap())),
        );
    }

    #[test]
    fn test_broadcast_like_transposition() {
        // The pullback sums the output cotangent over the replicated exemplar axis, and the exemplar receives no
        // cotangent.
        check_operation_transposition!(
            @exact,
            operation = BroadcastLikeOperation::new(vec![1]),
            cases = [{
                inputs = [
                    (@linear(type = ArrayType::new_static(DataType::F64, [3]))),
                    (@known, Array::matrix(2, 3, vec![0.0; 6]).unwrap()),
                ],
                output_cotangents = [Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()],
                input_cotangents = [Array::vector(vec![5.0, 7.0, 9.0]).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[2, 3], %1:f64[2, 3] .
                    let %2:f64[3] = reduce [kind=sum, axes=[0]] %0
                    in (%2)
                "},
            }],
        );

        // The pullback of one `broadcast_like` instruction with respect to its broadcast input.
        let pullback = |input_type: ArrayType, exemplar_type: ArrayType| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(input_type);
            let exemplar = builder.add_input(exemplar_type);
            let output = builder
                .add_instruction(BroadcastLikeOperation::new(vec![0]), Vec::new(), vec![input, exemplar], None)
                .unwrap()[0];
            builder
                .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
                .transpose_with_respect_to(&[0], &[])
                .map(|program| program.to_string())
        };

        // An integer broadcast input has no cotangent space, so its pullback carries no cotangent at all.
        let program = pullback(ArrayType::new_static(DataType::I32, [1]), ArrayType::new_static(DataType::F64, [2]));
        assert_eq!(
            program,
            Ok(indoc! {"
                lambda %0:zero[2], %1:f64[2] .
                let %2:zero[1] = zero [type=zero[1]]
                in (%2)
            "}
            .trim_end()
            .to_string()),
        );

        // A cotangent that varies along a manual mesh axis keeps that variation through the pullback, which sums it
        // over the stretched axis on every device.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = |size: usize| {
            ArrayType::new_static(DataType::F64, [size])
                .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
                .unwrap()
        };
        let program = pullback(varying_type(1), varying_type(2));
        assert_eq!(
            program,
            Ok(indoc! {"
                lambda \
                    %0:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], \
                    %1:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                let %2:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %0
                    %3:f64[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reshape [shape=[1]] %2
                in (%3)
            "}
            .trim_end()
            .to_string()),
        );
        // Placing an invariant broadcast input along a manual mesh axis makes the output vary along that axis, which
        // treats the shared input as one copy per device, so the pullback also sums the contributions of the devices.
        let invariant_type = ArrayType::new_static(DataType::F64, [1])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        let placed_type = ArrayType::new_static(DataType::F64, [2])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])
                    .unwrap()
                    .with_varying_manual_axes(["x"])
                    .unwrap(),
            )
            .unwrap();
        let program = pullback(invariant_type, placed_type);
        assert_eq!(
            program,
            Ok(indoc! {"
                lambda \
                    %0:f64[2][sharding={mesh<['x'=2:manual]>, [{'x'}], varying_manual={'x'}}], \
                    %1:f64[2][sharding={mesh<['x'=2:manual]>, [{'x'}], varying_manual={'x'}}] .
                let %2:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %0
                    %3:f64[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reshape [shape=[1]] %2
                    %4:f64[1][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        parallel_reduce [kind=sum, axis_name=\"x\", mesh=['x'=2:manual]] %3
                in (%4)
            "}
            .trim_end()
            .to_string()),
        );
    }

    #[test]
    fn test_broadcast_like_staging() {
        // The staged program of one `broadcast_like` call over the provided input and exemplar types.
        let stage = |input_type: ArrayType, exemplar_type: ArrayType| {
            let context = TracingContext::<Array, ArrayOperation<Array>>::new();
            let input = context.input(input_type);
            let exemplar = context.input(exemplar_type);
            let output = input.broadcast_like(&exemplar, &[1]).unwrap();
            context
                .builder()
                .borrow()
                .clone()
                .build::<Vec<Array>, Vec<Array>>(
                    vec![output.atom_id().unwrap()],
                    vec![Placeholder, Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(8)).unwrap());
        let r#type = |dimensions: Vec<Dimension>| ArrayType::new(DataType::F32, Shape::new(dimensions));

        // An output type that the static broadcast accepts stages that broadcast and leaves the exemplar unused,
        // including when a dynamic extent passes through from the broadcast input.
        assert_eq!(
            stage(ArrayType::new_static(DataType::F32, [3]), ArrayType::new_static(DataType::F64, [2, 3])).to_string(),
            indoc! {"
                lambda %0:f32[3], %1:f64[2, 3] .
                let %2:f32[2, 3] = broadcast [output_type=f32[2, 3], output_axes=[1]] %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage(
                r#type(vec![Dimension::Dynamic(size.clone())]),
                r#type(vec![2.into(), Dimension::Dynamic(size.clone())])
            )
            .to_string(),
            indoc! {"
                lambda %0:f32[size], %1:f32[2, size] .
                let %2:f32[2, size] = broadcast [output_type=f32[2, size], output_axes=[1]] %0
                in (%2)
            "}
            .trim_end(),
        );

        // A new dynamic axis keeps the exemplar as an input, whose extent is read when the program runs.
        let program =
            stage(ArrayType::new_static(DataType::F32, [3]), r#type(vec![Dimension::Dynamic(size), 3.into()]));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[3], %1:f32[size, 3] .
                let %2:f32[size, 3] = broadcast_like [output_axes=[1]] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        let input = Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap();
        assert_eq!(
            program.interpret(vec![input.clone(), Array::matrix(2, 3, vec![0.0f32; 6]).unwrap()]),
            Ok(vec![Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()]),
        );
        let empty = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 3]), &[]).unwrap();
        assert_eq!(program.interpret(vec![input, empty.clone()]), Ok(vec![empty]));
    }

    #[test]
    fn test_broadcast_like_staging_array_ir() {
        // Array IR values stage the broadcast of their array members, so a new dynamic axis binds the homogeneous
        // member operation with the exemplar as an input and without any dimension input.
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(8)).unwrap());
        let exemplar_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(size), 2.into()]));
        let input = context.input(ArrayType::new_static(DataType::F32, [2]).into());
        let exemplar = context.input(exemplar_type.clone().into());
        let output = input.broadcast_like(&exemplar, &[1]).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(exemplar_type));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[size, 2] .
                let %2:f32[size, 2] = broadcast_like [output_axes=[1]] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::matrix(3, 2, vec![0.0f32; 6]).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(3, 2, vec![1.0f32, 2.0, 1.0, 2.0, 1.0, 2.0]).unwrap())]),
        );
    }

    #[test]
    fn test_dynamic_broadcast() {
        let operation = DynamicBroadcastOperation::new(vec![1]);
        assert_eq!(operation.name(), BROADCAST_OPERATION_NAME);
        assert_eq!(operation.to_string(), "broadcast [output_axes=[1]]");

        assert_eq!(operation.output_axes(), &[1]);
        assert_eq!(operation.output_sharding(), None);
        assert_eq!(operation.output_layout(), None);
        assert_eq!(
            format!("{operation:?}"),
            "DynamicBroadcastOperation { output_axes: [1], output_sharding: None, output_layout: None }",
        );
        assert_eq!(operation, operation.clone());
        assert_ne!(operation, DynamicBroadcastOperation::new(vec![0]));
        assert_eq!(HashMap::from([(operation.clone(), "broadcast")]).get(&operation), Some(&"broadcast"));
        let layout = Layout::Strided(StridedLayout::new(vec![24, 8]));
        assert_eq!(operation.with_output_layout(layout.clone()).output_layout(), Some(&layout));
    }

    #[test]
    fn test_dynamic_broadcast_operation_serialization() {
        let plain = DynamicBroadcastOperation::new(vec![1]);
        let plain_json = serde_json::to_value(&plain).unwrap();
        assert_eq!(
            plain_json,
            serde_json::json!({ "output_axes": [1], "output_sharding": null, "output_layout": null }),
        );
        assert_eq!(serde_json::from_value::<DynamicBroadcastOperation>(plain_json).unwrap(), plain);

        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]).unwrap();
        let layout = Layout::Strided(StridedLayout::new(vec![12, 4]));
        let operation = DynamicBroadcastOperation::new(vec![1])
            .with_output_sharding(sharding.clone())
            .with_output_layout(layout.clone());
        let encoded = serde_json::to_value(&operation).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "output_axes": [1],
                "output_sharding": serde_json::to_value(&sharding).unwrap(),
                "output_layout": serde_json::to_value(&layout).unwrap(),
            }),
        );
        assert_eq!(serde_json::from_value::<DynamicBroadcastOperation>(encoded).unwrap(), operation);
        assert!(serde_json::from_str::<DynamicBroadcastOperation>(r#"{"output_axes":[],"extra":1}"#).is_err());

        // Record budgets account for `output_axes`, `output_layout`, and `output_sharding`.
        let total_records = 1 + 2 + 4;
        let already_used = MAXIMUM_SERIALIZED_RECORDS - total_records;
        let mut encoder = SerializationEncoder::new();
        encoder.reserve_records(already_used).unwrap();
        let operation = ArrayIrOperation::<Array>::Broadcast(operation);
        let wire = operation.encode(&[], &mut encoder).unwrap();
        assert_eq!(
            encoder.reserve_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        let decoder = SerializationDecoder::new(Vec::new());
        decoder.reserve_records(already_used).unwrap();
        assert_eq!(ArrayIrOperation::decode(wire, &[], &decoder), Ok(operation));
        assert_eq!(
            decoder.reserve_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_dynamic_broadcast_type_inference() {
        let two = DimensionValue::constant(2).unwrap().r#type().into_owned();
        let three = DimensionValue::constant(3).unwrap().r#type().into_owned();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9)).unwrap());
        let dynamic_extent = ArrayIrType::Dimension(DimensionType::from(extent.clone()));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let placed_input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![4])))
            .with_memory(Memory::Host { pinned: true });
        let sharded_input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![4])))
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap()
            .with_memory(Memory::Host { pinned: true });

        // Exact extents become static axes and dynamic extents keep their identity. The memory space is preserved, a
        // shape change clears the input layout, and the input sharding follows the axis mapping while new axes are
        // replicated. Malformed signatures report exact errors.
        check_operation_type_inference!(
            operation = DynamicBroadcastOperation::new(vec![1]),
            cases = [
                {
                    type = ArrayIrType,
                    input_types = [placed_input_type.into(), two.clone().into(), dynamic_extent],
                    output_types = [ArrayType::new(
                        DataType::F32,
                        Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(extent)]),
                    )
                    .with_memory(Memory::Host { pinned: true })
                    .into()],
                },
                {
                    type = ArrayIrType,
                    input_types = [
                        ArrayType::new(
                            DataType::F32,
                            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                                "exact",
                                DimensionBounds::new(2, Some(3)).unwrap(),
                            ))]),
                        ).into(),
                        two.clone().into(),
                        two.clone().into(),
                    ],
                    output_types = [ArrayType::new_static(DataType::F32, [2, 2]).into()],
                },
                {
                    type = ArrayIrType,
                    input_types = [sharded_input_type.into(), two.clone().into(), three.into()],
                    output_types = [ArrayType::new(
                        DataType::F32,
                        Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]),
                    )
                    .with_sharding(
                        Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])])
                            .unwrap(),
                    )
                    .unwrap()
                    .with_memory(Memory::Host { pinned: true })
                    .into()],
                },
                {
                    type = ArrayIrType,
                    input_types = [],
                    error = format!("`{BROADCAST_OPERATION_NAME}` expects an array followed by its output extents"),
                },
                {
                    type = ArrayIrType,
                    input_types = [two.clone().into()],
                    error = "expected array type but got dimension type",
                },
                {
                    type = ArrayIrType,
                    input_types = [ArrayType::scalar(DataType::F32).into(), ArrayType::scalar(DataType::I64).into()],
                    error = "expected dimension type but got array type",
                },
            ],
        );
        check_operation_type_inference!(
            operation = DynamicBroadcastOperation::new(vec![0, 0]),
            cases = [{
                type = ArrayIrType,
                input_types = [
                    ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1), Dimension::Static(1)])).into(),
                    two.into(),
                ],
                error = "broadcasting output axes map two input axes to output axis 0",
            }],
        );
    }

    #[test]
    fn test_dynamic_broadcast_type_inference_layout() {
        // An explicit output layout is applied to the inferred type and validated against the output rank.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let layout = Layout::Strided(StridedLayout::new(vec![8]));
        let input_type = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let extent_type = ArrayIrType::Dimension(DimensionType::from(extent.clone()));
        check_operation_type_inference!(
            operation = DynamicBroadcastOperation::new(vec![]).with_output_layout(layout.clone()),
            cases = [{
                type = ArrayIrType,
                input_types = [input_type.clone(), extent_type.clone()],
                output_types = [ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
                    .with_layout(layout)
                    .into()],
            }],
        );
        check_operation_type_inference!(
            operation = DynamicBroadcastOperation::new(vec![])
                .with_output_layout(Layout::Strided(StridedLayout::new(vec![8, 4]))),
            cases = [{
                type = ArrayIrType,
                input_types = [input_type.clone(), extent_type.clone()],
                error = "strided layout rank 2 does not match array rank 1",
            }],
        );
        check_operation_type_inference!(
            operation = DynamicBroadcastOperation::new(vec![])
                .with_output_layout(Layout::Tiled(TiledLayout::new(vec![1], vec![]))),
            cases = [{
                type = ArrayIrType,
                input_types = [input_type, extent_type],
                error = "tiled layout minor-to-major dimensions must be a permutation of 0..1",
            }],
        );
    }

    #[test]
    fn test_dynamic_broadcast_type_inference_identity_instantiation() {
        let bounds = DimensionBounds::new(1, Some(9)).unwrap();
        let source = DimensionVariable::new("source", bounds);
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1)])).into());
        let extent = builder.add_input(DimensionType::from(source.clone()).into());
        let one = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()));
        let output = builder
            .add_instruction(DynamicBroadcastOperation::new(vec![1]), Vec::new(), vec![input, extent, one], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let target = DimensionVariable::new("target", bounds);
        let instantiated = program
            .with_instantiated_type_identities(&[
                ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1)])).into(),
                DimensionType::from(target.clone()).into(),
            ])
            .unwrap()
            .into_owned();
        assert_eq!(
            instantiated.output_types(),
            vec![
                ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![Dimension::Dynamic(target.clone()), Dimension::Static(1)]),
                )
                .into()
            ],
        );
        let mut destination = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = destination.add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1)])).into());
        let extent = destination.add_input(DimensionType::from(target.clone()).into());
        let outputs = destination.splice_program(&instantiated, &[input, extent]).unwrap();
        let [instruction] = destination.instructions() else {
            panic!("expected the imported broadcast instruction");
        };
        assert_eq!(instruction.inputs()[..2], [input, extent]);
        assert_eq!(
            destination.atoms()[outputs[0].index()].r#type().as_ref(),
            &ArrayIrType::Array(ArrayType::new(
                DataType::F64,
                Shape::new(vec![Dimension::Dynamic(target), Dimension::Static(1)]),
            )),
        );
    }

    #[test]
    fn test_dynamic_broadcast_interpretation() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let inputs = [
            ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        ];
        assert_eq!(
            DynamicBroadcastOperation::new(vec![1]).interpret(&context, &EmptyRegionDriver, &inputs),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap())]),
        );
        assert_eq!(
            DynamicBroadcastOperation::new(vec![1]).interpret(&context, &EmptyRegionDriver, &[]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{BROADCAST_OPERATION_NAME}` expects an array followed by its output extents",
            )))),
        );
        let input = ArrayIrValue::Array(Array::vector(vec![1.0_f64, 2.0]).unwrap());
        let first_extent = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());
        let second_extent = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let expected_output = ArrayIrValue::Array(Array::matrix(3, 2, vec![1.0_f64, 2.0, 1.0, 2.0, 1.0, 2.0]).unwrap());
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(
            context.bind(
                DynamicBroadcastOperation::new(vec![1]),
                Vec::new(),
                &[input.clone(), first_extent.clone(), second_extent.clone()],
            ),
            Ok(vec![expected_output.clone()]),
        );
        let eager_dynamic_type = DimensionType::new("eager_extent", DimensionBounds::new(1, Some(9)).unwrap());
        assert_eq!(
            context.bind(
                DynamicBroadcastOperation::new(vec![1]),
                Vec::new(),
                &[
                    ArrayIrValue::Array(Array::vector(vec![7.0_f64]).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::new(eager_dynamic_type, 3).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::constant(1).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::matrix(3, 1, vec![7.0_f64, 7.0, 7.0]).unwrap())]),
        );
    }

    #[test]
    fn test_dynamic_broadcast_interpretation_layout() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let inputs = [
            ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        ];
        let layout = Layout::Strided(StridedLayout::new(vec![-8]));
        assert_eq!(
            DynamicBroadcastOperation::new(vec![]).with_output_layout(layout.clone()).interpret(
                &context,
                &EmptyRegionDriver,
                &inputs
            ),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new_static(DataType::F32, [3]).with_layout(layout),
                    &[2.0f32, 2.0, 2.0],
                )
                .unwrap()
            )]),
        );
        assert_eq!(
            DynamicBroadcastOperation::new(vec![])
                .with_output_layout(Layout::Strided(StridedLayout::new(vec![2])))
                .interpret(&context, &EmptyRegionDriver, &inputs),
            Err(ProgramError::Type(TypeError::invalid(
                "strided layout stride 2 on axis 0 is smaller than the 4-byte span occupied by more minor axes and \
                 may alias array elements",
            ))),
        );
    }

    #[test]
    fn test_dynamic_broadcast_interpretation_repeated_dimensions() {
        // Eager dimension values are typed exactly, so values created from one symbolic type are independent extents
        // rather than occurrences of one shared identity. A program that declares a repeated identity validates that
        // its occurrences agree when it is entered instead.
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dimension = DimensionType::new("size", DimensionBounds::unbounded());
        let input = ArrayIrValue::Array(Array::scalar(1.0f32).unwrap());
        let two = ArrayIrValue::Dimension(DimensionValue::new(dimension.clone(), 2).unwrap());
        let three = ArrayIrValue::Dimension(DimensionValue::new(dimension.clone(), 3).unwrap());
        let operation = DynamicBroadcastOperation::new(Vec::new());
        let square = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 2]), &[1.0f32; 4]).unwrap();
        let rectangle = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[1.0f32; 6]).unwrap();
        assert_eq!(
            operation.interpret(&context, &EmptyRegionDriver, &[input.clone(), two.clone(), two.clone()]),
            Ok(vec![ArrayIrValue::Array(square.clone())]),
        );
        assert_eq!(
            operation.interpret(&context, &EmptyRegionDriver, &[input.clone(), two.clone(), three.clone()]),
            Ok(vec![ArrayIrValue::Array(rectangle.clone())]),
        );
        assert_eq!(
            input.dynamic_broadcast_with_output_sharding(&[two.clone(), two.clone()], &[], None),
            Ok(ArrayIrValue::Array(square)),
        );
        assert_eq!(
            input.dynamic_broadcast_with_output_sharding(&[two.clone(), three.clone()], &[], None),
            Ok(ArrayIrValue::Array(rectangle)),
        );

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let inputs = vec![
            builder.add_input(ArrayType::scalar(DataType::F32).into()),
            builder.add_input(dimension.clone().into()),
            builder.add_input(dimension.into()),
        ];
        let output = builder.add_instruction(operation, Vec::new(), inputs, None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.interpret(vec![input, two, three]),
            Err(ProgramError::Type(
                DimensionError::InputDimensionMismatch { dimension: "size".to_owned(), expected: 2, actual: 3 }.into()
            )),
        );
    }

    #[test]
    fn test_dynamic_broadcast_partial_evaluation() {
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let two = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let three = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());
        let output = ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap());
        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, ArrayIrOperation<Array>),
            operation = DynamicBroadcastOperation::new(vec![1]),
            cases = [
                {
                    inputs = [(@known, input.clone()), (@known, two.clone()), (@known, three.clone())],
                    outputs = [(@known, output.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@unknown(type = input.r#type().into_owned(), replay = input.clone())),
                        (@known, two.clone()),
                        (@known, three.clone()),
                    ],
                    outputs = [(@residual, output)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_dynamic_broadcast_partial_evaluation_identity() {
        // Exact dimension inputs make an identity independent of the unknown array payload.
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let extent = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());
        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, ArrayIrOperation<Array>),
            operation = DynamicBroadcastOperation::new(vec![0]),
            cases = [{
                inputs = [(@unknown(type = input.r#type().into_owned(), replay = input.clone())), (@known, extent)],
                outputs = [(@residual, input)],
                residual_instructions = 0,
            }],
        );
    }

    #[test]
    fn test_dynamic_broadcast_batching() {
        // A mapped array input is lifted onto a leading batch axis while the replicated extents pass through. The
        // mixed batch and policy types differ from the array ones that `check_operation_batching!` constructs, so
        // these cases stay explicit.
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new(),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let inputs = [
            ArrayIrBatch::new(ArrayIrValue::Array(Array::matrix(2, 1, vec![1.0, 2.0]).unwrap()), BatchAxis::new(0))
                .unwrap(),
            ArrayIrBatch::replicated(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap())),
        ];
        let outputs = DynamicBroadcastOperation::new(vec![0]).batch(&context, &EmptyRegionDriver, &inputs).unwrap();
        assert_eq!(
            outputs,
            vec![
                ArrayIrBatch::new(
                    ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]).unwrap()),
                    BatchAxis::new(0),
                )
                .unwrap()
            ],
        );

        // Malformed mappings are rejected before lifting can overflow or index a non-existent axis.
        assert!(matches!(
            DynamicBroadcastOperation::new(vec![usize::MAX]).batch(&context, &EmptyRegionDriver, &inputs),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == format!(
                    "broadcasting `output_axes[0] = {}` is out of bounds for output rank 1", usize::MAX,
                ),
        ));
        assert!(matches!(
            DynamicBroadcastOperation::new(vec![]).batch(&context, &EmptyRegionDriver, &inputs),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == "broadcasting output axes has length 0 but input has rank 1",
        ));
        let duplicate_inputs = [
            ArrayIrBatch::new(
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 1]), &[1f32, 2.]).unwrap(),
                ),
                BatchAxis::new(0),
            )
            .unwrap(),
            inputs[1].clone(),
            inputs[1].clone(),
        ];
        assert!(matches!(
            DynamicBroadcastOperation::new(vec![0, 0]).batch(&context, &EmptyRegionDriver, &duplicate_inputs),
            Err(BatchingError::Type(TypeError::Invalid { message }))
                if message == "broadcasting output axes map two input axes to output axis 0",
        ));
    }

    #[test]
    fn test_dynamic_broadcast_batching_rejects_dense_mapped_extent_before_alignment() {
        // A rectangular integer array is ordinary data, even when mapped; it cannot supply one shared output extent.
        // Reject it before staging the non-leading batch-axis transpose.
        let trace = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            trace.clone(),
            trace.constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())),
        );
        let extents = trace.constant(ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::I64, [2]), &[1i64, 3]).unwrap(),
        ));
        let input =
            ArrayIrBatch::new(trace.input(ArrayType::new_static(DataType::F32, [1, 2]).into()), BatchAxis::new(1))
                .unwrap();
        let dimension = ArrayIrBatch::new(extents, BatchAxis::new(0)).unwrap();
        let operation = DynamicBroadcastOperation::new(vec![0]);
        assert_eq!(
            operation.batch(&context, &EmptyRegionDriver, &[input.clone(), dimension.clone()]),
            Err(BatchingError::Type(TypeError::invalid("expected dimension type but got array type"))),
        );
        assert!(trace.builder().borrow().instructions().is_empty());

        // Direct context binding must enforce the same contract without relying on capability-level validation.
        let error = context
            .bind(
                operation,
                Vec::new(),
                &[BatchingTracer::new(context.clone(), input), BatchingTracer::new(context.clone(), dimension)],
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<BatchingError>(),
            Some(&BatchingError::Type(TypeError::invalid("expected dimension type but got array type"))),
        );
        assert!(trace.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_dynamic_broadcast_batching_layout() {
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new(),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let inputs = [
            ArrayIrBatch::new(ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()), BatchAxis::new(0))
                .unwrap(),
            ArrayIrBatch::replicated(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap())),
        ];
        // A tiled output layout keeps each item's storage together by making the leading batch axis most major.
        let outputs = DynamicBroadcastOperation::new(vec![])
            .with_output_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![])))
            .batch(&context, &EmptyRegionDriver, &inputs)
            .unwrap();
        assert_eq!(
            outputs,
            vec![
                ArrayIrBatch::new(
                    ArrayIrValue::Array(
                        Array::from_elements(
                            ArrayType::new_static(DataType::F32, [2, 3])
                                .with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]))),
                            &[1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0],
                        )
                        .unwrap(),
                    ),
                    BatchAxis::new(0),
                )
                .unwrap()
            ],
        );
        assert!(matches!(
            DynamicBroadcastOperation::new(vec![])
                .with_output_layout(Layout::Strided(StridedLayout::new(vec![4])))
                .batch(&context, &EmptyRegionDriver, &inputs),
            Err(BatchingError::InvalidBatchMetadata { message })
                if message == "mapped dynamic broadcasting with an explicit strided output layout requires a runtime \
                               batch stride, which is not supported",
        ));
    }

    #[test]
    fn test_dynamic_broadcast_batching_preserves_declared_dynamic_extent() {
        // A mapped array input canonicalizes to a leading batch axis, and the declared output extents cross the
        // batching rule untouched: the lifted broadcast consumes the transform's own batch extent followed by exactly
        // the original extent inputs. A declared *dynamic* extent makes that forwarding observable, because a rule that
        // reconstructed output extents from the input type would have to stage its own `dimension_size` read.
        let trace = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let columns = DimensionVariable::new("columns", DimensionBounds::new(1, Some(9)).unwrap());
        let declared_extent = trace.input(DimensionType::from(columns.clone()).into());
        let input = trace
            .input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)])).into());
        let declared_extent_id = declared_extent.atom_id().unwrap();
        let input_id = input.atom_id().unwrap();
        let axis_extent = trace.constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let axis_extent_id = axis_extent.atom_id().unwrap();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(trace.clone(), axis_extent);

        let [output] = DynamicBroadcastOperation::new(vec![0])
            .batch(
                &context,
                &EmptyRegionDriver,
                &[ArrayIrBatch::new(input, BatchAxis::new(0)).unwrap(), ArrayIrBatch::replicated(declared_extent)],
            )
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(output.batch_axis(), BatchAxis::new(0));
        assert_eq!(
            output.value().r#type().as_ref(),
            &ArrayIrType::Array(ArrayType::new(
                DataType::F32,
                Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(columns)]),
            )),
        );
        let output_id = output.into_value().atom_id().unwrap();

        // The mapped axis already sits at position zero, so no axis move is staged and the single lifted broadcast
        // forwards the declared extent input by identity.
        let builder = trace.builder().borrow();
        let [instruction] = builder.instructions() else {
            panic!("expected exactly one lifted broadcast instruction");
        };
        assert_eq!(instruction.inputs(), &[input_id, axis_extent_id, declared_extent_id]);
        drop(builder);

        let program = trace
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output_id],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<columns ∈ [1, 9)>, %1:f32[2, 1] .
                let %2:dimension<2> = const 2
                    %3:f32[2, columns] = broadcast [output_axes=[0, 1]] %1 %2 %0
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
                ArrayIrValue::Array(
                    Array::from_elements::<f32>(
                        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)])),
                        &[1.0, 2.0]
                    )
                    .unwrap()
                ),
            ]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements::<f32>(
                    ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)])),
                    &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
                )
                .unwrap()
            )]),
        );
    }

    #[test]
    fn test_dynamic_broadcast_differentiation() {
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let tangent = ArrayIrValue::Array(Array::vector(vec![4.0, 5.0, 6.0]).unwrap());
        let (output, output_tangent) =
            differentiate_at(input).jvp(tangent, |value| value.dynamic_broadcast_to_sizes(&[2, 3])).unwrap();
        assert_eq!(output, ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()));
        assert_eq!(
            output_tangent,
            ArrayIrValue::Array(Array::matrix(2, 3, vec![4.0, 5.0, 6.0, 4.0, 5.0, 6.0]).unwrap())
        );
        let first_extent = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());
        let second_extent = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let expected_output = ArrayIrValue::Array(Array::matrix(3, 2, vec![1.0_f64, 2.0, 1.0, 2.0, 1.0, 2.0]).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)])).into());
        let first_extent = builder.add_constant(first_extent);
        let second_extent = builder.add_constant(second_extent);
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![1]),
                Vec::new(),
                vec![input, first_extent, second_extent],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2] .
                let %1:dimension<3> = const 3
                    %2:dimension<2> = const 2
                    %3:f64[3, 2] = broadcast [output_axes=[1]] %0 %1 %2
                in (%3)
            "}
            .trim_end(),
        );

        // The explicit output extents are non-differentiated shape values: the JVP replays the mixed broadcast on
        // the tangent under the same constant extents and the pullback sums the cotangent over the replicated axis.
        // `check_operation_differentiation!` perturbs every program input numerically and compares values
        // approximately, which neither the dimension inputs nor `ArrayIrValue` support, so both transforms are
        // checked explicitly here.
        let jvp = program.jvp().unwrap();
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[2], %1:f64[2] .
                let %2:dimension<3> = const 3
                    %3:dimension<2> = const 2
                    %4:f64[3, 2] = broadcast [output_axes=[1]] %0 %2 %3
                    %5:f64[3, 2] = broadcast [output_axes=[1]] %1 %2 %3
                in (%4, %5)
            "}
            .trim_end(),
        );
        assert_eq!(
            jvp.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0_f64, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![3.0_f64, 4.0]).unwrap()),
            ]),
            Ok(vec![
                expected_output,
                ArrayIrValue::Array(Array::matrix(3, 2, vec![3.0_f64, 4.0, 3.0, 4.0, 3.0, 4.0]).unwrap()),
            ]),
        );
        let pullback = program.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[3, 2] .
                let %1:dimension<3> = const 3
                    %2:dimension<2> = const 2
                    %3:f64[2] = reduce [kind=sum, axes=[0]] %0
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.interpret(vec![ArrayIrValue::Array(
                Array::matrix(3, 2, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0],).unwrap()
            )]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![9.0_f64, 12.0]).unwrap())]),
        );

        let dynamic_variable = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9)).unwrap());
        let dynamic_extent = DimensionType::from(dynamic_variable.clone());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder
            .add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(dynamic_variable)])).into());
        let extent = builder.add_input(dynamic_extent.clone().into());
        let output = builder
            .add_instruction(DynamicBroadcastOperation::new(vec![0]), Vec::new(), vec![input, extent], None)
            .unwrap()[0];
        let dynamic_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        // A dynamic input shape retains the exact extent as a residual of a linear call, so that the transpose can
        // rebind the input cotangent to its runtime shape.
        let linearization = dynamic_program.linearize().unwrap();
        assert_eq!(linearization.residual_count(), 1);
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[extent], %1:dimension<extent ∈ [1, 9)> .
                let %2:f64[extent] = linear_call [residual_count=1] %1 %0 [
                    forward={
                        lambda %0:dimension<extent ∈ [1, 9)>, %1:f64[extent] .
                        let %2:f64[extent] = broadcast [output_axes=[0]] %1 %0
                        in (%2)
                    },
                    transpose={
                        lambda %0:dimension<extent ∈ [1, 9)>, %1:f64[extent] .
                        let %2:f64[extent] = broadcast [output_axes=[0]] %1 %0
                        in (%2)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
        let input = ArrayIrValue::Array(Array::vector(vec![1.0_f64, 2.0, 3.0]).unwrap());
        let extent = ArrayIrValue::Dimension(DimensionValue::new(dynamic_extent, 3).unwrap());
        let mut primal_outputs = linearization.primal().interpret(vec![input, extent]).unwrap();
        let residuals = primal_outputs.split_off(1);
        let tangent = ArrayIrValue::Array(Array::vector(vec![4.0_f64, 5.0, 6.0]).unwrap());
        let mut tangent_inputs = vec![tangent.clone()];
        tangent_inputs.extend(residuals.clone());
        assert_eq!(linearization.tangent().interpret(tangent_inputs), Ok(vec![tangent.clone()]));
        let mut pullback_inputs = vec![tangent.clone()];
        pullback_inputs.extend(residuals);
        assert_eq!(linearization.pullback().unwrap().program().interpret(pullback_inputs), Ok(vec![tangent]));
    }

    #[test]
    fn test_dynamic_broadcast_differentiation_promoted_layout() {
        let input = ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::F8E8M0FNU, [1]), &[f8e8m0fnu::from_f64(2.).unwrap()])
                .unwrap(),
        );
        let tangent =
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::F32, [1]), &[1f32]).unwrap());
        let (output, tangent) = differentiate_at(input)
            .jvp(tangent, |value| {
                let context = value.domain();
                let extent = context.dimension_constant(2)?;
                Ok(context
                    .bind(
                        DynamicBroadcastOperation::new(vec![0])
                            .with_output_layout(Layout::Strided(StridedLayout::new(vec![1]))),
                        Vec::new(),
                        &[value, extent],
                    )?
                    .remove(0))
            })
            .unwrap();
        assert_eq!(
            output,
            ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new_static(DataType::F8E8M0FNU, [2])
                        .with_layout(Layout::Strided(StridedLayout::new(vec![1]))),
                    &[f8e8m0fnu::from_f64(2.).unwrap(); 2],
                )
                .unwrap()
            )
        );
        assert_eq!(
            tangent,
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[1f32, 1.],).unwrap())
        );
    }

    #[test]
    fn test_dynamic_broadcast_differentiation_dynamic_input_layout() {
        let size = DimensionVariable::new("size", DimensionBounds::new(1, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), 1.into()]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![4, 4])));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension = builder.add_input(DimensionType::from(size).into());
        let three = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![0, 1]),
                Vec::new(),
                vec![input, dimension, three],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(
            pullback.outputs().next().unwrap().r#type().as_ref(),
            &ArrayIrType::Array(input_type.with_layout(None)),
        );
        let concrete_type =
            ArrayType::new_static(DataType::F32, [2, 1]).with_layout(Layout::Strided(StridedLayout::new(vec![4, 4])));
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![
                ArrayIrValue::Array(Array::from_elements(concrete_type.clone(), &[1f32, 2.]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ])
            .unwrap();
        let residuals = primal_outputs.split_off(primal_outputs.len() - linearization.residual_count());
        let mut pullback_inputs = vec![ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3]), &[1f32, 2., 3., 4., 5., 6.]).unwrap(),
        )];
        pullback_inputs.extend(residuals);
        assert_eq!(
            pullback.interpret(pullback_inputs).unwrap()[0],
            ArrayIrValue::Array(Array::from_elements(concrete_type.with_layout(None), &[6f32, 15.]).unwrap(),)
        );

        // An identity broadcast can add layout metadata to its output. Cotangent types have no explicit layout, so
        // neither the seed nor the input cotangent has that metadata.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into()]));
        let layout = Layout::Strided(StridedLayout::new(vec![4]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension = builder.add_input(DimensionType::from(size).into());
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![0]).with_output_layout(layout.clone()),
                Vec::new(),
                vec![input, dimension],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(pullback.outputs().next().unwrap().r#type().as_ref(), &ArrayIrType::Array(input_type));
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[1f32, 2.]).unwrap(),
                ),
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ])
            .unwrap();
        let output_type = ArrayType::new_static(DataType::F32, [2]).with_layout(layout);
        assert_eq!(
            primal_outputs[0],
            ArrayIrValue::Array(Array::from_elements(output_type.clone(), &[1f32, 2.]).unwrap(),)
        );
        let residuals = primal_outputs.split_off(primal_outputs.len() - linearization.residual_count());
        let seed_type = output_type.with_layout(None);
        let mut pullback_inputs = vec![ArrayIrValue::Array(Array::from_elements(seed_type, &[3f32, 4.]).unwrap())];
        pullback_inputs.extend(residuals);
        assert_eq!(
            pullback.interpret(pullback_inputs).unwrap()[0],
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[3f32, 4.]).unwrap(),)
        );
    }

    #[test]
    fn test_dynamic_broadcast_differentiation_dynamic_input_sharding() {
        // Output placement does not become the placement of an originally unsharded input cotangent.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into()]));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension = builder.add_input(DimensionType::from(size).into());
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![0]).with_output_sharding(sharding.clone()),
                Vec::new(),
                vec![input, dimension],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(pullback.outputs().next().unwrap().r#type().as_ref(), &ArrayIrType::Array(input_type));
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[1f32, 2.]).unwrap(),
                ),
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ])
            .unwrap();
        let output_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding).unwrap();
        assert_eq!(
            primal_outputs[0],
            ArrayIrValue::Array(Array::from_elements(output_type.clone(), &[1f32, 2.]).unwrap(),)
        );
        let residuals = primal_outputs.split_off(primal_outputs.len() - linearization.residual_count());
        let mut pullback_inputs = vec![ArrayIrValue::Array(Array::from_elements(output_type, &[3f32, 4.]).unwrap())];
        pullback_inputs.extend(residuals);
        assert_eq!(
            pullback.interpret(pullback_inputs).unwrap()[0],
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[3f32, 4.]).unwrap(),)
        );
    }

    #[test]
    fn test_dynamic_broadcast_differentiation_dynamic_input_permutation() {
        // The pullback sums the expanded unit axis and restores the input axis order and singleton dimension.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), 1.into()]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.clone().into());
        let dimension = builder.add_input(DimensionType::from(size).into());
        let three = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![1, 0]),
                Vec::new(),
                vec![input, three, dimension],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap().into_program();
        assert_eq!(pullback.outputs().next().unwrap().r#type().as_ref(), &ArrayIrType::Array(input_type));
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1]), &[1f32, 2.]).unwrap(),
                ),
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ])
            .unwrap();
        assert_eq!(
            primal_outputs[0],
            ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::F32, [3, 2]), &[1f32, 2., 1., 2., 1., 2.],)
                    .unwrap()
            )
        );
        let residuals = primal_outputs.split_off(primal_outputs.len() - linearization.residual_count());
        let mut pullback_inputs = vec![ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::F32, [3, 2]), &[1f32, 2., 3., 4., 5., 6.]).unwrap(),
        )];
        pullback_inputs.extend(residuals);
        assert_eq!(
            pullback.interpret(pullback_inputs).unwrap()[0],
            ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1]), &[9f32, 12.]).unwrap(),
            )
        );

        // Empty dynamic extents preserve the input shape without introducing any cotangent elements.
        let empty_input = ArrayIrValue::Array(
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0, 1]), &[]).unwrap(),
        );
        let empty_output = ArrayIrValue::Array(
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [3, 0]), &[]).unwrap(),
        );
        let mut primal_outputs = linearization
            .primal()
            .interpret(vec![empty_input.clone(), ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap())])
            .unwrap();
        assert_eq!(primal_outputs[0], empty_output);
        let residuals = primal_outputs.split_off(primal_outputs.len() - linearization.residual_count());
        let mut pullback_inputs = vec![empty_output];
        pullback_inputs.extend(residuals);
        assert_eq!(pullback.interpret(pullback_inputs).unwrap()[0], empty_input);
    }

    #[test]
    fn test_dynamic_broadcast_transposition() {
        // A static input shape delegates to the homogeneous pullback, which sums the cotangent over the replicated
        // axis, while the known extent inputs receive no cotangent.
        check_operation_transposition!(
            @exact,
            backend = (ArrayIrValue<Array>, ArrayIrOperation<Array>),
            operation = DynamicBroadcastOperation::new(vec![1]),
            cases = [{
                inputs = [
                    (@linear(type = ArrayIrType::Array(ArrayType::new(
                        DataType::F64,
                        Shape::new(vec![Dimension::Static(3)]),
                    )))),
                    (@known, ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())),
                    (@known, ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap())),
                ],
                output_cotangents = [ArrayIrValue::Array(
                    Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
                )],
                input_cotangents = [ArrayIrValue::Array(Array::vector(vec![5.0, 7.0, 9.0]).unwrap())],
                pullback = indoc! {"
                    lambda %0:f64[2, 3], %1:dimension<2>, %2:dimension<3> .
                    let %3:f64[3] = reduce [kind=sum, axes=[0]] %0
                    in (%3)
                "},
            }],
        );

        // A zero cotangent needs no dynamic extent residual and leaves every input accumulator structural.
        let size = DimensionVariable::new("size", DimensionBounds::positive(Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into()]));
        let input_types = vec![ArrayIrType::Array(input_type), DimensionType::from(size).into()];
        let operation = DynamicBroadcastOperation::new(vec![0]);
        let output_type = operation.infer_output_types(&input_types, &[]).unwrap().remove(0);
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let mut transpose = TranspositionContext::new(context.clone());
        let inputs = input_types.iter().cloned().map(PartialValue::Unknown).collect::<Vec<_>>();
        let accumulators = transpose.cotangent_accumulators(&inputs, &[]).unwrap();
        operation
            .transpose(
                &mut transpose,
                &EmptyRegionDriver,
                &inputs,
                &[MaybeZero::Zero(output_type.cotangent().unwrap())],
                &accumulators,
            )
            .unwrap();
        let cotangents = transpose.take_cotangents(&accumulators).unwrap();
        assert_eq!(cotangents.len(), 2);
        for (cotangent, input_type) in cotangents.iter().zip(&input_types) {
            assert!(cotangent.is_zero());
            assert_eq!(cotangent.r#type().as_ref(), &input_type.cotangent().unwrap());
        }
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_dynamic_broadcast_transposition_rejects_a_dynamic_input_extent() {
        // The direct rule reduces and rebinds the cotangent from the input type alone, which cannot recover a runtime
        // input extent. It therefore rejects dynamic input extents by name; linearization is the supported route,
        // because it retains those extents as residuals.
        let size = DimensionVariable::new("size", DimensionBounds::new(1, Some(5)).unwrap());
        let input_type =
            ArrayIrType::Array(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(size.clone())])));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.clone());
        let extent = builder.add_input(DimensionType::from(size).into());
        let two = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let output = builder
            .add_instruction(DynamicBroadcastOperation::new(vec![1]), Vec::new(), vec![input, two, extent], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert!(matches!(
            program.transpose_with_respect_to(&[0], &[]),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!(
                    "direct transposition of a dynamic `{BROADCAST_OPERATION_NAME}` requires linearization so its \
                     input extents can be retained as residuals",
                ),
        ));
        assert_eq!(
            program.linearize().unwrap().pullback().unwrap().program().output_types(),
            vec![input_type.cotangent().unwrap()],
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let value = context.input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)])).into());
        let extent = context.constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
        assert_eq!(value.dynamic_broadcast(&[extent], &[0]).unwrap().atom_id(), value.atom_id());
        assert!(context.builder().borrow().instructions().is_empty());

        // A shape-preserving axis permutation is still a real broadcast. Eager execution transposes the payload and
        // tracing retains the operation even though its input and output types are equal.
        let square_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let square = ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap());
        let two = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let expected = ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0_f64, 3.0, 2.0, 4.0]).unwrap());
        assert_eq!(square.dynamic_broadcast(&[two.clone(), two.clone()], &[1, 0]), Ok(expected.clone()));

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let value = context.input(square_type.into());
        let extent = context.constant(two);
        let output = value.dynamic_broadcast(&[extent.clone(), extent], &[1, 0]).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2] .
                let %1:dimension<2> = const 2
                    %2:f64[2, 2] = broadcast [output_axes=[1, 0]] %0 %1 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![square]), Ok(vec![expected]));
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_invalid_output_count() {
        let array = Array::from_elements(ArrayType::scalar(DataType::I32), &[7_i32]).unwrap();
        // Exercise both missing and extra results. The context never runs the bound operation.
        for output_count in [0, 2] {
            let context =
                InvalidOutputContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>(output_count, PhantomData);
            let input = context.lift(ArrayIrValue::Array(array.clone())).unwrap();
            let extent = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())).unwrap();
            assert!(matches!(
                input.dynamic_broadcast(&[extent], &[]),
                Err(ProgramError::InvalidOutputCount { expected: 1, actual }) if actual == output_count,
            ));
        }
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 2);
        let operation = DynamicBroadcastOperation::new(vec![1]).with_output_sharding(sharding.clone());
        assert_eq!(operation.output_axes(), &[1]);
        assert_eq!(operation.output_sharding(), Some(&sharding));
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let dimensions = [
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        ];
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![2.into(), 3.into()]))
            .with_sharding(sharding.clone())
            .unwrap();
        assert_eq!(
            input.dynamic_broadcast_with_output_sharding(&dimensions, &[1], Some(sharding)),
            Ok(ArrayIrValue::Array(Array::from_elements::<f64>(output_type, &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap())),
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_to() {
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let dimensions = [
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        ];
        assert_eq!(
            input.dynamic_broadcast_to(&dimensions),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap())),
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_homogeneous_tracers() {
        // Tracers of homogeneous array programs take host extents and stage the ordinary broadcast to the static shape
        // that those extents describe.
        let input_type = ArrayType::new_static(DataType::F32, [3]);
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |array| array.dynamic_broadcast(&[2, 3], &[1]),
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[3] .
                let %1:f32[2, 3] = broadcast [output_type=f32[2, 3], output_axes=[1]] %0
                in (%1)"},
        );

        // A mapped input extent must equal its output extent or be one.
        assert_eq!(
            TracingContext::<Array, ArrayOperation<Array>>::trace(
                |array| array.dynamic_broadcast(&[2, 4], &[1]),
                input_type,
            )
            .map(|(_, program)| program.to_string()),
            Err(ProgramError::Type(TypeError::invalid(
                "broadcasting input axis 0 has size 3, which is neither 4 nor 1",
            ))),
        );

        // The inferred output placement follows the axis mapping, with new axes replicated, and keeps the memory.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        let output_type = ArrayType::new_static(DataType::F32, [2, 4])
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])]).unwrap(),
            )
            .unwrap()
            .with_memory(Memory::Host { pinned: true });
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |array| array.dynamic_broadcast(&[2, 4], &[1]),
            input_type.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:{input_type} .
                let %1:{output_type} = broadcast [
                    output_type={output_type},
                    output_axes=[1],
                ] %0
                in (%1)"},
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_to_first_class_dimensions() {
        let extent_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let scalar = context.input(ArrayType::scalar(DataType::F64).into());
        let extent = context.input(extent_type.clone().into());
        let output = scalar.dynamic_broadcast_to(std::slice::from_ref(&extent)).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:dimension<extent ∈ [1, 5)> .
                let %2:f64[extent] = broadcast [output_axes=[]] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(2.5_f64).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(extent_type.clone(), 3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![2.5_f64, 2.5, 2.5]).unwrap())]),
        );
        let pullback = program.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            pullback.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0_f64, 2.0, 3.0]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(6.0_f64).unwrap())]),
        );

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let value = context.input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1)])).into());
        let rows = context.constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let columns = context.constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
        let output = value.dynamic_broadcast_to(&[rows, columns]).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::vector(vec![7.0_f64]).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 3, vec![7.0_f64; 6]).unwrap())]),
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_to_exemplar_dimensions() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5)).unwrap());
        let value = context.input(ArrayType::scalar(DataType::F32).into());
        let exemplar = context.input(ArrayType::new(DataType::F32, Shape::new(vec![size.into(), 2.into()])).into());
        // Filling an exemplar's shape is an ordinary broadcast with sizes read from that exemplar.
        let dimensions = [exemplar.dimension_size(0).unwrap(), exemplar.dimension_size(1).unwrap()];
        let output = value.dynamic_broadcast_to(&dimensions).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let value = ArrayIrValue::Array(Array::scalar(3f32).unwrap());
        assert_eq!(
            program.interpret(vec![value.clone(), ArrayIrValue::Array(Array::matrix(2, 2, vec![0f32; 4]).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 2, vec![3f32; 4]).unwrap())])
        );
        assert_eq!(
            program.interpret(vec![value, ArrayIrValue::Array(Array::matrix(0, 2, Vec::<f32>::new()).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(0, 2, Vec::<f32>::new()).unwrap())])
        );
        let jvp = program.jvp().unwrap();
        assert_eq!(
            jvp.interpret(vec![
                ArrayIrValue::Array(Array::scalar(3f32).unwrap()),
                ArrayIrValue::Array(Array::matrix(2, 2, vec![0f32; 4]).unwrap()),
                ArrayIrValue::Array(Array::scalar(5f32).unwrap()),
                ArrayIrValue::Array(Array::matrix(2, 2, vec![0f32; 4]).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::matrix(2, 2, vec![3f32; 4]).unwrap()),
                ArrayIrValue::Array(Array::matrix(2, 2, vec![5f32; 4]).unwrap()),
            ])
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_to_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);
        let input =
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[3_i32, 7]).unwrap());
        let dimensions = [ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())];
        let output_type = ArrayType::new_static(DataType::I32, [2]).with_sharding(sharding.clone()).unwrap();
        let expected = ArrayIrValue::Array(Array::from_elements(output_type, &[3_i32, 7]).unwrap());
        assert_eq!(input.dynamic_broadcast_to_with_output_sharding(&dimensions, Some(sharding)), Ok(expected.clone()));
        assert_eq!(expected.dynamic_broadcast_to_with_output_sharding(&dimensions, None), Ok(expected));
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_leading() {
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        let dimensions = [ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())];
        assert_eq!(
            input.dynamic_broadcast_leading(&dimensions),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap())),
        );
        assert_eq!(input.dynamic_broadcast_leading(&[]), Ok(input));
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_leading_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 2);
        let input =
            ArrayIrValue::Array(Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[3_i32, 7]).unwrap());
        let dimensions = [ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())];
        let output_type = ArrayType::new_static(DataType::I32, [2, 2]).with_sharding(sharding.clone()).unwrap();
        assert_eq!(
            input.dynamic_broadcast_leading_with_output_sharding(&dimensions, Some(sharding)),
            Ok(ArrayIrValue::Array(Array::from_elements(output_type, &[3_i32, 7, 3, 7]).unwrap())),
        );

        // Empty leading dimensions return the receiver unchanged when no sharding is requested, and an explicit
        // sharding that provably leaves the complete type unchanged is elided as well, staging nothing.
        assert_eq!(input.dynamic_broadcast_leading_with_output_sharding(&[], None), Ok(input.clone()));
        let vector_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded_type = ArrayType::new_static(DataType::I32, [2]).with_sharding(vector_sharding.clone()).unwrap();
        let sharded_input = ArrayIrValue::Array(Array::from_elements(sharded_type.clone(), &[3_i32, 7]).unwrap());
        assert_eq!(
            sharded_input.dynamic_broadcast_leading_with_output_sharding(&[], Some(vector_sharding.clone())),
            Ok(sharded_input.clone()),
        );
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let traced = context.input(sharded_type.clone().into());
        let output = traced.dynamic_broadcast_leading_with_output_sharding(&[], Some(vector_sharding.clone())).unwrap();
        assert_eq!(output.atom_id(), traced.atom_id());
        assert!(context.builder().borrow().instructions().is_empty());

        // An explicit sharding that changes the type stages a shape-preserving broadcast that applies it.
        assert_eq!(
            input.dynamic_broadcast_leading_with_output_sharding(&[], Some(vector_sharding.clone())),
            Ok(sharded_input),
        );
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let traced = context.input(ArrayType::new_static(DataType::I32, [2]).into());
        let output = traced.dynamic_broadcast_leading_with_output_sharding(&[], Some(vector_sharding.clone())).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(sharded_type));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2] .
                let %1:dimension<2> = constant [value=2]
                    %2:i32[2][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] = broadcast [output_axes=[0], \
                        output_sharding={mesh<['x'=2:explicit]>, [{'x'}]}] %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        // An explicit sharding of the wrong rank is rejected, with or without new leading axes.
        assert_eq!(
            input.dynamic_broadcast_leading_with_output_sharding(
                &dimensions,
                Some(Sharding::replicated(mesh.clone(), 1)),
            ),
            Err(TypeError::invalid("sharding rank (1) does not match array rank (2)").into()),
        );
        assert_eq!(
            input.dynamic_broadcast_leading_with_output_sharding(&[], Some(Sharding::replicated(mesh.clone(), 2))),
            Err(TypeError::invalid("sharding rank (2) does not match array rank (1)").into()),
        );

        // A non-array receiver fails on both the empty and the broadcasting path.
        let dimension = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        assert_eq!(
            dimension.dynamic_broadcast_leading_with_output_sharding(&[], None),
            Err(TypeError::invalid("expected array type but got dimension type").into()),
        );
        assert_eq!(
            dimension.dynamic_broadcast_leading_with_output_sharding(&dimensions, None),
            Err(TypeError::invalid("expected array type but got dimension type").into()),
        );

        // Leading dimension kinds and the explicit sharding are validated before any dimension read is staged for a
        // dynamically shaped receiver, so a rejected request leaves no dead `dimension_size` behind.
        let size = DimensionVariable::new("size", DimensionBounds::new(1, Some(5)).unwrap());
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dynamic = context.input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(size)])).into());
        let scalar = context.input(ArrayType::scalar(DataType::F32).into());
        assert_eq!(
            dynamic.dynamic_broadcast_leading_with_output_sharding(&[scalar], None),
            Err(TypeError::invalid("expected dimension type but got array type").into()),
        );
        assert_eq!(
            dynamic.dynamic_broadcast_leading_with_output_sharding(&[], Some(Sharding::replicated(mesh, 2))),
            Err(TypeError::invalid("sharding rank (2) does not match array rank (1)").into()),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_to_sizes() {
        let input = ArrayIrValue::Array(Array::scalar(7.0).unwrap());
        assert_eq!(
            input.dynamic_broadcast_to_sizes(&[2, 3]),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![7.0; 6]).unwrap())),
        );
        assert_eq!(
            input.dynamic_broadcast_to_sizes(&[0]),
            Ok(ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap()))
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_leading_sizes() {
        let input = ArrayIrValue::Array(Array::vector(vec![1.0, 2.0, 3.0]).unwrap());
        assert_eq!(
            input.dynamic_broadcast_leading_sizes(&[2]),
            Ok(ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap())),
        );
        assert_eq!(input.dynamic_broadcast_leading_sizes(&[]), Ok(input));

        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5)).unwrap());
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let value = context.input(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Static(3)]))
                .into(),
        );
        let output = value.dynamic_broadcast_leading_sizes(&[2]).unwrap();
        assert_eq!(
            output.r#type().as_ref(),
            &ArrayIrType::Array(ArrayType::new(
                DataType::F64,
                Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(batch), Dimension::Static(3)]),
            )),
        );
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        // The existing dynamic extent is read from the input once, while the static extents become constants.
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[batch, 3] .
                let %1:dimension<2> = constant [value=2]
                    %2:dimension<batch ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:dimension<3> = constant [value=3]
                    %4:f64[2, batch, 3] = broadcast [output_axes=[1, 2]] %0 %1 %2 %3
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_dynamic_broadcast_dynamic_broadcast_arrays() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5)).unwrap());
        let scalar = context.input(ArrayType::scalar(DataType::I32).into());
        let vector = context.input(ArrayType::new(DataType::F32, Shape::new(vec![size.into()])).into());
        let outputs = Tracer::dynamic_broadcast_arrays(&[scalar, vector]).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs.iter().map(|output| output.atom_id().unwrap()).collect(),
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let scalar = ArrayIrValue::Array(Array::from_elements(ArrayType::scalar(DataType::I32), &[7_i32]).unwrap());
        let vector = ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::F32, [2]), &[1_f32, 2.0]).unwrap(),
        );
        assert_eq!(
            program.interpret(vec![scalar.clone(), vector.clone()]),
            Ok(vec![
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::I32, [2]), &[7_i32, 7]).unwrap()
                ),
                vector
            ]),
        );
        // Runtime zero extents remain zero, rather than becoming the allocation bound.
        let empty = ArrayIrValue::Array(
            Array::from_elements(ArrayType::new_static(DataType::F32, [0]), &[] as &[f32]).unwrap(),
        );
        assert_eq!(
            program.interpret(vec![scalar, empty.clone()]),
            Ok(vec![
                ArrayIrValue::Array(
                    Array::from_elements(ArrayType::new_static(DataType::I32, [0]), &[] as &[i32]).unwrap()
                ),
                empty
            ]),
        );
        assert_eq!(ArrayIrValue::<Array>::dynamic_broadcast_arrays(&[]), Ok(Vec::new()));
    }

    #[test]
    fn test_infer_explicit_broadcast_output_type() {
        // An exact identity preserves the complete input type, including its layout, while a shape change clears the
        // layout because replication does not determine a storage layout. The memory space is always preserved.
        let layout = Layout::Strided(StridedLayout::new(vec![8]));
        let input_type = ArrayType::new_static(DataType::F64, [3])
            .with_layout(layout.clone())
            .with_memory(Memory::Host { pinned: true });
        let identity = DynamicBroadcastOperation::new(vec![0]);
        assert_eq!(
            infer_explicit_broadcast_output_type(&input_type, Shape::new(vec![3.into()]), &identity),
            Ok(input_type.clone()),
        );
        let expansion = DynamicBroadcastOperation::new(vec![1]);
        assert_eq!(
            infer_explicit_broadcast_output_type(&input_type, Shape::new(vec![2.into(), 3.into()]), &expansion),
            Ok(ArrayType::new_static(DataType::F64, [2, 3]).with_memory(Memory::Host { pinned: true })),
        );

        // A shape-preserving axis permutation is not an identity and clears the layout as well.
        let square_type =
            ArrayType::new_static(DataType::F64, [2, 2]).with_layout(Layout::Strided(StridedLayout::new(vec![16, 8])));
        assert_eq!(
            infer_explicit_broadcast_output_type(
                &square_type,
                Shape::new(vec![2.into(), 2.into()]),
                &DynamicBroadcastOperation::new(vec![1, 0]),
            ),
            Ok(ArrayType::new_static(DataType::F64, [2, 2])),
        );

        // An explicit output layout on the operation replaces whatever the inference would otherwise produce.
        let explicit_layout = Layout::Strided(StridedLayout::new(vec![24, 8]));
        assert_eq!(
            infer_explicit_broadcast_output_type(
                &input_type,
                Shape::new(vec![2.into(), 3.into()]),
                &expansion.clone().with_output_layout(explicit_layout.clone()),
            ),
            Ok(ArrayType::new_static(DataType::F64, [2, 3])
                .with_layout(explicit_layout)
                .with_memory(Memory::Host { pinned: true })),
        );
        let identity_layout = Layout::Strided(StridedLayout::new(vec![16]));
        assert_eq!(
            infer_explicit_broadcast_output_type(
                &input_type,
                Shape::new(vec![3.into()]),
                &identity.clone().with_output_layout(identity_layout.clone()),
            ),
            Ok(input_type.clone().with_layout(identity_layout)),
        );

        // Sharding is inferred by mapping the input axes and replicating new axes unless the operation requests an
        // explicit output sharding, and the mapping itself is validated against the output shape.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded_type = ArrayType::new_static(DataType::F64, [3])
            .with_sharding(Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        assert_eq!(
            infer_explicit_broadcast_output_type(
                &sharded_type,
                Shape::new(vec![2.into(), 3.into()]),
                &DynamicBroadcastOperation::new(vec![1]),
            ),
            Ok(ArrayType::new_static(DataType::F64, [2, 3])
                .with_sharding(
                    Sharding::new(
                        mesh.clone(),
                        vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
                    )
                    .unwrap(),
                )
                .unwrap()),
        );
        let requested_sharding = Sharding::replicated(mesh, 2);
        assert_eq!(
            infer_explicit_broadcast_output_type(
                &sharded_type,
                Shape::new(vec![2.into(), 3.into()]),
                &DynamicBroadcastOperation::new(vec![1]).with_output_sharding(requested_sharding.clone()),
            ),
            Ok(ArrayType::new_static(DataType::F64, [2, 3]).with_sharding(requested_sharding).unwrap()),
        );
        assert_eq!(
            infer_explicit_broadcast_output_type(&input_type, Shape::new(vec![2.into()]), &identity),
            Err(TypeError::invalid("broadcasting input axis 0 has size 3, which is neither 2 nor 1")),
        );
        assert_eq!(
            infer_explicit_broadcast_output_type(&input_type, Shape::new(vec![3.into()]), &expansion),
            Err(TypeError::invalid("broadcasting `output_axes[0] = 1` is out of bounds for output rank 1")),
        );
    }

    #[test]
    fn test_validate_broadcast_output_axes() {
        assert_eq!(validate_broadcast_output_axes(0, 0, &[]), Ok(vec![]));
        assert_eq!(validate_broadcast_output_axes(0, 2, &[]), Ok(vec![false, false]));
        assert_eq!(validate_broadcast_output_axes(2, 3, &[2, 0]), Ok(vec![true, false, true]));
        assert_eq!(
            validate_broadcast_output_axes(2, 3, &[1]),
            Err(TypeError::invalid("broadcasting output axes has length 1 but input has rank 2")),
        );
        assert_eq!(
            validate_broadcast_output_axes(1, 2, &[2]),
            Err(TypeError::invalid("broadcasting `output_axes[0] = 2` is out of bounds for output rank 2")),
        );
        assert_eq!(
            validate_broadcast_output_axes(2, 2, &[1, 1]),
            Err(TypeError::invalid("broadcasting output axes map two input axes to output axis 1")),
        );
    }

    #[test]
    fn test_lift_broadcast_output_layout() {
        // Negative strides and holes remain local to each item; the inserted batch stride spans all its storage.
        let layout = Layout::Strided(StridedLayout::new(vec![-32, 8]));
        let item_type = ArrayType::new_static(DataType::I32, [2, 3]).with_layout(layout.clone());
        let lifted = lift_broadcast_output_layout(&layout, &item_type, 1, 2).unwrap();
        assert_eq!(lifted, Layout::Strided(StridedLayout::new(vec![-32, 52, 8])));
        let addressing = ArrayAddressing::new(
            item_type.with_inserted_dimension(1, Dimension::Static(2)).unwrap().with_layout(lifted),
        )
        .unwrap();
        assert_eq!(addressing.storage_byte_len(), 104);
        assert_eq!(addressing.byte_range(&[0, 0, 0]), Ok(32..36));
        assert_eq!(addressing.byte_range(&[0, 1, 0]), Ok(84..88));
        assert_eq!(addressing.byte_range(&[1, 1, 2]), Ok(68..72));

        // Nested physical tiles still address the original minor dimensions when the batch axis is inserted inside
        // the logical shape. The batch axis is physically most major, so a second item starts at byte 128.
        let tiles = vec![
            Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(4)]),
            Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(1)]),
        ];
        let layout = Layout::Tiled(TiledLayout::new(vec![1, 0], tiles.clone()));
        let item_type = ArrayType::new_static(DataType::F32, [4, 8]).with_layout(layout.clone());
        let lifted = lift_broadcast_output_layout(&layout, &item_type, 1, 2).unwrap();
        assert_eq!(lifted, Layout::Tiled(TiledLayout::new(vec![2, 0, 1], tiles)));
        let addressing = ArrayAddressing::new(
            item_type.with_inserted_dimension(1, Dimension::Static(2)).unwrap().with_layout(lifted),
        )
        .unwrap();
        assert_eq!(addressing.storage_byte_len(), 256);
        assert_eq!(addressing.byte_range(&[1, 0, 0]), Ok(4..8));
        assert_eq!(addressing.byte_range(&[1, 1, 0]), Ok(132..136));
        assert_eq!(addressing.byte_range(&[0, 1, 1]), Ok(136..140));

        // An empty item has no physical span, while a zero batch contains no copies of a non-empty item.
        let layout = Layout::Strided(StridedLayout::new(vec![4]));
        let empty_type = ArrayType::new_static(DataType::F32, [0]).with_layout(layout.clone());
        assert_eq!(
            lift_broadcast_output_layout(&layout, &empty_type, 0, 3),
            Ok(Layout::Strided(StridedLayout::new(vec![0, 4]))),
        );
        let item_type = ArrayType::new_static(DataType::F32, [2]).with_layout(layout.clone());
        let lifted = lift_broadcast_output_layout(&layout, &item_type, 0, 0).unwrap();
        assert_eq!(lifted, Layout::Strided(StridedLayout::new(vec![8, 4])));
        assert_eq!(
            ArrayAddressing::new(
                item_type.with_inserted_dimension(0, Dimension::Static(0)).unwrap().with_layout(lifted),
            )
            .unwrap()
            .storage_byte_len(),
            0,
        );

        // A representable single-item span may still be too large for an `isize` batch stride.
        let layout = Layout::Strided(StridedLayout::new(vec![isize::MAX]));
        let item_type = ArrayType::new_static(DataType::I8, [2]).with_layout(layout.clone());
        assert_eq!(
            lift_broadcast_output_layout(&layout, &item_type, 0, 2),
            Err(TypeError::invalid(format!(
                "mapped batching of a `{BROADCAST_OPERATION_NAME}` with 2 items of {} bytes each overflows the \
                 strided layout's byte offsets",
                isize::MAX as usize + 1,
            ))),
        );
    }
}
