use crate::arrays::{
    Array, ArrayAddressing, ArrayBatch, ArrayBatchingPolicy, ArrayElement, ArrayIrContext, ArrayIrType, ArrayType,
    DataType, Dimension, DimensionValue, dispatch_on_array_element_type,
};
use crate::batching::{BatchAxis, BatchingContext, BatchingTracer};
use crate::contexts::{Context, EagerContext, ProjectedContext, StagingContext};
use crate::differentiation::{
    DifferentiableType, DifferentiationContext, DifferentiationDual, DifferentiationPolicy, DifferentiationTracer,
};
use crate::macros::check_count;
use crate::operations::constants::constant::ConstantOperation;
use crate::operations::constants::validate_dynamic_constant_dimensions;
use crate::operations::manipulation::broadcasting::{
    BROADCAST_OPERATION_NAME, Broadcast, BroadcastOperation, DynamicBroadcastOperation,
};
use crate::operations::manipulation::conversions::ConvertElementType;
use crate::operations::manipulation::memory::TransferToMemory;
use crate::partial::{PartialEvaluationContext, PartialTracer};
use crate::programs::{Operation, OperationProjection, ProgramError, Type, TypeError, Typed, Value, ValueProjection};
use crate::tracing::Tracer;

/// Represents the ability to synthesize a value filled with one typed host literal. Eager [`Array`] fills write the
/// converted literal directly into unsharded arrays with the default layout. Staged fills encode the literal as a
/// rank-0 array, convert it to the requested [`DataType`] and [`Memory`](crate::Memory), and broadcast it to the
/// requested shape. This keeps the fill value explicit in Static Single Assignment (SSA) data flow and avoids the need
/// for a separate array fill operation type.
///
/// The rank-0 literal carries the rank-0 form of the requested [`Sharding`](crate::Sharding) (i.e., its mesh, reduced
/// axes, and varying manual axes), so a fill of a type that varies over manual mesh axes (e.g., inside `shard_map`) is
/// itself varying and combines with other varying values without further alignment. This is sound because a fill is a
/// non-differentiable constant, so no tangent flows through the `parallel_vary` that it skips. A fill holds the same
/// value on every device, which is a valid value along reduced axes but not a partial sum, so types that are unreduced
/// over any mesh axis are rejected. Use [`Zero`](crate::Zero) to create zero partial sums.
///
/// For a fill value that is already an array or a tracer, compose [`ConvertElementType::convert_element_type`] with
/// [`Broadcast::broadcast`] or [`Broadcast::broadcast_to`]. A scalar fills the whole result; array inputs follow the
/// same trailing-axis alignment and size-one expansion as any other broadcast. The value stays in data flow, so its
/// tangent is broadcast and its cotangent sums contributions from the replicated axes. If placement differs, compose
/// [`TransferToMemory::transfer_to_memory`] before broadcasting.
///
/// # Example
///
/// A runtime input can fill an array without becoming a host literal:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayOperation, ArrayType, Broadcast, ConvertElementType, DataType, ProgramError, StagingContext,
/// #     TracingContext, Typed,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let context = TracingContext::<Array, ArrayOperation<Array>>::new();
/// let value = context.input(ArrayType::scalar(DataType::F32));
/// let output_type = ArrayType::new_static(DataType::F64, [2, 3]);
/// let output = value.convert_element_type(DataType::F64)?.broadcast(output_type.clone(), &[])?;
/// assert_eq!(output.r#type().as_ref(), &output_type);
/// # Ok(())
/// # }
/// ```
pub trait Fill<L, V: Typed> {
    /// Returns a value of [`Type`] `type` with every element it holds set to `value`.
    fn fill(&self, r#type: &V::Type, value: L) -> Result<V, ProgramError>;
}

impl<L: ArrayElement, O: Operation<Type = ArrayType>> Fill<L, Array> for EagerContext<Array, O> {
    fn fill(&self, r#type: &ArrayType, value: L) -> Result<Array, ProgramError> {
        fn fill_dense<T: ArrayElement>(r#type: &ArrayType, value: T) -> Result<Array, ProgramError> {
            let mut output = Array::uninitialized(r#type.clone())?;
            let width = ArrayAddressing::element_byte_width_for_data_type(T::data_type());
            for element in output.storage_bytes_mut().chunks_exact_mut(width) {
                value.encode(element);
            }
            Ok(output)
        }

        if r#type.identities().next().is_some() {
            return Err(TypeError::invalid(format!(
                "cannot materialize a value of dynamically sized type `{}`; stage a rank-zero fill \
                 and expand it with a dynamic `{}` operation instead",
                r#type, BROADCAST_OPERATION_NAME,
            ))
            .into());
        }

        // Keep the placement checks and the conversion errors for types without elements on the broadcast path.
        if r#type.layout().is_some()
            || r#type.sharding().is_some()
            || matches!(r#type.data_type(), DataType::Token | DataType::Zero)
        {
            return fill_literal_array(r#type, value)?.broadcast(r#type.clone(), &[]);
        }

        // Keep the exact encoding of a matching literal. Otherwise, convert once, even for an empty result.
        if L::data_type() == r#type.data_type() {
            return fill_dense(r#type, value);
        }

        dispatch_on_array_element_type!(r#type.data_type(), |Element| {
            fill_dense(r#type, value.convert_to::<Element>()?)
        })
    }
}

impl<L, C: Context, T: Type> Fill<L, <C::Value as ValueProjection<T>>::Projected> for ProjectedContext<C, T>
where
    C::Value: ValueProjection<T, Projected: Value<Type = T>>,
    ProjectedContext<C, T>: Context<Type = T, Value = <C::Value as ValueProjection<T>>::Projected> + FillLiteral<L, T>,
{
    #[inline]
    fn fill(&self, r#type: &T, value: L) -> Result<<C::Value as ValueProjection<T>>::Projected, ProgramError> {
        <ProjectedContext<C, T> as FillLiteral<L, T>>::fill_literal(self, r#type, value)
    }
}

impl<L, T: Type, C: StagingContext<Type = T> + FillLiteral<L, T>> Fill<L, Tracer<C>> for C {
    #[inline]
    fn fill(&self, r#type: &C::Type, value: L) -> Result<Tracer<C>, ProgramError> {
        self.fill_literal(r#type, value)
    }
}

impl<L, T: Type, C: Context<Type = T>> Fill<L, PartialTracer<C>> for PartialEvaluationContext<C>
where
    PartialEvaluationContext<C>: Context<Type = T, Value = PartialTracer<C>> + FillLiteral<L, T>,
{
    #[inline]
    fn fill(&self, r#type: &C::Type, value: L) -> Result<PartialTracer<C>, ProgramError> {
        <PartialEvaluationContext<C> as FillLiteral<L, T>>::fill_literal(self, r#type, value)
    }
}

impl<L, C: Context<Type = ArrayType> + Fill<L, C::Value>> Fill<L, BatchingTracer<C, ArrayBatchingPolicy>>
    for BatchingContext<C, ArrayBatchingPolicy>
{
    #[inline]
    fn fill(&self, r#type: &ArrayType, value: L) -> Result<BatchingTracer<C, ArrayBatchingPolicy>, ProgramError> {
        let batch = ArrayBatch::new(self.parent().fill(r#type, value)?, BatchAxis::replicated())?;
        Ok(BatchingTracer::new(self.clone(), batch))
    }
}

impl<L, C: Context<Type: DifferentiableType> + Fill<L, C::Value>, P: DifferentiationPolicy<C>>
    Fill<L, DifferentiationTracer<C, P>> for DifferentiationContext<C, P>
{
    #[inline]
    fn fill(&self, r#type: &C::Type, value: L) -> Result<DifferentiationTracer<C, P>, ProgramError> {
        let dual = DifferentiationDual::new_with_zero_tangent(self.primal().fill(r#type, value)?)?;
        Ok(DifferentiationTracer::new(dual, self.clone()))
    }
}

/// Internal trait used for implementing [`Fill`] by embedding a typed host literal in the active [`Context`]. For
/// arrays, the implementation converts `value` into a rank-zero [`Array`] and binds it as a [`ConstantOperation`],
/// then broadcasts that scalar to the requested type. The [`Array`] is only a portable literal payload that a backend
/// context interprets or lowers the constant into its own runtime value. It is distinct from the context's
/// [`Domain::Constant`](crate::Domain::Constant) representation, which stores lifted constants and program captures.
pub(super) trait FillLiteral<L, T: Type>: Context<Type = T> {
    /// Embeds `value` as a host literal and expands it to a value of `type` in this [`Context`].
    fn fill_literal(&self, r#type: &T, value: L) -> Result<Self::Value, ProgramError>;
}

impl<L: ArrayElement, C: Context<Type = ArrayType>> FillLiteral<L, ArrayType> for C
where
    C::Value: Broadcast,
    C::Operation: From<ConstantOperation<Array>>,
{
    fn fill_literal(&self, r#type: &ArrayType, value: L) -> Result<Self::Value, ProgramError> {
        let value = fill_literal_array(r#type, value)?;
        r#type
            .clone()
            .with_sharding(r#type.sharding().cloned())
            .map_err(|error| TypeError::invalid(error.to_string()))?;
        BroadcastOperation::new(r#type.clone(), Vec::new()).infer_output_types(&[value.r#type().into_owned()], &[])?;
        ArrayAddressing::new(r#type.clone())?;
        let mut outputs = self.bind(ConstantOperation::new(value), Vec::new(), &[])?;
        check_count!("output", outputs, 1, ProgramError);
        outputs.remove(0).broadcast(r#type.clone(), &[])
    }
}

/// Represents the ability to construct an [`Array`] filled with a supplied value whose shape includes _dynamic_ (i.e.,
/// runtime) dimensions. Unlike [`Fill`], this capability supplies each dynamic axis with an explicit dimension value.
/// Static axes retain their declared sizes. Dynamic axes take their sizes from the inputs in axis order. Repeated
/// dimension identities require a corresponding input for every occurrence. Each input must have the exact dimension
/// identity declared by its axis. Repeated occurrences must carry the same runtime extent. Inconsistent values are
/// rejected when interpreted.
///
/// Note that a fully static output type is also accepted with no dimension inputs. The same capability works with eager
/// mixed-IR values and with tracer values, where construction records the dimension inputs in the staged program.
///
/// The output type declares the element type, rank, static sizes, and identities and bounds of dynamic axes without
/// needing their runtime extents. For example, shape `[N, 2, M]` takes dimension values for `[N, M]`; extents `3` and
/// `4` produce shape `[3, 2, 4]`. The converted literal is embedded once and broadcast using the existing constant and
/// broadcast operations. Singleton-bound dynamic axes may refine to static result dimensions but the corresponding
/// dimension inputs are still required.
///
/// When the fill value is already a mixed-domain array value, use
/// [`DynamicBroadcast::dynamic_broadcast_to`](crate::DynamicBroadcast::dynamic_broadcast_to) directly.
/// To fill the shape of an exemplar, use [`FillLike::fill_like`](crate::FillLike::fill_like), which uses the
/// exemplar's runtime shape, including empty dimensions, without reading its element contents.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayIrOperation, ArrayIrValue, ArrayType, DataType, Dimension, DimensionBounds, DimensionType,
/// #     DimensionValue, DimensionVariable, DynamicFill, EagerContext, Shape,
/// # };
/// let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
/// let size = DimensionVariable::new("size", DimensionBounds::unbounded());
/// let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(size.clone())]));
/// let dimension = ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(size), 3).unwrap());
/// assert_eq!(
///     context.dynamic_fill(&r#type, 2.5f32, &[dimension]),
///     Ok(ArrayIrValue::Array(Array::vector(vec![2.5f32; 3]).unwrap())),
/// );
/// ```
pub trait DynamicFill<L, V: Typed> {
    /// Constructs an array filled with `value`, using explicit values for its dynamic dimensions. The literal is
    /// converted to the output element type before broadcasting. The result preserves the requested memory and sharding
    /// and explicit layout. Layout structure is validated before staging; byte strides and storage bounds are checked
    /// against resolved dimensions during eager execution. The XLA backend supports dense minor-to-major permutations
    /// without tiles and rejects explicit byte-strided or physically tiled results. Input dimension types, static
    /// dimension constants, literal conversion, and broadcast metadata are checked before staging the literal.
    /// Failures reported by the context while binding or executing operations are not transactional.
    ///
    /// # Parameters
    ///
    ///   - `type`: Output [`ArrayType`] that may contain dynamic dimensions. Each dynamic axis names the dimension
    ///     identity that its corresponding input must carry.
    ///   - `value`: Host literal copied into every output element after element-type conversion.
    ///   - `dimensions`: Contains one dimension value per dynamic axis, in axis order. Static axes do not consume input
    ///     dimensions provided this way. Repeated identities still consume one input for each axis that uses them.
    fn dynamic_fill(&self, r#type: &ArrayType, value: L, dimensions: &[V]) -> Result<V, ProgramError>;
}

impl<L: ArrayElement, C: Context<Type = ArrayIrType>> DynamicFill<L, C::Value> for C
where
    C::Operation: OperationProjection<ArrayType, Projected: From<ConstantOperation<Array>> + From<BroadcastOperation>>
        + From<ConstantOperation<DimensionValue>>
        + From<DynamicBroadcastOperation>,
{
    fn dynamic_fill(&self, r#type: &ArrayType, value: L, dimensions: &[C::Value]) -> Result<C::Value, ProgramError> {
        validate_dynamic_constant_dimensions("fill", r#type, dimensions)?;
        r#type
            .clone()
            .with_sharding(r#type.sharding().cloned())
            .map_err(|error| TypeError::invalid(error.to_string()))?;
        let literal = fill_literal_array(r#type, value)?;

        // Check every locally decidable failure before binding the literal. Static output axes of a dynamic
        // broadcast need dimension constants too, and their extents must fit the dimension representation.
        let static_dimensions = if dimensions.is_empty() {
            BroadcastOperation::new(r#type.clone(), Vec::new())
                .infer_output_types(&[literal.r#type().into_owned()], &[])?;
            ArrayAddressing::new(r#type.clone())?;
            Vec::new()
        } else {
            r#type
                .shape()
                .dimensions()
                .iter()
                .filter_map(|dimension| match dimension {
                    Dimension::Static(extent) => Some(DimensionValue::constant(*extent)),
                    Dimension::Dynamic(_) => None,
                })
                .collect::<Result<Vec<_>, _>>()?
        };

        let operation = DynamicBroadcastOperation::new(Vec::new())
            .with_output_sharding(r#type.sharding().cloned())
            .with_output_layout(r#type.layout().cloned());
        if !dimensions.is_empty() {
            let mut static_dimensions = static_dimensions.iter();
            let mut dimensions = dimensions.iter();
            let mut input_types = Vec::with_capacity(r#type.rank() + 1);
            input_types.push(ArrayIrType::Array(literal.r#type().into_owned()));
            for dimension in r#type.shape().dimensions() {
                input_types.push(match dimension {
                    Dimension::Static(_) => {
                        ArrayIrType::Dimension(static_dimensions.next().unwrap().r#type().into_owned())
                    }
                    Dimension::Dynamic(_) => dimensions.next().unwrap().r#type().into_owned(),
                });
            }
            let output_types = operation.infer_output_types(&input_types, &[])?;
            let output_type = <&ArrayType>::try_from(&output_types[0])?;

            // Singleton bounds can make every storage extent known even with explicit dimension inputs.
            if output_type.static_shape().is_some() {
                ArrayAddressing::new(output_type.clone())?;
            }
        }

        let scalar = self.bind_array(ConstantOperation::new(literal), &[])?;
        if dimensions.is_empty() {
            return self.bind_array(BroadcastOperation::new(r#type.clone(), Vec::new()), &[scalar]);
        }

        // Dynamic broadcast consumes every output axis. Static axes become dimension constants, while the
        // caller's dynamic axes remain explicit inputs and retain their declared identity.
        let mut dimensions = dimensions.iter();
        let mut static_dimensions = static_dimensions.into_iter();
        let mut inputs = Vec::with_capacity(r#type.rank() + 1);
        inputs.push(scalar);
        for dimension in r#type.shape().dimensions() {
            inputs.push(match dimension {
                Dimension::Static(_) => {
                    let mut outputs =
                        self.bind(ConstantOperation::new(static_dimensions.next().unwrap()), Vec::new(), &[])?;
                    check_count!("output", outputs, 1, ProgramError);
                    outputs.remove(0)
                }
                Dimension::Dynamic(_) => dimensions.next().unwrap().clone(),
            });
        }

        let mut outputs = self.bind(operation, Vec::new(), &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Returns the rank-zero [`Array`] literal that a fill of `type` broadcasts, holding `value` converted to the element
/// [`DataType`] and placed in the [`Memory`](crate::Memory) of `type`. The literal carries the rank-zero form of the
/// [`Sharding`](crate::Sharding) of `type` (i.e., the same mesh, reduced axes, and varying manual axes, but no
/// dimension placements), so that broadcasting it to `type` changes neither its manual variation nor its manual
/// reduction state. A fill holds the same value on every device, which is a valid value along reduced axes (they are
/// computationally indistinguishable from replicated ones) but not a partial sum that still needs a cross-device
/// reduction. Fills of types that are unreduced over any mesh axis are therefore rejected; use [`Zero`](crate::Zero)
/// to create zero partial sums.
fn fill_literal_array<L: ArrayElement>(r#type: &ArrayType, value: L) -> Result<Array, ProgramError> {
    let literal = Array::scalar(value)?
        .convert_element_type(r#type.data_type())?
        .transfer_to_memory(r#type.memory())?;

    let Some(sharding) = r#type.sharding() else {
        return Ok(literal);
    };

    if !sharding.unreduced_axes().is_empty() {
        return Err(TypeError::invalid(format!(
            "cannot fill type `{}` because it is unreduced over mesh axes; a fill holds the same value on every \
             device rather than partial sums that still need a cross-device reduction",
            r#type,
        ))
        .into());
    }

    // A fill is a non-differentiable constant, so typing it as varying directly is sound: no tangent flows through
    // the skipped `parallel_vary`, whose transpose would otherwise be a cross-device sum.
    let sharding = sharding.with_dimensions(Vec::new()).map_err(|error| TypeError::invalid(error.to_string()))?;
    let literal_type = literal
        .r#type()
        .into_owned()
        .with_sharding(sharding)
        .map_err(|error| TypeError::invalid(error.to_string()))?;

    // Sharding metadata does not affect the physical storage of an array, so the literal bytes are reused as is.
    Ok(Array::new_unchecked(literal_type, literal.shared_storage_bytes().clone()))
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex as ComplexNumber;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayBatchingPolicy, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
        DimensionBounds, DimensionError, DimensionType, DimensionValue, DimensionVariable, Layout, LogicalMesh, Memory,
        MeshAxis, MeshAxisType, Shape, Sharding, StridedLayout, Tile, TileDimension, TiledLayout, f6e2m3fn, u4,
    };
    use crate::axes::NamedAxis;
    use crate::operations::manipulation::broadcasting::DynamicBroadcastOperation;
    use crate::parameters::Placeholder;
    use crate::programs::{AtomId, MaybeZero, ProgramBuilder};
    use crate::tracing::TracingContext;

    use super::*;

    #[test]
    fn test_fill_interpretation() {
        let context = EagerContext::<Array>::new();

        // Rank-zero and rank-positive fills both apply the requested element conversion exactly once.
        assert_eq!(context.fill(&ArrayType::scalar(DataType::U32), 2.5f64), Ok(Array::scalar(2u32).unwrap()));
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_memory(Memory::Host { pinned: true });
        assert_eq!(
            context.fill(&output_type, 2.5f64).unwrap(),
            Array::from_elements(output_type, &[2.5f32; 6]).unwrap(),
        );
        assert_eq!(
            context.fill(&ArrayType::new_static(DataType::F32, [2]), ComplexNumber::new(1.0f32, 2.0)),
            Ok(Array::vector(vec![1.0f32; 2]).unwrap()),
        );
        assert_eq!(
            context.fill(&ArrayType::new_static(DataType::Boolean, [2]), ComplexNumber::new(0.0f32, 2.0)),
            Array::from_elements(ArrayType::new_static(DataType::Boolean, [2]), &[true; 2]),
        );

        // Fill uses the same checked element codecs for low-precision and sub-byte values as direct array creation.
        let low_precision = f6e2m3fn::from_bits(0x08).unwrap();
        assert_eq!(
            context.fill(&ArrayType::new_static(DataType::F6E2M3FN, [2]), low_precision),
            Array::from_elements(ArrayType::new_static(DataType::F6E2M3FN, [2]), &[low_precision; 2]),
        );
        assert_eq!(
            context.fill(&ArrayType::new_static(DataType::U4, [2]), 2.5f64).unwrap().elements::<u4>(),
            Ok(vec![u4::new(2).unwrap(); 2]),
        );

        // Eager arrays have no runtime extent inputs from which to materialize a dynamically shaped result.
        let dynamic_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("size", DimensionBounds::unbounded()))]),
        );
        assert!(matches!(
            context.fill(&dynamic_type, 1.0f32),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "cannot materialize a value of dynamically sized type `f32[size]`; stage a rank-zero \
                               fill and expand it with a dynamic `broadcast` operation instead",
        ));
    }

    #[test]
    fn test_fill_interpretation_manual_variation() {
        // A fill holds the same value on every device, so it takes the varying manual axes and the reduced axes of the
        // requested type directly, but it cannot represent partial sums that still need a cross-device reduction.
        let context = EagerContext::<Array>::new();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(context.fill(&varying_type, 2.5f64), Array::from_elements(varying_type, &[2.5f32; 2]),);
        let reduced_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(context.fill(&reduced_type, 2.5f64), Array::from_elements(reduced_type, &[2.5f32; 2]),);
        let unreduced_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert!(matches!(
            context.fill(&unreduced_type, 2.5f64),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == format!(
                    "cannot fill type `{unreduced_type}` because it is unreduced over mesh axes; a fill holds the \
                     same value on every device rather than partial sums that still need a cross-device reduction",
                ),
        ));
    }

    #[test]
    fn test_fill_partial_evaluation() {
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let output_type = ArrayType::new_static(DataType::F32, [2]);
        let output = context.fill(&output_type, 3.5f32).unwrap();
        let expected = Array::from_elements(output_type, &[3.5f32; 2]).unwrap();
        assert_eq!(output.value().unwrap().as_known(), Some(&expected));
    }

    #[test]
    fn test_fill_batching() {
        let context =
            BatchingContext::<_, ArrayBatchingPolicy>::new(EagerContext::<Array, ArrayOperation<Array>>::new(), 4);
        let output_type = ArrayType::new_static(DataType::F32, [2]);
        let output = context.fill(&output_type, 4.5f32).unwrap();
        assert_eq!(output.batch().batch_axis(), BatchAxis::replicated());
        assert_eq!(output.batch().value(), &Array::from_elements(output_type, &[4.5f32; 2]).unwrap());
    }

    #[test]
    fn test_fill_differentiation() {
        let context = DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new());
        let output_type = ArrayType::new_static(DataType::F32, [2]);
        let output = context.fill(&output_type, 5.5f32).unwrap();
        assert_eq!(output.primal(), &Array::from_elements(output_type.clone(), &[5.5f32; 2]).unwrap());
        assert!(matches!(output.tangent(), MaybeZero::Zero(r#type) if r#type == &output_type));
    }

    #[test]
    fn test_array_ir_dynamic_literal_fill_jvp_materializes_shaped_zero() {
        let extent_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let extent = builder.add_input(extent_type.clone().into());
        let scalar = builder
            .add_instruction(
                ArrayOperation::from(ConstantOperation::new(Array::scalar(2.5_f64).unwrap())),
                Vec::new(),
                vec![],
                None,
            )
            .unwrap()[0];
        let output = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![scalar, extent], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let jvp = program.jvp().unwrap();
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap());
        assert_eq!(
            jvp.interpret(vec![extent]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![2.5_f64, 2.5, 2.5]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![0.0_f64, 0.0, 0.0]).unwrap()),
            ]),
        );
        let dynamic_zero = jvp
            .instructions()
            .iter()
            .find(|instruction| matches!(instruction.operation(), ArrayIrOperation::Zero(_)))
            .unwrap();
        assert_eq!(dynamic_zero.inputs(), &[AtomId::new(0)]);
    }

    #[test]
    fn test_projected_context_fill() {
        let parent = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let context = ProjectedContext::<_, ArrayType>::new(parent.clone());
        let output_type = ArrayType::new_static(DataType::F32, [2]);
        let output = context.fill(&output_type, 1.5f32).unwrap();
        assert_eq!(output.r#type().as_ref(), &output_type);
        let program = parent
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.into_value().atom_id().unwrap()],
                Vec::new(),
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = constant [value=1.5]
                    %1:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_fill_staging() {
        // A rank-zero fill is represented by its literal constant alone.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output = context.fill(&ArrayType::scalar(DataType::U32), 2.5f64).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], Vec::new(), vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:u32[] = constant [value=2]
                in (%0)
            "}
            .trim_end(),
        );

        // A rank-positive fill broadcasts that literal, retaining the requested memory placement in both operations.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_type = ArrayType::new_static(DataType::F32, [2, 3]).with_memory(Memory::Host { pinned: false });
        let output = context.fill(&output_type, 2.5f64).unwrap();
        assert_eq!(output.r#type().as_ref(), &output_type);
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], Vec::new(), vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:f32[]@Host[Unpinned] = constant [value=2.5]
                    %1:f32[2, 3]@Host[Unpinned] = broadcast \
                        [output_type=f32[2, 3]@Host[Unpinned], output_axes=[]] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_fill_staging_manual_variation() {
        // Inside a manual region, the staged literal carries the varying manual axes of the requested type, so its
        // broadcast preserves variation without staging a `parallel_vary` for the non-differentiable fill.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |input| {
                let output: Tracer<_> = input.domain().fill(&input.r#type(), 2.5f64)?;
                Ok(output)
            },
            varying_type.clone(),
            vec![("x".to_string(), NamedAxis::Mesh { axis: 0, size: 2, mesh, checks_manual_variation: true })],
        )
        .unwrap();
        assert_eq!(output_type, varying_type);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                let %1:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=2.5]
                    %2:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                        output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                        output_axes=[],
                    ] %1
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_dynamic_fill() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5)).unwrap());
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let dimension_type = DimensionType::from(size);
        let two = ArrayIrValue::Dimension(DimensionValue::new(dimension_type.clone(), 2).unwrap());
        let three = ArrayIrValue::Dimension(DimensionValue::new(dimension_type.clone(), 3).unwrap());
        assert_eq!(
            context.dynamic_fill(&r#type, 7f32, &[two.clone(), two.clone()]),
            Ok(ArrayIrValue::Array(Array::matrix(2, 2, vec![7f32; 4]).unwrap()))
        );
        assert_eq!(
            context.dynamic_fill(&r#type, 7f32, &[two, three]),
            Err(ProgramError::Type(
                DimensionError::InputDimensionMismatch { dimension: "size".to_string(), expected: 2, actual: 3 }.into()
            ))
        );
        let zero = ArrayIrValue::Dimension(DimensionValue::new(dimension_type, 0).unwrap());
        assert_eq!(
            context.dynamic_fill(&r#type, 7f32, &[zero.clone(), zero]),
            Ok(ArrayIrValue::Array(Array::matrix(0, 0, Vec::<f32>::new()).unwrap()))
        );

        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(5)).unwrap());
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 2);
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![rows.clone().into(), 2.into()]))
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(sharding.clone())
            .unwrap();
        let extent = ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(rows), 3).unwrap());
        let result = context.dynamic_fill(&output_type, 2.5_f64, &[extent]).unwrap();
        let expected_type = ArrayType::new_static(DataType::F32, [3, 2])
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(sharding.clone())
            .unwrap();
        assert_eq!(result, ArrayIrValue::Array(Array::from_elements(expected_type, &[2.5_f32; 6]).unwrap()));
        assert_eq!(
            context.dynamic_fill(&ArrayType::scalar(DataType::Boolean), true, &[]),
            Ok(ArrayIrValue::Array(Array::scalar(true).unwrap()))
        );
    }

    #[test]
    fn test_dynamic_fill_invalid_dimensions() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::unbounded());
        let dimension = context.input(DimensionType::from(size.clone()).into());
        let invalid_type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), usize::MAX.into()]));
        if usize::BITS >= 64 {
            let error = context.dynamic_fill(&invalid_type, 1f32, std::slice::from_ref(&dimension)).unwrap_err();
            assert_eq!(
                error.downcast_custom::<DimensionError>(),
                Some(&DimensionError::ExtentExceedsBackendWidth { value: usize::MAX, maximum: i64::MAX as usize })
            );
            assert!(context.builder().borrow().instructions().is_empty());
        }
        // Shape replacement can invalidate previously valid sharding metadata.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let invalid_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh, 0))
            .unwrap()
            .with_shape(Shape::new(vec![size.clone().into()]));
        assert!(matches!(context.dynamic_fill(&invalid_type, 1f32, std::slice::from_ref(&dimension)),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "sharding rank (0) does not match array rank (1)"));
        assert!(context.builder().borrow().instructions().is_empty());
        let invalid_type = ArrayType::new(DataType::Token, Shape::new(vec![size.into()]));
        assert!(context.dynamic_fill(&invalid_type, 1f32, &[dimension]).is_err());
        assert!(context.builder().borrow().instructions().is_empty());

        // Singleton inputs also expose statically decidable storage overflow before staging.
        let singleton = DimensionVariable::new("singleton", DimensionBounds::new(2, Some(3)).unwrap());
        let extent = context.input(DimensionType::from(singleton.clone()).into());
        let large_extent = (i64::MAX as usize).min(usize::MAX / 2);
        let invalid_type = ArrayType::new(DataType::F32, Shape::new(vec![singleton.into(), large_extent.into()]));
        let static_type = ArrayType::new_static(DataType::F32, [2, large_extent]);
        assert!(matches!(context.dynamic_fill(&invalid_type, 1f32, &[extent]),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == format!("array type `{static_type}` requires more bytes than can be represented")));
        assert!(context.builder().borrow().instructions().is_empty());

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(5)).unwrap());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![rows.clone().into()]));
        assert!(matches!(context.dynamic_fill(&output_type, 1.0_f32, &[]),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "`fill` expects one dimension input per dynamic output dimension (1) but got 0 inputs"));
        assert!(context.builder().borrow().instructions().is_empty());
        let extent = context.input(DimensionType::from(rows).into());
        let output_type = output_type.with_layout(Layout::Strided(StridedLayout::new(vec![4, 4])));
        assert!(matches!(context.dynamic_fill(&output_type, 1.0_f32, &[extent]),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "strided layout rank 2 does not match array rank 1"));
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_dynamic_fill_layout() {
        let size = DimensionVariable::new("size", DimensionBounds::non_negative(Some(5)).unwrap());
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into(), 2.into()]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])));
        let dimension_type = DimensionType::from(size);
        let extent = ArrayIrValue::Dimension(DimensionValue::new(dimension_type.clone(), 3).unwrap());
        let expected_type = r#type.clone().with_shape(Shape::new(vec![3.into(), 2.into()]));
        let expected = ArrayIrValue::Array(Array::from_elements(expected_type, &[7f32; 6]).unwrap());
        let eager = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(eager.dynamic_fill(&r#type, 7f32, std::slice::from_ref(&extent)), Ok(expected.clone()));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dimension = context.input(dimension_type.clone().into());
        let output = context.dynamic_fill(&r#type, 7f32, &[dimension]).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(r#type.clone()));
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
        assert_eq!(program.interpret(vec![extent.clone()]), Ok(vec![expected]));

        // Tiled padding is preserved both eagerly and through a program with runtime extents.
        let tiled_type = r#type.clone().with_layout(Layout::Tiled(TiledLayout::new(
            vec![1, 0],
            vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])],
        )));
        let expected = ArrayIrValue::Array(
            Array::from_elements(tiled_type.clone().with_shape(Shape::new(vec![3.into(), 2.into()])), &[7f32; 6])
                .unwrap(),
        );
        assert_eq!(eager.dynamic_fill(&tiled_type, 7f32, std::slice::from_ref(&extent)), Ok(expected.clone()));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dimension = context.input(dimension_type.clone().into());
        let output = context.dynamic_fill(&tiled_type, 7f32, &[dimension]).unwrap();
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
        assert_eq!(program.interpret(vec![extent.clone()]), Ok(vec![expected]));

        // A zero lower bound cannot establish whether rows alias. The runtime extents must be checked to reject
        // overlapping rows.
        let invalid_type = r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4, 4])));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dimension = context.input(dimension_type.clone().into());
        let output = context.dynamic_fill(&invalid_type, 7f32, &[dimension]).unwrap();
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
        assert!(matches!(program.interpret(vec![extent.clone()]),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "strided layout stride 4 on axis 1 is smaller than the 12-byte span occupied \
                               by more minor axes and may alias array elements",
        ));

        // A representable stride can still overflow the storage span after resolving a runtime dimension.
        let overflow_type = r#type.with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX, 4])));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let dimension = context.input(dimension_type.into());
        let output = context.dynamic_fill(&overflow_type, 7f32, &[dimension]).unwrap();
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
        let resolved_type = overflow_type.with_shape(Shape::new(vec![3.into(), 2.into()]));
        assert!(matches!(program.interpret(vec![extent]),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == format!("physical storage span for array type `{resolved_type}` cannot be represented"),
        ));
    }

    #[test]
    fn test_dynamic_fill_staging() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(5)).unwrap());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![rows.clone().into(), 2.into()]));
        let dimension_type = DimensionType::from(rows);
        let extent = context.input(dimension_type.clone().into());
        let result = context.dynamic_fill(&output_type, 3.0_f32, &[extent]).unwrap();
        assert_eq!(result.r#type().as_ref(), &ArrayIrType::Array(output_type));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![result.atom_id().unwrap()],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert!(matches!(program.instructions().last().unwrap().operation(), ArrayIrOperation::Broadcast(_)));
        let input = ArrayIrValue::Dimension(DimensionValue::new(dimension_type, 3).unwrap());
        assert_eq!(
            program.interpret(vec![input.clone()]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(3, 2, vec![3.0_f32; 6]).unwrap())])
        );
        assert_eq!(
            program.jvp().unwrap().interpret(vec![input]),
            Ok(vec![
                ArrayIrValue::Array(Array::matrix(3, 2, vec![3.0_f32; 6]).unwrap()),
                ArrayIrValue::Array(Array::matrix(3, 2, vec![0.0_f32; 6]).unwrap()),
            ])
        );
    }

    #[test]
    fn test_dynamic_fill_staging_singleton_dimension() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::new(3, Some(4)).unwrap());
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![size.clone().into()]));
        let dimension_type = DimensionType::from(size);
        let dimension = context.input(dimension_type.clone().into());
        let output = context.dynamic_fill(&r#type, 2f32, &[dimension]).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(ArrayType::new_static(DataType::F32, [3])));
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
            program.interpret(vec![ArrayIrValue::Dimension(DimensionValue::new(dimension_type, 3).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![2f32; 3]).unwrap())])
        );
    }
}
