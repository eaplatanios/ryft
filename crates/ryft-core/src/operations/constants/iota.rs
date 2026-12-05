use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::arrays::{
    Array, ArrayBatch, ArrayBatchingPolicy, ArrayElement, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType,
    ArrayOperation, ArrayType, Dimension, SerializedArrayType, dispatch_on_array_element_type,
};
use crate::batching::{BatchAxis, BatchingContext, BatchingTracer};
use crate::contexts::{Context, ContextProjection, Domain, EagerContext, ProjectedContext, StagingContext};
use crate::differentiation::{
    DifferentiationContext, DifferentiationDual, DifferentiationPolicy, DifferentiationTracer,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{
    check_count, impl_non_differentiable_operation, impl_nullary_batchable_operation,
    impl_nullary_transposable_operation,
};
use crate::operations::constants::{
    check_constructor_type_has_no_identity_references, validate_dynamic_constant_dimensions,
};
use crate::partial::{PartialEvaluationContext, PartialTracer, PartiallyEvaluatableOperation};
use crate::programs::serialization::{SerializationDecoder, SerializationEncoder, SerializationError};
use crate::programs::{
    Operation, OperationFormatter, OperationProjection, ProgramError, RegionInterface, Type, TypeError,
    TypeIdentityRenaming, Typed, Value, ValueProjection,
};
use crate::tracing::Tracer;

/// Canonical operation name for [`IotaOperation`].
pub const IOTA_OPERATION_NAME: &str = "iota";

/// [`Operation`] that has no inputs and that produces a single output of the [`Type`] it holds (i.e., its `r#type`
/// field) whose elements increase from `0` along a dimension chosen by [`dimension`](Self::dimension). Along that
/// dimension, the element at index `k` is `k`, and the value is constant along every other dimension. It is the
/// index-generating counterpart of constructing a scalar literal and broadcasting it. Rather than filling every
/// element with one scalar value, it synthesizes the per-position index through the [`Iota`] trait when interpreted.
/// It mirrors StableHLO's [`iota`](https://openxla.org/stablehlo/spec#iota).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IotaOperation<T: Type> {
    /// [`Type`] of the value produced when this operation is interpreted.
    r#type: T,

    /// Dimension of `type` along which the produced values increase from `0`.
    dimension: usize,
}

impl<T: Type> IotaOperation<T> {
    /// Returns the type of the value produced by this [`IotaOperation`].
    #[inline]
    pub fn r#type(&self) -> &T {
        &self.r#type
    }

    /// Returns the dimension along which the produced values increase from `0`.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

impl IotaOperation<ArrayType> {
    /// Creates an [`IotaOperation`] after validating its element type and varying dimension.
    #[inline]
    pub fn new(r#type: ArrayType, dimension: usize) -> Result<Self, TypeError> {
        if !r#type.data_type().is_numeric() {
            return Err(TypeError::invalid(format!(
                "`{}` requires a numeric element type but has {}",
                IOTA_OPERATION_NAME,
                r#type.data_type(),
            )));
        }
        if dimension >= r#type.rank() {
            return Err(TypeError::invalid(format!(
                "`{}` dimension {} is out of bounds for rank {}",
                IOTA_OPERATION_NAME,
                dimension,
                r#type.rank(),
            )));
        }
        Ok(Self { r#type, dimension })
    }

    /// Encodes this [`IotaOperation`] into its [`SerializedIotaOperation`] wire representation using `encoder`.
    #[inline]
    pub(crate) fn encode(
        &self,
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedIotaOperation, SerializationError> {
        Ok(SerializedIotaOperation { r#type: self.r#type.encode(encoder)?, dimension: self.dimension })
    }

    /// Reconstructs and validates an [`IotaOperation`] from its [`SerializedIotaOperation`] wire representation using
    /// `decoder`.
    #[inline]
    pub(crate) fn decode(
        wire: SerializedIotaOperation,
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        Ok(Self::new(ArrayType::decode(wire.r#type, decoder)?, wire.dimension)?)
    }
}

impl Display for IotaOperation<ArrayType> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for IotaOperation<ArrayType> {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        IOTA_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 0, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        check_constructor_type_has_no_identity_references(IOTA_OPERATION_NAME, &self.r#type)?;
        Ok(vec![self.r#type.clone()])
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<ArrayType as Type>::Identity>,
    ) -> Result<Self, TypeError> {
        Self::new(self.r#type.rename_identities(renaming)?, self.dimension)
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, IOTA_OPERATION_NAME)?.bracketed(|operation| {
            operation.field("type", &self.r#type)?;
            operation.field("dimension", self.dimension)
        })
    }
}

impl<C: Domain<Type = ArrayType> + Iota<C::Value>> InterpretableOperation<C> for IotaOperation<ArrayType> {
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 0, ProgramError);
        Ok(vec![context.iota(&self.r#type, self.dimension)?])
    }
}

impl<C: Context<Type = ArrayType>> PartiallyEvaluatableOperation<C> for IotaOperation<ArrayType> where
    C::Operation: From<IotaOperation<ArrayType>>
{
}

impl_nullary_batchable_operation!(@replicated IotaOperation<ArrayType>);
impl_nullary_batchable_operation!(@member<ArrayIrType, ArrayIrBatchingPolicy> IotaOperation<ArrayType>);
impl_non_differentiable_operation!(IotaOperation<ArrayType>);
impl_nullary_transposable_operation!(IotaOperation<ArrayType>);

impl_member_operation_for_array_ir_constant_operation!(IotaOperation<ArrayType>);
impl_member_interpretable_operation_for_array_ir_constant_operation!(
    IotaOperation<ArrayType>,
    Iota,
    |context, output_type, operation| context.iota(&output_type, operation.dimension()),
);

impl<A: Value<Type = ArrayType>> From<IotaOperation<ArrayType>> for ArrayIrOperation<A> {
    #[inline]
    fn from(operation: IotaOperation<ArrayType>) -> Self {
        // Prefer the homogeneous member encoding for static iotas and the mixed dimension-input encoding for dynamic
        // output types. Explicit mixed static constructors remain valid, but canonical lifts normalize them to the
        // homogeneous form.
        if operation
            .r#type()
            .shape()
            .dimensions()
            .iter()
            .any(|dimension| matches!(dimension, Dimension::Dynamic(_)))
        {
            Self::Iota(operation)
        } else {
            Self::Array(ArrayOperation::Iota(operation))
        }
    }
}

/// Wire representation of an [`IotaOperation<ArrayType>`]. [`IotaOperation`] uses [`SerializedIotaOperation`]
/// instead of deriving [`Serialize`] and [`Deserialize`] directly because its [`ArrayType`] may contain symbolic
/// [`DimensionVariable`](crate::DimensionVariable)s that resolve through the shared [`SerializationEncoder`] and
/// [`SerializationDecoder`] identity table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerializedIotaOperation {
    /// Serialized output [`ArrayType`] produced by the operation.
    r#type: SerializedArrayType,

    /// Zero-based dimension of `type` along which the produced coordinates increase from `0`.
    dimension: usize,
}

/// Represents the ability to synthesize a value for a given [`Type`] whose elements increase from `0` along a chosen
/// dimension in an interpretation context. [`Iota`] is the [`Type`]-driven capability needed by [`IotaOperation`] for
/// its [`InterpretableOperation`] implementation, sitting alongside [`Zero`](crate::Zero), [`One`](super::One), and
/// [`Fill`](super::Fill) in the same type-driven family.
///
/// For arrays, a zero-sized axis produces an empty result, including when products of other axis sizes would overflow.
/// Non-empty arrays must have representable strides and storage sizes. Integer coordinates narrow to the element type,
/// and complex coordinates have a zero imaginary component.
pub trait Iota<V: Typed> {
    /// Returns a value of `type` whose elements increase from `0` along `dimension` and are constant along every other
    /// dimension.
    ///
    /// # Parameters
    ///
    ///   - `r#type`: [`Type`] of the value to produce.
    ///   - `dimension`: Dimension of `type` along which the produced values increase from `0`.
    fn iota(&self, r#type: &V::Type, dimension: usize) -> Result<V, ProgramError>;
}

impl<O: Operation<Type = ArrayType>> Iota<Array> for EagerContext<Array, O> {
    fn iota(&self, r#type: &ArrayType, dimension: usize) -> Result<Array, ProgramError> {
        if !r#type.data_type().is_numeric() {
            return Err(TypeError::invalid(format!(
                "`{}` requires a numeric element type but has {}",
                IOTA_OPERATION_NAME,
                r#type.data_type(),
            ))
            .into());
        }

        let sizes = r#type
            .shape()
            .dimensions()
            .iter()
            .map(|dimension| {
                dimension.value().ok_or_else(|| {
                    TypeError::invalid(format!(
                        "cannot materialize an iota of dynamically sized type `{type}`; stage it in an array program \
                         over `ArrayIrOperation`, whose `Iota` constructor consumes one dimension input per \
                         dynamic axis",
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        if dimension >= sizes.len() {
            return Err(TypeError::invalid(format!(
                "iota dimension {dimension} is out of bounds for array type {type}",
            ))
            .into());
        }

        // In row-major order, the index along `dimension` at flat position `flat` is `(flat / stride) % size`, where
        // `stride` is the product of the sizes of the dimensions after `dimension`.
        let size = sizes[dimension];

        // Empty arrays never evaluate the element function, so their unused strides need not be representable.
        let stride = if sizes.contains(&0) {
            1
        } else {
            sizes[dimension + 1..]
                .iter()
                .try_fold(1usize, |stride, size| stride.checked_mul(*size))
                .ok_or_else(|| {
                    TypeError::invalid(format!("iota stride for array type `{type}` cannot be represented"))
                })?
        };

        let data_type = r#type.data_type();
        dispatch_on_array_element_type!(data_type, |Element| {
            Array::from_fn_elements(r#type.clone(), |flat| Element::from_unsigned(((flat / stride) % size) as u64))
        })
    }
}

impl<C: ContextProjection<ArrayType>> Iota<<C::Value as ValueProjection<ArrayType>>::Projected>
    for ProjectedContext<C, ArrayType>
where
    C::Operation: OperationProjection<ArrayType, Projected: From<IotaOperation<ArrayType>>>,
{
    #[inline]
    fn iota(
        &self,
        r#type: &ArrayType,
        dimension: usize,
    ) -> Result<<C::Value as ValueProjection<ArrayType>>::Projected, ProgramError> {
        let mut outputs = self.bind(IotaOperation::new(r#type.clone(), dimension)?, Vec::new(), &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl<C: StagingContext<Type = ArrayType, Operation: From<IotaOperation<ArrayType>>>> Iota<Tracer<C>> for C {
    #[inline]
    fn iota(&self, r#type: &ArrayType, dimension: usize) -> Result<Tracer<C>, ProgramError> {
        let mut outputs = self.stage_nullary_operation(IotaOperation::new(r#type.clone(), dimension)?)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl<C: Context<Type = ArrayType>> Iota<PartialTracer<C>> for PartialEvaluationContext<C>
where
    C::Operation: From<IotaOperation<ArrayType>>,
    Self: Context<Type = C::Type, Value = PartialTracer<C>, Operation = C::Operation>,
{
    #[inline]
    fn iota(&self, r#type: &ArrayType, dimension: usize) -> Result<PartialTracer<C>, ProgramError> {
        let mut outputs = self.bind(IotaOperation::new(r#type.clone(), dimension)?, Vec::new(), &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl<C: Context<Type = ArrayType> + Iota<C::Value>> Iota<BatchingTracer<C, ArrayBatchingPolicy>>
    for BatchingContext<C, ArrayBatchingPolicy>
{
    #[inline]
    fn iota(
        &self,
        r#type: &ArrayType,
        dimension: usize,
    ) -> Result<BatchingTracer<C, ArrayBatchingPolicy>, ProgramError> {
        let batch = ArrayBatch::new(self.parent().iota(r#type, dimension)?, BatchAxis::replicated())?;
        Ok(BatchingTracer::new(self.clone(), batch))
    }
}

impl<C: Context<Type = ArrayType> + Iota<C::Value>, P: DifferentiationPolicy<C>> Iota<DifferentiationTracer<C, P>>
    for DifferentiationContext<C, P>
{
    #[inline]
    fn iota(&self, r#type: &ArrayType, dimension: usize) -> Result<DifferentiationTracer<C, P>, ProgramError> {
        let dual = DifferentiationDual::new_with_zero_tangent(self.primal().iota(r#type, dimension)?)?;
        Ok(DifferentiationTracer::new(dual, self.clone()))
    }
}

/// Represents the ability to construct an [`Array`] of coordinates whose shape includes _dynamic_ (i.e., runtime)
/// dimensions. Unlike [`Iota`], this capability supplies each dynamic axis with an explicit dimension value. Static
/// axes retain their declared sizes. Dynamic axes take their sizes from the inputs in axis order, with one input per
/// dynamic axis, so a repeated identity consumes one input for every occurrence. Each input either carries the identity
/// declared by its axis, which the result keeps, or has an exact type (e.g., that of an eager dimension value) whose
/// extent the axis bounds admit, which makes that axis static in the result. Every occurrence of a repeated identity
/// must carry the same extent, and conflicting extents are rejected.
///
/// Note that a fully static output type is also accepted with no dimension inputs. The same capability works with eager
/// mixed-IR values and with tracer values, where construction records the dimension inputs in the staged program.
///
/// Each element is its zero-based index along the selected axis, converted to the output element data type;
/// coordinates repeat along the other axes. Complex outputs have zero imaginary components.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayIrOperation, ArrayIrValue, ArrayType, DataType, Dimension, DimensionBounds, DimensionType,
/// #     DimensionValue, DimensionVariable, DynamicIota, EagerContext, Shape,
/// # };
/// let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
/// let size = DimensionVariable::new("size", DimensionBounds::unbounded());
/// let r#type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(size.clone())]));
/// let dimension = ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(size), 3).unwrap());
/// assert_eq!(
///     context.dynamic_iota(&r#type, 0, &[dimension]),
///     Ok(ArrayIrValue::Array(Array::vector(vec![0i32, 1, 2]).unwrap())),
/// );
/// ```
pub trait DynamicIota<V: Typed> {
    /// Constructs an array of coordinates with explicit values for its dynamic dimensions. Returns an error for a
    /// non-numeric output element type, an out-of-range axis, or dimension inputs that do not match the output type.
    ///
    /// # Parameters
    ///
    ///   - `type`: Output [`ArrayType`] that may contain dynamic dimensions. Each dynamic axis names the dimension
    ///     identity that its corresponding input must carry.
    ///   - `dimension`: Zero-based output axis along which the coordinates increase.
    ///   - `dimensions`: Contains one dimension value per dynamic axis, in axis order. Static axes do not consume input
    ///     dimensions provided this way. Repeated identities still consume one input for each axis that uses them.
    fn dynamic_iota(&self, r#type: &ArrayType, dimension: usize, dimensions: &[V]) -> Result<V, ProgramError>;
}

impl<C: Context<Type = ArrayIrType, Operation: From<IotaOperation<ArrayType>>>> DynamicIota<C::Value> for C {
    #[inline]
    fn dynamic_iota(
        &self,
        r#type: &ArrayType,
        dimension: usize,
        dimensions: &[C::Value],
    ) -> Result<C::Value, ProgramError> {
        let operation = IotaOperation::new(r#type.clone(), dimension)?;
        validate_dynamic_constant_dimensions(IOTA_OPERATION_NAME, r#type, dimensions)?;
        let mut outputs = self.bind(operation, Vec::new(), dimensions)?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex as ComplexNumber;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayBatchingPolicy, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
        DimensionBounds, DimensionError, DimensionType, DimensionValue, DimensionVariable, Shape, i4, u4,
    };
    use crate::batching::{BatchAxis, BatchingContext};
    use crate::contexts::EagerContext;
    use crate::differentiation::{TransposableOperation, TranspositionContext};
    use crate::interpretation::InterpretableOperation;
    use crate::macros::{check_operation_partial_evaluation, check_operation_type_inference};
    use crate::parameters::Placeholder;
    use crate::partial::PartialValue;
    use crate::programs::serialization::SerializedDimensionVariable;
    use crate::programs::{EmptyRegionDriver, MaybeZero, Operation, ProgramBuilder};
    use crate::tracing::TracingContext;

    use super::*;

    #[test]
    fn test_iota() {
        let r#type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));

        // Operation construction validates the varying dimension and element type.
        assert_eq!(
            IotaOperation::new(r#type.clone(), 2).unwrap_err(),
            TypeError::invalid("`iota` dimension 2 is out of bounds for rank 2"),
        );
        assert_eq!(
            IotaOperation::new(ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(2)])), 0)
                .unwrap_err(),
            TypeError::invalid("`iota` requires a numeric element type but has bool"),
        );
        // Verify the operation's stored type and axis, identity, and rendering.
        let operation = IotaOperation::new(r#type.clone(), 1).unwrap();
        assert_eq!(operation.name(), IOTA_OPERATION_NAME);
        assert_eq!(format!("{operation}"), "iota [type=f64[2, 3], dimension=1]");
        assert_eq!(operation.r#type(), &r#type);
        assert_eq!(operation.dimension(), 1);

        // Verify the operation's textual form when it appears in a program.
        let mut builder = ProgramBuilder::<Array, IotaOperation<ArrayType>>::new();
        let output = builder.add_instruction(operation, Vec::new(), vec![], None).unwrap()[0];
        let program = builder.build::<(), Array>(vec![output], (), Placeholder).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:f64[2, 3] = iota [type=f64[2, 3], dimension=1]
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_iota_operation_encode() {
        let static_operation = IotaOperation::new(ArrayType::new_static(DataType::F64, [2, 3]), 1).unwrap();
        let wire = static_operation.encode(&mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            serde_json::json!({
                "type": {
                    "data_type": "F64",
                    "shape": [{ "Static": 2 }, { "Static": 3 }],
                    "layout": null,
                    "memory": "Device",
                    "sharding": null,
                },
                "dimension": 1,
            }),
        );

        // Dynamic extents encode as identity table indices, so the encoder registers the variable they reference.
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic_operation = IotaOperation::new(
            ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(4)])),
            0,
        )
        .unwrap();
        let mut encoder = SerializationEncoder::new();
        let dynamic_wire = dynamic_operation.encode(&mut encoder).unwrap();
        assert_eq!(
            serde_json::to_value(&dynamic_wire).unwrap(),
            serde_json::json!({
                "type": {
                    "data_type": "I32",
                    "shape": [{ "Dynamic": 0 }, { "Static": 4 }],
                    "layout": null,
                    "memory": "Device",
                    "sharding": null,
                },
                "dimension": 0,
            }),
        );
        assert_eq!(encoder.into_variables(), vec![SerializedDimensionVariable::new("extent", 1, Some(8))]);
    }

    #[test]
    fn test_iota_operation_decode() {
        let static_json = serde_json::json!({
            "type": {
                "data_type": "F64",
                "shape": [{ "Static": 2 }, { "Static": 3 }],
                "layout": null,
                "memory": "Device",
                "sharding": null,
            },
            "dimension": 1,
        });
        assert_eq!(
            IotaOperation::decode(
                serde_json::from_value::<SerializedIotaOperation>(static_json.clone()).unwrap(),
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(IotaOperation::new(ArrayType::new_static(DataType::F64, [2, 3]), 1).unwrap()),
        );

        // Dynamic extents resolve through the decoder's identity table.
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic_wire = serde_json::from_value::<SerializedIotaOperation>(serde_json::json!({
            "type": {
                "data_type": "I32",
                "shape": [{ "Dynamic": 0 }, { "Static": 4 }],
                "layout": null,
                "memory": "Device",
                "sharding": null,
            },
            "dimension": 0,
        }))
        .unwrap();
        assert_eq!(
            IotaOperation::decode(dynamic_wire, &SerializationDecoder::new(vec![extent.clone()])),
            Ok(IotaOperation::new(
                ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(4)])),
                0,
            )
            .unwrap()),
        );

        // Out-of-bounds dimensions, non-numeric element types, and unknown fields are rejected when decoding.
        let mut out_of_bounds = static_json;
        out_of_bounds["dimension"] = serde_json::json!(2);
        assert_eq!(
            IotaOperation::decode(
                serde_json::from_value::<SerializedIotaOperation>(out_of_bounds).unwrap(),
                &SerializationDecoder::new(Vec::new()),
            ),
            Err(SerializationError::Type(TypeError::invalid("`iota` dimension 2 is out of bounds for rank 2"))),
        );
        let boolean_wire = SerializedIotaOperation {
            r#type: ArrayType::new_static(DataType::Boolean, [2]).encode(&mut SerializationEncoder::new()).unwrap(),
            dimension: 0,
        };
        assert_eq!(
            IotaOperation::decode(boolean_wire, &SerializationDecoder::new(Vec::new())),
            Err(SerializationError::Type(TypeError::invalid("`iota` requires a numeric element type but has bool"))),
        );
        assert!(
            serde_json::from_value::<SerializedIotaOperation>(serde_json::json!({
                "type": serde_json::to_value(
                    ArrayType::new_static(DataType::I32, [2])
                        .encode(&mut SerializationEncoder::new())
                        .unwrap(),
                )
                .unwrap(),
                "dimension": 0,
                "extra": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn test_iota_type_inference() {
        let r#type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = IotaOperation::new(r#type.clone(), 1).unwrap();
        assert_eq!(operation.infer_output_types(&[], &[]), Ok(vec![r#type.clone()]));

        let complex_type = ArrayType::new(DataType::C64, Shape::new(vec![Dimension::Static(2)]));
        assert_eq!(
            IotaOperation::new(complex_type.clone(), 0).unwrap().infer_output_types(&[], &[]),
            Ok(vec![complex_type]),
        );
        let variable = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(variable.clone())]));
        assert_eq!(
            IotaOperation::new(dynamic_type, 0).unwrap().infer_output_types(&[], &[]),
            Err(TypeError::invalid(format!(
                "`iota` cannot construct type f64[extent] without inputs because it references identity {variable}",
            ))),
        );
    }

    #[test]
    fn test_iota_type_inference_array_ir_static() {
        let output_type = ArrayType::new_static(DataType::I32, [3]);
        check_operation_type_inference!(
            operation = ArrayIrOperation::<Array>::Iota(IotaOperation::new(output_type.clone(), 0).unwrap()),
            cases = [{ input_types = [], output_types = [output_type.into()] }],
        );
    }

    #[test]
    fn test_iota_type_inference_dynamic_identity_instantiation() {
        let formal = DimensionVariable::new("formal", DimensionBounds::new(1, Some(5)).unwrap());
        let caller = DimensionVariable::new("caller", DimensionBounds::new(2, Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let extent = builder.add_input(DimensionType::from(formal.clone()).into());
        let output = builder
            .add_instruction(
                IotaOperation::new(ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(formal)])), 0)
                    .unwrap(),
                Vec::new(),
                vec![extent],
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
        let caller_input = ArrayIrType::Dimension(DimensionType::from(caller.clone()));
        let instantiated = program.with_instantiated_type_identities(std::slice::from_ref(&caller_input)).unwrap();
        let [instruction] = instantiated.instructions() else {
            panic!("expected one instantiated instruction");
        };
        let ArrayIrOperation::Iota(instantiated_iota) = instruction.operation() else {
            panic!("expected the instantiated operation to remain a dynamic iota");
        };
        assert_eq!(
            instantiated_iota.r#type(),
            &ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(caller.clone())])),
        );
        assert_eq!(
            instantiated
                .interpret(vec![ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(caller), 3).unwrap())]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(3)])),
                    &[0i32, 1, 2],
                )
                .unwrap(),
            )]),
        );
    }

    #[test]
    fn test_iota_interpretation() {
        let r#type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let operation = IotaOperation::new(r#type.clone(), 1).unwrap();
        // Eager interpretation along axis one varies between columns and repeats across rows.
        let context = EagerContext::<Array, IotaOperation<ArrayType>>::new();
        let expected = Array::from_elements::<f64>(r#type.clone(), &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0]).unwrap();
        assert_eq!(
            InterpretableOperation::<EagerContext<Array, IotaOperation<ArrayType>>>::interpret(
                &operation,
                &context,
                &EmptyRegionDriver,
                &[],
            ),
            Ok(vec![expected.clone()]),
        );

        let context = EagerContext::<Array>::new();

        // Each selected axis varies independently and repeats along every other axis.
        let output_type = ArrayType::new_static(DataType::I32, [2, 3]);
        assert_eq!(context.iota(&output_type, 0), Array::from_elements(output_type.clone(), &[0i32, 0, 0, 1, 1, 1]),);
        assert_eq!(context.iota(&output_type, 1), Array::from_elements(output_type, &[0i32, 1, 2, 0, 1, 2]),);

        // Iota uses the checked element codecs for sub-byte values.
        assert_eq!(
            context.iota(&ArrayType::new_static(DataType::U4, [2, 3]), 1).unwrap().elements::<u4>(),
            Ok(vec![
                u4::new(0).unwrap(),
                u4::new(1).unwrap(),
                u4::new(2).unwrap(),
                u4::new(0).unwrap(),
                u4::new(1).unwrap(),
                u4::new(2).unwrap(),
            ]),
        );

        // Integer coordinates narrow in two's-complement form rather than failing at the first unrepresentable index.
        assert_eq!(
            context.iota(&ArrayType::new_static(DataType::I4, [10]), 0).unwrap().elements::<i4>(),
            Ok(vec![
                i4::new(0).unwrap(),
                i4::new(1).unwrap(),
                i4::new(2).unwrap(),
                i4::new(3).unwrap(),
                i4::new(4).unwrap(),
                i4::new(5).unwrap(),
                i4::new(6).unwrap(),
                i4::new(7).unwrap(),
                i4::new(-8).unwrap(),
                i4::new(-7).unwrap(),
            ]),
        );

        // Empty arrays do not compute coordinates or unused strides, even if the nonzero sizes would overflow.
        let empty_type = ArrayType::new_static(DataType::I32, [0, usize::MAX, usize::MAX]);
        assert_eq!(context.iota(&empty_type, 0), Array::from_elements::<i32>(empty_type, &[]));
        let empty_type = ArrayType::new_static(DataType::I32, [usize::MAX, usize::MAX, 0]);
        assert_eq!(context.iota(&empty_type, 0), Array::from_elements::<i32>(empty_type, &[]));

        // Nonempty oversized shapes are rejected before allocating storage, in both debug and release builds.
        let oversized_type = ArrayType::new_static(DataType::I32, [1, usize::MAX, 2]);
        assert_eq!(
            context.iota(&oversized_type, 0),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "iota stride for array type `{oversized_type}` cannot be represented",
            )))),
        );
        let oversized_type = ArrayType::new_static(DataType::I32, [usize::MAX]);
        assert_eq!(
            context.iota(&oversized_type, 0),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `{oversized_type}` requires more bytes than can be represented",
            )))),
        );

        // Non-numeric elements, out-of-range axes, and dynamic eager shapes are rejected.
        assert_eq!(
            context.iota(&ArrayType::new_static(DataType::Boolean, [2]), 0),
            Err(ProgramError::Type(TypeError::invalid("`iota` requires a numeric element type but has bool"))),
        );
        assert_eq!(
            context.iota(&ArrayType::new_static(DataType::F32, [2]), 1),
            Err(ProgramError::Type(TypeError::invalid("iota dimension 1 is out of bounds for array type f32[2]"))),
        );
        let dynamic_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("size", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            context.iota(&dynamic_type, 0),
            Err(ProgramError::Type(TypeError::invalid(
                "cannot materialize an iota of dynamically sized type `f32[size]`; stage it in an array program over \
                 `ArrayIrOperation`, whose `Iota` constructor consumes one dimension input per dynamic axis",
            ))),
        );

        // Iota materializes coordinates along the requested dimension in the declared element data type.
        assert_eq!(
            context.iota(&ArrayType::new_static(DataType::I32, [2, 3]), 1).unwrap().elements::<i32>(),
            Ok(vec![0, 1, 2, 0, 1, 2]),
        );
        assert_eq!(context.iota(&ArrayType::new_static(DataType::F64, [3]), 0).unwrap().to_f64s(), vec![0.0, 1.0, 2.0]);
        assert_eq!(
            context
                .iota(&ArrayType::new_static(DataType::C64, [3]), 0)
                .unwrap()
                .elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(0.0, 0.0), ComplexNumber::new(1.0, 0.0), ComplexNumber::new(2.0, 0.0),]),
        );

        // Kernels that materialize a payload from a type reject dynamically sized types. `zero` and `one` share the
        // storage-level rejection raised by `ArrayAddressing::new`, while `iota` names the array-program route that
        // admits dynamic extents.
        let dynamic_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![
                Dimension::Dynamic(DimensionVariable::new("dynamic", DimensionBounds::unbounded())),
                Dimension::Static(3),
            ]),
        );
        assert_eq!(
            context.iota(&dynamic_type, 1).unwrap_err().to_string(),
            "cannot materialize an iota of dynamically sized type `f64[dynamic, 3]`; stage it in an array program over \
             `ArrayIrOperation`, whose `Iota` constructor consumes one dimension input per dynamic axis",
        );
    }

    #[test]
    fn test_iota_interpretation_array_ir_static() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let output_type = ArrayType::new_static(DataType::I32, [3]);
        let operation = ArrayIrOperation::Iota(IotaOperation::new(output_type.clone(), 0).unwrap());
        assert_eq!(
            context.bind(operation.clone(), Vec::new(), &[]),
            Ok(vec![ArrayIrValue::Array(Array::from_elements(output_type, &[0i32, 1, 2]).unwrap())]),
        );
        assert_eq!(
            context.bind(operation, Vec::new(), &[ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap())]),
            Err(ProgramError::InvalidInputCount { expected: 0, actual: 1 }),
        );
    }

    #[test]
    fn test_iota_interpretation_rejects_stored_axis_bounds() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let bounds = DimensionBounds::new(1, Some(4)).unwrap();
        let bounded = DimensionVariable::new("bounded", bounds);

        // Raw eager binding skips inference, so the stored output axis must reject the extent before allocation.
        let error = context
            .bind(
                IotaOperation::new(ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(bounded)])), 0)
                    .unwrap(),
                Vec::new(),
                &[ArrayIrValue::Dimension(DimensionValue::constant(5).unwrap())],
            )
            .unwrap_err();
        assert_eq!(
            error.downcast_custom::<DimensionError>(),
            Some(&DimensionError::BindingOutOfBounds { variable: "bounded".to_string(), value: 5, bounds }),
        );
    }

    #[test]
    fn test_iota_partial_evaluation() {
        let context = PartialEvaluationContext::new(EagerContext::<Array, ArrayOperation<Array>>::new());
        let output_type = ArrayType::new_static(DataType::I32, [2, 3]);
        let output = context.iota(&output_type, 1).unwrap();
        let expected = Array::from_elements(output_type, &[0i32, 1, 2, 0, 1, 2]).unwrap();
        assert_eq!(output.value().unwrap().as_known(), Some(&expected));
    }

    #[test]
    fn test_iota_partial_evaluation_dynamic() {
        let extent_type = DimensionType::new("iota_extent", DimensionBounds::new(1, Some(5)).unwrap());
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type.clone(), 3).unwrap());
        let extent_program_type = extent.r#type().into_owned();
        let output = ArrayIrValue::Array(Array::vector(vec![0i32, 1, 2]).unwrap());
        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, ArrayIrOperation<Array>),
            operation = IotaOperation::new(
                ArrayType::new(DataType::I32, Shape::new(vec![extent_type.dimension().clone()])),
                0,
            )
            .unwrap(),
            cases = [
                {
                    inputs = [(@known, extent.clone())],
                    outputs = [(@known, output.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = extent_program_type, replay = extent))],
                    outputs = [(@residual, output)],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_iota_batching() {
        let context =
            BatchingContext::<_, ArrayBatchingPolicy>::new(EagerContext::<Array, ArrayOperation<Array>>::new(), 4);
        let output_type = ArrayType::new_static(DataType::I32, [2, 3]);
        let output = context.iota(&output_type, 1).unwrap();
        assert_eq!(output.batch().batch_axis(), BatchAxis::replicated());
        assert_eq!(output.batch().value(), &Array::from_elements(output_type, &[0i32, 1, 2, 0, 1, 2]).unwrap());
    }

    #[test]
    fn test_iota_differentiation() {
        let context = DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new());
        let output_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let output = context.iota(&output_type, 1).unwrap();
        assert_eq!(
            output.primal(),
            &Array::from_elements(output_type.clone(), &[0.0f32, 1.0, 2.0, 0.0, 1.0, 2.0]).unwrap(),
        );
        assert!(matches!(output.tangent(), MaybeZero::Zero(r#type) if r#type == &output_type));
    }

    #[test]
    fn test_iota_differentiation_dynamic() {
        let extent_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let extent = builder.add_input(extent_type.clone().into());
        let output = builder
            .add_instruction(
                IotaOperation::new(ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()])), 0)
                    .unwrap(),
                Vec::new(),
                vec![extent],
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
        let jvp = program.jvp().unwrap();
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap());
        assert_eq!(
            jvp.interpret(vec![extent]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![0.0_f64, 1.0, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![0.0_f64, 0.0, 0.0]).unwrap()),
            ]),
        );
        assert_eq!(jvp.instructions().len(), 2);
        assert!(matches!(jvp.instructions()[0].operation(), ArrayIrOperation::Iota(_)));
        assert!(matches!(jvp.instructions()[1].operation(), ArrayIrOperation::Zero(_)));
        assert_eq!(jvp.instructions()[0].inputs(), jvp.instructions()[1].inputs());
    }

    #[test]
    fn test_iota_transposition() {
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::new_static(DataType::F64, [2]));
        IotaOperation::new(ArrayType::new_static(DataType::F64, [2]), 0)
            .unwrap()
            .transpose(
                &mut TranspositionContext::new(context),
                &EmptyRegionDriver,
                &[],
                &[MaybeZero::Value(output_cotangent)],
                &[],
            )
            .unwrap();
        assert_eq!((), ());
    }

    #[test]
    fn test_iota_transposition_dynamic() {
        // Dynamic constructors use their extent inputs only as non-differentiable shape information, so every extent
        // receives a structural zero cotangent regardless of the output cotangent being live.
        let extent_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()]));
        let operation = ArrayIrOperation::<Array>::from(IotaOperation::new(output_type.clone(), 0).unwrap());
        let mut context =
            TranspositionContext::new(TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new());
        let output_cotangent = context.input(output_type.clone().into());
        let inputs = [PartialValue::Unknown(extent_type.clone().into())];
        let accumulators = context.cotangent_accumulators(&inputs, &[]).unwrap();
        operation
            .transpose(&mut context, &EmptyRegionDriver, &inputs, &[MaybeZero::Value(output_cotangent)], &accumulators)
            .unwrap();
        let cotangents = context.take_cotangents(&accumulators).unwrap();
        let [cotangent] = cotangents.as_slice() else {
            panic!("expected one cotangent per operation input");
        };
        assert!(matches!(cotangent, MaybeZero::Zero(_)));
    }

    #[test]
    fn test_projected_context_iota() {
        let parent = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let context = ProjectedContext::<_, ArrayType>::new(parent.clone());
        let output_type = ArrayType::new_static(DataType::I32, [2, 3]);
        let output = context.iota(&output_type, 1).unwrap();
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
                let %0:i32[2, 3] = iota [type=i32[2, 3], dimension=1]
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_iota_staging() {
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_type = ArrayType::new_static(DataType::I32, [2, 3]);
        let output = context.iota(&output_type, 1).unwrap();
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
                let %0:i32[2, 3] = iota [type=i32[2, 3], dimension=1]
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_iota_staging_constant_dimensions() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let columns_type = DimensionType::new("columns", DimensionBounds::non_negative(Some(9)).unwrap());
        let output_type = ArrayType::new(DataType::I32, Shape::new(vec![columns_type.dimension().clone()]));
        let extent = context.constant(ArrayIrValue::Dimension(DimensionValue::new(columns_type, 3).unwrap()));
        let output =
            context.bind(IotaOperation::new(output_type, 0).unwrap(), Vec::new(), &[extent]).unwrap().remove(0);
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output.atom_id().unwrap()],
                Vec::new(),
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda  .
                let %0:dimension<3> = const 3
                    %1:i32[3] = iota [type=i32[columns], dimension=0] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_dynamic_iota() {
        let extent_type = DimensionType::new("extent", DimensionBounds::unbounded());
        let output_type =
            ArrayType::new(DataType::I32, Shape::new(vec![extent_type.dimension().clone(), Dimension::Static(2)]));
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap());
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(
            context.dynamic_iota(&output_type, 0, &[extent]),
            Ok(ArrayIrValue::Array(
                Array::from_elements(ArrayType::new_static(DataType::I32, [3, 2]), &[0i32, 0, 1, 1, 2, 2]).unwrap(),
            )),
        );
        assert_eq!(
            context.dynamic_iota(&ArrayType::new_static(DataType::I32, [3]), 0, &[]),
            Ok(ArrayIrValue::Array(Array::vector(vec![0i32, 1, 2]).unwrap())),
        );
    }

    #[test]
    fn test_dynamic_iota_invalid_axis() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(
            context.dynamic_iota(&ArrayType::new_static(DataType::I32, [3]), 1, &[]),
            Err(TypeError::invalid("`iota` dimension 1 is out of bounds for rank 1").into()),
        );
    }

    #[test]
    fn test_dynamic_iota_invalid_dimensions() {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let output_type = ArrayType::new(
            DataType::I32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("extent", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            context.dynamic_iota(&output_type, 0, &[]),
            Err(TypeError::invalid(
                "`iota` expects one dimension input per dynamic output dimension (1) but got 0 inputs",
            )
            .into()),
        );
        assert_eq!(
            context.dynamic_iota(&output_type, 0, &[ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())]),
            Err(TypeError::invalid("`iota` input 0 must be a dimension but has type f32[]").into()),
        );

        // An eager dimension value is typed exactly, so any value refines an unbounded axis.
        let distinct = DimensionVariable::new("extent", DimensionBounds::unbounded());
        let dimension = ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(distinct.clone()), 3).unwrap());
        assert_eq!(
            context.dynamic_iota(&output_type, 0, &[dimension]),
            Ok(ArrayIrValue::Array(Array::vector(vec![0i32, 1, 2]).unwrap())),
        );

        // Symbolic inputs must define the identity of their axis. Matching diagnostic names and bounds do not make
        // separately created identities interchangeable.
        let tracing = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(
            tracing
                .dynamic_iota(&output_type, 0, &[tracing.input(DimensionType::from(distinct).into())])
                .unwrap_err(),
            ProgramError::Type(TypeError::invalid(
                "`iota` input 0 has type dimension<extent ∈ [0, ∞)> but the output shape requires \
                 dimension<extent ∈ [0, ∞)>",
            )),
        );
    }

    #[test]
    fn test_dynamic_iota_staging() {
        let extent_type = DimensionType::new("extent", DimensionBounds::unbounded());
        let output_type = ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()]));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let extent = context.input(extent_type.clone().into());
        let output = context.dynamic_iota(&output_type, 0, &[extent]).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(output_type));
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
        let [instruction] = program.instructions() else {
            panic!("expected one dynamic iota instruction");
        };
        assert!(matches!(instruction.operation(), ArrayIrOperation::Iota(_)));
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap());
        assert_eq!(
            program.interpret(vec![extent.clone()]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![0.0f64, 1.0, 2.0]).unwrap())]),
        );
        // Transform replay retains the extent input for both coordinates and their zero tangent.
        assert_eq!(
            program.jvp().unwrap().interpret(vec![extent]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![0.0f64, 1.0, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![0.0f64, 0.0, 0.0]).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_dynamic_iota_staging_singleton_dimension() {
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let size = DimensionVariable::new("size", DimensionBounds::new(3, Some(4)).unwrap());
        let dimension_type = DimensionType::from(size.clone());
        let dimension = context.input(dimension_type.clone().into());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(size)]));
        let output = context.dynamic_iota(&output_type, 0, std::slice::from_ref(&dimension)).unwrap();

        // The explicit dimension input binds the declared identity even when its bounds imply one extent.
        assert_eq!(output.r#type().as_ref(), &ArrayIrType::Array(output_type.clone()));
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
        let [instruction] = program.instructions() else {
            panic!("expected one dynamic iota instruction");
        };
        assert!(
            matches!(instruction.operation(), ArrayIrOperation::Iota(operation) if operation.r#type() == &output_type)
        );
        assert_eq!(instruction.inputs(), &[dimension.atom_id().unwrap()]);
        let extent = ArrayIrValue::Dimension(DimensionValue::new(dimension_type, 3).unwrap());
        assert_eq!(
            program.interpret(vec![extent.clone()]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![0.0f32, 1.0, 2.0]).unwrap())]),
        );
        assert_eq!(
            program.jvp().unwrap().interpret(vec![extent]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![0.0f32, 1.0, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![0.0f32; 3]).unwrap()),
            ]),
        );
    }
}
