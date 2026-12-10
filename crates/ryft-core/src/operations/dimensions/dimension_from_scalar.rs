use std::borrow::Cow;
use std::fmt::Display;
use std::ops::RangeInclusive;

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrType, ArrayIrValue, ArrayType, DataType, DimensionError,
    DimensionType, DimensionValue, DimensionVariable,
};
use crate::batching::{BatchableOperation, BatchingContext, BatchingDriver, BatchingError};
use crate::contexts::{Context, Domain};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{
    check_count, impl_non_differentiable_operation, impl_non_transposable_operation,
    impl_reference_dischargeable_operation,
};
use crate::operations::Capability;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    Concretizable, EffectClass, EffectClasses, Effects, Operation, OperationFormatter, ProgramError, ProjectedValue,
    RegionInterface, Type, TypeError, TypeIdentityRenaming, Typed, Value, ValueDomainDispatch, ValueProjection,
};

/// Canonical operation name for [`DimensionFromScalarOperation`].
pub const DIMENSION_FROM_SCALAR_OPERATION_NAME: &str = "dimension_from_scalar";

/// Scalar-array-to-dimension operation used by [`DimensionFromScalar`].
/// Refer to [`DimensionFromScalar`] for semantic details and an example.
///
/// # Device Invariance
///
/// A dimension is an extent, and every device of a Single Program Multiple Data (SPMD) program agrees on every extent,
/// which is why dimension types record no sharding and no manual variation. Type inference therefore rejects an input
/// whose sharding varies along a manual mesh axis with [`DimensionError::VaryingScalar`], and an input with unreduced
/// axes (i.e., one whose devices hold partial values that are not yet combined) with
/// [`DimensionError::UnreducedScalar`], whether or not the axes are manual, so the values must be combined first. An
/// input with reduced axes is accepted, because every device holds the same data along a reduced axis. Without this
/// rule, `dimension_to_scalar(dimension_from_scalar(x))` would type a per device value as the same on every device.
/// This is the device counterpart of the batching rule, which rejects a scalar that is mapped over batch items for
/// the same reason. A per device offset (e.g., one derived from `axis_index`) stays an array value, which
/// [`DynamicSliceOperation`](crate::DynamicSliceOperation) accepts as a start index. The body of a `shard_map` that
/// does not check manual variation types no value as varying, so there the rule relies on the caller's promise that
/// the scalar is the same on every device, which compiled execution trusts. Reference execution rejects the first
/// dimension that it produces itself on which the devices disagree, but not one that is created and consumed
/// entirely inside a region operation that runs once per device.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DimensionFromScalarOperation {
    /// Output [`DimensionType`] of this [`Operation`].
    output_type: DimensionType,

    /// Whether execution must check that the input scalar lies inside [`Self::output_type`]'s bounds and fits
    /// [`MAX_DIMENSION_EXTENT`](crate::MAX_DIMENSION_EXTENT). It starts at `true` and [`Self::with_input_types`]
    /// refines it.
    requires_runtime_assertion: bool,
}

impl DimensionFromScalarOperation {
    /// Creates a new [`DimensionFromScalarOperation`] that decodes a dimension of type `output_type`. A static
    /// `output_type` (e.g., that of a stored residual whose extent is known) defines no identity, and decoding
    /// checks that the scalar equals its extent, just as it checks a symbolic output against its bounds. The
    /// operation initially retains its runtime bounds check. Use [`Self::with_input_types`] to remove it when the
    /// input type proves that every representable scalar value lies within [`Self::output_type`]'s bounds and fits
    /// [`MAX_DIMENSION_EXTENT`](crate::MAX_DIMENSION_EXTENT).
    #[inline]
    pub fn new(output_type: DimensionType) -> Self {
        Self { output_type, requires_runtime_assertion: true }
    }

    /// Returns this [`DimensionFromScalarOperation`] with its runtime bounds check requirement recomputed from the
    /// provided input types, after validating the complete input signature.
    ///
    /// The conversion is proved infallible when `input_types[0]` is an unsigned integer scalar
    /// (i.e., `u1`, `u2`, `u4`, `u8`, `u16`, or `u32`) whose maximum representable value fits
    /// [`MAX_DIMENSION_EXTENT`](crate::MAX_DIMENSION_EXTENT), the lower bound of [`Self::output_type`] is zero,
    /// and any exclusive upper bound of [`Self::output_type`] strictly exceeds that maximum value. Every bit pattern
    /// then decodes to an in-bounds extent, so the returned operation is free of [`EffectClass::OrderedAssertion`].
    /// Otherwise, it retains that effect because a runtime input can fail conversion.
    ///
    /// An operation without the check rejects subsequent type inference requests for input types that would require
    /// one, rather than silently changing its effects. Calling this function again recomputes the requirement for a
    /// different signature and can restore the check.
    ///
    /// # Parameters
    ///
    ///   - `input_types`: Single-element input type signature to validate and inspect.
    ///
    /// # Errors
    ///
    /// Returns the [`TypeError`] of type inference when `input_types` is not a valid input signature.
    pub fn with_input_types(mut self, input_types: &[ArrayIrType]) -> Result<Self, TypeError> {
        self.requires_runtime_assertion = true;
        self.infer_output_types(input_types, &[])?;
        let input_type = <&ArrayType>::try_from(&input_types[0])?;
        self.requires_runtime_assertion = !self.is_infallible_for(input_type.data_type());
        Ok(self)
    }

    /// Returns the output [`DimensionType`] of this [`DimensionFromScalarOperation`].
    #[inline]
    pub fn output_type(&self) -> &DimensionType {
        &self.output_type
    }

    /// Returns whether execution must check that the input scalar lies inside [`Self::output_type`]'s
    /// bounds and fits [`MAX_DIMENSION_EXTENT`](crate::MAX_DIMENSION_EXTENT). When `true`, the operation carries
    /// [`EffectClass::OrderedAssertion`], so a failing check is observable even when the decoded dimension is unused.
    /// [`Self::with_input_types`] sets this flag to `false` when every representable scalar value is valid.
    #[inline]
    pub const fn requires_runtime_assertion(&self) -> bool {
        self.requires_runtime_assertion
    }

    /// Returns the inclusive range of extents that an integer scalar of `data_type` can
    /// decode to. Both endpoints fit `data_type`, the declared bounds of [`Self::output_type`], and
    /// [`MAX_DIMENSION_EXTENT`](crate::MAX_DIMENSION_EXTENT). Returns [`None`] for non-integer [`DataType`]s
    /// or when no input value can satisfy all three constraints.
    pub fn input_extent_range(&self, data_type: DataType) -> Option<RangeInclusive<usize>> {
        if !data_type.is_integer() {
            return None;
        }
        let magnitude_bits = data_type.bit_width() - usize::from(data_type.is_signed());
        let input_maximum = usize::try_from((1u128 << magnitude_bits) - 1).unwrap_or(usize::MAX);
        let (lower, upper) = self.output_type.bounds().representable_extent_range().ok()?;
        let upper = upper.min(input_maximum);
        (lower <= upper).then_some(lower..=upper)
    }

    /// Returns whether every value of an integer scalar of `data_type` decodes to a valid extent, in which case the
    /// conversion needs no runtime check. This holds for an unsigned `data_type` whose values are exactly the extents
    /// of [`Self::input_extent_range`].
    pub fn is_infallible_for(&self, data_type: DataType) -> bool {
        data_type.is_unsigned()
            && self
                .input_extent_range(data_type)
                .is_some_and(|range| *range.start() == 0 && *range.end() as u128 + 1 == 1u128 << data_type.bit_width())
    }

    /// Reconstructs a [`DimensionFromScalarOperation`] from its decoded `output_type` and its recorded runtime bounds
    /// check requirement. The record is untrusted, so the result is only usable after type inference, which rejects a
    /// missing check for any input type that does not prove it unnecessary.
    #[inline]
    pub(crate) fn decode(output_type: DimensionType, requires_runtime_assertion: bool) -> Self {
        Self { output_type, requires_runtime_assertion }
    }

    /// Validates the provided input [`ArrayType`], which must be a rank-0 integer array that is the same on every
    /// device (i.e., one without manual variation and without unreduced axes).
    fn validate_input_type(&self, input_type: &ArrayType) -> Result<(), TypeError> {
        if input_type.rank() != 0 || !input_type.data_type().is_integer() {
            return Err(TypeError::invalid(format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` input must be a rank-0 integer array but has type \
                 `{input_type}`",
            )));
        }

        if let Some(sharding) = input_type.sharding() {
            if let Some(axis_name) = sharding.varying_manual_axes().iter().next() {
                return Err(DimensionError::VaryingScalar {
                    r#type: Box::new(self.output_type.clone()),
                    axis_name: axis_name.clone(),
                }
                .into());
            }

            if let Some(axis_name) = sharding.unreduced_axes().iter().next() {
                return Err(DimensionError::UnreducedScalar {
                    r#type: Box::new(self.output_type.clone()),
                    axis_name: axis_name.clone(),
                }
                .into());
            }
        }

        if !self.requires_runtime_assertion && !self.is_infallible_for(input_type.data_type()) {
            return Err(TypeError::invalid(format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` was constructed without a runtime assertion, \
                 but input type `{input_type}` requires one",
            )));
        }

        Ok(())
    }
}

impl Display for DimensionFromScalarOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for DimensionFromScalarOperation {
    type Type = ArrayIrType;

    #[inline]
    fn name(&self) -> &'static str {
        DIMENSION_FROM_SCALAR_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        check_count!("region", region_interfaces, 0, TypeError);
        let input_type = <&ArrayType>::try_from(&input_types[0])?;
        self.validate_input_type(input_type)?;
        Ok(vec![self.output_type.clone().into()])
    }

    #[inline]
    fn effects(&self) -> Cow<'_, Effects> {
        if self.requires_runtime_assertion {
            Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)))
        } else {
            Cow::Borrowed(Effects::empty())
        }
    }

    #[inline]
    fn rename_type_identities(&self, renaming: &TypeIdentityRenaming<DimensionVariable>) -> Result<Self, TypeError> {
        Ok(Self {
            output_type: self.output_type.rename_identities(renaming)?,
            requires_runtime_assertion: self.requires_runtime_assertion,
        })
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, DIMENSION_FROM_SCALAR_OPERATION_NAME)?.bracketed(|operation| {
            operation.field("bounds", self.output_type.bounds())?;
            if !self.requires_runtime_assertion {
                operation.field("requires_runtime_assertion", false)?;
            }
            Ok(())
        })
    }
}

impl_reference_dischargeable_operation!(@reference_free DimensionFromScalarOperation);

impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for DimensionFromScalarOperation
where
    C::Value: DimensionFromScalar<C::Value>,
{
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        self.infer_output_types(&[inputs[0].r#type().into_owned()], &[])?;
        Ok(vec![inputs[0].to_dimension(self.output_type.to_variable())?])
    }
}

impl<C: Context<Type = ArrayIrType, Operation: From<DimensionFromScalarOperation>>> PartiallyEvaluatableOperation<C>
    for DimensionFromScalarOperation
{
}

impl<C: Context<Type = ArrayIrType, Operation: From<DimensionFromScalarOperation>>>
    BatchableOperation<C, ArrayIrBatchingPolicy> for DimensionFromScalarOperation
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        _driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        // Batching rejects mapped scalar inputs because converting one scalar per batch item would produce a different
        // first-class dimension for each item. A replicated scalar is converted once and remains replicated.
        check_count!("input", inputs, 1, ProgramError);
        let input = &inputs[0];
        <&ArrayType>::try_from(&input.unbatched_type())?;
        if !input.batch_axis().is_replicated() {
            return Err(BatchingError::MappedDimension {
                r#type: Box::new(self.output_type().clone()),
                axis: input.batch_axis(),
            });
        }
        Ok(context
            .parent()
            .bind(self.clone(), Vec::new(), std::slice::from_ref(input.value()))?
            .into_iter()
            .map(ArrayIrBatch::replicated)
            .collect())
    }
}

impl_non_differentiable_operation!(DimensionFromScalarOperation);
impl_non_transposable_operation!(DimensionFromScalarOperation);

/// Capability to convert ordinary rank-zero integer [`Array`]s into [`DimensionValue`]s.
///
/// This is the explicit boundary that converts numerical data into a dimension value. `output` declares the fresh
/// [`DimensionVariable`] and authoritative bounds of the produced dimension. Eager execution rejects negative,
/// out-of-bounds, host-unrepresentable, and backend-width-incompatible values before returning the dimension.
///
/// The input may use any signed or unsigned integer element type. It must be rank zero. Under batching, a mapped
/// scalar is rejected because array shapes must be shared by every batch item, and inside a manual region, a
/// scalar that varies across devices or is unreduced is rejected because they must be shared by every device
/// (refer to the `# Device Invariance` section of the documentation of [`DimensionFromScalarOperation`]).
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values (including the projected array members of array IR values) implement this capability for [`ArrayType`] and
/// array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayIrValue, DimensionBounds, DimensionFromScalar, DimensionValue, DimensionVariable, Mul,
/// #     ProgramError,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let scalar = ArrayIrValue::Array(Array::scalar(5_i32).unwrap());
/// let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9))?);
/// let dimension = scalar.to_dimension(batch)?;
/// let ArrayIrValue::Dimension(dimension) = dimension else {
///     unreachable!("`dimension_from_scalar` always returns a dimension member");
/// };
/// assert_eq!(dimension.extent(), 5);
/// let doubled = dimension.mul(&DimensionValue::constant(2)?)?;
/// assert_eq!(doubled.extent(), 10);
/// # Ok(())
/// # }
/// ```
///
/// Extract vector elements with ordinary array operations before crossing this gateway. This keeps indexing a general
/// array concern and keeps this operation the numerical-data-to-scalar-dimension boundary:
///
/// ```rust
/// # use ryft_core::{
/// #     Array, DimensionBounds, DimensionFromScalar, DimensionVariable, ProgramError, Shape, Reshape, Slice,
/// # };
/// # fn main() -> Result<(), ProgramError> {
/// let extents = Array::vector(vec![3_i32, 5_i32]).unwrap();
/// let sequence = extents.slice(&[1], &[2], &[1])?.reshape(Shape::scalar())?;
/// let sequence = sequence.to_dimension(DimensionVariable::new(
///     "sequence",
///     DimensionBounds::new(1, Some(9))?,
/// ))?;
/// assert_eq!(sequence.extent(), 5);
/// # Ok(())
/// # }
/// ```
#[capability]
pub trait DimensionFromScalar<Output = Self, T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns this rank-zero integer array as a first-class dimension value described by `output`.
    fn to_dimension(&self, output: DimensionVariable) -> Result<Output, ProgramError>;
}

impl<
    V: Value<
            Dispatch = ValueDomainDispatch,
            Type = ArrayIrType,
            Domain: Context<Type = ArrayIrType, Operation: From<DimensionFromScalarOperation>>,
        >,
> DimensionFromScalar<V, ArrayIrType> for V
{
    fn to_dimension(&self, output: DimensionVariable) -> Result<V, ProgramError> {
        Ok(self
            .domain()
            .bind(DimensionFromScalarOperation::new(output.into()), Vec::new(), std::slice::from_ref(self))?
            .remove(0))
    }
}

impl DimensionFromScalar<DimensionValue, ArrayType> for Array {
    fn to_dimension(&self, output: DimensionVariable) -> Result<DimensionValue, ProgramError> {
        let operation = DimensionFromScalarOperation::new(output.into());
        operation.validate_input_type(self.r#type().as_ref())?;

        // A value outside the bounds of `output`, which includes every negative value, is reported as a failure of this
        // operation, with the diagnostic that a compiled program reports for the same value. The value is read as an
        // `i128`, which holds every signed and unsigned integer that the input can have.
        let output_type = operation.output_type();
        let value: i128 = self.concretize()?;
        let bounds = output_type.bounds();
        let Some(extent) = usize::try_from(value).ok().filter(|extent| bounds.contains(*extent)) else {
            return Err(DimensionError::RequirementViolation {
                message: format!(
                    "`{}` failed: input dimension `{}` = {} is outside its declared bounds {}",
                    DIMENSION_FROM_SCALAR_OPERATION_NAME,
                    output_type.simplified_dimension(),
                    value,
                    bounds,
                ),
            }
            .into());
        };

        Ok(DimensionValue::new(output_type.clone(), extent)?)
    }
}

impl<A: Value<Type = ArrayType> + DimensionFromScalar<DimensionValue>> DimensionFromScalar<Self, ArrayIrType>
    for ArrayIrValue<A>
{
    fn to_dimension(&self, output: DimensionVariable) -> Result<Self, ProgramError> {
        let array = <Self as ValueProjection<ArrayType>>::projected(self)?;
        Ok(Self::Dimension(array.to_dimension(output)?))
    }
}

impl<
    V: Value<
            Dispatch = ValueDomainDispatch,
            Type = ArrayIrType,
            Domain: Context<Type = ArrayIrType, Operation: From<DimensionFromScalarOperation>>,
        >,
> DimensionFromScalar<V, ArrayType> for ProjectedValue<ArrayType, V>
{
    fn to_dimension(&self, output: DimensionVariable) -> Result<V, ProgramError> {
        Ok(self
            .value()
            .domain()
            .bind(DimensionFromScalarOperation::new(output.into()), Vec::new(), std::slice::from_ref(self.value()))?
            .remove(0))
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        ArrayIrOperation, ArrayOperation, Dimension, DimensionBounds, LogicalMesh, MAX_DIMENSION_EXTENT, MeshAxis,
        MeshAxisType, Shape, Sharding, i1, i2, i4, u1, u2, u4,
    };
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::{EagerContext, StagingContext};
    use crate::differentiation::{DifferentiationError, TransposableOperation, TranspositionContext};
    use crate::macros::{check_operation_partial_evaluation, check_operation_type_inference};
    use crate::operations::assertions::AssertOperation;
    use crate::operations::comparisons::{CompareOperation, ComparisonDirection};
    use crate::operations::logical::AndOperation;
    use crate::operations::manipulation::broadcasting::DynamicBroadcastOperation;
    use crate::operations::trigonometric::SinOperation;
    use crate::parameters::Placeholder;
    use crate::programs::{EmptyRegionDriver, ProgramBuilder, TypedProgram};
    use crate::tracing::TracingContext;

    use super::*;

    #[test]
    fn test_dimension_from_scalar() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());

        assert_eq!(operation.name(), DIMENSION_FROM_SCALAR_OPERATION_NAME);
        assert_eq!(operation.output_type(), &DimensionType::from(variable.clone()));
        assert!(operation.requires_runtime_assertion());
        assert_eq!(operation.to_string(), "dimension_from_scalar [bounds=[0, 9)]");
        assert_eq!(operation.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));

        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |input| input.to_dimension(variable.clone()),
            ArrayIrType::Array(ArrayType::scalar(DataType::I32)),
        )
        .unwrap();
        let [instruction] = program.instructions() else {
            panic!("expected one dimension-from-scalar instruction");
        };
        assert_eq!(instruction.inputs(), program.input_ids());
        assert_eq!(instruction.outputs(), program.output_ids());
        assert!(instruction.regions().is_empty());
        assert!(
            matches!(instruction.operation(), ArrayIrOperation::DimensionFromScalar(actual) if actual == &operation)
        );
        assert_eq!(output_type, ArrayIrType::Dimension(DimensionType::from(variable.clone())));

        assert_eq!(program.type_identity_signature().internal_identities(), std::slice::from_ref(&variable));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:dimension<extent ∈ [0, 9)> = dimension_from_scalar [bounds=[0, 9)] %0
                in (%1)"},
        );
    }

    #[test]
    fn test_dimension_from_scalar_with_input_types() {
        let scalar = |data_type| ArrayIrType::Array(ArrayType::scalar(data_type));
        let operation_for = |lower, upper| {
            let bounds = DimensionBounds::new(lower, upper).unwrap();
            DimensionFromScalarOperation::new(DimensionVariable::new("extent", bounds).into())
        };

        // Unsigned integer scalars up to 32 bits are pure whenever `[0, max_value]` lies inside `output_type`'s bounds.
        for (data_type, minimum_exclusive_upper) in [
            (DataType::U1, 2usize),
            (DataType::U2, 4),
            (DataType::U4, 16),
            (DataType::U8, usize::from(u8::MAX) + 1),
            (DataType::U16, usize::from(u16::MAX) + 1),
        ] {
            let pure = operation_for(0, Some(minimum_exclusive_upper))
                .with_input_types(std::slice::from_ref(&scalar(data_type)))
                .unwrap();
            assert!(!pure.requires_runtime_assertion());
            assert_eq!(pure.effects().as_ref(), Effects::empty());
            assert_eq!(
                pure.to_string(),
                format!(
                    "dimension_from_scalar [bounds=[0, {minimum_exclusive_upper}), requires_runtime_assertion=false]"
                ),
            );

            // Tightening the exclusive upper bound by one leaves `max_value` out of bounds, keeping the assertion.
            let checked = operation_for(0, Some(minimum_exclusive_upper - 1))
                .with_input_types(std::slice::from_ref(&scalar(data_type)))
                .unwrap();
            assert!(checked.requires_runtime_assertion());
            assert_eq!(checked.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
            assert_eq!(
                checked.to_string(),
                format!("dimension_from_scalar [bounds=[0, {})]", minimum_exclusive_upper - 1),
            );
        }

        // `u32` is pure under unbounded `[0, ∞)` output bounds, whereas `u64` can exceed `MAX_DIMENSION_EXTENT` and
        // signed types can be negative, so both retain their runtime assertion.
        let unbounded = operation_for(0, None);
        let pure_u32 = unbounded.clone().with_input_types(&[scalar(DataType::U32)]).unwrap();
        assert!(!pure_u32.requires_runtime_assertion());
        assert_eq!(pure_u32.effects().as_ref(), Effects::empty());
        assert_eq!(pure_u32.to_string(), "dimension_from_scalar [bounds=[0, ∞), requires_runtime_assertion=false]");

        for data_type in [
            DataType::U64,
            DataType::I1,
            DataType::I2,
            DataType::I4,
            DataType::I8,
            DataType::I16,
            DataType::I32,
            DataType::I64,
        ] {
            let checked = unbounded.clone().with_input_types(&[scalar(data_type)]).unwrap();
            assert!(checked.requires_runtime_assertion());
            assert_eq!(checked.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        }

        // Non-zero lower bounds and static output dimensions always require runtime checking.
        let positive = operation_for(1, None).with_input_types(&[scalar(DataType::U8)]).unwrap();
        assert!(positive.requires_runtime_assertion());
        let static_zero = DimensionFromScalarOperation::new(DimensionType::from(Dimension::Static(0)))
            .with_input_types(&[scalar(DataType::U1)])
            .unwrap();
        assert!(static_zero.requires_runtime_assertion());

        // An operation refined to omit its runtime assertion rejects subsequent unproved input types, while calling
        // `with_input_types` again recomputes and restores the check.
        assert_eq!(
            pure_u32.infer_output_types(&[scalar(DataType::I32)], &[]),
            Err(TypeError::invalid(
                "`dimension_from_scalar` was constructed without a runtime assertion, \
                 but input type `i32[]` requires one",
            )),
        );
        let restored = pure_u32.clone().with_input_types(&[scalar(DataType::I32)]).unwrap();
        assert!(restored.requires_runtime_assertion());

        // Type identity renaming preserves `requires_runtime_assertion = false`.
        let mut renaming = TypeIdentityRenaming::new();
        renaming
            .insert(
                pure_u32.output_type().variable().unwrap().clone(),
                DimensionVariable::new("renamed", DimensionBounds::unbounded()),
            )
            .unwrap();
        let renamed = pure_u32.rename_type_identities(&renaming).unwrap();
        assert!(!renamed.requires_runtime_assertion());
        assert_eq!(renamed.effects().as_ref(), Effects::empty());
    }

    #[test]
    fn test_dimension_from_scalar_input_extent_range() {
        let operation = |bounds| DimensionFromScalarOperation::new(DimensionVariable::new("extent", bounds).into());
        let unbounded = operation(DimensionBounds::unbounded());
        assert_eq!(unbounded.input_extent_range(DataType::I1), Some(0..=0));
        assert_eq!(unbounded.input_extent_range(DataType::I32), Some(0..=i32::MAX as usize));
        assert_eq!(unbounded.input_extent_range(DataType::U32), Some(0..=u32::MAX as usize));
        assert_eq!(unbounded.input_extent_range(DataType::U64), Some(0..=MAX_DIMENSION_EXTENT));
        assert_eq!(unbounded.input_extent_range(DataType::Boolean), None);
        assert_eq!(unbounded.input_extent_range(DataType::F32), None);

        // Declared bounds narrow the range, and bounds that the input type cannot reach leave no extent.
        let bounded = operation(DimensionBounds::new(32, Some(300)).unwrap());
        assert_eq!(bounded.input_extent_range(DataType::U4), None);
        assert_eq!(bounded.input_extent_range(DataType::U8), Some(32..=255));
        assert_eq!(bounded.input_extent_range(DataType::U16), Some(32..=299));
    }

    #[test]
    fn test_dimension_from_scalar_is_infallible_for() {
        let operation = |bounds| DimensionFromScalarOperation::new(DimensionVariable::new("extent", bounds).into());
        let unbounded = operation(DimensionBounds::unbounded());
        assert!(unbounded.is_infallible_for(DataType::U1));
        assert!(unbounded.is_infallible_for(DataType::U32));

        // Signed inputs can be negative, and wide or non-integer inputs can exceed the largest extent.
        assert!(!unbounded.is_infallible_for(DataType::I1));
        assert!(!unbounded.is_infallible_for(DataType::I32));
        assert!(!unbounded.is_infallible_for(DataType::U64));
        assert!(!unbounded.is_infallible_for(DataType::F32));

        // Declared bounds must admit every input value.
        assert!(operation(DimensionBounds::new(0, Some(256)).unwrap()).is_infallible_for(DataType::U8));
        assert!(!operation(DimensionBounds::new(0, Some(255)).unwrap()).is_infallible_for(DataType::U8));
        assert!(!operation(DimensionBounds::new(1, None).unwrap()).is_infallible_for(DataType::U8));
    }

    #[test]
    fn test_dimension_from_scalar_type_inference() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        check_operation_type_inference!(
            operation = operation.clone(),
            cases = [
                {
                    input_types = [ArrayType::scalar(DataType::I1).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I2).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I4).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U1).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U2).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U4).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I8).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I16).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I32).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::I64).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U8).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U16).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U32).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::scalar(DataType::U64).into()],
                    output_types = [DimensionType::from(variable.clone()).into()],
                },
                {
                    input_types = [ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(1)])).into()],
                    error = "`dimension_from_scalar` input must be a rank-0 integer array but has type `i32[1]`",
                },
                {
                    input_types = [ArrayType::scalar(DataType::Boolean).into()],
                    error = "`dimension_from_scalar` input must be a rank-0 integer array but has type `bool[]`",
                },
                {
                    input_types = [ArrayType::scalar(DataType::F32).into()],
                    error = "`dimension_from_scalar` input must be a rank-0 integer array but has type `f32[]`",
                },
                {
                    input_types = [DimensionType::from(variable.clone()).into()],
                    error = "expected array type but got dimension type",
                },
                {
                    input_types = [],
                    error = "expected 1 input but got 0",
                },
            ],
        );
        assert_eq!(
            operation.infer_output_types(
                &[ArrayType::scalar(DataType::I32).into()],
                &[RegionInterface::new(Vec::new(), Vec::new(), EffectClasses::NONE)],
            ),
            Err(TypeError::invalid("expected 0 regions but got 1")),
        );
    }

    #[test]
    fn test_dimension_from_scalar_type_inference_rejects_device_dependent_inputs() {
        // A dimension is the same on every device, so a scalar placed on a manual mesh is accepted only when it neither
        // varies along a manual axis nor is unreduced along a mesh axis.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let variable = DimensionVariable::new("extent", DimensionBounds::new(0, Some(9)).unwrap());
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let scalar =
            |sharding: Sharding| ArrayIrType::Array(ArrayType::scalar(DataType::I32).with_sharding(sharding).unwrap());
        let replicated = Sharding::replicated(mesh, 0);
        assert_eq!(
            operation.infer_output_types(&[scalar(replicated.clone())], &[]),
            Ok(vec![DimensionType::from(variable.clone()).into()]),
        );

        let varying =
            operation.infer_output_types(&[scalar(replicated.clone().with_varying_manual_axes(["x"]).unwrap())], &[]);
        assert_eq!(
            varying,
            Err(DimensionError::VaryingScalar {
                r#type: Box::new(DimensionType::from(variable.clone())),
                axis_name: "x".to_string(),
            }
            .into()),
        );
        assert_eq!(
            varying.unwrap_err().to_string(),
            "a dimension of type `dimension<extent ∈ [0, 9)>` cannot be created from a scalar that varies along manual \
             mesh axis `x`, because a dimension must be the same on every device",
        );

        let unreduced =
            operation.infer_output_types(&[scalar(replicated.clone().with_unreduced_axes(["x"]).unwrap())], &[]);
        assert_eq!(
            unreduced,
            Err(DimensionError::UnreducedScalar {
                r#type: Box::new(DimensionType::from(variable.clone())),
                axis_name: "x".to_string(),
            }
            .into()),
        );
        assert_eq!(
            unreduced.unwrap_err().to_string(),
            "a dimension of type `dimension<extent ∈ [0, 9)>` cannot be created from a scalar that is unreduced along \
             mesh axis `x`, because a dimension must be the same on every device",
        );

        // A reduced axis is indistinguishable from a replicated one, so every device holds the same scalar.
        assert_eq!(
            operation.infer_output_types(&[scalar(replicated.with_reduced_axes(["x"]).unwrap())], &[]),
            Ok(vec![DimensionType::from(variable).into()]),
        );
    }

    #[test]
    fn test_dimension_from_scalar_rename_type_identities() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let renamed_variable = DimensionVariable::new("renamed", bounds);
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(variable.clone(), renamed_variable.clone()).unwrap();
        let renamed_operation = operation.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed_operation.output_type().variable(), Some(&renamed_variable));
        assert_eq!(renamed_operation.output_type().bounds(), bounds);
    }

    #[test]
    fn test_dimension_from_scalar_rename_type_identities_splicing() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut relocated_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let relocated_input = relocated_builder.add_input(ArrayType::scalar(DataType::I32).into());
        let relocated_outputs = relocated_builder.splice_program(&program, &[relocated_input]).unwrap();
        let [relocated_instruction] = relocated_builder.instructions() else {
            panic!("expected one relocated dimension-from-scalar instruction");
        };
        assert_eq!(relocated_instruction.inputs(), &[relocated_input]);
        assert_eq!(relocated_instruction.outputs(), relocated_outputs.as_slice());
        let ArrayIrOperation::DimensionFromScalar(relocated_operation) = relocated_instruction.operation() else {
            panic!("expected a relocated dimension-from-scalar operation");
        };
        assert_ne!(relocated_operation.output_type().variable(), Some(&variable));
        assert_eq!(relocated_operation.output_type().variable().unwrap().name(), variable.name());
        assert_eq!(relocated_operation.output_type().bounds(), bounds);

        // The relocated identity is fresh but retains the same bounds and relationships, so the relocated program
        // renders exactly like its source.
        let relocated = relocated_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                relocated_outputs,
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(relocated.to_string(), program.to_string());
    }

    #[test]
    fn test_dimension_from_scalar_interpretation() {
        let operation = DimensionFromScalarOperation::new(
            DimensionVariable::new("extent", DimensionBounds::new(0, Some(9)).unwrap()).into(),
        );
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert_eq!(
            context.bind(operation.clone(), Vec::new(), &[ArrayIrValue::Array(Array::scalar(7_i32).unwrap())],),
            Ok(vec![ArrayIrValue::Dimension(DimensionValue::new(operation.output_type().clone(), 7).unwrap(),)]),
        );
        assert_eq!(
            context.bind(
                operation.clone(),
                Vec::new(),
                &[ArrayIrValue::Dimension(DimensionValue::new(operation.output_type().clone(), 7).unwrap(),)],
            ),
            Err(TypeError::invalid("expected array type but got dimension type").into()),
        );
    }

    #[test]
    fn test_dimension_from_scalar_interpretation_shared_extent() {
        // Two consumers share the gateway's identity and bounds assertion through the same dimension input.
        let total = DimensionVariable::new("total", DimensionBounds::new(1, Some(9)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let extent_scalar = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let first_value = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let second_value = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let extent = builder
            .add_instruction(DimensionFromScalarOperation::new(total.into()), Vec::new(), vec![extent_scalar], None)
            .unwrap()[0];
        let first = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![first_value, extent], None)
            .unwrap()[0];
        let second = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![second_value, extent], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![first, second],
                vec![Placeholder, Placeholder, Placeholder],
                vec![Placeholder, Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[], %1:f64[], %2:f64[] .
                let %3:dimension<total ∈ [1, 9)> = dimension_from_scalar [bounds=[1, 9)] %0
                    %4:f64[total] = broadcast [output_axes=[]] %1 %3
                    %5:f64[total] = broadcast [output_axes=[]] %2 %3
                in (%4, %5)"},
        );
        let output_types = program.output_types();
        assert_eq!(output_types[0], output_types[1]);

        // Both outputs share the lower bound, an interior extent, and the last admitted extent.
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(1i32).unwrap()),
                ArrayIrValue::Array(Array::scalar(2.0f64).unwrap()),
                ArrayIrValue::Array(Array::scalar(3.0f64).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![2.0f64; 1]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![3.0f64; 1]).unwrap()),
            ]),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(5i32).unwrap()),
                ArrayIrValue::Array(Array::scalar(2.0f64).unwrap()),
                ArrayIrValue::Array(Array::scalar(3.0f64).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![2.0f64; 5]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![3.0f64; 5]).unwrap()),
            ]),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(8i32).unwrap()),
                ArrayIrValue::Array(Array::scalar(2.0f64).unwrap()),
                ArrayIrValue::Array(Array::scalar(3.0f64).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::vector(vec![2.0f64; 8]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![3.0f64; 8]).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_dimension_from_scalar_partial_evaluation() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let scalar_type = ArrayIrType::Array(ArrayType::scalar(DataType::I32));
        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, ArrayIrOperation<Array>),
            operation = operation.clone(),
            cases = [
                {
                    inputs = [
                        (@known, ArrayIrValue::Array(Array::scalar(7_i32).unwrap())),
                    ],
                    outputs = [
                        (@known, ArrayIrValue::Dimension(
                            DimensionValue::new(operation.output_type().clone(), 7).unwrap()
                        )),
                    ],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@unknown(
                            type = scalar_type.clone(),
                            replay = ArrayIrValue::Array(Array::scalar(7_i32).unwrap())
                        )),
                    ],
                    outputs = [
                        (@residual, ArrayIrValue::Dimension(
                            DimensionValue::new(operation.output_type().clone(), 7).unwrap()
                        )),
                    ],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_dimension_from_scalar_batching() {
        let variable = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let trace = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            trace.clone(),
            trace.constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())),
        );
        let input = ArrayIrBatch::new(trace.input(ArrayType::new_static(DataType::I32, [2]).into()), BatchAxis::new(0))
            .unwrap();
        assert_eq!(
            operation.batch(&context, &EmptyRegionDriver, &[input]).map(|_| ()),
            Err(BatchingError::MappedDimension {
                r#type: Box::new(operation.output_type().clone()),
                axis: BatchAxis::new(0),
            }),
        );
        assert!(trace.builder().borrow().instructions().is_empty());

        // Empty batches cannot make data-dependent dimensions representable either.
        let empty_context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            trace.clone(),
            trace.constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap())),
        );
        let empty = ArrayIrBatch::new(trace.input(ArrayType::new_static(DataType::I32, [0]).into()), BatchAxis::new(0))
            .unwrap();
        assert_eq!(
            operation.batch(&empty_context, &EmptyRegionDriver, &[empty]).map(|_| ()),
            Err(BatchingError::MappedDimension {
                r#type: Box::new(operation.output_type().clone()),
                axis: BatchAxis::new(0),
            }),
        );
        assert!(trace.builder().borrow().instructions().is_empty());

        let eager = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
            EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new(),
            ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
        );
        let input = ArrayIrBatch::replicated(ArrayIrValue::Array(Array::scalar(3i32).unwrap()));
        let outputs = operation.batch(&eager, &EmptyRegionDriver, &[input]).unwrap();
        assert_eq!(
            outputs,
            vec![ArrayIrBatch::replicated(ArrayIrValue::Dimension(DimensionValue::new(variable.into(), 3).unwrap(),))],
        );
    }

    #[test]
    fn test_dimension_from_scalar_batching_rejects_mapped_input() {
        // The public entry point surfaces the same rejection for a scalar that varies across batch items.
        let variable = DimensionVariable::new("extent", DimensionBounds::new(1, Some(4)).unwrap());
        let output: Result<ArrayIrValue<Array>, BatchingError> = batch(
            |input| input.to_dimension(variable.clone()),
            ArrayIrValue::Array(Array::vector(vec![1_i32, 3]).unwrap()),
            BatchAxis::new(0),
            BatchAxis::replicated(),
            None,
        );
        assert_eq!(
            output,
            Err(BatchingError::MappedDimension { r#type: Box::new(variable.into()), axis: BatchAxis::new(0) }),
        );
    }

    #[test]
    fn test_dimension_from_scalar_differentiation() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let differentiated = program.jvp().unwrap();
        assert_eq!(differentiated.input_ids().len(), 1);
        assert_eq!(differentiated.output_ids().len(), 1);
        assert_eq!(differentiated.to_string(), program.to_string());
        assert_eq!(
            differentiated.interpret(vec![ArrayIrValue::Array(Array::scalar(7_i32).unwrap())]),
            Ok(vec![ArrayIrValue::Dimension(DimensionValue::new(DimensionType::from(variable), 7).unwrap())]),
        );
    }

    #[test]
    fn test_dimension_from_scalar_differentiation_ordered_assertions() {
        // Both checks require runtime data. Differentiation must preserve their order and execute each once.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(9)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let value = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let extent_scalar = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let extent = builder
            .add_instruction(
                DimensionFromScalarOperation::new(rows.clone().into()),
                Vec::new(),
                vec![extent_scalar],
                None,
            )
            .unwrap()[0];
        let lower = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let upper = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(8).unwrap()));
        let above_lower = builder
            .add_instruction(
                CompareOperation::<ArrayIrType>::new(ComparisonDirection::GreaterThanOrEqual),
                Vec::new(),
                vec![extent, lower],
                None,
            )
            .unwrap()[0];
        let below_upper = builder
            .add_instruction(
                CompareOperation::<ArrayIrType>::new(ComparisonDirection::LessThan),
                Vec::new(),
                vec![extent, upper],
                None,
            )
            .unwrap()[0];
        let condition = builder
            .add_instruction(ArrayOperation::And(AndOperation::new()), Vec::new(), vec![above_lower, below_upper], None)
            .unwrap()[0];
        builder
            .add_instruction(
                AssertOperation::<ArrayIrType>::new("`rows` must be in `[2, 8)`").with_labels(vec!["rows".to_owned()]),
                Vec::new(),
                vec![condition, extent],
                None,
            )
            .unwrap();
        let broadcast = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![value, extent], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Sin(SinOperation::new())),
                Vec::new(),
                vec![broadcast],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:i32[] .
                let %2:dimension<rows ∈ [1, 9)> = dimension_from_scalar [bounds=[1, 9)] %1
                    %3:dimension<2> = const 2
                    %4:dimension<8> = const 8
                    %5:bool[] = compare [direction=GreaterThanOrEqual] %2 %3
                    %6:bool[] = compare [direction=LessThan] %2 %4
                    %7:bool[] = and %5 %6
                    () = assert [message=\"`rows` must be in `[2, 8)`\", labels=[\"rows\"]] %7 %2
                    %8:f64[rows] = broadcast [output_axes=[]] %0 %2
                    %9:f64[rows] = sin %8
                in (%9)
            "}
            .trim_end(),
        );

        // Dimensions have no tangent, so forward differentiation must not duplicate either assertion.
        let jvp = program.jvp().unwrap();
        assert_eq!(jvp.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(
            jvp.to_string(),
            indoc! {"
                lambda %0:f64[], %1:i32[], %2:f64[] .
                let %3:dimension<2> = const 2
                    %4:dimension<8> = const 8
                    %5:dimension<rows ∈ [1, 9)> = dimension_from_scalar [bounds=[1, 9)] %1
                    %6:bool[] = compare [direction=GreaterThanOrEqual] %5 %3
                    %7:bool[] = compare [direction=LessThan] %5 %4
                    %8:bool[] = and %6 %7
                    () = assert [message=\"`rows` must be in `[2, 8)`\", labels=[\"rows\"]] %8 %5
                    %9:f64[rows] = broadcast [output_axes=[]] %0 %5
                    %10:f64[rows] = broadcast [output_axes=[]] %2 %5
                    %11:f64[rows] = sin %9
                    %12:f64[rows] = cos %9
                    %13:f64[rows] = mul %12 %10
                in (%11, %13)
            "}
            .trim_end(),
        );

        // Linearization keeps both assertions in the primal; the tangent consumes the checked extent as a residual.
        let linearization = program.linearize().unwrap();
        assert_eq!(linearization.primal().effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[], %1:i32[] .
                let %2:dimension<rows ∈ [1, 9)> = dimension_from_scalar [bounds=[1, 9)] %1
                    %3:dimension<2> = const 2
                    %4:bool[] = compare [direction=GreaterThanOrEqual] %2 %3
                    %5:dimension<8> = const 8
                    %6:bool[] = compare [direction=LessThan] %2 %5
                    %7:bool[] = and %4 %6
                    () = assert [message=\"`rows` must be in `[2, 8)`\", labels=[\"rows\"]] %7 %2
                    %8:f64[rows] = broadcast [output_axes=[]] %0 %2
                    %9:f64[rows] = sin %8
                    %10:f64[rows] = cos %8
                in (%9, %2, %10)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.tangent().effects().classes(), EffectClasses::NONE);
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[], %1:dimension<rows ∈ [1, 9)>, %2:f64[rows] .
                let %3:f64[rows] = broadcast [output_axes=[]] %0 %1
                    %4:f64[rows] = mul %2 %3
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_dimension_from_scalar_transposition() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());
        let transposition_context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        assert!(matches!(
            <DimensionFromScalarOperation as TransposableOperation<
                ArrayIrValue<Array>,
                ArrayIrOperation<Array>,
            >>::transpose(
                &operation,
                &mut TranspositionContext::new(transposition_context),
                &EmptyRegionDriver,
                &[],
                &[],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `dimension_from_scalar` is not transposable",
        ));
    }

    #[test]
    fn test_dimension_from_scalar_to_dimension() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let variable = DimensionVariable::new("extent", bounds);
        let operation = DimensionFromScalarOperation::new(variable.clone().into());

        // Every integer element type preserves the output identity and checked extent.
        for (array, extent) in [
            (Array::scalar(7_i8).unwrap(), 7),
            (Array::scalar(7_i16).unwrap(), 7),
            (Array::scalar(7_i32).unwrap(), 7),
            (Array::scalar(7_i64).unwrap(), 7),
            (Array::scalar(7_u8).unwrap(), 7),
            (Array::scalar(7_u16).unwrap(), 7),
            (Array::scalar(7_u32).unwrap(), 7),
            (Array::scalar(7_u64).unwrap(), 7),
            (Array::scalar(i1::new(0).unwrap()).unwrap(), 0),
            (Array::scalar(i2::new(1).unwrap()).unwrap(), 1),
            (Array::scalar(i4::new(7).unwrap()).unwrap(), 7),
            (Array::scalar(u1::new(1).unwrap()).unwrap(), 1),
            (Array::scalar(u2::new(3).unwrap()).unwrap(), 3),
            (Array::scalar(u4::new(7).unwrap()).unwrap(), 7),
        ] {
            assert_eq!(
                array.to_dimension(variable.clone()),
                Ok(DimensionValue::new(operation.output_type().clone(), extent).unwrap()),
            );
        }
        assert_eq!(
            Array::scalar(0_i32).unwrap().to_dimension(variable.clone()),
            Ok(DimensionValue::new(DimensionType::from(variable.clone()), 0).unwrap()),
        );
        let bounded_variable = DimensionVariable::new("bounded", DimensionBounds::new(2, Some(5)).unwrap());
        assert_eq!(
            Array::scalar(2_i32).unwrap().to_dimension(bounded_variable.clone()),
            Ok(DimensionValue::new(DimensionType::from(bounded_variable.clone()), 2).unwrap()),
        );
        assert_eq!(
            Array::scalar(4_i32).unwrap().to_dimension(bounded_variable.clone()),
            Ok(DimensionValue::new(DimensionType::from(bounded_variable.clone()), 4).unwrap()),
        );

        // A value outside the declared bounds, which includes every negative value and every unsigned value beyond the
        // signed range, fails with a diagnostic that names the operation, the dimension, the value and the bounds.
        let failure = |array: Array, variable: &DimensionVariable| {
            let error = array.to_dimension(variable.clone()).unwrap_err();
            match error.downcast_custom::<DimensionError>() {
                Some(DimensionError::RequirementViolation { message }) => message.clone(),
                _ => panic!("unexpected dimension conversion error: {error:?}"),
            }
        };
        assert_eq!(
            failure(Array::scalar(-1_i32).unwrap(), &variable),
            format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `{variable}` = -1 is outside its \
                 declared bounds {}",
                variable.bounds(),
            ),
        );
        assert_eq!(
            failure(Array::scalar(1_i32).unwrap(), &bounded_variable),
            format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `bounded` = 1 is outside its \
                 declared bounds [2, 5)",
            ),
        );
        assert_eq!(
            failure(Array::scalar(5_i32).unwrap(), &bounded_variable),
            format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `bounded` = 5 is outside its \
                 declared bounds [2, 5)",
            ),
        );
        assert_eq!(
            failure(Array::scalar(u64::MAX).unwrap(), &bounded_variable),
            format!(
                "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `bounded` = {} is outside its \
                 declared bounds [2, 5)",
                u64::MAX,
            ),
        );

        if let Some(unrepresentable) = MAX_DIMENSION_EXTENT.checked_add(1) {
            let error = Array::scalar(u64::try_from(unrepresentable).unwrap())
                .unwrap()
                .to_dimension(DimensionVariable::new("wide", DimensionBounds::at_least(0)))
                .unwrap_err();
            assert_eq!(
                error.downcast_custom::<DimensionError>(),
                Some(&DimensionError::ExtentExceedsBackendWidth {
                    value: unrepresentable,
                    maximum: MAX_DIMENSION_EXTENT,
                }),
            );
        }
    }

    #[test]
    fn test_dimension_from_scalar_to_dimension_projected() {
        let bounds = DimensionBounds::new(0, Some(9)).unwrap();
        let projected_context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let projected_input = projected_context.input(ArrayType::scalar(DataType::I32).into());
        let projected_input = ValueProjection::<ArrayType>::into_projected(projected_input).unwrap();
        let projected_variable = DimensionVariable::new("projected", bounds);
        let projected_output = projected_input.to_dimension(projected_variable.clone()).unwrap();
        assert_eq!(
            projected_output.r#type().as_ref(),
            &ArrayIrType::Dimension(DimensionType::from(projected_variable)),
        );
        assert!(matches!(
            projected_context.builder().borrow().instructions(),
            [instruction] if matches!(instruction.operation(), ArrayIrOperation::DimensionFromScalar(_)),
        ));
    }
}
