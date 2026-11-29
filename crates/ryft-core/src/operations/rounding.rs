//! Operations that round real floating-point values elementwise to integral values. Each operation is defined by an
//! [`Operation`](crate::Operation) type (e.g., [`RoundOperation`]) together with a value capability trait (e.g.,
//! [`Round`]) whose functions apply it to eager [`Array`](crate::Array)s and traced values alike, so the same code
//! executes immediately or records into a program depending on the value it runs on:
//!
//!   - [`Ceil`] rounds toward positive infinity (i.e., `x ↦ ⌈x⌉`).
//!   - [`Floor`] rounds toward negative infinity (i.e., `x ↦ ⌊x⌋`).
//!   - [`Round`] rounds to the nearest integer. By default ties go to even (e.g., `2.5 ↦ 2`). With
//!     [`RoundingMethod::AwayFromZero`] they go away from zero (e.g., `2.5 ↦ 3`).
//!
//! Only real floating-point inputs are supported, similar to StableHLO's
//! [`ceil`](https://openxla.org/stablehlo/spec#ceil), [`floor`](https://openxla.org/stablehlo/spec#floor),
//! [`round_nearest_afz`](https://openxla.org/stablehlo/spec#round_nearest_afz), and
//! [`round_nearest_even`](https://openxla.org/stablehlo/spec#round_nearest_even). The output keeps the element type
//! and array metadata of the input. NaNs remain NaN, signed zeros are preserved, and inputs that carry partial sums
//! over unreduced mesh axes are rejected. A zero output in [`DataType::F8E8M0FNU`](crate::DataType::F8E8M0FNU), which
//! has no zero encoding, becomes NaN. Their derivatives are zero everywhere, including at discontinuities. Reverse
//! mode transposes these zero linearizations. The non-linear primal operations have no linear transpose.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, ProgramError, Round, RoundingMethod};
//! # fn main() -> Result<(), ProgramError> {
//! let input = Array::vector(vec![1.5f64, 2.5, -1.5])?;
//! assert_eq!(input.round()?, Array::vector(vec![2.0, 2.0, -2.0])?);
//! assert_eq!(input.round_with_method(RoundingMethod::AwayFromZero)?, Array::vector(vec![2.0, 3.0, -2.0])?);
//! # Ok(())
//! # }
//! ```

use std::fmt::{Display, Formatter};

use ryft_macros::capability;

use crate::arrays::{ArrayIrType, ArrayType, RealFloatingPointArrayElement};
use crate::contexts::Context;
use crate::macros::{
    define_elementwise_capability, define_elementwise_operation, impl_array_elementwise_operation,
    impl_differentiable_elementwise_operation,
};
use crate::operations::Capability;
use crate::parameters::{Parameter, Parameterized, Parameterwise};
use crate::programs::{OperationProvider, ProgramError, Type, Value, ValueDomainDispatch, ValueProjection};

/// Canonical operation name for [`CeilOperation`].
pub const CEIL_OPERATION_NAME: &str = "ceil";

define_elementwise_operation!(
    @unary
    /// [`Operation`](crate::Operation) that computes the elementwise ceiling of one value (i.e., `x ↦ ⌈x⌉`, rounding
    /// toward positive infinity) while preserving its array metadata. Only real floating-point inputs are supported,
    /// and inputs that still carry partial sums are rejected. Refer to the documentation of StableHLO's
    /// [`ceil`](https://openxla.org/stablehlo/spec#ceil) for the elementwise semantics.
    CeilOperation,
    CEIL_OPERATION_NAME,
    Ceil,
    ceil,
    check_data_types = [@float @real],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation!(@non_differentiable CeilOperation);

define_elementwise_capability!(
    @unary
    /// Represents the ability to round elementwise toward positive infinity. Concrete arrays compute immediately while
    /// context-carrying values apply [`CeilOperation`] through their context.
    Ceil,
    /// Rounds each element toward positive infinity, preserving the input type. Returns an error if the input types or
    /// metadata are unsupported.
    ceil,
    CeilOperation,
);

impl_array_elementwise_operation!(
    @unary
    Ceil,
    ceil,
    operation = "ceil",
    inputs = @float @real,
    checks = [@no_unreduced],
    |input| RealFloatingPointArrayElement::ceil(input),
);

/// Implements [`Ceil`] for one host primitive type.
macro_rules! impl_ceil_for_primitive {
    ($type:ty) => {
        impl Ceil for $type {
            #[inline]
            fn ceil(&self) -> Result<Self, ProgramError> {
                Ok(<$type>::ceil(*self))
            }
        }
    };
}

impl_ceil_for_primitive!(f32);
impl_ceil_for_primitive!(f64);

/// Canonical operation name for [`FloorOperation`].
pub const FLOOR_OPERATION_NAME: &str = "floor";

define_elementwise_operation!(
    @unary
    /// [`Operation`](crate::Operation) that computes the elementwise floor of one value (i.e., `x ↦ ⌊x⌋`, rounding
    /// toward negative infinity) while preserving its array metadata. Only real floating-point inputs are supported,
    /// and inputs that still carry partial sums are rejected. Refer to the documentation of StableHLO's
    /// [`floor`](https://openxla.org/stablehlo/spec#floor) for the elementwise semantics.
    FloorOperation,
    FLOOR_OPERATION_NAME,
    Floor,
    floor,
    check_data_types = [@float @real],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation!(@non_differentiable FloorOperation);

define_elementwise_capability!(
    @unary
    /// Represents the ability to round elementwise toward negative infinity. Concrete arrays compute immediately while
    /// context-carrying values apply [`FloorOperation`] through their context.
    Floor,
    /// Rounds each element toward negative infinity, preserving the input type. Returns an error if the input types or
    /// metadata are unsupported.
    floor,
    FloorOperation,
);

impl_array_elementwise_operation!(
    @unary
    Floor,
    floor,
    operation = "floor",
    inputs = @float @real,
    checks = [@no_unreduced],
    |input| RealFloatingPointArrayElement::floor(input),
);

/// Implements [`Floor`] for one host primitive type.
macro_rules! impl_floor_for_primitive {
    ($type:ty) => {
        impl Floor for $type {
            #[inline]
            fn floor(&self) -> Result<Self, ProgramError> {
                Ok(<$type>::floor(*self))
            }
        }
    };
}

impl_floor_for_primitive!(f32);
impl_floor_for_primitive!(f64);

/// Halfway tie policy of the elementwise [`RoundOperation`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RoundingMethod {
    /// Chooses the even integer (e.g., `−0.5 ↦ −0` and `2.5 ↦ 2`). This is the default for [`Round::round`].
    #[default]
    ToNearestEven,

    /// Chooses the integer farther from zero (e.g., `−0.5 ↦ −1` and `2.5 ↦ 3`).
    AwayFromZero,
}

impl Display for RoundingMethod {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToNearestEven => formatter.write_str("to_nearest_even"),
            Self::AwayFromZero => formatter.write_str("away_from_zero"),
        }
    }
}

/// Canonical operation name for [`RoundOperation`].
pub const ROUND_OPERATION_NAME: &str = "round";

define_elementwise_operation!(
    @unary @rounding_method
    /// [`Operation`](crate::Operation) that rounds each element to the nearest integer according to its [`RoundingMethod`],
    /// preserving the array metadata. Only real floating-point inputs without partial sums are supported.
    RoundOperation,
    ROUND_OPERATION_NAME,
    Round,
    round_with_method,
    check_data_types = [@float @real],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation!(@non_differentiable RoundOperation);

/// Represents the ability to round each element to the nearest integer. Concrete arrays compute immediately while
/// context-carrying values apply [`RoundOperation`] through their context.
///
/// For Rust floating-point primitives, use `Round::round(&value)` to select the ties-to-even default.
/// Their inherent `value.round()` resolves ties away from zero.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`], array IR values implement it for [`ArrayIrType`] through
/// their array members, and host scalars `f32` and `f64` implement it in their own universes.
#[capability]
pub trait Round<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Rounds to the nearest integer with halfway ties going to the even integer. Returns an error if the input types
    /// or metadata are unsupported.
    fn round(&self) -> Result<Self, ProgramError>;

    /// Rounds to the nearest integer using the provided [`RoundingMethod`] for halfway ties. Preserves signed zeros,
    /// infinities, and NaNs subject to the element format. The default implementation supports ties to even through
    /// [`Self::round`].
    #[inline]
    fn round_with_method(&self, method: RoundingMethod) -> Result<Self, ProgramError> {
        match method {
            RoundingMethod::ToNearestEven => self.round(),
            RoundingMethod::AwayFromZero => Err(ProgramError::UnsupportedOperation {
                message: format!("rounding method `{method}` is unsupported for this value"),
            }),
        }
    }
}

impl<T: Type, V: Value<Type = T, Dispatch = ValueDomainDispatch>> Round<T> for V
where
    RoundOperation<T>: OperationProvider<T>,
    V::Domain: Context<Type = T, Value = V, Operation: From<<RoundOperation<T> as OperationProvider<T>>::Operation>>,
{
    #[inline]
    fn round(&self) -> Result<Self, ProgramError> {
        self.round_with_method(RoundingMethod::ToNearestEven)
    }

    fn round_with_method(&self, method: RoundingMethod) -> Result<Self, ProgramError> {
        let input_type = self.r#type();
        let input_types = [input_type.as_ref()];
        let operation = match method {
            RoundingMethod::ToNearestEven => RoundOperation::<T>::provide((), &input_types)?,
            RoundingMethod::AwayFromZero => <RoundOperation<T> as OperationProvider<T>>::provide_configured(
                RoundOperation::new().with_rounding_method(method),
                &input_types,
            )?,
        };
        Ok(self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?.remove(0))
    }
}

impl<V: Value<Type = ArrayIrType> + ValueProjection<ArrayType>> Round<ArrayIrType> for V
where
    V::Projected: Round<ArrayType>,
{
    // Project both functions so the array member's implementation of the optional tie policy is preserved.

    #[inline]
    fn round(&self) -> Result<Self, ProgramError> {
        Ok(Self::from_projected(self.clone().into_projected()?.round()?))
    }

    #[inline]
    fn round_with_method(&self, method: RoundingMethod) -> Result<Self, ProgramError> {
        Ok(Self::from_projected(self.clone().into_projected()?.round_with_method(method)?))
    }
}

impl<T, P: Parameter + Round<T>, S: Parameterized<P>> Round<T> for Parameterwise<P, S> {
    #[inline]
    fn round(&self) -> Result<Self, ProgramError> {
        self.map(Round::round)
    }

    #[inline]
    fn round_with_method(&self, method: RoundingMethod) -> Result<Self, ProgramError> {
        self.map(|parameter| parameter.round_with_method(method))
    }
}

impl_array_elementwise_operation!(
    @unary
    Round,
    round_with_method(method: RoundingMethod),
    default = round,
    operation = ROUND_OPERATION_NAME,
    inputs = @float @real,
    checks = [@no_unreduced],
    |input| RealFloatingPointArrayElement::round_with_method(input, method),
);

/// Implements [`Round`] for one host primitive type.
macro_rules! impl_round_for_primitive {
    ($type:ty) => {
        impl Round for $type {
            #[inline]
            fn round(&self) -> Result<Self, ProgramError> {
                Ok(<$type>::round_ties_even(*self))
            }

            #[inline]
            fn round_with_method(&self, method: RoundingMethod) -> Result<Self, ProgramError> {
                RealFloatingPointArrayElement::round_with_method(*self, method)
            }
        }
    };
}

impl_round_for_primitive!(f32);
impl_round_for_primitive!(f64);

/// Group of the elementwise rounding capabilities [`Floor`], [`Ceil`], and [`Round`]. It is implemented automatically
/// for every type that implements all of its members.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor and is passed to every member,
/// so that homogeneous array values implement this bundle for [`ArrayType`](crate::ArrayType) and array IR values
/// implement it for [`ArrayIrType`](crate::ArrayIrType), while host scalars (e.g., `f32`) implement it in their own
/// universes.
pub trait RoundingOperations<T = <Self as Capability>::Universe>: Capability + Floor<T> + Ceil<T> + Round<T> {}

impl<T, V: Floor<T> + Ceil<T> + Round<T>> RoundingOperations<T> for V {}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{Array, ArrayIrValue, ArrayOperation, ArrayType, DataType, f8e8m0fnu};
    use crate::contexts::EagerContext;
    use crate::differentiation::{DifferentiationError, differentiate_at};
    use crate::interpretation::InterpretableOperation;
    use crate::macros::{
        check_count, check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_transposition, check_operation_type_inference,
    };
    use crate::operations::Sqrt;
    use crate::programs::{EmptyRegionDriver, OperationProvider};
    use crate::tests::{ProjectedMemberOperation, ProjectedMemberType, ProjectedMemberValue};
    use crate::tracing::TracingContext;

    use super::*;

    impl Round for ProjectedMemberValue<0> {
        fn round(&self) -> Result<Self, ProgramError> {
            Ok(self.clone())
        }
    }

    impl OperationProvider<ProjectedMemberType<0>> for RoundOperation<ProjectedMemberType<0>> {
        type Operation = ProjectedMemberOperation<0>;

        fn provide(_request: (), input_types: &[&ProjectedMemberType<0>]) -> Result<Self::Operation, ProgramError> {
            check_count!("input", input_types, 1, ProgramError);
            Ok(ProjectedMemberOperation::Identity)
        }
    }

    #[test]
    fn test_ceil_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = CeilOperation,
            cases = [
                {
                    input_data_types = [DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`ceil` does not support input data type `i32`",
                },
                {
                    input_data_types = [DataType::C64],
                    error = "`ceil` does not support input data type `c64`",
                },
            ],
        );

        check_operation_type_inference!(
            @reject @unreduced,
            operation = CeilOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_ceil_interpretation() -> Result<(), ProgramError> {
        assert_eq!(
            CeilOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(1.5f64)?],
            ),
            Ok(vec![Array::scalar(2.0f64)?]),
        );
        Ok(())
    }

    #[test]
    fn test_ceil_partial_evaluation() -> Result<(), ProgramError> {
        check_operation_partial_evaluation!(
            operation = CeilOperation::new(),
            inputs = [Array::scalar(2.3)?],
            expected = Array::scalar(3.0)?,
        );
        Ok(())
    }

    #[test]
    fn test_ceil_batching() -> Result<(), ProgramError> {
        check_operation_batching!(
            @exact,
            operation = CeilOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -1.5])?)],
                outputs = [(@mapped(axis = 0), Array::vector(vec![1.0, -1.0])?)],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_ceil_differentiation() -> Result<(), DifferentiationError> {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = CeilOperation::new(),
            cases = [{
                primals = [Array::scalar(2.5)?],
                tangents = [Array::scalar(1.0)?],
                primal_outputs = [Array::scalar(3.0)?],
                tangent_outputs = [Array::scalar(0.0)?],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_ceil_differentiation_discontinuity() -> Result<(), DifferentiationError> {
        // The declared derivative stays zero at jumps, where a finite-difference estimate is not applicable.
        assert_eq!(
            differentiate_at(Array::scalar(2.0f64)?).jvp(Array::scalar(1.0f64)?, |input| input.ceil()),
            Ok((Array::scalar(2.0f64)?, Array::scalar(0.0f64)?)),
        );
        Ok(())
    }

    #[test]
    fn test_ceil_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = CeilOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_ceil() -> Result<(), ProgramError> {
        assert_eq!(Array::scalar(2.3f32)?.ceil(), Ok(Array::scalar(3.0f32)?));
        assert_eq!(Array::scalar(bf16::from_f32(2.3))?.ceil(), Ok(Array::scalar(bf16::from_f32(3.0))?));
        assert_eq!(Array::scalar(f16::from_f32(2.3))?.ceil(), Ok(Array::scalar(f16::from_f32(3.0))?));

        // Compare encodings because floating-point equality does not distinguish signed zeros.
        let output = Array::vector(vec![-1.5f64, -0.25, -0.0, 0.0, 1.0, 2.5, 3.5])?.ceil()?;
        assert_eq!(
            output.elements::<f64>()?.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            [-1.0f64, -0.0, -0.0, 0.0, 1.0, 3.0, 4.0].map(f64::to_bits),
        );

        // Both quiet and signaling NaNs remain NaN; their payloads need not be preserved.
        let output = Array::vector(vec![f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)])?.ceil()?;
        let elements = output.elements::<f64>()?;
        assert!(elements[0].is_nan());
        assert!(elements[1].is_nan());
        Ok(())
    }

    #[test]
    fn test_array_ceil_unsigned_float() -> Result<(), ProgramError> {
        // The ceiling is representable even though this format has no zero.
        let input = Array::scalar(f8e8m0fnu::from_f64(0.25)?)?;
        let output = input.ceil()?;
        assert_eq!(output.elements::<f8e8m0fnu>(), Ok(vec![f8e8m0fnu::from_f64(1.0)?]));
        Ok(())
    }

    #[test]
    fn test_ceil_primitives() {
        assert_eq!(Ceil::ceil(&1.25f32), Ok(2.0));
        assert_eq!(Ceil::ceil(&-1.25f64), Ok(-1.0));
    }

    #[test]
    fn test_floor_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = FloorOperation,
            cases = [
                {
                    input_data_types = [DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`floor` does not support input data type `i32`",
                },
                {
                    input_data_types = [DataType::C64],
                    error = "`floor` does not support input data type `c64`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = FloorOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_floor_interpretation() -> Result<(), ProgramError> {
        assert_eq!(
            FloorOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(1.5f64)?],
            ),
            Ok(vec![Array::scalar(1.0f64)?]),
        );
        Ok(())
    }

    #[test]
    fn test_floor_partial_evaluation() -> Result<(), ProgramError> {
        check_operation_partial_evaluation!(
            operation = FloorOperation::new(),
            inputs = [Array::scalar(2.7)?],
            expected = Array::scalar(2.0)?,
        );
        Ok(())
    }

    #[test]
    fn test_floor_batching() -> Result<(), ProgramError> {
        check_operation_batching!(
            @exact,
            operation = FloorOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -1.5])?)],
                outputs = [(@mapped(axis = 0), Array::vector(vec![0.0, -2.0])?)],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_floor_differentiation() -> Result<(), DifferentiationError> {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = FloorOperation::new(),
            cases = [{
                primals = [Array::scalar(-2.5)?],
                tangents = [Array::scalar(1.0)?],
                primal_outputs = [Array::scalar(-3.0)?],
                tangent_outputs = [Array::scalar(0.0)?],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_floor_differentiation_discontinuity() -> Result<(), DifferentiationError> {
        // The declared derivative stays zero at jumps, where a finite-difference estimate is not applicable.
        assert_eq!(
            differentiate_at(Array::scalar(2.0f64)?).jvp(Array::scalar(1.0f64)?, |input| input.floor()),
            Ok((Array::scalar(2.0f64)?, Array::scalar(0.0f64)?)),
        );
        Ok(())
    }

    #[test]
    fn test_floor_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = FloorOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_floor() -> Result<(), ProgramError> {
        assert_eq!(Array::scalar(2.7f32)?.floor(), Ok(Array::scalar(2.0f32)?));
        assert_eq!(Array::scalar(bf16::from_f32(2.7))?.floor(), Ok(Array::scalar(bf16::from_f32(2.0))?));
        assert_eq!(Array::scalar(f16::from_f32(2.7))?.floor(), Ok(Array::scalar(f16::from_f32(2.0))?));

        // Compare encodings because floating-point equality does not distinguish signed zeros.
        let output = Array::vector(vec![-1.5f64, -0.0, 0.0, 0.25, 1.0, 2.5, 3.5])?.floor()?;
        assert_eq!(
            output.elements::<f64>()?.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            [-2.0f64, -0.0, 0.0, 0.0, 1.0, 2.0, 3.0].map(f64::to_bits),
        );

        // Both quiet and signaling NaNs remain NaN; their payloads need not be preserved.
        let output = Array::vector(vec![f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)])?.floor()?;
        let elements = output.elements::<f64>()?;
        assert!(elements[0].is_nan());
        assert!(elements[1].is_nan());
        Ok(())
    }

    #[test]
    fn test_array_floor_unsigned_float() -> Result<(), ProgramError> {
        // Zero has no encoding in this format, so the output is NaN instead of an error.
        let input = Array::scalar(f8e8m0fnu::from_f64(0.25)?)?;
        let output = input.floor()?;
        assert!(output.elements::<f8e8m0fnu>()?[0].is_nan());
        Ok(())
    }

    #[test]
    fn test_floor_primitives() {
        assert_eq!(Floor::floor(&1.75f32), Ok(1.0));
        assert_eq!(Floor::floor(&-1.75f64), Ok(-2.0));
    }

    #[test]
    fn test_round() -> Result<(), ProgramError> {
        let input_type = ArrayType::scalar(DataType::F64);
        let default = RoundOperation::<ArrayType>::provide((), &[&input_type])?;
        let away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
        assert_eq!(default.rounding_method(), RoundingMethod::ToNearestEven);
        assert_eq!(away.rounding_method(), RoundingMethod::AwayFromZero);
        assert_ne!(default, away);
        assert_eq!(away.to_string(), "round [rounding_method=away_from_zero]");
        assert_eq!(format!("{away:?}"), "RoundOperation { rounding_method: AwayFromZero }");

        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input| Ok((input.round()?, input.round_with_method(RoundingMethod::AwayFromZero)?)),
            input_type,
        )?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = round %0
                    %2:f64[] = round [rounding_method=away_from_zero] %0
                in (%1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(Array::scalar(2.5f64)?), Ok((Array::scalar(2.0f64)?, Array::scalar(3.0f64)?)));
        Ok(())
    }

    #[test]
    fn test_round_handwritten_capability() {
        // A handwritten receiver-only implementation supplies ties to even through the provided method.
        let input = ProjectedMemberValue::<0>(7);
        assert_eq!(input.round_with_method(RoundingMethod::ToNearestEven), Ok(input.clone()));
        assert!(matches!(
            input.round_with_method(RoundingMethod::AwayFromZero),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "rounding method `away_from_zero` is unsupported for this value"
        ));
    }

    #[test]
    fn test_round_array_ir_projection() -> Result<(), ProgramError> {
        let input = ArrayIrValue::Array(Array::scalar(2.5f64)?);
        assert_eq!(input.round(), Ok(ArrayIrValue::Array(Array::scalar(2.0f64)?)));
        assert_eq!(
            input.round_with_method(RoundingMethod::AwayFromZero),
            Ok(ArrayIrValue::Array(Array::scalar(3.0f64)?)),
        );
        Ok(())
    }

    #[test]
    fn test_round_custom_provider() -> Result<(), ProgramError> {
        // A family with only a unit provider retains its selected operation for both spellings of ties to even.
        let (_, program) = TracingContext::<ProjectedMemberValue<0>, ProjectedMemberOperation<0>>::trace(
            |input| {
                assert!(matches!(
                    input.round_with_method(RoundingMethod::AwayFromZero),
                    Err(ProgramError::UnsupportedOperation { message })
                        if message == format!(
                            "operation provider `{}` does not support explicit configuration",
                            std::any::type_name::<RoundOperation<ProjectedMemberType<0>>>(),
                        )
                ));
                input.round()?.round_with_method(RoundingMethod::ToNearestEven)
            },
            ProjectedMemberType::<0>,
        )?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:member_0 .
                let %1:member_0 = projected_member %0
                    %2:member_0 = projected_member %1
                in (%2)
            "}
            .trim_end(),
        );
        Ok(())
    }

    #[test]
    fn test_round_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = RoundOperation,
            cases = [
                {
                    input_data_types = [DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`round` does not support input data type `i32`",
                },
                {
                    input_data_types = [DataType::C64],
                    error = "`round` does not support input data type `c64`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = RoundOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_round_interpretation() -> Result<(), ProgramError> {
        assert_eq!(
            RoundOperation::<ArrayType>::new().with_rounding_method(RoundingMethod::AwayFromZero).interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(2.5f64)?],
            ),
            Ok(vec![Array::scalar(3.0f64)?]),
        );
        Ok(())
    }

    #[test]
    fn test_round_partial_evaluation() -> Result<(), ProgramError> {
        check_operation_partial_evaluation!(
            operation = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero),
            inputs = [Array::scalar(2.5)?],
            expected = Array::scalar(3.0)?,
        );
        Ok(())
    }

    #[test]
    fn test_round_batching() -> Result<(), ProgramError> {
        check_operation_batching!(
            @exact,
            operation = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, 1.5])?)],
                outputs = [(@mapped(axis = 0), Array::vector(vec![1.0, 2.0])?)],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_round_differentiation() -> Result<(), DifferentiationError> {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = RoundOperation::new(),
            cases = [{
                primals = [Array::scalar(2.4)?],
                tangents = [Array::scalar(1.0)?],
                primal_outputs = [Array::scalar(2.0)?],
                tangent_outputs = [Array::scalar(0.0)?],
            }],
        );
        Ok(())
    }

    #[test]
    fn test_round_differentiation_discontinuity() -> Result<(), DifferentiationError> {
        // Both tie policies declare zero derivatives at a jump, including for a nonfinite seed.
        let input = Array::scalar(-0.5f64)?;
        let seed = Array::scalar(f64::NAN)?;
        let zero = Array::scalar(0.0f64)?;
        let (_, tangent) = differentiate_at(input.clone()).jvp(seed.clone(), |input| input.round())?;
        assert_eq!(tangent, zero);
        let (_, pullback) =
            differentiate_at(input).vjp(|input| input.round_with_method(RoundingMethod::AwayFromZero))?;
        assert_eq!(pullback.apply_materialized(seed), Ok(zero));
        Ok(())
    }

    #[test]
    fn test_round_differentiation_zero_before_singular_derivative() -> Result<(), Box<dyn std::error::Error>> {
        // sqrt'(0) is singular. Keeping round's derivative structural avoids evaluating 0 / sqrt(0).
        let input_type = ArrayType::new_static(DataType::F32, [2]);
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(|x| x.round()?.sqrt(), input_type)?;
        let zero = Array::vector(vec![0.0f32; 2])?;
        assert_eq!(
            program
                .into_flat_program()
                .jvp()?
                .interpret(vec![zero.clone(), Array::vector(vec![f32::NAN; 2])?])?,
            vec![zero.clone(), zero],
        );
        Ok(())
    }

    #[test]
    fn test_round_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = RoundOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_round() -> Result<(), ProgramError> {
        // Ties resolve toward the nearest even integer.
        assert_eq!(Array::scalar(-2.5f32)?.round()?, Array::scalar(-2.0f32)?);
        assert_eq!(Array::scalar(2.3f64)?.round()?, Array::scalar(2.0f64)?);
        assert_eq!(Array::scalar(bf16::from_f32(2.5))?.round()?, Array::scalar(bf16::from_f32(2.0))?);
        assert_eq!(Array::scalar(f16::from_f32(3.5))?.round()?, Array::scalar(f16::from_f32(4.0))?);

        // Compare encodings because floating-point equality does not distinguish signed zeros.
        let output = Array::vector(vec![-2.5f64, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5])?.round()?;
        assert_eq!(
            output.elements::<f64>()?.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            [-2.0f64, -2.0, -0.0, -0.0, 0.0, 0.0, 2.0, 2.0, 4.0].map(f64::to_bits),
        );

        // Both quiet and signaling NaNs remain NaN; their payloads need not be preserved.
        let output = Array::vector(vec![f64::NAN, f64::from_bits(0x7ff0_0000_0000_0001)])?.round()?;
        let elements = output.elements::<f64>()?;
        assert!(elements[0].is_nan());
        assert!(elements[1].is_nan());
        Ok(())
    }

    #[test]
    fn test_array_round_with_method() -> Result<(), ProgramError> {
        // Exact halfway values go to the integer farther from zero. Their adjacent representable values round
        // to the same integers under either policy, and rounding a tiny negative input retains its zero sign.
        let input = Array::vector(vec![-2.5f64, -0.5, -0.5f64.next_down(), -0.0, 0.5f64.next_down(), 0.5, 2.5])?;
        let output = input.round_with_method(RoundingMethod::AwayFromZero)?.elements::<f64>()?;
        assert_eq!(
            output.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            [-3.0f64, -1.0, -0.0, -0.0, 0.0, 1.0, 3.0].map(f64::to_bits)
        );
        Ok(())
    }

    #[test]
    fn test_array_round_unsigned_float() -> Result<(), ProgramError> {
        // Zero has no encoding in this format, so the output is NaN instead of an error.
        let input = Array::scalar(f8e8m0fnu::from_f64(0.25)?)?;
        let output = input.round()?;
        assert!(output.elements::<f8e8m0fnu>()?[0].is_nan());
        let half = Array::scalar(f8e8m0fnu::from_f64(0.5)?)?;
        assert_eq!(half.round_with_method(RoundingMethod::AwayFromZero), Ok(Array::scalar(f8e8m0fnu::from_f64(1.0)?)?));
        Ok(())
    }

    #[test]
    fn test_round_primitives() {
        assert_eq!(Round::round(&2.5f32), Ok(2.0));
        assert_eq!(Round::round(&3.5f64), Ok(4.0));
        assert_eq!(Round::round_with_method(&-2.5f64, RoundingMethod::AwayFromZero), Ok(-3.0));
    }
}
