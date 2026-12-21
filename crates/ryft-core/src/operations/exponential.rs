//! Operations that compute exponential and logarithmic functions elementwise. Each operation is defined by an
//! [`Operation`](crate::Operation) type (e.g., [`ExpOperation`]) together with a value capability trait (e.g., [`Exp`])
//! whose functions apply it to eager [`Array`](crate::Array)s and traced values alike, so the same code executes
//! immediately or records into a program depending on the value it runs on:
//!
//!   - [`Exp`] and [`Log`] compute the natural exponential and logarithm (i.e., `x ↦ eˣ` and `x ↦ ln(x)`, with the
//!     principal branch of the logarithm for complex values).
//!   - [`ExpM1`] computes `exp(x) - 1` accurately near zero.
//!   - [`Ln1p`] computes `ln(1 + x)` accurately near zero.
//!   - [`LogAddExp`] computes `log(exp(a) + exp(b))` without forming potentially overflowing exponentials.
//!   - [`Logistic`] computes the logistic sigmoid (i.e., `x ↦ 1 / (1 + e^{-x})`).
//!
//! All operations support real floating-point and complex inputs. Complex logarithms use principal branches.
//! Unary operations preserve input metadata. [`LogAddExp`] promotes element types and broadcasts shapes. Its
//! low-precision real inputs use `f32` intermediates before conversion back to the output type. Inputs that carry
//! partial sums over unreduced mesh axes are rejected. These operations are non-linear, so reverse mode
//! differentiation transposes their linearizations.
//!
//! # Examples
//!
//! ```rust
//! # use ryft_core::{Array, Exp, Log, ProgramError};
//! # fn main() -> Result<(), ProgramError> {
//! assert_eq!(Array::scalar(0.0f64)?.exp()?, Array::scalar(1.0)?);
//! assert_eq!(Array::scalar(1.0f64)?.log()?, Array::scalar(0.0)?);
//! # Ok(())
//! # }
//! ```

use crate::arrays::FloatingPointArrayElement;
use crate::differentiation::{
    DifferentiableType, DifferentiationDual, DifferentiationError, ElementwiseDerivativeAlignment,
};
use crate::macros::{
    check_count, define_elementwise_capability, define_elementwise_operation, impl_array_elementwise_operation,
    impl_differentiable_elementwise_operation, impl_differentiable_operation,
};
use crate::operations::arithmetic::{Add, Div, Mul, Neg, Sub};
use crate::operations::comparisons::{Compare, ComparisonDirection};
use crate::operations::complex::{Complex, Real};
use crate::operations::constants::one_like::OneLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::logical::And;
use crate::operations::{Accuracy, Capability};
use crate::programs::{MaybeZero, ProgramError, Type, Typed};

/// Canonical operation name for [`ExpOperation`].
pub const EXP_OPERATION_NAME: &str = "exp";

define_elementwise_operation!(
    @unary @accuracy
    /// [`Operation`](crate::Operation) that computes the elementwise natural exponential of one value (i.e., `x ↦ eˣ`,
    /// the analytic continuation `e^z` on complex inputs) while preserving its array metadata. Only floating-point and
    /// complex inputs are supported, and inputs that still carry partial sums are rejected.
    ExpOperation,
    EXP_OPERATION_NAME,
    Exp,
    exp_with_accuracy,
    check_data_types = [@float],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation! {
    @unary
    ExpOperation,
    jvp<C> where C::Value: Mul {
        |(_, input_tangent) -> output| output.mul(&input_tangent)?
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @unary @accuracy
    /// Represents the ability to compute elementwise natural exponentials. Concrete arrays compute immediately while
    /// context-carrying values apply [`ExpOperation`] through their context.
    Exp,
    /// Computes the natural exponential of each floating-point or complex element. Returns an error if the input types
    /// or metadata are unsupported.
    exp,
    /// Behaves like [`exp`](Self::exp), but requests the provided result [`Accuracy`], which selects among the
    /// implementations of backends that provide several of them. Returns an error if the input types or metadata are
    /// unsupported.
    exp_with_accuracy,
    ExpOperation,
);

impl_array_elementwise_operation!(
    @unary
    Exp,
    exp_with_accuracy(_accuracy),
    operation = "exp",
    inputs = @float,
    checks = [@no_unreduced],
    |input| FloatingPointArrayElement::exp(input),
);

/// Implements [`Exp`] for one host primitive type, which provides one implementation for every requested [`Accuracy`].
macro_rules! impl_exp_for_primitive {
    ($type:ty) => {
        impl Exp for $type {
            #[inline]
            fn exp_with_accuracy(&self, _accuracy: Accuracy) -> Result<Self, ProgramError> {
                Ok(<$type>::exp(*self))
            }
        }
    };
}

impl_exp_for_primitive!(f32);
impl_exp_for_primitive!(f64);

/// Canonical operation name for [`ExpM1Operation`].
pub const EXP_M1_OPERATION_NAME: &str = "exp_m1";

define_elementwise_operation!(
    @unary @accuracy
    /// [`Operation`](crate::Operation) that computes `exp(x) - 1` elementwise while retaining accuracy near zero
    /// and preserving input metadata. Complex inputs use the analytic continuation `exp(z) - 1`, retaining small
    /// real and imaginary components without subtracting one from a rounded complex exponential. Only floating-point
    /// and complex inputs are supported; inputs that carry partial sums are rejected.
    ExpM1Operation,
    EXP_M1_OPERATION_NAME,
    ExpM1,
    exp_m1_with_accuracy,
    check_data_types = [@float],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation! {
    @unary
    ExpM1Operation,
    jvp<C> where C::Value: Exp + Mul {
        // Recompute `exp(x)` from the aligned input: adding one to `exp_m1(x)` would lose the derivative
        // when a sufficiently negative input makes the primal round to exactly minus one.
        |operation, (input, input_tangent)| input.exp_with_accuracy(operation.accuracy())?.mul(&input_tangent)?
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @unary @accuracy
    /// Represents the ability to compute elementwise `exp(input) - 1` accurately near zero. Concrete arrays compute
    /// immediately while context-carrying values apply [`ExpM1Operation`] through their context.
    ExpM1,
    /// Computes `exp(input) - 1` elementwise, retaining accuracy near zero for real and complex inputs. Returns an
    /// error if the input types or metadata are unsupported.
    exp_m1,
    /// Behaves like [`exp_m1`](Self::exp_m1), but requests the provided result [`Accuracy`], which selects among the
    /// implementations of backends that provide several of them. Returns an error if the input types or metadata
    /// are unsupported.
    exp_m1_with_accuracy,
    ExpM1Operation,
);

impl_array_elementwise_operation!(
    @unary
    ExpM1,
    exp_m1_with_accuracy(_accuracy),
    operation = "exp_m1",
    inputs = @float,
    checks = [@no_unreduced],
    |input| FloatingPointArrayElement::exp_m1(input),
);

/// Implements [`ExpM1`] for one host primitive type, which provides one implementation
/// for every requested [`Accuracy`].
macro_rules! impl_exp_m1_for_primitive {
    ($type:ty) => {
        impl ExpM1 for $type {
            #[inline]
            fn exp_m1_with_accuracy(&self, _accuracy: Accuracy) -> Result<Self, ProgramError> {
                Ok(<$type>::exp_m1(*self))
            }
        }
    };
}

impl_exp_m1_for_primitive!(f32);
impl_exp_m1_for_primitive!(f64);

/// Canonical operation name for [`LogOperation`].
pub const LOG_OPERATION_NAME: &str = "log";

define_elementwise_operation!(
    @unary @accuracy
    /// [`Operation`](crate::Operation) that computes the elementwise natural logarithm of one value (i.e., `x ↦ ln(x)`,
    /// the principal branch `ln(z)` on complex inputs) while preserving its array metadata. Only floating-point and
    /// complex inputs are supported, and inputs that still carry partial sums are rejected.
    LogOperation,
    LOG_OPERATION_NAME,
    Log,
    log_with_accuracy,
    check_data_types = [@float],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation! {
    @unary
    LogOperation,
    jvp<C> where C::Value: Div {
        |(input, input_tangent)| input_tangent.div(&input)?
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @unary @accuracy
    /// Represents the ability to compute elementwise natural logarithms. Concrete arrays compute immediately while
    /// context-carrying values apply [`LogOperation`] through their context.
    Log,
    /// Computes the natural logarithm of each element, using the principal branch for complex values. Returns an error
    /// if the input types or metadata are unsupported.
    log,
    /// Behaves like [`log`](Self::log), but requests the provided result [`Accuracy`], which selects among the
    /// implementations of backends that provide several of them. Returns an error if the input types or metadata
    /// are unsupported.
    log_with_accuracy,
    LogOperation,
);

impl_array_elementwise_operation!(
    @unary
    Log,
    log_with_accuracy(_accuracy),
    operation = "log",
    inputs = @float,
    checks = [@no_unreduced],
    |input| FloatingPointArrayElement::log(input),
);

/// Implements [`Log`] for one host primitive type, which provides one implementation for every requested [`Accuracy`].
macro_rules! impl_log_for_primitive {
    ($type:ty) => {
        impl Log for $type {
            #[inline]
            fn log_with_accuracy(&self, _accuracy: Accuracy) -> Result<Self, ProgramError> {
                Ok(<$type>::ln(*self))
            }
        }
    };
}

impl_log_for_primitive!(f32);
impl_log_for_primitive!(f64);

/// Canonical operation name for [`Ln1pOperation`].
pub const LN_1P_OPERATION_NAME: &str = "ln_1p";

define_elementwise_operation!(
    @unary @accuracy
    /// [`Operation`](crate::Operation) that computes `ln(1 + x)` elementwise while retaining accuracy near zero
    /// and preserving input metadata. Real inputs below `-1` produce NaN, and `-1` produces negative infinity,
    /// subject to the output format's representation. Complex inputs use the principal logarithm of `1 + x`,
    /// with a branch cut on the real axis below `-1` and signed imaginary zeros selecting the side of the cut.
    /// Only floating-point and complex inputs are supported; inputs that carry partial sums are rejected.
    Ln1pOperation,
    LN_1P_OPERATION_NAME,
    Ln1p,
    ln_1p_with_accuracy,
    check_data_types = [@float],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation! {
    @unary
    Ln1pOperation,
    jvp<C>
    where
        C::Value: OneLike + Add + Div,
    {
        // `d(ln_1p(x)) = dx / (1 + x)`. The denominator is formed from the aligned input primal so that it carries
        // the tangent's element data type, and `one_like` supplies the one at exactly that type.
        |(input, input_tangent)| input_tangent.div(&input.one_like()?.add(&input)?)?
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @unary @accuracy
    /// Represents the ability to compute elementwise `ln(1 + input)` accurately near zero. Concrete arrays compute
    /// immediately while context-carrying values apply [`Ln1pOperation`] through their context.
    Ln1p,
    /// Computes `ln(1 + input)` elementwise, retaining accuracy near zero and using the principal branch for complex
    /// inputs. Returns an error
    /// if the input types or metadata are unsupported.
    ln_1p,
    /// Behaves like [`ln_1p`](Self::ln_1p), but requests the provided result [`Accuracy`], which selects among the
    /// implementations of backends that provide several of them. Returns an error if the input types or metadata are
    /// unsupported.
    ln_1p_with_accuracy,
    Ln1pOperation,
);

impl_array_elementwise_operation!(
    @unary
    Ln1p,
    ln_1p_with_accuracy(_accuracy),
    operation = "ln_1p",
    inputs = @float,
    checks = [@no_unreduced],
    |input| FloatingPointArrayElement::ln_1p(input),
);

/// Implements [`Ln1p`] for one host primitive type, which provides one implementation for every requested [`Accuracy`].
macro_rules! impl_ln_1p_for_primitive {
    ($type:ty) => {
        impl Ln1p for $type {
            #[inline]
            fn ln_1p_with_accuracy(&self, _accuracy: Accuracy) -> Result<Self, ProgramError> {
                Ok(<$type>::ln_1p(*self))
            }
        }
    };
}

impl_ln_1p_for_primitive!(f32);
impl_ln_1p_for_primitive!(f64);

/// Canonical operation name for [`LogAddExpOperation`].
pub const LOG_ADD_EXP_OPERATION_NAME: &str = "log_add_exp";

define_elementwise_operation!(
    @binary
    /// [`Operation`](crate::Operation) that computes `log(exp(a) + exp(b))` elementwise, promoting element types
    /// and broadcasting shapes. Factoring out the larger input avoids overflow in the intermediate exponentials.
    /// Output overflow still follows the element format's numerical conversion rules.
    ///
    /// Real inputs use `max(a, b) + ln_1p(exp(-abs(a - b)))`. Equal-sign infinities return that infinity, mixed
    /// infinities return positive infinity, and NaNs propagate. `BF16` uses `f64` intermediates to preserve subnormal
    /// tails. Other formats narrower than `f32` use `f32` and round the final output back to their element type.
    ///
    /// Complex inputs factor out the input `p` with the larger real component, as `p + ln_1p(exp(q - p))`, to retain
    /// small corrections. A compensated half-phase difference preserves widely separated phases and resolves nearly
    /// opposite exponentials. The imaginary output lies in `[-π, π]`, reduced through `atan2` when needed. This selects
    /// a principal logarithm branch; derivatives apply away from its cut, and their weights avoid subtracting
    /// imaginary components too. Inputs that carry partial sums are rejected, and reduced-axis markers must agree.
    LogAddExpOperation,
    LOG_ADD_EXP_OPERATION_NAME,
    LogAddExp,
    log_add_exp,
    check_data_types = [@float],
    check_array_types = [@no_unreduced, @same_reduced_axes],
);

impl_differentiable_operation! {
    <T> LogAddExpOperation<T>,
    jvp<C>
    where
        T: Type,
        C::Type: DifferentiableType,
        C::Value: ZeroLike
            + Add
            + Sub
            + Mul
            + Real
            + Complex
            + Exp
            + LogAddExp
            + And
            + Compare<C::Value>
            + Select
            + ElementwiseDerivativeAlignment<C::Type>,
    {
        |_operation, context, _driver, inputs| {
            // The tangent is the sum of the input tangents weighted by exp(x) / (exp(a) + exp(b)).
            check_count!("input", inputs, 2, ProgramError);
            let left = &inputs[0];
            let right = &inputs[1];
            let primal = left.primal().log_add_exp(right.primal())?;
            let target = primal.r#type().tangent()?;
            let has_left_tangent = left.tangent().as_value().is_some();
            let has_right_tangent = right.tangent().as_value().is_some();
            if !has_left_tangent && !has_right_tangent {
                return Ok(vec![DifferentiationDual::new(primal, MaybeZero::Zero(target))?]);
            }

            if target.is_zero_space() {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{}` output type `{}` has no tangent space",
                        LOG_ADD_EXP_OPERATION_NAME,
                        primal.r#type(),
                    ),
                }
                .into());
            }

            let output_primal = primal;
            let primal = context.primal_to_tangent(output_primal.clone())?;

            let left_input = context.primal_to_tangent(left.primal().clone())?.align_tangent(&target, &primal)?;
            let right_input = context.primal_to_tangent(right.primal().clone())?.align_tangent(&target, &primal)?;
            let real = |value: &C::Value| {
                if target.is_complex() { value.real() } else { Ok(value.clone()) }
            };

            // The weights are invariant to a common real offset. Subtract the larger real component before computing
            // the normalization so an input as large as 2^25 in `F32` can still retain the ln(2) correction. When the
            // difference is non-finite, use the original inputs to preserve the exceptional-value conventions below.
            let left_real = real(&left_input)?;
            let right_real = real(&right_input)?;
            let zero = left_real.zero_like()?;
            let difference = left_real.sub(&right_real)?;
            let is_finite = difference.mul(&zero)?.compare(&zero, ComparisonDirection::Equal)?;
            let maximum = left_real.compare(&right_real, ComparisonDirection::GreaterThanOrEqual)?
                .select(&left_real, &right_real)?;
            let shift = is_finite.select(&maximum, &zero)?;
            let shift = if target.is_complex() { shift.complex(&zero)? } else { shift };
            let left_input = left_input.sub(&shift)?;
            let right_input = right_input.sub(&shift)?;
            let normalization = left_input.log_add_exp(&right_input)?;

            // Following JAX, replace positive infinity in each input and in the normalization with zero. In particular,
            // a finite input paired with positive infinity has weight exp(input). The product `x · 0` is NaN exactly
            // when `x` is infinite or NaN, and `x > 0` then keeps only positive infinity. Formats without infinities
            // never produce a NaN there (a saturated finite maximum times zero is zero), so their representable maximum
            // is never mistaken for positive infinity. Building no constants also keeps the rule free of shape-typed
            // fills, which cannot replicate a scalar into a dynamic axis.
            let real_output = real(&normalization)?;
            let replace_infinity = |value: C::Value, component: C::Value| -> Result<C::Value, DifferentiationError> {
                let product = component.mul(&zero)?;
                let is_non_finite = product.compare(&product, ComparisonDirection::NotEqual)?;
                let is_positive = component.compare(&zero, ComparisonDirection::GreaterThan)?;
                let is_positive_infinity = is_non_finite.and(&is_positive)?;

                // A real value is its own component, so the zero it is compared against also replaces it.
                let replacement = if target.is_complex() { value.zero_like()? } else { zero.clone() };
                Ok(is_positive_infinity.select(&replacement, &value)?)
            };

            let output_exponent = replace_infinity(normalization, real_output)?;

            // Subtracting a complex output from a complex input also subtracts their imaginary components, which
            // loses the input's phase when the two differ widely in magnitude. Complex weights therefore split the
            // exponential around the real component `s` of the output, as `exp(input - s) · exp(s - output)`, which
            // is identical in exact arithmetic but only ever subtracts real components. Real weights keep the single
            // exponential.
            let (output_exponent, output_phase) = if target.is_complex() {
                let shift = real(&output_exponent)?;
                let shift = shift.complex(&shift.zero_like()?)?;
                let phase = shift.sub(&output_exponent)?.exp()?;
                (shift, Some(phase))
            } else {
                (output_exponent, None)
            };

            let term = |input: C::Value, tangent: Option<&C::Value>| -> Result<Option<C::Value>, DifferentiationError> {
                let Some(tangent) = tangent else { return Ok(None) };
                let component = real(&input)?;
                let input = replace_infinity(input, component)?;
                let weight = input.sub(&output_exponent)?.exp()?;
                let weight = match &output_phase {
                    Some(phase) => weight.mul(phase)?,
                    None => {
                        // Finite-only `float8` formats encode a negative overflow in the subtraction as NaN. Its
                        // exponential rounds to zero. Unordered inputs still propagate an actual NaN.
                        let negative = input.compare(&output_exponent, ComparisonDirection::LessThan)?;
                        let overflow = weight.compare(&weight, ComparisonDirection::NotEqual)?.and(&negative)?;
                        overflow.select(&zero, &weight)?
                    }
                };
                Ok(Some(weight.mul(&tangent.align_tangent(&target, &primal)?)?))
            };

            let left_term = term(left_input, left.tangent().as_value())?;
            let right_term = term(right_input, right.tangent().as_value())?;
            let tangent = match (left_term, right_term) {
                (Some(left), Some(right)) => MaybeZero::Value(left.add(&right)?),
                (Some(value), None) | (None, Some(value)) => MaybeZero::Value(value),
                (None, None) => MaybeZero::Zero(target),
            };

            Ok(vec![DifferentiationDual::new(output_primal, tangent)?])
        }
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @binary
    /// Represents the ability to compute stable elementwise log-sums of exponentials. Concrete arrays compute
    /// immediately while context-carrying values apply [`LogAddExpOperation`] through their context.
    LogAddExp,
    /// Computes `log(exp(self) + exp(other))` without forming potentially overflowing exponentials, promoting and
    /// broadcasting the inputs. Returns an error if the input types or metadata are unsupported.
    log_add_exp(other),
    LogAddExpOperation,
);

impl_array_elementwise_operation!(
    @binary
    LogAddExp,
    log_add_exp,
    operation = "log_add_exp",
    inputs = @float,
    checks = [@no_unreduced, @same_reduced_axes],
    |left, right| FloatingPointArrayElement::log_add_exp(left, right),
);

/// Implements [`LogAddExp`] for one host primitive type.
macro_rules! impl_log_add_exp_for_primitive {
    ($type:ty) => {
        impl LogAddExp for $type {
            fn log_add_exp(&self, other: &Self) -> Result<Self, ProgramError> {
                let delta = *self - *other;
                Ok(if delta.is_nan() {
                    *self + *other
                } else {
                    <$type>::max(*self, *other) + (-delta.abs()).exp().ln_1p()
                })
            }
        }
    };
}

impl_log_add_exp_for_primitive!(f32);
impl_log_add_exp_for_primitive!(f64);

/// Canonical operation name for [`LogisticOperation`].
pub const LOGISTIC_OPERATION_NAME: &str = "logistic";

define_elementwise_operation!(
    @unary @accuracy
    /// [`Operation`](crate::Operation) that computes the elementwise logistic sigmoid of one value (i.e.,
    /// `x ↦ 1 / (1 + e^{-x})`, the analytic continuation on complex inputs) while preserving its array metadata.
    /// Only floating-point and complex inputs are supported, and inputs that still carry partial sums are rejected.
    LogisticOperation,
    LOGISTIC_OPERATION_NAME,
    Logistic,
    logistic_with_accuracy,
    check_data_types = [@float],
    check_array_types = [@no_unreduced],
);

impl_differentiable_elementwise_operation! {
    @unary
    LogisticOperation,
    jvp<C>
    where
        C::Value: Neg + Mul + Logistic,
    {
        // `logistic(-x)` retains the small complement even when `logistic(x)` rounds to one. Both factors
        // use the tangent's element type, and remain differentiable for higher-order transforms.
        |operation, (input, input_tangent) -> output|
            output.mul(&input.neg()?.logistic_with_accuracy(operation.accuracy())?)?.mul(&input_tangent)?
    },
    transpose = @non_linear,
}

define_elementwise_capability!(
    @unary @accuracy
    /// Represents the ability to compute the elementwise logistic function. Concrete arrays compute immediately while
    /// context-carrying values apply [`LogisticOperation`] through their context.
    Logistic,
    /// Computes `1 / (1 + exp(-input))` elementwise for floating-point or complex values. Returns an error if the input
    /// types or metadata are unsupported.
    logistic,
    /// Behaves like [`logistic`](Self::logistic), but requests the provided result [`Accuracy`], which selects among
    /// the implementations of backends that provide several of them. Returns an error if the input types or metadata
    /// are unsupported.
    logistic_with_accuracy,
    LogisticOperation,
);

impl_array_elementwise_operation!(
    @unary
    Logistic,
    logistic_with_accuracy(_accuracy),
    operation = "logistic",
    inputs = @float,
    checks = [@no_unreduced],
    |input| FloatingPointArrayElement::logistic(input),
);

/// Implements [`Logistic`] for one host primitive type, which provides one implementation for every requested
/// [`Accuracy`].
macro_rules! impl_logistic_for_primitive {
    ($type:ty) => {
        impl Logistic for $type {
            #[inline]
            fn logistic_with_accuracy(&self, _accuracy: Accuracy) -> Result<Self, ProgramError> {
                Ok(if *self >= 0.0 {
                    ((-*self).exp() + 1.0).recip()
                } else {
                    let exponential = <$type>::exp(*self);
                    exponential / (1.0 + exponential)
                })
            }
        }
    };
}

impl_logistic_for_primitive!(f32);
impl_logistic_for_primitive!(f64);

/// Group of the elementwise exponential and logarithmic capabilities [`Exp`], [`ExpM1`], [`Log`], [`Ln1p`],
/// [`LogAddExp`], and [`Logistic`]. It is implemented automatically for every type that implements all of its members.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor and is passed to every member,
/// so that homogeneous array values implement this bundle for [`ArrayType`](crate::ArrayType) and array IR values
/// implement it for [`ArrayIrType`](crate::ArrayIrType), while host scalars (e.g., `f32`) implement it in their own
/// universes.
pub trait ExponentialOperations<T = <Self as Capability>::Universe>:
    Capability + Exp<T> + ExpM1<T> + Log<T> + Ln1p<T> + LogAddExp<T> + Logistic<T>
{
}

impl<T, V: Exp<T> + ExpM1<T> + Log<T> + Ln1p<T> + LogAddExp<T> + Logistic<T>> ExponentialOperations<T> for V {}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use half::{bf16, f16};
    use indoc::indoc;
    use num_complex::Complex as ComplexNumber;
    use pretty_assertions::assert_eq;

    use crate::arrays::{Array, ArrayIrValue, ArrayOperation, ArrayType, DataType, f4e2m1fn, f8e4m3fn, f8e8m0fnu};
    use crate::contexts::EagerContext;
    use crate::differentiation::differentiate_at;
    use crate::interpretation::InterpretableOperation;
    use crate::macros::{
        check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_transposition, check_operation_type_inference,
    };
    use crate::parameters::{Parameterwise, Placeholder};
    use crate::programs::{EmptyRegionDriver, ProgramBuilder, TypeError};

    use super::*;

    #[test]
    fn test_exp() {
        // The default accuracy renders as the bare operation name, and every other accuracy as a bracketed field.
        let operation = ExpOperation::<ArrayType>::new();
        assert_eq!(operation.accuracy(), Accuracy::Default);
        assert_eq!(operation.to_string(), "exp");
        assert_eq!(operation.with_accuracy(Accuracy::Highest).to_string(), "exp [accuracy=highest]");
    }

    #[test]
    fn test_exp_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = ExpOperation,
            cases = [
                {
                    input_data_types = [DataType::C64],
                    output_data_types = [DataType::C64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`exp` does not support input data type `i32`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = ExpOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_exp_interpretation() {
        assert_eq!(
            ExpOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(0.0f64).unwrap()],
            ),
            Ok(vec![Array::scalar(1.0f64).unwrap()]),
        );
    }

    #[test]
    fn test_exp_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = ExpOperation::new(),
            inputs = [Array::scalar(0.7).unwrap()],
            expected = Array::scalar(0.7f64.exp()).unwrap(),
        );
    }

    #[test]
    fn test_exp_batching() {
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = ExpOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -1.0]).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![0.5f64.exp(), (-1.0f64).exp()]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_exp_differentiation() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = ExpOperation::new(),
            cases = [{
                primals = [Array::scalar(0.7).unwrap()],
                tangents = [Array::scalar(3.0).unwrap()],
                primal_outputs = [Array::scalar(0.7f64.exp()).unwrap()],
                tangent_outputs = [Array::scalar(3.0 * 0.7f64.exp()).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = exp %0
                        %3:f64[] = mul %2 %1
                    in (%2, %3)
                "},
            }],
        );
    }

    #[test]
    fn test_exp_differentiation_complex() {
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_eq!(
            differentiate_at(Array::scalar(input).unwrap()).holomorphic().gradient(|input| input.exp().unwrap()),
            Ok(Array::scalar(input.exp()).unwrap()),
        );
    }

    #[test]
    fn test_exp_differentiation_low_precision_uses_widened_tangents() {
        let primal = Array::scalar(f8e8m0fnu::from_f64(2.0).unwrap()).unwrap();
        let input_tangent = Array::scalar(3.0f32).unwrap();
        let (primal_output, tangent) = differentiate_at(primal).jvp(input_tangent, |input| input.exp()).unwrap();

        // The primal keeps its exponent-only encoding: `exp(2) ≈ 7.39` rounds to the nearest representable power of
        // two, `8 = 2^3`, whose biased-exponent encoding is `0x82`.
        assert_eq!(primal_output.r#type().as_ref(), &ArrayType::scalar(DataType::F8E8M0FNU));
        assert_eq!(primal_output.logical_bytes(), vec![0x82]);

        // The tangent is evaluated in its widened `f32` representation.
        assert_eq!(tangent.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_abs_diff_eq!(tangent.elements::<f32>().unwrap()[0], 3.0 * 2.0f32.exp(), epsilon = 1e-6);

        // The widened staged tangent program recomputes the coefficient in the widened differential representation
        // instead of converting the narrower primal output.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F8E8M0FNU));
        let output = builder.add_instruction(ExpOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[], %1:f32[] .
                let %2:f8e8m0fnu[] = exp %0
                    %3:f32[] = convert_element_type [data_type=f32] %0
                    %4:f32[] = exp %3
                    %5:f32[] = mul %4 %1
                in (%2, %5)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_exp_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = ExpOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_exp() {
        // Native and half-precision inputs retain their element types.
        assert_eq!(Array::scalar(0.5f32).unwrap().exp(), Ok(Array::scalar(0.5f32.exp()).unwrap()));
        assert_eq!(Array::scalar(0.5f64).unwrap().exp(), Ok(Array::scalar(0.5f64.exp()).unwrap()));
        assert_eq!(
            Array::scalar(bf16::from_f32(0.5)).unwrap().exp(),
            Ok(Array::scalar(bf16::from_f32(0.5f32.exp())).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(0.5)).unwrap().exp(),
            Ok(Array::scalar(f16::from_f32(0.5f32.exp())).unwrap()),
        );

        // Vectors are exponentiated elementwise.
        assert_eq!(Array::vector(vec![0.0, 1.0]).unwrap().exp(), Ok(Array::vector(vec![1.0, 1.0f64.exp()]).unwrap()),);
    }

    #[test]
    fn test_array_exp_complex() {
        // Complex inputs compute the analytic continuation `e^z`, including Euler's identity `e^{iπ} = -1`.
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_abs_diff_eq!(
            Array::scalar(input).unwrap().exp().unwrap(),
            Array::scalar(input.exp()).unwrap(),
            epsilon = 1e-12,
        );
        assert_abs_diff_eq!(
            Array::scalar(ComplexNumber::new(0.0f64, std::f64::consts::PI)).unwrap().exp().unwrap(),
            Array::scalar(ComplexNumber::new(-1.0f64, 0.0)).unwrap(),
            epsilon = 1e-12,
        );

        // Complex vectors retain both components of every element.
        let values = [ComplexNumber::new(1.0f64, 2.0), ComplexNumber::new(0.5, -1.0)];
        assert_abs_diff_eq!(
            Array::vector(values.to_vec()).unwrap().exp().unwrap(),
            Array::vector(vec![values[0].exp(), values[1].exp()]).unwrap(),
            epsilon = 1e-12,
        );
    }

    #[test]
    fn test_array_exp_low_precision() {
        // Low-precision formats compute through decoded values and re-encode the nearest representable result.
        assert_eq!(
            Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0).unwrap()])
                .unwrap()
                .exp(),
            Ok(Array::vector(vec![f8e4m3fn::from_f64(1.0).unwrap(), f8e4m3fn::from_f64(1.0f64.exp()).unwrap()])
                .unwrap()),
        );
    }

    #[test]
    fn test_exp_primitives() {
        assert_eq!(Exp::exp(&0.0f32), Ok(1.0));
        assert_eq!(Exp::exp(&0.0f64), Ok(1.0));
    }

    #[test]
    fn test_exp_m1() {
        let operation = ExpM1Operation::<ArrayType>::new();
        assert_eq!(operation.accuracy(), Accuracy::Default);
        assert_eq!(operation.to_string(), "exp_m1");
        assert_eq!(operation.with_accuracy(Accuracy::Highest).to_string(), "exp_m1 [accuracy=highest]");
    }

    #[test]
    fn test_exp_m1_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = ExpM1Operation,
            cases = [{
                input_data_types = [DataType::F32],
                output_data_types = [DataType::F32],
            }, {
                input_data_types = [DataType::C128],
                output_data_types = [DataType::C128],
            }, {
                input_data_types = [DataType::I32],
                error = "`exp_m1` does not support input data type `i32`",
            }],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = ExpM1Operation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_exp_m1_interpretation() {
        assert_eq!(
            ExpM1Operation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(1e-20f32).unwrap()],
            ),
            Ok(vec![Array::scalar(1e-20f32).unwrap()]),
        );
    }

    #[test]
    fn test_exp_m1_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = ExpM1Operation::new(),
            inputs = [Array::scalar(0.7).unwrap()],
            expected = Array::scalar(0.7f64.exp_m1()).unwrap(),
        );
    }

    #[test]
    fn test_exp_m1_batching() {
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = ExpM1Operation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -1.0]).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![0.5f64.exp_m1(), (-1.0f64).exp_m1()]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_exp_m1_differentiation() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = ExpM1Operation::new(),
            cases = [{
                primals = [Array::scalar(0.7).unwrap()],
                tangents = [Array::scalar(3.0).unwrap()],
                primal_outputs = [Array::scalar(0.7f64.exp_m1()).unwrap()],
                tangent_outputs = [Array::scalar(3.0 * 0.7f64.exp()).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = exp_m1 %0
                        %3:f64[] = exp %0
                        %4:f64[] = mul %3 %1
                    in (%2, %4)
                "},
            }],
        );
    }

    #[test]
    fn test_exp_m1_differentiation_saturated_and_higher_order() {
        // The rounded primal is exactly minus one, but its derivative remains representable.
        let input = Array::scalar(-20.0f32).unwrap();
        assert_eq!(input.exp_m1(), Ok(Array::scalar(-1.0f32).unwrap()));
        let gradient = differentiate_at(input.clone()).gradient(|input| input.exp_m1()).unwrap();
        assert_eq!(gradient.elements::<f32>(), Ok(vec![(-20.0f32).exp()]));
        let hessian = differentiate_at(input).hessian(|input| input.exp_m1()).unwrap();
        assert_eq!(hessian.values()[0].elements::<f32>(), Ok(vec![(-20.0f32).exp()]));
    }

    #[test]
    fn test_exp_m1_differentiation_complex() {
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_eq!(
            differentiate_at(Array::scalar(input).unwrap()).holomorphic().gradient(|input| input.exp_m1()),
            Ok(Array::scalar(input.exp()).unwrap()),
        );
    }

    #[test]
    fn test_exp_m1_differentiation_low_precision_uses_widened_tangents() {
        let primal = Array::scalar(f8e8m0fnu::from_f64(2.0).unwrap()).unwrap();
        let (output, tangent) =
            differentiate_at(primal).jvp(Array::scalar(3.0f32).unwrap(), |input| input.exp_m1()).unwrap();
        assert_eq!(output.logical_bytes(), vec![0x82]);
        assert_eq!(tangent.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_abs_diff_eq!(tangent.elements::<f32>().unwrap()[0], 3.0 * 2.0f32.exp(), epsilon = 1e-6);

        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F8E8M0FNU));
        let output = builder.add_instruction(ExpM1Operation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[], %1:f32[] .
                let %2:f8e8m0fnu[] = exp_m1 %0
                    %3:f32[] = convert_element_type [data_type=f32] %0
                    %4:f32[] = exp %3
                    %5:f32[] = mul %4 %1
                in (%2, %5)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_exp_m1_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = ExpM1Operation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_exp_m1() {
        assert_eq!(Array::scalar(1e-20f32).unwrap().exp_m1(), Ok(Array::scalar(1e-20f32).unwrap()));
        assert_eq!(Array::scalar(1e-40f64).unwrap().exp_m1(), Ok(Array::scalar(1e-40f64).unwrap()));
        assert_eq!(
            Array::scalar(bf16::from_f32(0.5)).unwrap().exp_m1(),
            Ok(Array::scalar(bf16::from_f32(0.5f32.exp_m1())).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(0.5)).unwrap().exp_m1(),
            Ok(Array::scalar(f16::from_f32(0.5f32.exp_m1())).unwrap()),
        );
        assert_eq!(Array::scalar(f64::NEG_INFINITY).unwrap().exp_m1(), Ok(Array::scalar(-1.0f64).unwrap()));
        assert_eq!(Array::scalar(f64::INFINITY).unwrap().exp_m1(), Ok(Array::scalar(f64::INFINITY).unwrap()));
        assert!(Array::scalar(f64::NAN).unwrap().exp_m1().unwrap().elements::<f64>().unwrap()[0].is_nan());
        assert_eq!(
            Array::scalar(-0.0f64).unwrap().exp_m1().unwrap().elements::<f64>().unwrap()[0].to_bits(),
            (-0.0f64).to_bits(),
        );
        assert_eq!(Array::vector(Vec::<f64>::new()).unwrap().exp_m1(), Ok(Array::vector(Vec::<f64>::new()).unwrap()));
    }

    #[test]
    fn test_array_exp_m1_complex() {
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_abs_diff_eq!(
            Array::scalar(input).unwrap().exp_m1().unwrap(),
            Array::scalar(input.exp() - 1.0).unwrap(),
            epsilon = 1e-12,
        );
        assert_eq!(
            Array::scalar(ComplexNumber::new(1e-20f64, 1e-20)).unwrap().exp_m1(),
            Ok(Array::scalar(ComplexNumber::new(1e-20f64, 1e-20)).unwrap()),
        );
        assert_eq!(
            Array::scalar(ComplexNumber::new(1e-20f32, 1e-20)).unwrap().exp_m1(),
            Ok(Array::scalar(ComplexNumber::new(1e-20f32, 1e-20)).unwrap()),
        );
        let output = Array::scalar(ComplexNumber::new(0.0f64, 1e-10))
            .unwrap()
            .exp_m1()
            .unwrap()
            .elements::<ComplexNumber<f64>>()
            .unwrap()[0];
        assert_abs_diff_eq!(output.re, -5e-21, epsilon = 1e-35);
        assert_eq!(output.im, 1e-10);
    }

    #[test]
    fn test_array_exp_m1_low_precision() {
        assert_eq!(
            Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0).unwrap()])
                .unwrap()
                .exp_m1(),
            Ok(Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0f64.exp_m1()).unwrap()])
                .unwrap()),
        );
    }

    #[test]
    fn test_exp_m1_primitives() {
        assert_eq!(ExpM1::exp_m1(&1e-20f32), Ok(1e-20));
        assert_eq!(ExpM1::exp_m1(&1e-40f64), Ok(1e-40));
    }

    #[test]
    fn test_exp_m1_array_ir_and_parameterwise() {
        assert_eq!(
            ArrayIrValue::Array(Array::scalar(1e-20f32).unwrap()).exp_m1(),
            Ok(ArrayIrValue::Array(Array::scalar(1e-20f32).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap()).exp_m1(),
            Ok(ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap())),
        );
        let inputs = Parameterwise::<Array, _>::from(vec![Array::scalar(1e-20f32).unwrap()]);
        assert_eq!(inputs.exp_m1().map(Parameterwise::into_inner), Ok(vec![Array::scalar(1e-20f32).unwrap()]));
    }

    #[test]
    fn test_log() {
        // The default accuracy renders as the bare operation name, and every other accuracy as a bracketed field.
        let operation = LogOperation::<ArrayType>::new();
        assert_eq!(operation.accuracy(), Accuracy::Default);
        assert_eq!(operation.to_string(), "log");
        assert_eq!(operation.with_accuracy(Accuracy::Highest).to_string(), "log [accuracy=highest]");
    }

    #[test]
    fn test_log_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = LogOperation,
            cases = [
                {
                    input_data_types = [DataType::C64],
                    output_data_types = [DataType::C64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`log` does not support input data type `i32`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = LogOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_log_interpretation() {
        assert_eq!(
            LogOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(1.0f64).unwrap()],
            ),
            Ok(vec![Array::scalar(0.0f64).unwrap()]),
        );
    }

    #[test]
    fn test_log_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = LogOperation::new(),
            inputs = [Array::scalar(0.7).unwrap()],
            expected = Array::scalar(0.7f64.ln()).unwrap(),
        );
    }

    #[test]
    fn test_log_batching() {
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = LogOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, 2.0]).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![0.5f64.ln(), 2.0f64.ln()]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_log_differentiation() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = LogOperation::new(),
            cases = [{
                primals = [Array::scalar(0.7).unwrap()],
                tangents = [Array::scalar(3.0).unwrap()],
                primal_outputs = [Array::scalar(0.7f64.ln()).unwrap()],
                tangent_outputs = [Array::scalar(3.0 / 0.7).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = log %0
                        %3:f64[] = div %1 %0
                    in (%2, %3)
                "},
            }],
        );
    }

    #[test]
    fn test_log_differentiation_complex() {
        // The analytic quotient and the scalar division algorithm may round their intermediate values differently.
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_abs_diff_eq!(
            differentiate_at(Array::scalar(input).unwrap())
                .holomorphic()
                .gradient(|input| input.log().unwrap())
                .unwrap(),
            Array::scalar(ComplexNumber::new(1.0, 0.0) / input).unwrap(),
            epsilon = 1e-15,
        );
    }

    #[test]
    fn test_log_differentiation_low_precision_uses_widened_tangents() {
        let primal = Array::scalar(f8e8m0fnu::from_f64(2.0).unwrap()).unwrap();
        let input_tangent = Array::scalar(3.0f32).unwrap();
        let (_, tangent) = differentiate_at(primal).jvp(input_tangent, |input| input.log()).unwrap();
        assert_eq!(tangent, Array::scalar(1.5f32).unwrap());

        // The widened staged tangent program divides by the input converted to the widened differential representation.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F8E8M0FNU));
        let output = builder.add_instruction(LogOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[], %1:f32[] .
                let %2:f8e8m0fnu[] = log %0
                    %3:f32[] = convert_element_type [data_type=f32] %0
                    %4:f32[] = div %1 %3
                in (%2, %4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_log_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = LogOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_log() {
        // Native and half-precision inputs retain their element types.
        assert_eq!(Array::scalar(0.5f32).unwrap().log(), Ok(Array::scalar(0.5f32.ln()).unwrap()));
        assert_eq!(Array::scalar(0.5f64).unwrap().log(), Ok(Array::scalar(0.5f64.ln()).unwrap()));
        assert_eq!(
            Array::scalar(bf16::from_f32(0.5)).unwrap().log(),
            Ok(Array::scalar(bf16::from_f32(0.5f32.ln())).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(0.5)).unwrap().log(),
            Ok(Array::scalar(f16::from_f32(0.5f32.ln())).unwrap()),
        );

        // Vectors take logarithms elementwise.
        assert_eq!(
            Array::vector(vec![1.0, std::f64::consts::E]).unwrap().log(),
            Ok(Array::vector(vec![0.0, 1.0]).unwrap()),
        );

        // The boundary of the real domain maps to negative infinity, and negative inputs have no real logarithm.
        assert_eq!(Array::scalar(0.0f64).unwrap().log(), Ok(Array::scalar(f64::NEG_INFINITY).unwrap()));
        assert!(Array::scalar(-1.0f64).unwrap().log().unwrap().elements::<f64>().unwrap()[0].is_nan());
    }

    #[test]
    fn test_array_log_complex() {
        // Complex inputs use the principal branch, which maps the negative real axis to `ln|x| + iπ`.
        let input = ComplexNumber::new(0.7f64, -0.3);
        assert_abs_diff_eq!(
            Array::scalar(input).unwrap().log().unwrap(),
            Array::scalar(input.ln()).unwrap(),
            epsilon = 1e-12,
        );
        assert_abs_diff_eq!(
            Array::scalar(ComplexNumber::new(-1.0f64, 0.0)).unwrap().log().unwrap(),
            Array::scalar(ComplexNumber::new(0.0f64, std::f64::consts::PI)).unwrap(),
            epsilon = 1e-12,
        );

        // Complex vectors retain both components of every element.
        let values = [ComplexNumber::new(1.0f64, 2.0), ComplexNumber::new(0.5, -1.0)];
        assert_abs_diff_eq!(
            Array::vector(values.to_vec()).unwrap().log().unwrap(),
            Array::vector(vec![values[0].ln(), values[1].ln()]).unwrap(),
            epsilon = 1e-12,
        );
    }

    #[test]
    fn test_array_log_low_precision() {
        // Low-precision formats compute through decoded values and re-encode the nearest representable result.
        assert_eq!(
            Array::vector(vec![f8e4m3fn::from_f64(1.0).unwrap(), f8e4m3fn::from_f64(2.0).unwrap()])
                .unwrap()
                .log(),
            Ok(Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(2.0f64.ln()).unwrap()])
                .unwrap()),
        );
    }

    #[test]
    fn test_log_primitives() {
        assert_eq!(Log::log(&1.0f32), Ok(0.0));
        assert_eq!(Log::log(&1.0f64), Ok(0.0));
    }

    #[test]
    fn test_ln_1p() {
        // The default accuracy renders as the bare operation name, and every other accuracy as a bracketed field.
        let operation = Ln1pOperation::<ArrayType>::new();
        assert_eq!(operation.accuracy(), Accuracy::Default);
        assert_eq!(operation.to_string(), "ln_1p");
        assert_eq!(operation.with_accuracy(Accuracy::Highest).to_string(), "ln_1p [accuracy=highest]");
    }

    #[test]
    fn test_ln_1p_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = Ln1pOperation,
            cases = [
                {
                    input_data_types = [DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::C64],
                    output_data_types = [DataType::C64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`ln_1p` does not support input data type `i32`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = Ln1pOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_ln_1p_interpretation() {
        assert_eq!(
            Ln1pOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(0.0f64).unwrap()],
            ),
            Ok(vec![Array::scalar(0.0f64).unwrap()]),
        );
    }

    #[test]
    fn test_ln_1p_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = Ln1pOperation::new(),
            inputs = [Array::scalar(0.7).unwrap()],
            expected = Array::scalar(0.7f64.ln_1p()).unwrap(),
        );
    }

    #[test]
    fn test_ln_1p_batching() {
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = Ln1pOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -0.5]).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![0.5f64.ln_1p(), (-0.5f64).ln_1p()]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_ln_1p_differentiation() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = Ln1pOperation::new(),
            cases = [{
                primals = [Array::scalar(0.7).unwrap()],
                tangents = [Array::scalar(3.0).unwrap()],
                primal_outputs = [Array::scalar(0.7f64.ln_1p()).unwrap()],
                tangent_outputs = [Array::scalar(3.0 / 1.7).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = ln_1p %0
                        %3:f64[] = one_like %0
                        %4:f64[] = add %3 %0
                        %5:f64[] = div %1 %4
                    in (%2, %5)
                "},
            }],
        );
    }

    #[test]
    fn test_ln_1p_differentiation_complex() {
        // The derivative is `1 / (1 + z)`, which is `(0.6, -0.2)` at `z = 0.5 + 0.5i`.
        let input = ComplexNumber::new(0.5f64, 0.5);
        assert_abs_diff_eq!(
            differentiate_at(Array::scalar(input).unwrap())
                .holomorphic()
                .gradient(|input| input.ln_1p())
                .unwrap(),
            Array::scalar(ComplexNumber::new(0.6, -0.2)).unwrap(),
            epsilon = 1e-15,
        );
    }

    #[test]
    fn test_ln_1p_differentiation_low_precision_uses_widened_tangents() {
        let primal = Array::scalar(f8e8m0fnu::from_f64(2.0).unwrap()).unwrap();
        let input_tangent = Array::scalar(3.0f32).unwrap();
        let (_, tangent) = differentiate_at(primal).jvp(input_tangent, |input| input.ln_1p()).unwrap();
        assert_eq!(tangent, Array::scalar(1.0f32).unwrap());

        // The widened staged tangent program forms `1 + x` from the input converted to the widened differential
        // representation.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F8E8M0FNU));
        let output = builder.add_instruction(Ln1pOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[], %1:f32[] .
                let %2:f8e8m0fnu[] = ln_1p %0
                    %3:f32[] = convert_element_type [data_type=f32] %0
                    %4:f32[] = one_like %3
                    %5:f32[] = add %4 %3
                    %6:f32[] = div %1 %5
                in (%2, %6)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_ln_1p_differentiation_unrepresentable_tangent() {
        // The primal saturates to the finite minimum, but a live zero tangent requires an unrepresentable NaN.
        assert_eq!(
            differentiate_at(Array::scalar(f4e2m1fn::from_f64(-1.0).unwrap()).unwrap())
                .jvp(Array::scalar(f4e2m1fn::from_f64(0.0).unwrap()).unwrap(), |input| input.ln_1p()),
            Err(DifferentiationError::Program(TypeError::invalid("data type `f4e2m1fn` cannot represent NaN").into())),
        );
    }

    #[test]
    fn test_ln_1p_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = Ln1pOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_ln_1p() {
        // Native and half-precision inputs retain their element types.
        assert_eq!(Array::scalar(0.5f32).unwrap().ln_1p(), Ok(Array::scalar(0.5f32.ln_1p()).unwrap()));
        assert_eq!(Array::scalar(0.5f64).unwrap().ln_1p(), Ok(Array::scalar(0.5f64.ln_1p()).unwrap()));
        assert_eq!(
            Array::scalar(bf16::from_f32(0.5)).unwrap().ln_1p(),
            Ok(Array::scalar(bf16::from_f32(0.5f32.ln_1p())).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(0.5)).unwrap().ln_1p(),
            Ok(Array::scalar(f16::from_f32(0.5f32.ln_1p())).unwrap()),
        );

        // The fixed point and the boundary values of the real domain.
        assert_eq!(Array::scalar(0.0f64).unwrap().ln_1p(), Ok(Array::scalar(0.0f64).unwrap()));
        assert_eq!(Array::scalar(-1.0f64).unwrap().ln_1p(), Ok(Array::scalar(f64::NEG_INFINITY).unwrap()));
        assert!(Array::scalar(-2.0f64).unwrap().ln_1p().unwrap().elements::<f64>().unwrap()[0].is_nan());

        // This input is lost by forming `1 + x`, but its logarithm rounds back to `x` itself.
        assert_eq!(Array::scalar(1e-20f64).unwrap().ln_1p(), Ok(Array::scalar(1e-20f64).unwrap()));
    }

    #[test]
    fn test_array_ln_1p_complex() {
        // Complex inputs use the principal logarithm of `1 + z`.
        assert_abs_diff_eq!(
            Array::scalar(ComplexNumber::new(0.0f64, 1.0)).unwrap().ln_1p().unwrap(),
            Array::scalar(ComplexNumber::new(std::f64::consts::LN_2 / 2.0, std::f64::consts::FRAC_PI_4)).unwrap(),
            epsilon = 1e-15,
        );

        // On the branch cut below `-1`, the sign of the imaginary zero selects the side of the cut.
        assert_abs_diff_eq!(
            Array::scalar(ComplexNumber::new(-2.0f64, 0.0)).unwrap().ln_1p().unwrap(),
            Array::scalar(ComplexNumber::new(0.0f64, std::f64::consts::PI)).unwrap(),
            epsilon = 1e-15,
        );
        assert_abs_diff_eq!(
            Array::scalar(ComplexNumber::new(-2.0f64, -0.0)).unwrap().ln_1p().unwrap(),
            Array::scalar(ComplexNumber::new(0.0f64, -std::f64::consts::PI)).unwrap(),
            epsilon = 1e-15,
        );
    }

    #[test]
    fn test_array_ln_1p_low_precision() {
        // Low-precision formats compute through decoded values and re-encode the nearest representable result.
        assert_eq!(
            Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0).unwrap()])
                .unwrap()
                .ln_1p(),
            Ok(Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0f64.ln_1p()).unwrap()])
                .unwrap()),
        );
    }

    #[test]
    fn test_ln_1p_primitives() {
        assert_eq!(Ln1p::ln_1p(&0.0f64), Ok(0.0));
        assert_eq!(Ln1p::ln_1p(&0.0f32), Ok(0.0));
    }

    #[test]
    fn test_log_add_exp_type_inference() {
        check_operation_type_inference!(
            @elementwise @binary,
            operation = LogAddExpOperation,
            cases = [
                {
                    input_data_types = [DataType::F32, DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::C64, DataType::C64],
                    output_data_types = [DataType::C64],
                },
                {
                    input_data_types = [DataType::I32, DataType::F32],
                    error = "`log_add_exp` does not support input data type `i32`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = LogAddExpOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],
        );
        check_operation_type_inference!(
            @reject @mismatched_reduced,
            operation = LogAddExpOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_log_add_exp_interpretation() {
        assert_eq!(
            LogAddExpOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(0.0f64).unwrap(), Array::scalar(f64::NEG_INFINITY).unwrap()],
            ),
            Ok(vec![Array::scalar(0.0f64).unwrap()]),
        );
    }

    #[test]
    fn test_log_add_exp_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = LogAddExpOperation::new(),
            inputs = [Array::scalar(0.0f64).unwrap(), Array::scalar(0.0f64).unwrap()],
            expected = Array::scalar(std::f64::consts::LN_2).unwrap(),
        );
    }

    #[test]
    fn test_log_add_exp_batching() {
        // Each batch item is `max(a, b) + ln_1p(exp(-|a - b|))` against the replicated input.
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = LogAddExpOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [
                    (@mapped(axis = 0), Array::vector(vec![0.5, -1.0]).unwrap()),
                    (@replicated, Array::scalar(2.0).unwrap()),
                ],
                outputs = [(
                    @mapped(axis = 0),
                    Array::vector(vec![2.0 + (-1.5f64).exp().ln_1p(), 2.0 + (-3.0f64).exp().ln_1p()]).unwrap(),
                )],
            }],
        );
    }

    #[test]
    fn test_log_add_exp_differentiation() -> Result<(), DifferentiationError> {
        // The tangent is the softmax-weighted combination of the input tangents.
        let (left, right) = (0.7f64, -0.3f64);
        let (left_tangent, right_tangent) = (0.4f64, -0.2f64);
        let output = left + (right - left).exp().ln_1p();
        let tangent = (left - output).exp() * left_tangent + (right - output).exp() * right_tangent;
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = LogAddExpOperation::new(),
            cases = [{
                primals = [Array::scalar(left)?, Array::scalar(right)?],
                tangents = [Array::scalar(left_tangent)?, Array::scalar(right_tangent)?],
                primal_outputs = [Array::scalar(output)?],
                tangent_outputs = [Array::scalar(tangent)?],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                    let %4:f64[] = log_add_exp %0 %1
                        %5:f64[] = zero [type=f64[]]
                        %6:f64[] = sub %0 %1
                        %7:f64[] = mul %6 %5
                        %8:bool[] = compare [direction=Equal] %7 %5
                        %9:bool[] = compare [direction=GreaterThanOrEqual] %0 %1
                        %10:f64[] = select %9 %0 %1
                        %11:f64[] = select %8 %10 %5
                        %12:f64[] = sub %0 %11
                        %13:f64[] = sub %1 %11
                        %14:f64[] = log_add_exp %12 %13
                        %15:f64[] = mul %14 %5
                        %16:bool[] = compare [direction=NotEqual] %15 %15
                        %17:bool[] = compare [direction=GreaterThan] %14 %5
                        %18:bool[] = and %16 %17
                        %19:f64[] = select %18 %5 %14
                        %20:f64[] = mul %12 %5
                        %21:bool[] = compare [direction=NotEqual] %20 %20
                        %22:bool[] = compare [direction=GreaterThan] %12 %5
                        %23:bool[] = and %21 %22
                        %24:f64[] = select %23 %5 %12
                        %25:f64[] = sub %24 %19
                        %26:f64[] = exp %25
                        %27:bool[] = compare [direction=LessThan] %24 %19
                        %28:bool[] = compare [direction=NotEqual] %26 %26
                        %29:bool[] = and %28 %27
                        %30:f64[] = select %29 %5 %26
                        %31:f64[] = mul %30 %2
                        %32:f64[] = mul %13 %5
                        %33:bool[] = compare [direction=NotEqual] %32 %32
                        %34:bool[] = compare [direction=GreaterThan] %13 %5
                        %35:bool[] = and %33 %34
                        %36:f64[] = select %35 %5 %13
                        %37:f64[] = sub %36 %19
                        %38:f64[] = exp %37
                        %39:bool[] = compare [direction=LessThan] %36 %19
                        %40:bool[] = compare [direction=NotEqual] %38 %38
                        %41:bool[] = and %40 %39
                        %42:f64[] = select %41 %5 %38
                        %43:f64[] = mul %42 %3
                        %44:f64[] = add %31 %43
                    in (%4, %44)
                "},
            }],
        );
        Ok(())
    }

    #[test]
    fn test_log_add_exp_differentiation_large_common_offset() -> Result<(), DifferentiationError> {
        // The primal rounds to the common input, but each partial derivative remains one half.
        let input = Array::scalar(-1e20f64)?;
        assert_eq!(
            differentiate_at((input.clone(), input)).gradient(|(left, right)| left.log_add_exp(&right)),
            Ok((Array::scalar(0.5f64)?, Array::scalar(0.5f64)?)),
        );

        // This one-unit difference remains representable even though the correction to the larger input does not.
        let left = Array::scalar(16_777_216.0f32)?;
        let right = Array::scalar(16_777_215.0f32)?;
        let (left_weight, right_weight) =
            differentiate_at((left, right)).gradient(|(left, right)| left.log_add_exp(&right))?;
        assert_abs_diff_eq!(left_weight.elements::<f32>()?[0], 0.7310586, epsilon = f32::EPSILON);
        assert_abs_diff_eq!(right_weight.elements::<f32>()?[0], 0.26894143, epsilon = f32::EPSILON);
        Ok(())
    }

    #[test]
    fn test_log_add_exp_differentiation_exceptional_tangents() -> Result<(), DifferentiationError> {
        // These results are conventions of the differentiation rule rather than mathematical extensions of the
        // primal, so they are pinned exactly. They follow from replacing only *positive* infinity with zero before
        // the weight subtraction, exactly as JAX's `_logaddexp_jvp` does.
        let tangents = (Array::scalar(2.0)?, Array::scalar(3.0)?);

        // Both weights become `exp(0 - 0) = 1`, so the tangents simply add.
        assert_eq!(
            differentiate_at((Array::scalar(f64::INFINITY)?, Array::scalar(f64::INFINITY)?))
                .jvp(tangents.clone(), |(left, right)| left.log_add_exp(&right))
                .map(|(_, tangent)| tangent),
            Ok(Array::scalar(5.0)?),
        );

        // Negative infinity is not replaced, so both weights are `exp(-∞ - -∞) = exp(NaN)`.
        let (_, tangent) = differentiate_at((Array::scalar(f64::NEG_INFINITY)?, Array::scalar(f64::NEG_INFINITY)?))
            .jvp(tangents.clone(), |(left, right)| left.log_add_exp(&right))?;
        assert!(tangent.elements::<f64>()?[0].is_nan());

        // The replaced `+∞` output makes the finite input's weight `exp(a)` instead of zero.
        assert_eq!(
            differentiate_at((Array::scalar(1.0)?, Array::scalar(f64::INFINITY)?))
                .jvp(tangents.clone(), |(left, right)| left.log_add_exp(&right))
                .map(|(_, tangent)| tangent),
            Ok(Array::scalar(1.0f64.exp() * 2.0 + 3.0)?),
        );

        // A `-∞` input contributes nothing, so the finite input carries the whole tangent.
        assert_eq!(
            differentiate_at((Array::scalar(1.0)?, Array::scalar(f64::NEG_INFINITY)?))
                .jvp(tangents.clone(), |(left, right)| left.log_add_exp(&right))
                .map(|(_, tangent)| tangent),
            Ok(Array::scalar(2.0)?),
        );

        // A NaN input propagates through both the primal and the weights, whichever side it is on.
        let (_, tangent) = differentiate_at((Array::scalar(f64::NAN)?, Array::scalar(1.0)?))
            .jvp(tangents.clone(), |(left, right)| left.log_add_exp(&right))?;
        assert!(tangent.elements::<f64>()?[0].is_nan());
        let (_, tangent) = differentiate_at((Array::scalar(1.0)?, Array::scalar(f64::NAN)?))
            .jvp(tangents, |(left, right)| left.log_add_exp(&right))?;
        assert!(tangent.elements::<f64>()?[0].is_nan());
        Ok(())
    }

    #[test]
    fn test_log_add_exp_differentiation_finite_maximum() -> Result<(), DifferentiationError> {
        // Infinity literals saturate in this format, so its finite maximum must retain the finite-input derivative.
        let left = Array::scalar(f4e2m1fn::from_f64(6.0)?)?;
        let right = Array::scalar(f4e2m1fn::from_f64(0.0)?)?;
        let tangent = Array::scalar(f4e2m1fn::from_f64(1.0)?)?;
        assert_eq!(
            differentiate_at((left.clone(), right.clone()))
                .jvp((right.clone(), tangent), |(left, right)| left.log_add_exp(&right)),
            Ok((left, right)),
        );

        // The difference of opposite extrema overflows to NaN in `F8E4M3FN`, but their weights round to zero and one.
        assert_eq!(
            differentiate_at((Array::scalar(f8e4m3fn::MIN)?, Array::scalar(f8e4m3fn::MAX)?))
                .gradient(|(left, right)| left.log_add_exp(&right)),
            Ok((Array::scalar(f8e4m3fn::from_f64(0.0)?)?, Array::scalar(f8e4m3fn::from_f64(1.0)?)?)),
        );
        Ok(())
    }

    #[test]
    fn test_log_add_exp_differentiation_low_precision_uses_widened_tangents() -> Result<(), DifferentiationError> {
        // The tangent of the left input is weighted by `exp(a - log_add_exp(a, b)) = 1 / (1 + exp(b - a))`,
        // evaluated in the widened `f32` representation.
        let left = Array::scalar(f8e8m0fnu::from_f64(1.0)?)?;
        let right = Array::scalar(f8e8m0fnu::from_f64(0.5)?)?;
        let (output, tangent) = differentiate_at((left.clone(), right))
            .jvp((Array::scalar(1.0f32)?, Array::scalar(0.0f32)?), |(left, right)| left.log_add_exp(&right))?;
        assert_eq!(output, left);
        assert_abs_diff_eq!(tangent.elements::<f32>()?[0], 1.0 / (1.0 + (-0.5f32).exp()), epsilon = 1e-7);
        Ok(())
    }

    #[test]
    fn test_log_add_exp_differentiation_complex() -> Result<(), DifferentiationError> {
        // Equal complex inputs each have weight one half, even when the real component absorbs the ln(2) correction.
        let input = Array::scalar(ComplexNumber::new(1e20f64, 0.5))?;
        let zero = Array::scalar(ComplexNumber::new(0.0f64, 0.0))?;
        let two = Array::scalar(ComplexNumber::new(2.0f64, 0.0))?;
        let (output, tangent) =
            differentiate_at((input.clone(), input)).jvp((two, zero), |(left, right)| left.log_add_exp(&right))?;
        assert_abs_diff_eq!(output, Array::scalar(ComplexNumber::new(1e20f64, 0.5))?, epsilon = 1e-15);
        assert_abs_diff_eq!(tangent, Array::scalar(ComplexNumber::new(1.0, 0.0))?, epsilon = 1e-15);

        // Inputs whose imaginary components differ widely in magnitude keep both phases in the output and in the
        // coefficients, which are the softmax weights of their exponentials. Subtracting `1e16` from `1` would round
        // to a multiple of two and shift the smaller input's phase by a full radian.
        let first = ComplexNumber::new(0.0f64, 1e16);
        let second = ComplexNumber::new(-1.0f64, 1.0);
        let total = first.exp() + second.exp();
        let (output, tangent) = differentiate_at((Array::scalar(first)?, Array::scalar(second)?)).jvp(
            (Array::scalar(ComplexNumber::new(0.0f64, 0.0))?, Array::scalar(ComplexNumber::new(1.0, 0.0))?),
            |(left, right)| left.log_add_exp(&right),
        )?;
        assert_abs_diff_eq!(output, Array::scalar(total.ln())?, epsilon = 1e-15);
        assert_abs_diff_eq!(tangent, Array::scalar(second.exp() / total)?, epsilon = 1e-15);
        Ok(())
    }

    #[test]
    fn test_log_add_exp_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = LogAddExpOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_log_add_exp() {
        // Native and half-precision inputs retain their element types.
        let expected = 2.0 + (-1.0f64).exp().ln_1p();
        assert_eq!(
            Array::scalar(1.0f64).unwrap().log_add_exp(&Array::scalar(2.0f64).unwrap()),
            Ok(Array::scalar(expected).unwrap()),
        );
        assert_eq!(
            Array::scalar(1.0f32).unwrap().log_add_exp(&Array::scalar(2.0f32).unwrap()),
            Ok(Array::scalar(2.0f32 + (-1.0f32).exp().ln_1p()).unwrap()),
        );
        assert_eq!(
            Array::scalar(bf16::from_f32(1.0))
                .unwrap()
                .log_add_exp(&Array::scalar(bf16::from_f32(2.0)).unwrap()),
            Ok(Array::scalar(bf16::from_f32(2.0f32 + (-1.0f32).exp().ln_1p())).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(1.0)).unwrap().log_add_exp(&Array::scalar(f16::from_f32(2.0)).unwrap()),
            Ok(Array::scalar(f16::from_f32(2.0f32 + (-1.0f32).exp().ln_1p())).unwrap()),
        );

        // The operation is symmetric, and two equal inputs add exactly `log(2)`.
        assert_eq!(
            Array::scalar(2.0f64).unwrap().log_add_exp(&Array::scalar(1.0f64).unwrap()),
            Ok(Array::scalar(expected).unwrap()),
        );
        assert_eq!(
            Array::scalar(0.0f64).unwrap().log_add_exp(&Array::scalar(0.0f64).unwrap()),
            Ok(Array::scalar(std::f64::consts::LN_2).unwrap()),
        );

        // The reason the primitive exists: neither exponential is ever formed, so inputs far outside the range of
        // `exp` still produce the exact shifted result instead of infinity.
        assert_eq!(
            Array::scalar(1000.0f64).unwrap().log_add_exp(&Array::scalar(1000.0f64).unwrap()),
            Ok(Array::scalar(1000.0 + std::f64::consts::LN_2).unwrap()),
        );
        assert!((1000.0f64.exp() + 1000.0f64.exp()).ln().is_infinite());

        // The pinned exceptional values: same-sign infinities saturate, mixed infinities return positive infinity,
        // an infinite input dominates a finite one, and NaN propagates from either input.
        assert_eq!(
            Array::scalar(f64::INFINITY).unwrap().log_add_exp(&Array::scalar(f64::INFINITY).unwrap()),
            Ok(Array::scalar(f64::INFINITY).unwrap()),
        );
        assert_eq!(
            Array::scalar(f64::NEG_INFINITY).unwrap().log_add_exp(&Array::scalar(f64::NEG_INFINITY).unwrap()),
            Ok(Array::scalar(f64::NEG_INFINITY).unwrap()),
        );
        assert_eq!(
            Array::scalar(f64::INFINITY).unwrap().log_add_exp(&Array::scalar(f64::NEG_INFINITY).unwrap()),
            Ok(Array::scalar(f64::INFINITY).unwrap()),
        );
        assert_eq!(
            Array::scalar(f64::NEG_INFINITY).unwrap().log_add_exp(&Array::scalar(f64::INFINITY).unwrap()),
            Ok(Array::scalar(f64::INFINITY).unwrap()),
        );
        assert_eq!(
            Array::scalar(1.0f64).unwrap().log_add_exp(&Array::scalar(f64::INFINITY).unwrap()),
            Ok(Array::scalar(f64::INFINITY).unwrap()),
        );
        assert_eq!(
            Array::scalar(1.0f64).unwrap().log_add_exp(&Array::scalar(f64::NEG_INFINITY).unwrap()),
            Ok(Array::scalar(1.0f64).unwrap()),
        );
        let output = Array::scalar(f64::NAN).unwrap().log_add_exp(&Array::scalar(1.0f64).unwrap()).unwrap();
        assert!(output.elements::<f64>().unwrap()[0].is_nan());
        let output = Array::scalar(1.0f64).unwrap().log_add_exp(&Array::scalar(f64::NAN).unwrap()).unwrap();
        assert!(output.elements::<f64>().unwrap()[0].is_nan());
    }

    #[test]
    fn test_array_log_add_exp_complex() {
        // Complex outputs wrap their imaginary part into `[-π, π]`.
        let input = Array::scalar(ComplexNumber::new(1.0f64, 4.0)).unwrap();
        assert_abs_diff_eq!(
            input.log_add_exp(&input).unwrap(),
            Array::scalar(ComplexNumber::new(1.0 + std::f64::consts::LN_2, 4.0 - std::f64::consts::TAU)).unwrap(),
            epsilon = 1e-15,
        );
    }

    #[test]
    fn test_array_log_add_exp_low_precision() {
        // Low-precision formats compute through `f32` intermediates and round only the final output.
        let zero = Array::scalar(f8e4m3fn::from_f64(0.0).unwrap()).unwrap();
        assert_eq!(
            zero.log_add_exp(&zero),
            Ok(Array::scalar(f8e4m3fn::from_f64(f64::from(std::f32::consts::LN_2)).unwrap()).unwrap()),
        );
    }

    #[test]
    fn test_log_add_exp_primitives() {
        assert_eq!(LogAddExp::log_add_exp(&0.0f64, &0.0), Ok(std::f64::consts::LN_2));
        assert_eq!(LogAddExp::log_add_exp(&0.0f32, &0.0), Ok(std::f32::consts::LN_2));
    }

    #[test]
    fn test_logistic() {
        // The default accuracy renders as the bare operation name, and every other accuracy as a bracketed field.
        let operation = LogisticOperation::<ArrayType>::new();
        assert_eq!(operation.accuracy(), Accuracy::Default);
        assert_eq!(operation.to_string(), "logistic");
        assert_eq!(operation.with_accuracy(Accuracy::Highest).to_string(), "logistic [accuracy=highest]");
    }

    #[test]
    fn test_logistic_type_inference() {
        check_operation_type_inference!(
            @elementwise @unary,
            operation = LogisticOperation,
            cases = [
                {
                    input_data_types = [DataType::C64],
                    output_data_types = [DataType::C64],
                },
                {
                    input_data_types = [DataType::I32],
                    error = "`logistic` does not support input data type `i32`",
                },
            ],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = LogisticOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_logistic_interpretation() {
        assert_eq!(
            LogisticOperation::<ArrayType>::new().interpret(
                &EagerContext::<Array>::new(),
                &EmptyRegionDriver,
                &[Array::scalar(0.0f64).unwrap()],
            ),
            Ok(vec![Array::scalar(0.5f64).unwrap()]),
        );
    }

    #[test]
    fn test_logistic_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = LogisticOperation::new(),
            inputs = [Array::scalar(0.7).unwrap()],
            expected = Array::scalar(1.0 / (1.0 + (-0.7f64).exp())).unwrap(),
        );
    }

    #[test]
    fn test_logistic_batching() {
        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = LogisticOperation::new(),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::vector(vec![0.5, -1.0]).unwrap())],
                outputs = [(
                    @mapped(axis = 0),
                    Array::vector(vec![1.0 / (1.0 + (-0.5f64).exp()), 1.0 / (1.0 + 1.0f64.exp())]).unwrap(),
                )],
            }],
        );
    }

    #[test]
    fn test_logistic_differentiation() {
        let logistic = 1.0 / (1.0 + (-0.7f64).exp());
        let expected_tangent = 3.0 * logistic / (1.0 + 0.7f64.exp());
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = LogisticOperation::new(),
            cases = [{
                primals = [Array::scalar(0.7).unwrap()],
                tangents = [Array::scalar(3.0).unwrap()],
                primal_outputs = [Array::scalar(logistic).unwrap()],
                tangent_outputs = [Array::scalar(expected_tangent).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = logistic %0
                        %3:f64[] = neg %0
                        %4:f64[] = logistic %3
                        %5:f64[] = mul %2 %4
                        %6:f64[] = mul %5 %1
                    in (%2, %6)
                "},
            }],
        );
    }

    #[test]
    fn test_logistic_differentiation_saturated_and_higher_order() {
        let expected = (-20.0f32).exp() / (1.0 + (-20.0f32).exp()).powi(2);
        assert_eq!(Array::scalar(20.0f32).unwrap().logistic(), Ok(Array::scalar(1.0f32).unwrap()));
        let gradient = differentiate_at(Array::scalar(20.0f32).unwrap()).gradient(|input| input.logistic()).unwrap();
        assert_abs_diff_eq!(gradient.elements::<f32>().unwrap()[0], expected, epsilon = 1e-15);
        let gradient = differentiate_at(Array::scalar(-20.0f32).unwrap()).gradient(|input| input.logistic()).unwrap();
        assert_abs_diff_eq!(gradient.elements::<f32>().unwrap()[0], expected, epsilon = 1e-15);

        let hessian = differentiate_at(Array::scalar(20.0f32).unwrap()).hessian(|input| input.logistic()).unwrap();
        assert_abs_diff_eq!(hessian.values()[0].elements::<f32>().unwrap()[0], -expected, epsilon = 1e-15);
        let hessian = differentiate_at(Array::scalar(-20.0f32).unwrap()).hessian(|input| input.logistic()).unwrap();
        assert_abs_diff_eq!(hessian.values()[0].elements::<f32>().unwrap()[0], expected, epsilon = 1e-15);

        // Overflow in `exp(-x)` must not erase a representable subnormal sigmoid or derivative.
        let gradient = differentiate_at(Array::scalar(-100.0f32).unwrap()).gradient(|input| input.logistic()).unwrap();
        assert_eq!(gradient.elements::<f32>(), Ok(vec![(-100.0f32).exp()]));
        let gradient = differentiate_at(Array::scalar(100.0f32).unwrap()).gradient(|input| input.logistic()).unwrap();
        assert_eq!(gradient.elements::<f32>(), Ok(vec![(-100.0f32).exp()]));
    }

    #[test]
    fn test_logistic_differentiation_complex() {
        let input = ComplexNumber::new(0.7f64, -0.3);
        let expected = {
            let logistic = ComplexNumber::new(1.0, 0.0) / (ComplexNumber::new(1.0, 0.0) + (-input).exp());
            logistic * (ComplexNumber::new(1.0, 0.0) - logistic)
        };
        assert_abs_diff_eq!(
            differentiate_at(Array::scalar(input).unwrap())
                .holomorphic()
                .gradient(|input| input.logistic())
                .unwrap(),
            Array::scalar(expected).unwrap(),
            epsilon = 1e-12,
        );
    }

    #[test]
    fn test_logistic_differentiation_low_precision_uses_widened_tangents() {
        let primal = Array::scalar(f8e8m0fnu::from_f64(2.0).unwrap()).unwrap();
        let input_tangent = Array::scalar(3.0f32).unwrap();
        let (_, tangent) = differentiate_at(primal).jvp(input_tangent, |input| input.logistic()).unwrap();
        let logistic = 1.0 / (1.0 + (-2.0f32).exp());
        assert_eq!(tangent.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_abs_diff_eq!(tangent.elements::<f32>().unwrap()[0], 3.0 * logistic * (1.0 - logistic), epsilon = 1e-6);

        // The widened staged tangent program recomputes the logistic output in the widened differential
        // representation instead of converting the narrower primal output.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F8E8M0FNU));
        let output = builder.add_instruction(LogisticOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .jvp()
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[], %1:f32[] .
                let %2:f8e8m0fnu[] = logistic %0
                    %3:f32[] = convert_element_type [data_type=f32] %0
                    %4:f32[] = convert_element_type [data_type=f32] %0
                    %5:f32[] = logistic %4
                    %6:f32[] = neg %3
                    %7:f32[] = logistic %6
                    %8:f32[] = mul %5 %7
                    %9:f32[] = mul %8 %1
                in (%2, %9)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_logistic_transposition() {
        check_operation_transposition!(
            @rejected,
            operation = LogisticOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_array_logistic() {
        // Native and half-precision inputs retain their element types.
        assert_eq!(
            Array::scalar(0.5f32).unwrap().logistic(),
            Ok(Array::scalar(1.0 / (1.0 + (-0.5f32).exp())).unwrap()),
        );
        assert_eq!(
            Array::scalar(0.5f64).unwrap().logistic(),
            Ok(Array::scalar(1.0 / (1.0 + (-0.5f64).exp())).unwrap()),
        );
        assert_eq!(
            Array::scalar(bf16::from_f32(0.5)).unwrap().logistic(),
            Ok(Array::scalar(bf16::from_f32(1.0 / (1.0 + (-0.5f32).exp()))).unwrap()),
        );
        assert_eq!(
            Array::scalar(f16::from_f32(0.5)).unwrap().logistic(),
            Ok(Array::scalar(f16::from_f32(1.0 / (1.0 + (-0.5f32).exp()))).unwrap()),
        );

        // Extreme inputs saturate to the asymptotes instead of producing NaNs, even when `exp(-x)` overflows.
        assert_eq!(Array::scalar(-1000.0f64).unwrap().logistic(), Ok(Array::scalar(0.0f64).unwrap()));
        assert_eq!(Array::scalar(1000.0f64).unwrap().logistic(), Ok(Array::scalar(1.0f64).unwrap()));
        assert_eq!(Array::scalar(-100.0f32).unwrap().logistic(), Ok(Array::scalar((-100.0f32).exp()).unwrap()));
        assert_eq!(Array::scalar(-710.0f64).unwrap().logistic(), Ok(Array::scalar((-710.0f64).exp()).unwrap()));
    }

    #[test]
    fn test_array_logistic_complex() -> Result<(), ProgramError> {
        // Complex inputs compute the analytic continuation `1 / (1 + e^{-z})`.
        let input = ComplexNumber::new(0.7f64, -0.3);
        let expected = ComplexNumber::new(1.0, 0.0) / (ComplexNumber::new(1.0, 0.0) + (-input).exp());
        assert_abs_diff_eq!(Array::scalar(input)?.logistic()?, Array::scalar(expected)?, epsilon = 1e-12,);
        assert_eq!(
            Array::scalar(ComplexNumber::new(-1000.0f64, 0.0))?.logistic(),
            Ok(Array::scalar(ComplexNumber::new(0.0f64, 0.0))?),
        );

        // On the imaginary axis the real part is exactly one half, including next to a pole where cos(y) rounds to -1.
        let phase = std::f64::consts::PI;
        let value = Array::scalar(ComplexNumber::new(0.0, phase))?.logistic()?.elements::<ComplexNumber<f64>>()?[0];
        assert_eq!(value.re, 0.5);
        assert!((value.im / (0.5 * (phase * 0.5).tan()) - 1.0).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn test_array_logistic_low_precision() {
        // Low-precision formats compute through decoded values and re-encode the nearest representable result.
        assert_eq!(
            Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(), f8e4m3fn::from_f64(1.0).unwrap()])
                .unwrap()
                .logistic(),
            Ok(Array::vector(vec![
                f8e4m3fn::from_f64(0.5).unwrap(),
                f8e4m3fn::from_f64(1.0 / (1.0 + (-1.0f64).exp())).unwrap(),
            ])
            .unwrap()),
        );
    }

    #[test]
    fn test_logistic_primitives() {
        assert_eq!(Logistic::logistic(&0.0f32), Ok(0.5));
        assert_eq!(Logistic::logistic(&0.0f64), Ok(0.5));
    }
}
