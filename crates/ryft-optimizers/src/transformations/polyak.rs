//! Use [`ScaleByPolyak`] to choose a step size from the gap between the current objective value and a target minimum.
//! Provide the objective value with each update. The input sets the direction, so for descent pass a negated gradient
//! as [`PolyakSgd`](crate::PolyakSgd) does.

use ryft_core::{Add, DataType, Div, Mul, Parameterized, Sub};

use crate::transformations::normalization::scaled_global_squared_norm;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, validate_finite,
    validate_non_negative, validate_parameters,
};

/// Determines how [`ScaleByPolyak`] handles an objective value below the target minimum.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PolyakVariant {
    /// Uses the signed gap in the stochastic Polyak step size (SPS) of
    /// [Loizou et al. (2021)](https://arxiv.org/abs/2002.10542). A negative gap reverses the step when the denominator
    /// is large enough.
    Sps,

    /// Clamps negative gaps to zero, skipping the step when the objective falls below the target. This is the `sps+`
    /// variant of [Garrigos et al. (2023)](https://arxiv.org/abs/2307.14528).
    SpsPlus,
}

/// Multiplies all components of the incoming update `g` by the same Polyak step size. For objective value `f`, target
/// minimum `f*`, regularization term `ε` and upper bound `η_max`, the step size is `min((f − f*) / (‖g‖² + ε), η_max)`.
/// The squared L2 norm `‖g‖²` sums over all parameters. If the denominator is at most `f64::EPSILON`, the step size is
/// zero. The gap and ratio use `f64` when the objective or any gradient uses `f64` and `f32` otherwise. The norm uses
/// the precision of the gradients, with at least `f32` precision.
///
/// The defaults are `f* = 0`, `η_max = 1` and `ε = 0`. [`PolyakVariant::Sps`] allows a negative step size when
/// `f < f*`. Choose [`PolyakVariant::SpsPlus`] to skip the step in that case. This transformation keeps no state and
/// applies no sign change for descent.
///
/// Supply `f` at the current parameters with [`UpdateArguments::with_value`](crate::UpdateArguments::with_value). This
/// builder returns [`OptimizerError::InvalidConfiguration`] unless `f` is a rank-0 signed floating-point array. If you
/// omit `f`, [`UpdateContext::require_value`] returns [`OptimizerError::MissingArgument`]. Even an empty structure
/// requires the value and then passes through unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByPolyak {
    /// Target minimum `f*` of the objective.
    minimum_value: f64,

    /// Upper bound `η_max` on the signed step size.
    maximum_learning_rate: f64,

    /// Regularization term `ε` added to the squared global norm.
    epsilon: f64,

    /// Rule for handling a negative gap.
    variant: PolyakVariant,
}

impl ScaleByPolyak {
    /// Uses [`PolyakVariant::Sps`] with a target minimum of `0`, maximum learning rate of `1` and no regularization.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_value: 0.0, maximum_learning_rate: 1.0, epsilon: 0.0, variant: PolyakVariant::Sps }
    }

    /// Measures the gap from `minimum_value` to the current objective value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_value` is not finite.
    #[inline]
    pub fn with_minimum_value(mut self, minimum_value: f64) -> Result<Self, OptimizerError> {
        validate_finite("minimum_value", minimum_value)?;
        self.minimum_value = minimum_value;
        Ok(self)
    }

    /// Caps the step size at `maximum_learning_rate`. This upper bound still allows negative steps with
    /// [`PolyakVariant::Sps`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is negative or non-finite.
    #[inline]
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("maximum_learning_rate", maximum_learning_rate)?;
        self.maximum_learning_rate = maximum_learning_rate;
        Ok(self)
    }

    /// Adds `epsilon` to the squared global norm in the denominator.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Selects how to handle objective values below the target minimum. See [`PolyakVariant`].
    #[inline]
    pub fn with_variant(mut self, variant: PolyakVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Returns the target minimum subtracted from the objective value.
    #[inline]
    pub fn minimum_value(&self) -> f64 {
        self.minimum_value
    }

    /// Returns the upper bound on the step size.
    #[inline]
    pub fn maximum_learning_rate(&self) -> f64 {
        self.maximum_learning_rate
    }

    /// Returns the term added to the squared global norm.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the rule for handling a negative gap.
    #[inline]
    pub fn variant(&self) -> PolyakVariant {
        self.variant
    }

    /// Computes the Polyak step for validated gradients and a scalar objective value.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        mut gradients: S,
        value: &P,
    ) -> Result<S, OptimizerError> {
        let Some((magnitude, squared_norm)) = scaled_global_squared_norm(&gradients, &[])? else {
            return Ok(gradients);
        };

        let statistic_type =
            if value.r#type().data_type() == DataType::F64 { DataType::F64 } else { squared_norm.r#type().data_type() };
        let value = value.convert_to(statistic_type)?;
        let zero = value.fill_like(0f64)?;

        // Divide the denominator by scale², and both the gap and gradient by scale. This avoids squaring a large
        // magnitude or storing a step too small to represent. Leave small norms unscaled for the epsilon test.
        let one = value.fill_like(1f64)?;
        let magnitude = magnitude.convert_to(statistic_type)?;
        let scale = magnitude.maximum(&one)?;
        let small = magnitude.minimum(&one)?;
        let squared_norm = Mul::mul(&Mul::mul(&squared_norm.convert_to(statistic_type)?, &small)?, &small)?;
        let regularizer = Div::div(&Div::div(&value.fill_like(self.epsilon)?, &scale)?, &scale)?;
        let denominator = Add::add(&squared_norm, &regularizer)?;

        let vanishing = denominator.less_than_or_equal(&value.fill_like(f64::EPSILON)?)?;
        let (gap, denominator) = if self.minimum_value == 0.0 {
            (value, denominator)
        } else {
            // Subtract first to preserve small gaps. If the difference overflows, halve both operands and the
            // denominator. Even a unit gradient can have a large squared norm across many elements.
            let target = value.fill_like(self.minimum_value)?;
            let gap = Sub::sub(&value, &target)?;
            let finite = gap.finite_elements()?;
            let half = value.fill_like(0.5f64)?;
            let half_gap = Sub::sub(&Mul::mul(&value, &half)?, &Mul::mul(&target, &half)?)?;
            (finite.select(&gap, &half_gap)?, finite.select(&denominator, &Mul::mul(&denominator, &half)?)?)
        };
        let gap = Div::div(&gap, &scale)?;
        let gap = match self.variant {
            PolyakVariant::Sps => gap,
            PolyakVariant::SpsPlus => gap.maximum(&zero)?,
        };

        // Guard the division itself so the derivative of the inactive branch stays finite.
        let denominator = vanishing.select(&one, &denominator)?;
        let limit = Mul::mul(&gap.fill_like(self.maximum_learning_rate)?, &scale)?;
        let step = Div::div(&vanishing.select(&zero, &gap)?, &denominator)?.minimum(&limit)?;
        let step = vanishing.select(&zero, &step)?;

        // Cancel common factors before scaling individual elements. Dividing by a large scale first can erase
        // a small component even at a unit step. The common factor cancels from the derivative as well.
        let common = step.stop_gradient()?.abs()?.maximum(&one)?.minimum(&scale)?;
        let step = Div::div(&step, &common)?;
        let scale = Div::div(&scale, &common)?;
        for gradient in gradients.parameters_mut() {
            let data_type = gradient.r#type().data_type();
            let scaled = Div::div(&gradient.convert_to(statistic_type)?, &scale)?;
            *gradient = Mul::mul(&step, &scaled)?.convert_to(data_type)?;
        }

        Ok(gradients)
    }
}

impl Default for ScaleByPolyak {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByPolyak {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let value = context.require_value(self)?;
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(gradients, value)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, FillLike, differentiate_at, f16};

    use crate::tests::{assert_parity, parity_quadratic_updates};
    use crate::transformations::scaling::Scale;
    use crate::{Chain, UpdateArguments};

    use super::*;

    #[test]
    fn test_scale_by_polyak_new() {
        let polyak = ScaleByPolyak::new();
        assert_eq!(
            (polyak.minimum_value(), polyak.maximum_learning_rate(), polyak.epsilon(), polyak.variant()),
            (0.0, 1.0, 0.0, PolyakVariant::Sps),
        );
        assert_eq!(ScaleByPolyak::default(), polyak);
    }

    #[test]
    fn test_scale_by_polyak_with_minimum_value() {
        assert_eq!(ScaleByPolyak::new().with_minimum_value(-1.0).unwrap().minimum_value(), -1.0);
    }

    #[test]
    fn test_scale_by_polyak_with_minimum_value_invalid() {
        assert!(matches!(
            ScaleByPolyak::new().with_minimum_value(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`minimum_value` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_polyak_with_maximum_learning_rate() {
        assert_eq!(ScaleByPolyak::new().with_maximum_learning_rate(0.5).unwrap().maximum_learning_rate(), 0.5);
    }

    #[test]
    fn test_scale_by_polyak_with_maximum_learning_rate_invalid() {
        assert!(matches!(
            ScaleByPolyak::new().with_maximum_learning_rate(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_learning_rate` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_polyak_with_epsilon() {
        assert_eq!(ScaleByPolyak::new().with_epsilon(1e-3).unwrap().epsilon(), 1e-3);
    }

    #[test]
    fn test_scale_by_polyak_with_epsilon_invalid() {
        assert!(matches!(
            ScaleByPolyak::new().with_epsilon(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_polyak_with_variant() {
        assert_eq!(ScaleByPolyak::new().with_variant(PolyakVariant::SpsPlus).variant(), PolyakVariant::SpsPlus);
    }

    #[test]
    fn test_scale_by_polyak_update() {
        // The squared norm is `25`, so an objective of `5` gives a step size of `0.2`.
        let polyak = ScaleByPolyak::new();
        let gradients = vec![Array::vector(vec![3.0f32, 4.0]).unwrap()];
        let value = Array::scalar(5.0f32).unwrap();
        let arguments = UpdateArguments::new(gradients.clone()).with_value(&value).unwrap();
        assert_eq!(
            polyak.update(&gradients, arguments, ()),
            Ok((vec![Array::vector(vec![(5.0f32 / 25.0) * 3.0, (5.0f32 / 25.0) * 4.0]).unwrap()], ())),
        );

        // An objective value of `50` gives a step size of `2` before the cap of `1` applies.
        let value = Array::scalar(50.0f32).unwrap();
        let arguments = UpdateArguments::new(gradients.clone()).with_value(&value).unwrap();
        assert_eq!(polyak.update(&gradients, arguments, ()), Ok((gradients.clone(), ())));

        // A negative gap reverses the step unless `sps+` clamps it to zero.
        let value = Array::scalar(-5.0f32).unwrap();
        let arguments = UpdateArguments::new(gradients.clone()).with_value(&value).unwrap();
        assert_eq!(
            polyak.update(&gradients, arguments, ()),
            Ok((vec![Array::vector(vec![(-5.0f32 / 25.0) * 3.0, (-5.0f32 / 25.0) * 4.0]).unwrap()], ())),
        );
        let plus = polyak.clone().with_variant(PolyakVariant::SpsPlus);
        let arguments = UpdateArguments::new(gradients.clone()).with_value(&value).unwrap();
        assert_eq!(plus.update(&gradients, arguments, ()), Ok((vec![Array::vector(vec![0.0f32, 0.0]).unwrap()], ())));

        // The step size for `f64` gradients stays in `f64`, so `1 / 25` retains its full precision.
        let gradients = vec![Array::vector(vec![3.0f64, 4.0]).unwrap()];
        let value = Array::scalar(1.0f64).unwrap();
        let arguments = UpdateArguments::new(gradients.clone()).with_value(&value).unwrap();
        assert_eq!(
            polyak.update(&gradients, arguments, ()),
            Ok((vec![Array::vector(vec![(1.0f64 / 25.0) * 3.0, (1.0f64 / 25.0) * 4.0]).unwrap()], ())),
        );
    }

    #[test]
    fn test_scale_by_polyak_update_precision() {
        // The target would round to the objective in `f16`.
        let optimizer = ScaleByPolyak::new().with_minimum_value(0.9999).unwrap();
        let value = Array::scalar(f16::from_f32(1.0)).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let arguments = UpdateArguments::new(gradient.clone()).with_value(&value).unwrap();
        assert_eq!(optimizer.update(&gradient, arguments, ()), Ok((Array::scalar(1f32 - 0.9999).unwrap(), ())));

        // The gap and gradient cancel even though the squared norm would overflow.
        let large = Array::scalar(1e20f32).unwrap();
        let arguments = UpdateArguments::new(large.clone()).with_value(&large).unwrap();
        assert_eq!(ScaleByPolyak::new().update(&large, arguments, ()), Ok((gradient, ())));

        // The cap gives a unit step. Dividing the second element by the first would underflow.
        let gradient = Array::vector(vec![2f64.powi(500), 2f64.powi(-700)]).unwrap();
        let value = Array::scalar(2f64.powi(1001)).unwrap();
        let arguments = UpdateArguments::new(gradient.clone()).with_value(&value).unwrap();
        assert_eq!(ScaleByPolyak::new().update(&gradient, arguments, ()), Ok((gradient, ())));
    }

    #[test]
    fn test_scale_by_polyak_update_overflowing_gap() {
        let optimizer = ScaleByPolyak::new().with_minimum_value(-2f64.powi(127)).unwrap();
        let value = Array::scalar(2f32.powi(127)).unwrap();
        let (update, derivative) = differentiate_at(value)
            .value_and_gradient(|value| {
                let gradient = value.fill_like(2f32.powi(100))?;
                let arguments = UpdateArguments::new(gradient.clone()).with_value(&value)?;
                Ok(optimizer.update(&gradient, arguments, ())?.0)
            })
            .unwrap();
        assert_eq!(update, Array::scalar(2f32.powi(28)).unwrap());
        assert_eq!(derivative, Array::scalar(2f32.powi(-100)).unwrap());

        // No individual gradient is large enough to scale down the gap. The squared norm still divides it by four.
        let optimizer = optimizer.with_maximum_learning_rate(2f64.powi(127)).unwrap();
        let value = Array::scalar(2f32.powi(127)).unwrap();
        let gradient = Array::vector(vec![1f32; 4]).unwrap();
        let arguments = UpdateArguments::new(gradient.clone()).with_value(&value).unwrap();
        let (update, _) = optimizer.update(&gradient, arguments, ()).unwrap();
        assert_eq!(update, Array::vector(vec![2f32.powi(126); 4]).unwrap());
    }

    #[test]
    fn test_scale_by_polyak_update_zero_norm() {
        // The step size is identically zero in a neighborhood of the origin.
        let zero = Array::scalar(0f32).unwrap();
        let (update, derivative) = differentiate_at(zero.clone())
            .value_and_gradient(|gradient| {
                let arguments = UpdateArguments::new(gradient.clone()).with_value(&gradient)?;
                Ok(ScaleByPolyak::new().update(&gradient, arguments, ())?.0)
            })
            .unwrap();
        assert_eq!(update, zero);
        assert_eq!(derivative, zero);
    }

    #[test]
    fn test_scale_by_polyak_update_vanishing_norm() {
        // A squared norm of exactly `f64::EPSILON` gives a zero step. Doubling the gradient allows a full step.
        let polyak = ScaleByPolyak::new();
        let value = Array::scalar(1f64).unwrap();
        let small = Array::scalar(f64::EPSILON.sqrt()).unwrap();
        let larger = Array::scalar(2.0 * f64::EPSILON.sqrt()).unwrap();
        let arguments = UpdateArguments::new(small.clone()).with_value(&value).unwrap();
        assert_eq!(polyak.update(&small, arguments, ()), Ok((Array::scalar(0f64).unwrap(), ())));
        let arguments = UpdateArguments::new(larger.clone()).with_value(&value).unwrap();
        assert_eq!(polyak.update(&larger, arguments, ()), Ok((larger, ())));

        // With no parameters there is no norm to divide by.
        let empty = vec![Vec::<Array>::new()];
        let arguments = UpdateArguments::new(empty.clone()).with_value(&value).unwrap();
        assert_eq!(polyak.update(&empty, arguments, ()), Ok((empty, ())));
    }

    #[test]
    fn test_scale_by_polyak_update_missing_value() {
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        assert!(matches!(
            ScaleByPolyak::new().update(&gradients, gradients.clone(), ()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByPolyak` requires the `value` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_scale_by_polyak_update_reference_trajectory() {
        const POLYAK_SPS: [[f32; 9]; 3] = [
            [0.123917796, 0.99134237, -0.7435068, -0.0, 0.3717534, 0.27881503, 1.4870136, -0.3097945, 0.1858767],
            [0.101808265, 0.5461024, -0.2083039, -0.0, 0.30542478, 0.19132996, 0.8191535, -0.12872519, 0.05207595],
            [0.08313133, 0.28039727, -0.043817937, -0.0, 0.24939401, 0.1272344, 0.42059597, -0.04658616, 0.010954511],
        ];

        const POLYAK_SPS_PLUS: [[f32; 9]; 3] = [
            [0.117192246, 0.93753797, -0.7031535, -0.0, 0.35157675, 0.26368254, 1.406307, -0.2929806, 0.17578837],
            [0.083368905, 0.46277174, -0.19394411, -0.0, 0.25010672, 0.1588673, 0.69415754, -0.112713076, 0.04848601],
            [
                0.041406583,
                0.16585107,
                -0.04268822,
                -0.0,
                0.124219745,
                0.06792001,
                0.24877661,
                -0.032601807,
                0.010672055,
            ],
        ];

        let polyak = ScaleByPolyak::new().with_maximum_learning_rate(0.5).unwrap().with_epsilon(1e-3).unwrap();
        let optimizer = Chain::new(polyak, Scale::new(-1.0).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 3), &POLYAK_SPS);

        let polyak = ScaleByPolyak::new().with_minimum_value(0.9).unwrap().with_variant(PolyakVariant::SpsPlus);
        let optimizer = Chain::new(polyak, Scale::new(-1.0).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 3), &POLYAK_SPS_PLUS);
    }
}
