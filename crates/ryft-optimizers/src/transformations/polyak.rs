//! Use [`ScaleByPolyak`] to choose a step size from the gap between the current objective value and a target minimum.
//! Provide the objective value with each update. The input sets the direction, so for descent pass a negated gradient
//! as [`PolyakSgd`](crate::PolyakSgd) does.

use ryft_core::{Add, Div, Mul, Parameterized};

use crate::transformations::normalization::global_squared_norm;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, convert_to, validate_finite, validate_non_negative,
    validate_parameters,
};

// TODO(eaplatanios): Review this module.

/// Determines how [`ScaleByPolyak`] handles an objective value below the target minimum.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PolyakVariant {
    /// Uses the signed gap in the stochastic Polyak step size (SPS) of [Loizou et al.
    /// (2021)](https://arxiv.org/abs/2002.10542). A negative gap reverses the step when the denominator is large
    /// enough.
    Sps,

    /// Clamps negative gaps to zero, skipping the step when the objective falls below the target. This is the `sps+`
    /// variant of [Garrigos et al. (2023)](https://arxiv.org/abs/2305.07283).
    SpsPlus,
}

/// Multiplies every leaf of an incoming update `g` by the same Polyak step size. For objective value `f`, target
/// minimum `f*`, regularization term `ε` and upper bound `η_max`, the step size is `min((f − f*) / (‖g‖² + ε), η_max)`.
/// The squared L2 norm `‖g‖²` includes all leaves. If the denominator is at most `f64::EPSILON`, the step size is zero.
///
/// The defaults are `f* = 0`, `η_max = 1` and `ε = 0`. [`PolyakVariant::Sps`] allows a negative step size when `f <
/// f*`. Choose [`PolyakVariant::SpsPlus`] to skip the step in that case. This transformation keeps no state and applies
/// no sign change for descent.
///
/// Supply `f` at the current parameters with [`UpdateArguments::with_value`]. [`UpdateArguments::validate_value`]
/// returns [`OptimizerError::MissingArgument`] if the value is absent or [`OptimizerError::InvalidConfiguration`] if it
/// is not a rank-0 floating-point array. Even a structure without leaves requires the value and then passes through
/// unchanged.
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
}

impl Default for ScaleByPolyak {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByPolyak {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let value = arguments.validate_value("ScaleByPolyak")?;
        validate_parameters(&gradients, parameters)?;

        let structure = gradients.parameter_structure();
        let gradients = gradients.into_parameters().collect::<Vec<_>>();
        let Some(squared_norm) = global_squared_norm(&gradients)? else {
            return Ok((S::from_parameters(structure, gradients)?, state));
        };
        let statistic_type = squared_norm.r#type().data_type();
        let gap = convert_to(&value.sub(&value.fill_like(self.minimum_value)?)?, statistic_type)?;
        let gap = match self.variant {
            PolyakVariant::Sps => gap,
            PolyakVariant::SpsPlus => gap.max(&gap.fill_like(0f64)?)?,
        };

        // Both branches are evaluated. Guard the division itself so the derivative of the inactive branch stays finite.
        let denominator = Add::add(&squared_norm, &squared_norm.fill_like(self.epsilon)?)?;
        let vanishing = denominator.less_than_or_equal(&denominator.fill_like(f64::EPSILON)?)?;
        let denominator = vanishing.select(&denominator.fill_like(1f64)?, &denominator)?;
        let step = Div::div(&gap, &denominator)?.min(&gap.fill_like(self.maximum_learning_rate)?)?;
        let step = vanishing.select(&step.fill_like(0f64)?, &step)?;

        let updates = gradients
            .into_iter()
            .map(|gradient| {
                let data_type = gradient.r#type().data_type();
                let gradient = convert_to(&gradient, statistic_type)?;
                Ok(convert_to(&Mul::mul(&step, &gradient)?, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, differentiate_at};

    use crate::Chain;
    use crate::macros::check_optimizer_builders;
    use crate::tests::{assert_parity, parity_quadratic_updates};
    use crate::transformations::scaling::Scale;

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

    check_optimizer_builders! {
        let polyak = ScaleByPolyak::new();
        test_scale_by_polyak_with_minimum_value =>
            assert_eq!(polyak.with_minimum_value(-1.0).unwrap().minimum_value(), -1.0);
        test_scale_by_polyak_with_maximum_learning_rate =>
            assert_eq!(polyak.with_maximum_learning_rate(0.5).unwrap().maximum_learning_rate(), 0.5);
        test_scale_by_polyak_with_maximum_learning_rate_invalid => assert!(matches!(
            polyak.with_maximum_learning_rate(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_learning_rate` must be finite and non-negative but got `-1`",
        ));
        test_scale_by_polyak_with_epsilon => assert_eq!(polyak.with_epsilon(1e-3).unwrap().epsilon(), 1e-3);
        test_scale_by_polyak_with_variant =>
            assert_eq!(polyak.with_variant(PolyakVariant::SpsPlus).variant(), PolyakVariant::SpsPlus);
    }

    #[test]
    fn test_scale_by_polyak_update() {
        // The gradient `[3, 4]` has squared norm `25`, so an objective value of `5` gives a step size of `5 / 25 =
        // 0.2`.
        let polyak = ScaleByPolyak::new();
        let gradients = vec![Array::vector(vec![3.0f32, 4.0]).unwrap()];
        let value = Array::scalar(5.0f32).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);
        assert_eq!(
            polyak.update(gradients.clone(), (), &gradients, &arguments),
            Ok((vec![Array::vector(vec![(5.0f32 / 25.0) * 3.0, (5.0f32 / 25.0) * 4.0]).unwrap()], ())),
        );

        // An objective value of `50` gives a step size of `2` before the cap of `1` applies.
        let value = Array::scalar(50.0f32).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);
        assert_eq!(polyak.update(gradients.clone(), (), &gradients, &arguments), Ok((gradients.clone(), ())));

        // A negative gap reverses the step unless `sps+` clamps it to zero.
        let value = Array::scalar(-5.0f32).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);
        assert_eq!(
            polyak.update(gradients.clone(), (), &gradients, &arguments),
            Ok((vec![Array::vector(vec![(-5.0f32 / 25.0) * 3.0, (-5.0f32 / 25.0) * 4.0]).unwrap()], ())),
        );
        let plus = polyak.clone().with_variant(PolyakVariant::SpsPlus);
        assert_eq!(
            plus.update(gradients.clone(), (), &gradients, &arguments),
            Ok((vec![Array::vector(vec![0.0f32, 0.0]).unwrap()], ())),
        );

        // The step size for `f64` gradients stays in `f64`, so `1 / 25` retains its full precision.
        let gradients = vec![Array::vector(vec![3.0f64, 4.0]).unwrap()];
        let value = Array::scalar(1.0f64).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);
        assert_eq!(
            polyak.update(gradients.clone(), (), &gradients, &arguments),
            Ok((vec![Array::vector(vec![(1.0f64 / 25.0) * 3.0, (1.0f64 / 25.0) * 4.0]).unwrap()], ())),
        );
    }

    #[test]
    fn test_scale_by_polyak_update_zero_norm() {
        // The step size is identically zero in a neighborhood of the origin.
        let zero = Array::scalar(0f32).unwrap();
        let (update, derivative) = differentiate_at(zero.clone())
            .value_and_gradient(|gradient| {
                let arguments = UpdateArguments::new().with_value(&gradient);
                Ok(ScaleByPolyak::new().update(gradient.clone(), (), &gradient, &arguments).unwrap().0)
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
        let arguments = UpdateArguments::new().with_value(&value);
        let small = Array::scalar(f64::EPSILON.sqrt()).unwrap();
        let larger = Array::scalar(2.0 * f64::EPSILON.sqrt()).unwrap();
        assert_eq!(polyak.update(small.clone(), (), &small, &arguments), Ok((Array::scalar(0f64).unwrap(), ())));
        assert_eq!(polyak.update(larger.clone(), (), &larger, &arguments), Ok((larger, ())));

        // With no leaves there is no norm to divide by.
        let empty = vec![Vec::<Array>::new()];
        let arguments = UpdateArguments::new().with_value(&value);
        assert_eq!(polyak.update(empty.clone(), (), &empty, &arguments), Ok((empty, ())));
    }

    #[test]
    fn test_scale_by_polyak_update_missing_value() {
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        assert!(matches!(
            ScaleByPolyak::new().update(gradients.clone(), (), &gradients, &UpdateArguments::new()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByPolyak` requires the `value` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_scale_by_polyak_update_reference_values() {
        // Optax 9ecde04b: `optax.chain(optax.scale_by_polyak(max_learning_rate=0.5, eps=1e-3), optax.scale(-1.0))` on
        // the parity quadratic.
        const POLYAK_SPS: [[f32; 9]; 3] = [
            [0.123917796, 0.99134237, -0.7435068, -0.0, 0.3717534, 0.27881503, 1.4870136, -0.3097945, 0.1858767],
            [0.101808265, 0.5461024, -0.2083039, -0.0, 0.30542478, 0.19132996, 0.8191535, -0.12872519, 0.05207595],
            [0.08313133, 0.28039727, -0.043817937, -0.0, 0.24939401, 0.1272344, 0.42059597, -0.04658616, 0.010954511],
        ];

        // Optax 9ecde04b: `optax.chain(optax.scale_by_polyak(f_min=0.9, variant='sps+'), optax.scale(-1.0))` on the
        // parity quadratic.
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
