//! Scale gradients by their recent magnitude, their variation around the mean or their full history of squared values.
//!
//! For RMSProp, [`ScaleByRms`] divides each gradient by its recent root-mean-square. [`ScaleByStdDev`] uses the
//! standard deviation instead. The difference matters for a nearly constant gradient, which can have a large magnitude
//! but very little variation.
//!
//! [`ScaleByRss`] accumulates every squared gradient as in Adagrad. [`ScaleByAdadelta`] also tracks the size of recent
//! updates to set the scale of the next one. These rules keep separate statistics for each element. [`ScaleByNovoGrad`]
//! uses one squared norm per parameter to normalize the gradient before applying momentum.
//!
//! By default, the state stores statistics in `f64` for `f64` parameters and `f32` otherwise. The transformations
//! compute statistics in `f64` for `f64` gradients and `f32` otherwise, then return each update in the data type of its
//! gradient.

use std::marker::PhantomData;

use ryft_core::{Add, DataType, Div, Mul, Parameter, ParameterPath, Parameterized, ReductionKind, Sub};
use ryft_macros::Parameterized;

use crate::transformations::normalization::safe_sqrt;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, ValidationSource,
    bias_corrected, bias_correction, filled_statistics, initial_count, statistic_type, statistic_type_for,
    update_moment, validate_decay_rate, validate_finite, validate_floating_point, validate_non_negative,
    validate_parameters, validate_positive, validate_positive_f32, validate_scalar, validate_statistics,
    validate_structure,
};

/// Step count and moving averages of squared gradients for [`ScaleByRms`]. The averages have the same structure `S`
/// and shapes as the parameters. The count advances even when bias correction is disabled.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByRmsState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Exponential moving averages of the squared gradients before bias correction.
    second_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByRmsState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the moving averages of the squared gradients before bias correction.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }
}

/// Divides each gradient by its recent root-mean-square, as in RMSProp by
/// [Hinton (2012)](https://www.cs.toronto.edu/~hinton/coursera/lecture6/lec6.pdf#page=26).
///
/// For a gradient element `g`, the moving average starts at `v₀` and follows `v = (1 − β) · g² + β · v`. By default,
/// the estimate `v̂` is `v` itself. With bias correction, `v̂ = v / (1 − βᵗ)` at step `t`, starting at `1`.
///
/// The update is `g / √(v̂ + ε)`. Moving `ε` outside the square root gives `g / (√v̂ + ε)`. For small estimates the
/// placement matters. At `v̂ = 0` and `ε = 1e-8`, the two denominators are `1e-4` and `1e-8`, respectively.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByRms {
    /// Decay rate `β` for the moving average of the squared gradients.
    decay: f64,

    /// Offset `ε` in the denominator.
    epsilon: f64,

    /// Initial value `v₀` of each second moment.
    initial_scale: f64,

    /// Whether to add `ε` before taking the square root.
    epsilon_in_sqrt: bool,

    /// Whether to correct the second moment for its initial bias.
    bias_correction: bool,
}

impl ScaleByRms {
    /// Creates a [`ScaleByRms`] with `β = 0.9`, `v₀ = 0` and `ε = 1e-8` inside the square root. Bias correction starts
    /// disabled.
    #[inline]
    pub fn new() -> Self {
        Self { decay: 0.9, epsilon: 1e-8, initial_scale: 0.0, epsilon_in_sqrt: true, bias_correction: false }
    }

    /// Sets the decay rate for the squared gradients. A larger `decay` gives past gradients more weight.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is not in `[0, 1)`.
    #[inline]
    pub fn with_decay(mut self, decay: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("decay", decay)?;
        self.decay = decay;
        Ok(self)
    }

    /// Sets the offset in the denominator. Choose an `epsilon` that stays positive in the statistic type to prevent
    /// division by zero. [`Self::with_epsilon_in_sqrt`] controls where to add it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Starts each second moment at `initial_scale`. A larger initial value reduces the magnitude of the first few
    /// updates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `initial_scale` is negative or not finite.
    #[inline]
    pub fn with_initial_scale(mut self, initial_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("initial_scale", initial_scale)?;
        self.initial_scale = initial_scale;
        Ok(self)
    }

    /// Adds `ε` inside the square root when `epsilon_in_sqrt` is `true`. For a second moment estimate `v̂`, the
    /// denominator is then `√(v̂ + ε)`. Otherwise, it is `√v̂ + ε`.
    #[inline]
    pub fn with_epsilon_in_sqrt(mut self, epsilon_in_sqrt: bool) -> Self {
        self.epsilon_in_sqrt = epsilon_in_sqrt;
        self
    }

    /// When `bias_correction` is enabled, divides the second moment by `1 − βᵗ` at step `t`. The stored average stays
    /// uncorrected. The division also scales any contribution from a non-zero initial value.
    #[inline]
    pub fn with_bias_correction(mut self, bias_correction: bool) -> Self {
        self.bias_correction = bias_correction;
        self
    }

    /// Returns the decay rate `β` for the squared gradients.
    #[inline]
    pub fn decay(&self) -> f64 {
        self.decay
    }

    /// Returns the offset `ε` used in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the initial value `v₀` of each second moment.
    #[inline]
    pub fn initial_scale(&self) -> f64 {
        self.initial_scale
    }

    /// Returns whether to add `ε` before taking the square root.
    #[inline]
    pub fn epsilon_in_sqrt(&self) -> bool {
        self.epsilon_in_sqrt
    }

    /// Returns whether to correct the second moment for its initial bias.
    #[inline]
    pub fn bias_correction(&self) -> bool {
        self.bias_correction
    }

    /// Checks the second moments against the validated paths and normalizes the gradients.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByRmsState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByRmsState<P, S>), OptimizerError> {
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let correction = if self.bias_correction {
            Some(bias_correction(&count.convert_to(statistic_type_for::<P, _>(&gradients))?, self.decay)?)
        } else {
            None
        };

        for (output, stored_second_moment) in gradients.parameters_mut().zip(state.second_moments.parameters_mut()) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let second_moment_type = stored_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let second_moment = update_moment(
                &Mul::mul(&gradient, &gradient)?,
                &stored_second_moment.convert_to(statistic_type)?,
                self.decay,
            )?;

            let estimate = match &correction {
                Some(correction) => bias_corrected(&second_moment, correction)?,
                None => second_moment.clone(),
            };
            let update = self.normalize(&gradient, &estimate)?;

            *output = update.convert_to(data_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByRmsState {
            count,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }

    /// Divides the gradient by the regularized root-mean-square or standard deviation. Computing the reciprocal
    /// separately can overflow its derivative for small offsets even when the derivative of the quotient fits.
    fn normalize<P: OptimizerValue>(&self, gradient: &P, estimate: &P) -> Result<P, OptimizerError> {
        let denominator = if self.epsilon_in_sqrt {
            root_denominator(estimate, self.epsilon, 0.0)?
        } else {
            root_denominator(estimate, 0.0, self.epsilon)?
        };
        Ok(Div::div(gradient, &denominator)?)
    }
}

impl Default for ScaleByRms {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByRms {
    type State<S: Parameterized<P>> = ScaleByRmsState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByRmsState {
            count: initial_count(self, parameters)?,
            second_moments: filled_statistics(parameters, self.initial_scale, None)?,
        })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Step count, means and centered second moments for [`ScaleByStdDev`]. Both sets of statistics have the same structure
/// `S` and shapes as the parameters. With bias correction enabled, the state stores the corrected mean and keeps the
/// centered second moment before correction.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByStdDevState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Running gradient means, including bias correction when enabled.
    first_moments: S,

    /// Centered second moments before bias correction.
    second_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByStdDevState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the running gradient means, including bias correction when enabled.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the centered second moments. With bias correction enabled, divide by `1 − βᵗ` at step `t` to obtain the
    /// variances, where `β` is the decay rate. Otherwise the stored values are already the variances.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }
}

/// Divides each gradient by its recent standard deviation, as in centered RMSProp by
/// [Graves (2013)](https://arxiv.org/abs/1308.0850).
///
/// For a gradient element `g`, consider the moving averages `m = (1 − β) · g + β · m` and `v = (1 − β) · g² + β · v`.
/// With bias correction enabled, divide each average by `1 − βᵗ` at step `t` to get `m̂` and `v̂`. Otherwise, the
/// estimates are the averages themselves.
///
/// The variance is `v̂ − m̂²`. For nearly constant gradients these terms can round to the same value. To preserve small
/// variances, the state tracks the mean and the centered second moment directly.
///
/// Only the denominator changes from [`ScaleByRms`]. The update is `g / √(v̂ − m̂² + ε)` by default, or
/// `g / (√(v̂ − m̂²) + ε)` with `ε` outside the square root. The numerator remains the original gradient.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByStdDev {
    /// Centering changes the statistics and preserves every setting of the uncentered rule.
    rms: ScaleByRms,
}

impl ScaleByStdDev {
    /// Creates a [`ScaleByStdDev`] with the same defaults as [`ScaleByRms`]. The decay is `0.9`, both moments start at
    /// zero, `ε = 1e-8` goes inside the square root and bias correction starts disabled.
    #[inline]
    pub fn new() -> Self {
        Self { rms: ScaleByRms::new() }
    }

    /// Sets the decay rate for the mean and centered second moment. A larger `decay` gives past gradients more weight.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is not in `[0, 1)`.
    #[inline]
    pub fn with_decay(mut self, decay: f64) -> Result<Self, OptimizerError> {
        self.rms = self.rms.with_decay(decay)?;
        Ok(self)
    }

    /// Sets the offset in the denominator. When the gradient has no variation, an `epsilon` that stays positive in
    /// the statistic type prevents division by zero. [`Self::with_epsilon_in_sqrt`] controls where to add it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.rms = self.rms.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Starts each centered second moment at `initial_scale`. The mean still starts at zero. A positive initial value
    /// contributes to the first variance estimate even with bias correction enabled.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `initial_scale` is negative or not finite.
    #[inline]
    pub fn with_initial_scale(mut self, initial_scale: f64) -> Result<Self, OptimizerError> {
        self.rms = self.rms.with_initial_scale(initial_scale)?;
        Ok(self)
    }

    /// Adds `ε` inside the square root when `epsilon_in_sqrt` is `true`. For variance `v`, this gives the denominator
    /// `√(v + ε)` instead of `√v + ε`.
    #[inline]
    pub fn with_epsilon_in_sqrt(mut self, epsilon_in_sqrt: bool) -> Self {
        self.rms = self.rms.with_epsilon_in_sqrt(epsilon_in_sqrt);
        self
    }

    /// Enables bias correction of the mean and variance when `bias_correction` is `true`. With a zero initial scale,
    /// the first corrected mean equals the first gradient and the first variance is zero.
    #[inline]
    pub fn with_bias_correction(mut self, bias_correction: bool) -> Self {
        self.rms = self.rms.with_bias_correction(bias_correction);
        self
    }

    /// Returns the decay rate `β` for the mean and centered second moment.
    #[inline]
    pub fn decay(&self) -> f64 {
        self.rms.decay()
    }

    /// Returns the offset `ε` used in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.rms.epsilon()
    }

    /// Returns the initial value of each centered second moment.
    #[inline]
    pub fn initial_scale(&self) -> f64 {
        self.rms.initial_scale()
    }

    /// Returns whether to add `ε` before taking the square root.
    #[inline]
    pub fn epsilon_in_sqrt(&self) -> bool {
        self.rms.epsilon_in_sqrt()
    }

    /// Returns whether to correct the mean and variance for their initial bias.
    #[inline]
    pub fn bias_correction(&self) -> bool {
        self.rms.bias_correction()
    }

    /// Returns the uncentered rule with the same settings for [`RmsProp`](crate::RmsProp).
    #[inline]
    pub(crate) fn rms(&self) -> &ScaleByRms {
        &self.rms
    }

    /// Checks both moments against the validated paths and normalizes the gradients.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByStdDevState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByStdDevState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;

        // Earlier samples carry total weight `β · (1 − βᵗ⁻¹)`. Adding the current weight `1 − β` gives `1 − βᵗ` and
        // makes the first sample's share exactly one, even when `β` is close to one.
        let count = state.count.increment_count()?;
        let weights = if self.rms.bias_correction {
            let previous =
                bias_correction(&state.count.convert_to(statistic_type_for::<P, _>(&gradients))?, self.rms.decay)?;
            let previous = Mul::mul(&previous, &previous.fill_like(self.rms.decay)?)?;
            let current = previous.fill_like(1.0 - self.rms.decay)?;
            let total = Add::add(&previous, &current)?;
            Some((Div::div(&current, &total)?, Div::div(&previous, &total)?, total))
        } else {
            None
        };

        let moments = state.first_moments.parameters_mut().zip(state.second_moments.parameters_mut());

        for (output, (stored_first_moment, stored_second_moment)) in gradients.parameters_mut().zip(moments) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let mean = stored_first_moment.convert_to(statistic_type)?;
            let delta = Sub::sub(&gradient, &mean)?;
            let (current, previous) = match &weights {
                Some((current, previous, _)) => {
                    (current.convert_to(statistic_type)?, previous.convert_to(statistic_type)?)
                }
                None => (gradient.fill_like(1.0 - self.rms.decay)?, gradient.fill_like(self.rms.decay)?),
            };

            // Using the squared distance from the old mean preserves small variances. Subtracting the squared mean from
            // the raw second moment can lose them when gradients are nearly constant.
            let first_moment = Add::add(&mean, &Mul::mul(&current, &delta)?)?;
            let deviation = Mul::mul(&Mul::mul(&previous, &delta)?, &delta)?;
            let second_moment =
                update_moment(&deviation, &stored_second_moment.convert_to(statistic_type)?, self.rms.decay)?;
            let variance = match &weights {
                Some((_, _, total)) => bias_corrected(&second_moment, total)?,
                None => second_moment.clone(),
            };
            let update = self.rms.normalize(&gradient, &variance)?;

            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByStdDevState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByStdDev {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByStdDev {
    type State<S: Parameterized<P>> = ScaleByStdDevState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByStdDevState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, self.rms.initial_scale, None)?,
        })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Cumulative sums of squared gradients for [`ScaleByRss`], with the same structure `S` and shapes as the parameters.
/// Each sum includes its initial accumulator value.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByRssState<P: Parameter, S: Parameterized<P>> {
    /// One running sum of squared gradients per element.
    sum_of_squares: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByRssState<P, S> {
    /// Returns the sums of squared gradients, including the initial accumulator value.
    #[inline]
    pub fn sum_of_squares(&self) -> &S {
        &self.sum_of_squares
    }
}

/// Divides each gradient by the square root of its cumulative sum of squares, as in Adagrad by
/// [Duchi et al. (2011)](https://jmlr.org/papers/v12/duchi11a.html).
///
/// For a gradient element `g`, the sum starts at the configured accumulator value and grows by `s = s + g²`. Earlier
/// gradients retain their full weight, so the denominator never decreases. The update is `g / √(s + ε)` when
/// `s + ε > 0`. If both terms vanish, the update and its derivative are zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByRss {
    /// Initial value of each sum of squares.
    initial_accumulator_value: f64,

    /// Offset `ε` added inside the square root.
    epsilon: f64,
}

impl ScaleByRss {
    /// Creates a [`ScaleByRss`] with an initial accumulator value of `0.1` and `ε = 1e-7`.
    #[inline]
    pub fn new() -> Self {
        Self { initial_accumulator_value: 0.1, epsilon: 1e-7 }
    }

    /// Starts every sum of squares at `initial_accumulator_value`. A positive value contributes to the denominator from
    /// the first update onward.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `initial_accumulator_value` is negative or not finite.
    #[inline]
    pub fn with_initial_accumulator_value(mut self, initial_accumulator_value: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("initial_accumulator_value", initial_accumulator_value)?;
        self.initial_accumulator_value = initial_accumulator_value;
        Ok(self)
    }

    /// Adds `epsilon` inside the square root. The stored sum of squares excludes this offset.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the initial value of each sum of squares.
    #[inline]
    pub fn initial_accumulator_value(&self) -> f64 {
        self.initial_accumulator_value
    }

    /// Returns the offset `ε` added inside the square root.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }
}

impl Default for ScaleByRss {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByRss {
    type State<S: Parameterized<P>> = ScaleByRssState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByRssState {
            sum_of_squares: filled_statistics(parameters, self.initial_accumulator_value, None)?,
            parameter: PhantomData,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        mut state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let paths = validate_parameters(&gradients, parameters)?;
        validate_statistics("sum_of_squares", &paths, &state.sum_of_squares, parameters)?;

        for (output, stored_sum_of_squares) in gradients.parameters_mut().zip(state.sum_of_squares.parameters_mut()) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let sum_of_squares_type = stored_sum_of_squares.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let sum_of_squares =
                Add::add(&Mul::mul(&gradient, &gradient)?, &stored_sum_of_squares.convert_to(statistic_type)?)?;
            let regularized = Add::add(&sum_of_squares, &gradient.fill_like(self.epsilon)?)?;
            let update = safe_divide_by_root(&gradient, &regularized, None)?;

            *output = update.convert_to(data_type)?;
            *stored_sum_of_squares = sum_of_squares.convert_to(sum_of_squares_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByRssState {
            sum_of_squares: S::from_parameters(structure, state.sum_of_squares.into_parameters())?,
            parameter: PhantomData,
        };

        Ok((gradients, state))
    }
}

/// Moving averages of squared gradients and squared updates for [`ScaleByAdadelta`]. Both start at zero and have the
/// same structure `S` and shapes as the parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByAdadeltaState<P: Parameter, S: Parameterized<P>> {
    /// Moving averages of the squared gradients.
    squared_gradient_averages: S,

    /// Moving averages of the squared updates before any later transformations.
    squared_update_averages: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByAdadeltaState<P, S> {
    /// Returns the exponential moving averages of the squared gradients.
    #[inline]
    pub fn squared_gradient_averages(&self) -> &S {
        &self.squared_gradient_averages
    }

    /// Returns the exponential moving averages of the squared updates as computed by [`ScaleByAdadelta`], before any
    /// later transformations.
    #[inline]
    pub fn squared_update_averages(&self) -> &S {
        &self.squared_update_averages
    }
}

/// Scales gradients by the ratio of the root mean squares of recent updates and gradients, as in Adadelta by
/// [Zeiler (2012)](https://arxiv.org/abs/1212.5701).
///
/// For a gradient element `g`, Adadelta first updates `E[g²] = (1 − ρ) · g² + ρ · E[g²]`. The denominator therefore
/// includes the current gradient, while the numerator uses only previous updates. The result is
/// `u = (√(E[Δ²] + ε) / √(E[g²] + ε)) · g`.
///
/// Adadelta then records `E[Δ²] = (1 − ρ) · u² + ρ · E[Δ²]` for the next step. Any later scaling of `u`,
/// such as applying a learning rate, leaves this average unchanged.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByAdadelta {
    /// Decay rate `ρ` shared by both moving averages.
    rho: f64,

    /// Offset `ε` added inside both square roots.
    epsilon: f64,
}

impl ScaleByAdadelta {
    /// Creates a [`ScaleByAdadelta`] with `ρ = 0.9` and `ε = 1e-6`.
    #[inline]
    pub fn new() -> Self {
        Self { rho: 0.9, epsilon: 1e-6 }
    }

    /// Sets the decay rate for both averages. A larger `rho` gives past gradients and updates more weight.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `rho` is not in `[0, 1)`.
    #[inline]
    pub fn with_rho(mut self, rho: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("rho", rho)?;
        self.rho = rho;
        Ok(self)
    }

    /// Adds `epsilon` inside both square roots. A positive value keeps the initial numerator non-zero before any
    /// squared updates have accumulated.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is not positive and finite. The update also
    /// rejects a value that rounds to zero or infinity in the statistic data type.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_positive("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the decay rate `ρ` shared by both moving averages.
    #[inline]
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Returns the offset `ε` added inside both square roots.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Checks both averages against the validated paths before computing the Adadelta direction.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByAdadeltaState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByAdadeltaState<P, S>), OptimizerError> {
        validate_statistics("squared_gradient_averages", paths, &state.squared_gradient_averages, parameters)?;
        validate_statistics("squared_update_averages", paths, &state.squared_update_averages, parameters)?;

        let averages =
            state.squared_gradient_averages.parameters_mut().zip(state.squared_update_averages.parameters_mut());

        for (output, (stored_gradient_average, stored_update_average)) in gradients.parameters_mut().zip(averages) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let gradient_average_type = stored_gradient_average.r#type().data_type();
            let update_average_type = stored_update_average.r#type().data_type();

            // A zero offset freezes the update average and an infinite offset gives `∞ / ∞`.
            if statistic_type == DataType::F32 {
                validate_positive_f32("epsilon", self.epsilon)?;
            }

            let gradient = output.convert_to(statistic_type)?;
            let epsilon = gradient.fill_like(self.epsilon)?;
            let gradient_average = update_moment(
                &Mul::mul(&gradient, &gradient)?,
                &stored_gradient_average.convert_to(statistic_type)?,
                self.rho,
            )?;

            let update_average = stored_update_average.convert_to(statistic_type)?;
            let ratio = Div::div(
                &Add::add(&update_average, &epsilon)?.sqrt()?,
                &Add::add(&gradient_average, &epsilon)?.sqrt()?,
            )?;
            let update = Mul::mul(&ratio, &gradient)?;
            let update_average = update_moment(&Mul::mul(&update, &update)?, &update_average, self.rho)?;

            *output = update.convert_to(data_type)?;
            *stored_gradient_average = gradient_average.convert_to(gradient_average_type)?;
            *stored_update_average = update_average.convert_to(update_average_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdadeltaState {
            squared_gradient_averages: S::from_parameters(
                structure.clone(),
                state.squared_gradient_averages.into_parameters(),
            )?,
            squared_update_averages: S::from_parameters(structure, state.squared_update_averages.into_parameters())?,
            parameter: PhantomData,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByAdadelta {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByAdadelta {
    type State<S: Parameterized<P>> = ScaleByAdadeltaState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdadeltaState {
            squared_gradient_averages: filled_statistics(parameters, 0.0, None)?,
            squared_update_averages: filled_statistics(parameters, 0.0, None)?,
            parameter: PhantomData,
        })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Step count, momentum and squared norm estimates for [`ScaleByNovoGrad`]. Both sets of statistics have the same
/// structure `S` as the parameters. Momentum keeps the full shape of each parameter, while each squared norm estimate
/// is a rank-0 array.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByNovoGradState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Momentum of the normalized gradients, including any weight decay.
    first_moments: S,

    /// One moving average of the squared gradient norm per parameter.
    second_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByNovoGradState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the momentum of the normalized gradients, including any weight decay.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the moving averages of the squared gradient norms. Each average is a rank-0 array.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }
}

/// Normalizes each gradient by a single scale before accumulating momentum, as in NovoGrad by
/// [Ginsburg et al. (2019)](https://arxiv.org/abs/1905.11286).
///
/// For each gradient `g`, the first step sets `v = ‖g‖²`, the sum of squared elements over every axis. Later steps use
/// `v = (1 − β₂) · ‖g‖² + β₂ · v`. Every element of `g` shares the denominator `√(v + ε̄) + ε`.
///
/// NovoGrad adds weight decay after normalization. For parameter `θ`, the contribution to momentum is
/// `a = g / (√(v + ε̄) + ε) + λ · θ`. The first update sets `m = a`. Subsequent updates accumulate `m = β₁ · m + a`,
/// giving the new contribution its full weight. The returned update is the stored momentum converted to the gradient
/// data type.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByNovoGrad {
    /// Decay rate `β₁` for momentum.
    beta_1: f64,

    /// Decay rate `β₂` for the squared norm of each gradient.
    beta_2: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added inside the square root in the denominator.
    epsilon_root: f64,

    /// Coefficient `λ` of the parameter added to the normalized gradient.
    weight_decay: f64,

    /// Momentum storage type, or [`None`] to use the default for each parameter.
    first_moment_data_type: Option<DataType>,
}

impl ScaleByNovoGrad {
    /// Creates a [`ScaleByNovoGrad`] with `β₁ = 0.9`, `β₂ = 0.25`, `ε = 1e-8`, `ε̄ = 0` and no weight decay.
    #[inline]
    pub fn new() -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.25,
            epsilon: 1e-8,
            epsilon_root: 0.0,
            weight_decay: 0.0,
            first_moment_data_type: None,
        }
    }

    /// Sets the fraction of the previous momentum to retain. The new contribution keeps its full weight regardless of
    /// `beta_1`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_1", beta_1)?;
        self.beta_1 = beta_1;
        Ok(self)
    }

    /// Sets the decay rate for the average squared norm of each gradient. A larger `beta_2` gives previous norms more
    /// weight after the first update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_2", beta_2)?;
        self.beta_2 = beta_2;
        Ok(self)
    }

    /// Adds `epsilon` after taking the square root in the denominator. A positive value prevents division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Adds `epsilon_root` inside the square root in the denominator. A positive value keeps the derivative of the
    /// square root finite at zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon_root` is negative or not finite.
    #[inline]
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon_root", epsilon_root)?;
        self.epsilon_root = epsilon_root;
        Ok(self)
    }

    /// Adds `weight_decay` times the parameter to the normalized gradient before accumulating momentum. With zero
    /// weight decay the update does not need the parameter values.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        validate_finite("weight_decay", weight_decay)?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    /// Stores momentum in `data_type` between updates. NovoGrad converts the stored momentum to the gradient data type
    /// to produce the update. Choosing a narrower storage type can therefore round the current update as well as the
    /// momentum used on the next step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a signed floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("first_moment_data_type", data_type)?;
        self.first_moment_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the momentum decay rate `β₁`.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` for the average squared norm of each gradient.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the offset `ε` added after taking the square root in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the offset `ε̄` added inside the square root in the denominator.
    #[inline]
    pub fn epsilon_root(&self) -> f64 {
        self.epsilon_root
    }

    /// Returns the coefficient `λ` of the parameter added to the normalized gradient.
    #[inline]
    pub fn weight_decay(&self) -> f64 {
        self.weight_decay
    }

    /// Returns the momentum storage type, or [`None`] to use `f64` for `f64` parameters and `f32` otherwise.
    #[inline]
    pub fn first_moment_data_type(&self) -> Option<DataType> {
        self.first_moment_data_type
    }
}

impl Default for ScaleByNovoGrad {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByNovoGrad {
    type State<S: Parameterized<P>> = ScaleByNovoGradState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let second_moments = parameters
            .parameters()
            .map(|parameter| {
                Ok(parameter.zero_count_like()?.convert_to(statistic_type(parameter.r#type().data_type()))?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(ScaleByNovoGradState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, self.first_moment_data_type)?,
            second_moments: S::from_parameters(parameters.parameter_structure(), second_moments)?,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        mut state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let paths = validate_parameters(&gradients, parameters)?;
        validate_statistics("first_moments", &paths, &state.first_moments, parameters)?;
        validate_structure("second_moments", &paths, &state.second_moments)?;

        let count = state.count.increment_count()?;
        let first_update = count.equal(&count.fill_like(1i32)?)?;

        let statistics = state.first_moments.parameters_mut().zip(state.second_moments.parameters_mut());

        for ((output, parameter), (stored_first_moment, stored_second_moment)) in
            gradients.parameters_mut().zip(parameters.parameters()).zip(statistics)
        {
            validate_scalar("second_moments", stored_second_moment, ValidationSource::State)?;
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;

            // Sum the squares directly. Taking a norm and squaring it would introduce a square root with a singular
            // derivative at zero.
            let squared_norm = Mul::mul(&gradient, &gradient)?.reduce(&gradient.all_axes(), ReductionKind::Sum)?;
            let second_moment = first_update.select(
                &squared_norm,
                &update_moment(&squared_norm, &stored_second_moment.convert_to(statistic_type)?, self.beta_2)?,
            )?;
            let denominator = root_denominator(&second_moment, self.epsilon_root, self.epsilon)?;

            let normalized = Div::div(&gradient, &denominator)?;
            let addition = if self.weight_decay == 0.0 {
                normalized
            } else {
                let parameter = parameter.convert_to(statistic_type)?;
                Add::add(&normalized, &Mul::mul(&parameter.fill_like(self.weight_decay)?, &parameter)?)?
            };
            let first_moment = stored_first_moment.convert_to(statistic_type)?;
            let accumulated = Add::add(&Mul::mul(&first_moment.fill_like(self.beta_1)?, &first_moment)?, &addition)?;
            let first_moment = first_update.select(&addition, &accumulated)?;

            // Round to the storage type before returning the update so it agrees with the momentum kept for the next
            // step.
            let first_moment = first_moment.convert_to(first_moment_type)?;
            *output = first_moment.convert_to(data_type)?;
            *stored_first_moment = first_moment;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByNovoGradState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

/// Computes `√(value + ε̄) + ε`. When the inner offset vanishes in statistic precision, the root uses a zero derivative
/// at zero so that a regularized quotient can be differentiated there.
pub(super) fn root_denominator<P: OptimizerValue>(
    value: &P,
    epsilon_root: f64,
    epsilon: f64,
) -> Result<P, OptimizerError> {
    let root = if epsilon_root == 0.0 || (value.r#type().data_type() == DataType::F32 && epsilon_root as f32 == 0.0) {
        safe_sqrt(value)?
    } else {
        Add::add(value, &value.fill_like(epsilon_root)?)?.sqrt()?
    };
    if epsilon == 0.0 { Ok(root) } else { Ok(Add::add(&root, &value.fill_like(epsilon)?)?) }
}

/// Divides `numerator` by the square root of a regularized sum of squares. When both the sum and the offset vanish,
/// use zero for the update and its derivative. Protect the input before taking the root so the discarded branch
/// cannot introduce a non-finite derivative.
///
/// For a factored estimate, compute the root and zero test on the reduced axes before broadcasting to the numerator.
pub(super) fn safe_divide_by_root<P: OptimizerValue>(
    numerator: &P,
    value: &P,
    broadcast_axes: Option<&[usize]>,
) -> Result<P, OptimizerError> {
    let at_zero = value.equal(&value.fill_like(0f64)?)?;
    let root = at_zero.select(&value.fill_like(1f64)?, value)?.sqrt()?;
    let (at_zero, root) = match broadcast_axes {
        Some(axes) => (at_zero.broadcast_like(numerator, axes)?, root.broadcast_like(numerator, axes)?),
        None => (at_zero, root),
    };
    let update = Div::div(numerator, &root)?;
    Ok(at_zero.select(&update.fill_like(0f64)?, &update)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayOperation, ArrayType, EagerContext, LinearizationTracer, Typed, differentiate_at};

    use crate::tests::{
        PARITY_GRADIENTS, assert_parity, parity_updates, state_paths, vector_updates, vector_updates_with_state,
    };

    use super::*;

    /// Differentiates the first scalar update with respect to its gradient at zero.
    fn derivative_at_zero(
        optimizer: impl Optimizer<LinearizationTracer<EagerContext<Array, ArrayOperation<Array>>>>,
    ) -> f32 {
        let derivative = differentiate_at(Array::scalar(0f32).unwrap())
            .gradient(|gradient| {
                let state = optimizer.initialize(&gradient).unwrap();
                Ok(optimizer.update(&gradient, gradient.clone(), state).unwrap().0)
            })
            .unwrap();
        derivative.elements::<f32>().unwrap()[0]
    }

    #[test]
    fn test_scale_by_rms_new() {
        let rms = ScaleByRms::new();
        assert_eq!((rms.decay(), rms.epsilon(), rms.initial_scale()), (0.9, 1e-8, 0.0));
        assert!(rms.epsilon_in_sqrt());
        assert!(!rms.bias_correction());
        assert_eq!(ScaleByRms::default(), rms);
    }

    #[test]
    fn test_scale_by_rms_with_decay() {
        assert_eq!(ScaleByRms::new().with_decay(0.5).unwrap().decay(), 0.5);
    }

    #[test]
    fn test_scale_by_rms_with_epsilon() {
        assert_eq!(ScaleByRms::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_rms_with_initial_scale() {
        assert_eq!(ScaleByRms::new().with_initial_scale(1.0).unwrap().initial_scale(), 1.0);
    }

    #[test]
    fn test_scale_by_rms_with_initial_scale_invalid() {
        assert!(matches!(
            ScaleByRms::new().with_initial_scale(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_scale` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_rms_with_epsilon_in_sqrt() {
        assert!(!ScaleByRms::new().with_epsilon_in_sqrt(false).epsilon_in_sqrt());
    }

    #[test]
    fn test_scale_by_rms_with_bias_correction() {
        assert!(ScaleByRms::new().with_bias_correction(true).bias_correction());
    }

    #[test]
    fn test_scale_by_rms_initialize() {
        assert_eq!(
            state_paths(&ScaleByRms::new()),
            vec!["$.count", "$.second_moments[\"bias\"]", "$.second_moments[\"weights\"]"],
        );
    }

    #[test]
    fn test_scale_by_rms_update() {
        // With `β = 0.5` and `ε = 0` outside the square root, the first gradient `2` gives `v = 2` and an update of
        // `2 / √2`. The next gradient `1` gives `v = 0.5 + 1 = 1.5` and an update of `1 / √1.5`.
        let rms = ScaleByRms::new().with_decay(0.5).unwrap().with_epsilon(0.0).unwrap().with_epsilon_in_sqrt(false);
        let (updates, state) = vector_updates_with_state(&rms, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![2.0f32 / 2.0f32.sqrt()], vec![1.0f32 / 1.5f32.sqrt()]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.second_moments()[0], Array::vector(vec![1.5f32]).unwrap());

        // With bias correction and `ε` inside the square root, the first estimate is `v̂ = 2 / 0.5 = 4`, so the update
        // is `2 / √4 = 1`.
        let rms = rms.with_epsilon_in_sqrt(true).with_bias_correction(true);
        assert_eq!(vector_updates(&rms, &[0.0], &[&[2.0]]), vec![vec![1.0]]);
    }

    #[test]
    fn test_scale_by_rms_update_derivative_at_zero() {
        for epsilon in [1e-30, 1e-40] {
            let rms = ScaleByRms::new().with_epsilon(epsilon).unwrap();
            let actual = derivative_at_zero(rms);
            let expected = (epsilon as f32).sqrt().recip();
            assert!((actual / expected - 1.0).abs() < 1e-6, "expected {expected:e} but got {actual:e}");
        }
    }

    #[test]
    fn test_scale_by_rms_update_reference_trajectory() {
        const SCALE_BY_RMS: [[f32; 9]; 4] = [
            [
                0.15752427,
                -0.31272915,
                0.46346214,
                0.60787743,
                -0.15752427,
                0.31272915,
                -0.46346214,
                0.7445292,
                -0.8724102,
            ],
            [-0.087963305, 0.42880952, 0.1721581, 0.3358618, 0.51404244, -0.6672229, 0.1721581, -0.3292432, 0.55126655],
            [0.5703381, -0.19099836, -0.37923977, -0.2793243, 0.09566334, 0.78547066, 0.47026053, 0.69907, -0.17549802],
            [0.41744286, 0.3169357, -0.70395887, 0.20721038, -0.61656904, 0.097446084, -0.87121, 0.3848147, 0.56903976],
        ];

        let optimizer = ScaleByRms::new()
            .with_decay(0.8)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_initial_scale(0.5)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_RMS);

        const SCALE_BY_RMS_BIAS_CORRECTED: [[f32; 9]; 4] = [
            [
                0.99009895,
                -0.99502486,
                0.9966778,
                0.99750626,
                -0.99009895,
                0.99502486,
                -0.9966778,
                0.998004,
                -0.99833614,
            ],
            [-0.64619297, 1.0863482, 0.4663364, 0.6525178, 1.2802275, -1.2210063, 0.4663364, -0.5462267, 0.7313734],
            [1.4864877, -0.5310623, -0.95677614, -0.58920366, 0.27309397, 1.17486, 1.0863482, 1.0503683, -0.2678028],
            [0.9923525, 0.84959054, -1.3168156, 0.4645519, -1.3047079, 0.15973875, -1.3956803, 0.6041104, 0.8557635],
        ];

        let optimizer = ScaleByRms::new()
            .with_decay(0.8)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_initial_scale(0.0)
            .unwrap()
            .with_epsilon_in_sqrt(false)
            .with_bias_correction(true);
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_RMS_BIAS_CORRECTED);
    }

    #[test]
    fn test_scale_by_std_dev_new() {
        let std_dev = ScaleByStdDev::new();
        assert_eq!((std_dev.decay(), std_dev.epsilon(), std_dev.initial_scale()), (0.9, 1e-8, 0.0));
        assert!(std_dev.epsilon_in_sqrt());
        assert!(!std_dev.bias_correction());
        assert_eq!(ScaleByStdDev::default(), std_dev);
    }

    #[test]
    fn test_scale_by_std_dev_with_decay() {
        assert_eq!(ScaleByStdDev::new().with_decay(0.5).unwrap().decay(), 0.5);
    }

    #[test]
    fn test_scale_by_std_dev_with_decay_invalid() {
        assert!(matches!(
            ScaleByStdDev::new().with_decay(-0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay` must be in `[0, 1)` but got `-0.5`",
        ));
    }

    #[test]
    fn test_scale_by_std_dev_with_epsilon() {
        assert_eq!(ScaleByStdDev::new().with_epsilon(1.0).unwrap().epsilon(), 1.0);
    }

    #[test]
    fn test_scale_by_std_dev_with_initial_scale() {
        assert_eq!(ScaleByStdDev::new().with_initial_scale(2.0).unwrap().initial_scale(), 2.0);
    }

    #[test]
    fn test_scale_by_std_dev_with_epsilon_in_sqrt() {
        assert!(!ScaleByStdDev::new().with_epsilon_in_sqrt(false).epsilon_in_sqrt());
    }

    #[test]
    fn test_scale_by_std_dev_with_bias_correction() {
        assert!(ScaleByStdDev::new().with_bias_correction(true).bias_correction());
    }

    #[test]
    fn test_scale_by_std_dev_initialize() {
        assert_eq!(
            state_paths(&ScaleByStdDev::new()),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_scale_by_std_dev_update() {
        // With `β = 0.5`, the first gradient `2` gives a mean and variance of `1`. The next gradient `4` gives a mean
        // of `2.5` and a variance of `0.5 · (1 + 0.5 · (4 - 1)²) = 2.75`.
        let std_dev =
            ScaleByStdDev::new().with_decay(0.5).unwrap().with_epsilon(0.0).unwrap().with_epsilon_in_sqrt(false);
        let (updates, state) = vector_updates_with_state(&std_dev, &[0.0], &[&[2.0], &[4.0]]);
        assert_eq!(updates, vec![vec![2.0], vec![4.0f32 / 2.75f32.sqrt()]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0], Array::vector(vec![2.5f32]).unwrap());
        assert_eq!(state.second_moments()[0], Array::vector(vec![2.75f32]).unwrap());

        // The initial second moment contributes `0.5 · 4` to the first variance. Bias correction divides that
        // contribution by `0.5`, giving an update of `2 / √4 = 1`.
        let std_dev = std_dev.with_initial_scale(4.0).unwrap().with_bias_correction(true);
        assert_eq!(vector_updates(&std_dev, &[0.0], &[&[2.0]]), vec![vec![1.0]]);
    }

    #[test]
    fn test_scale_by_std_dev_update_constant_gradient() {
        // For a constant gradient `g` and zero initialization, the variance is `g² · βᵗ · (1 - βᵗ)`. Subtracting
        // separately rounded moments gave a negative result for `5.5` and a spurious positive one for `1`.
        let updates = vector_updates(&ScaleByStdDev::new(), &[0.0, 0.0], &[&[5.5, 1.0][..]; 300]);
        for (step, update) in updates.iter().enumerate() {
            let weight = 0.9f64.powi(step as i32 + 1);
            for (&value, gradient) in update.iter().zip([5.5, 1.0]) {
                let variance = gradient * gradient * weight * (1.0 - weight);
                let expected = gradient / (variance + 1e-8).sqrt();
                assert!((f64::from(value) / expected - 1.0).abs() < 1e-3);
            }
        }

        // With bias correction the variance is exactly zero from the first observation onward.
        let std_dev = ScaleByStdDev::new().with_decay(0.99).unwrap().with_bias_correction(true);
        let expected = 9.1f32 / 1e-8f32.sqrt();
        assert_eq!(vector_updates(&std_dev, &[0.0], &[&[9.1], &[9.1]]), vec![vec![expected]; 2]);
    }

    #[test]
    fn test_scale_by_std_dev_update_derivative_at_zero() {
        for epsilon in [1e-30, 1e-40] {
            let std_dev = ScaleByStdDev::new().with_epsilon(epsilon).unwrap();
            let actual = derivative_at_zero(std_dev);
            let expected = (epsilon as f32).sqrt().recip();
            assert!((actual / expected - 1.0).abs() < 1e-6, "expected {expected:e} but got {actual:e}");
        }
    }

    #[test]
    fn test_scale_by_std_dev_update_reference_trajectory() {
        const SCALE_BY_STDDEV: [[f32; 9]; 4] = [
            [
                0.15760252,
                -0.31334266,
                0.46546605,
                0.61242026,
                -0.15760252,
                0.31334266,
                -0.46546605,
                0.75292325,
                -0.8860011,
            ],
            [-0.0879682, 0.42901406, 0.17335007, 0.3411043, 0.5155096, -0.6693719, 0.17235847, -0.32995933, 0.5517294],
            [
                0.57471585,
                -0.19100928,
                -0.3793812,
                -0.28070515,
                0.09602308,
                0.7886762,
                0.47089556,
                0.7128596,
                -0.17594965,
            ],
            [
                0.42533037,
                0.31739742,
                -0.70887953,
                0.20897363,
                -0.6173105,
                0.097936414,
                -0.8788411,
                0.3973672,
                0.5698076,
            ],
        ];

        let optimizer = ScaleByStdDev::new()
            .with_decay(0.8)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_initial_scale(0.5)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_STDDEV);

        const SCALE_BY_STDDEV_BIAS_CORRECTED: [[f32; 9]; 3] = [
            [-0.6175402, 1.1070186, 0.9588588, 1.9177179, 1.4905984, -1.334157, 0.49686614, -0.57262725, 0.73977494],
            [1.948894, -0.5274106, -0.95994276, -0.6489998, 0.31264213, 1.2213022, 1.1146809, 1.3145647, -0.2745156],
            [1.5330614, 0.8667279, -1.4135908, 0.5294052, -1.3183607, 0.16592452, -1.4910911, 0.8047948, 0.8622698],
        ];

        let optimizer = ScaleByStdDev::new()
            .with_decay(0.8)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_initial_scale(0.0)
            .unwrap()
            .with_epsilon_in_sqrt(true)
            .with_bias_correction(true);

        // Subtracting separately rounded moments can obscure the exact zero variance on the first step. Check it
        // directly before comparing the remaining steps with the reference values.
        let updates = parity_updates(&optimizer);
        assert_eq!(updates[0], PARITY_GRADIENTS[0].map(|gradient| gradient / 1e-3f32.sqrt()));
        assert_parity(&updates[1..], &SCALE_BY_STDDEV_BIAS_CORRECTED);
    }

    #[test]
    fn test_scale_by_rss_new() {
        let rss = ScaleByRss::new();
        assert_eq!((rss.initial_accumulator_value(), rss.epsilon()), (0.1, 1e-7));
        assert_eq!(ScaleByRss::default(), rss);
    }

    #[test]
    fn test_scale_by_rss_with_initial_accumulator_value() {
        assert_eq!(ScaleByRss::new().with_initial_accumulator_value(0.0).unwrap().initial_accumulator_value(), 0.0);
    }

    #[test]
    fn test_scale_by_rss_with_epsilon() {
        assert_eq!(ScaleByRss::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_rss_with_epsilon_invalid() {
        assert!(matches!(
            ScaleByRss::new().with_epsilon(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_rss_initialize() {
        assert_eq!(
            state_paths(&ScaleByRss::new()),
            vec!["$.sum_of_squares[\"bias\"]", "$.sum_of_squares[\"weights\"]"],
        );
    }

    #[test]
    fn test_scale_by_rss_update() {
        // With zero initialization and `ε = 0`, the first gradient `2` gives `s = 4` and an update of `2 / √4 = 1`. The
        // next gradient `3` gives `s = 13` and an update of `3 / √13`. An element whose sum is still zero gets a zero
        // update.
        let rss = ScaleByRss::new().with_initial_accumulator_value(0.0).unwrap().with_epsilon(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&rss, &[0.0, 0.0], &[&[2.0, 0.0], &[3.0, 0.0]]);
        assert_eq!(updates, vec![vec![1.0, 0.0], vec![3.0f32 / 13.0f32.sqrt(), 0.0]]);
        assert_eq!(state.sum_of_squares()[0], Array::vector(vec![13.0f32, 0.0]).unwrap());
    }

    #[test]
    fn test_scale_by_rss_update_derivative_at_zero() {
        // A positive offset gives a non-zero slope even before the first non-zero gradient.
        for (epsilon, expected) in [(0.25, 2f32), (1e-40, 1e-40f32.sqrt().recip()), (0.0, 0.0)] {
            let rss = ScaleByRss::new().with_initial_accumulator_value(0.0).unwrap().with_epsilon(epsilon).unwrap();
            assert_eq!(derivative_at_zero(rss), expected);
        }
    }

    #[test]
    fn test_scale_by_rss_update_reference_trajectory() {
        const SCALE_BY_RSS: [[f32; 9]; 4] = [
            [0.21770017, -0.40740043, 0.556128, 0.6657427, -0.21770017, 0.40740043, -0.556128, 0.74452925, -0.80106884],
            [-0.108210914, 0.453796, 0.18227066, 0.31583324, 0.546812, -0.6316664, 0.18227066, -0.28542322, 0.42334926],
            [
                0.54455525,
                -0.17859991,
                -0.34249386,
                -0.23049663,
                0.0907592,
                0.57926047,
                0.41465583,
                0.4957578,
                -0.120081685,
            ],
            [
                0.34124526,
                0.2587746,
                -0.51409477,
                0.15188171,
                -0.4782433,
                0.06422938,
                -0.59814197,
                0.24059744,
                0.33892354,
            ],
        ];

        let optimizer = ScaleByRss::new().with_initial_accumulator_value(0.2).unwrap().with_epsilon(1e-3).unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_RSS);
    }

    #[test]
    fn test_scale_by_adadelta_new() {
        let adadelta = ScaleByAdadelta::new();
        assert_eq!((adadelta.rho(), adadelta.epsilon()), (0.9, 1e-6));
        assert_eq!(ScaleByAdadelta::default(), adadelta);
    }

    #[test]
    fn test_scale_by_adadelta_with_rho() {
        assert_eq!(ScaleByAdadelta::new().with_rho(0.5).unwrap().rho(), 0.5);
    }

    #[test]
    fn test_scale_by_adadelta_with_rho_invalid() {
        assert!(matches!(
            ScaleByAdadelta::new().with_rho(1.0),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`rho` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_scale_by_adadelta_with_epsilon_invalid() {
        assert!(matches!(
            ScaleByAdadelta::new().with_epsilon(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_adadelta_with_epsilon() {
        assert_eq!(ScaleByAdadelta::new().with_epsilon(1.0).unwrap().epsilon(), 1.0);
    }

    #[test]
    fn test_scale_by_adadelta_initialize() {
        assert_eq!(
            state_paths(&ScaleByAdadelta::new()),
            vec![
                "$.squared_gradient_averages[\"bias\"]",
                "$.squared_gradient_averages[\"weights\"]",
                "$.squared_update_averages[\"bias\"]",
                "$.squared_update_averages[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_scale_by_adadelta_update() {
        // With `ρ = 0.5` and `ε = 1`, the first gradient `2` gives `E[g²] = 2` and `u₁ = (√1 / √3) · 2`. Only then does
        // `E[Δ²]` become `0.5 · u₁²`. The next gradient `1` gives `E[g²] = 1.5` and an update of
        // `(√(E[Δ²] + 1) / √2.5) · 1`.
        let adadelta = ScaleByAdadelta::new().with_rho(0.5).unwrap().with_epsilon(1.0).unwrap();
        let first = 1.0f32.sqrt() / 3.0f32.sqrt() * 2.0;
        let update_average = 0.5f32 * (first * first) + 0.5 * 0.0;
        let second = (update_average + 1.0).sqrt() / 2.5f32.sqrt() * 1.0;
        let (updates, state) = vector_updates_with_state(&adadelta, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![first], vec![second]]);
        assert_eq!(state.squared_gradient_averages()[0], Array::vector(vec![1.5f32]).unwrap());
        let average = 0.5 * (update_average + second * second);
        assert_eq!(state.squared_update_averages()[0], Array::vector(vec![average]).unwrap());
    }

    #[test]
    fn test_scale_by_adadelta_update_with_unrepresentable_epsilon() {
        let adadelta = ScaleByAdadelta::new().with_epsilon(1e-50).unwrap();
        let wide = Array::scalar(0f64).unwrap();
        let state = adadelta.initialize(&wide).unwrap();
        assert_eq!(adadelta.update(&wide, wide.clone(), state).unwrap().0, wide);

        let gradient = Array::scalar(0f32).unwrap();
        let state = adadelta.initialize(&gradient).unwrap();
        assert!(matches!(
            adadelta.update(&gradient, gradient.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` `1e-50` rounds to `0` in `f32`",
        ));

        let adadelta = adadelta.with_epsilon(1e300).unwrap();
        let state = adadelta.initialize(&gradient).unwrap();
        assert!(matches!(
            adadelta.update(&gradient, gradient.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` `1e300` rounds to `inf` in `f32`",
        ));
    }

    #[test]
    fn test_scale_by_adadelta_update_reference_trajectory() {
        const SCALE_BY_ADADELTA: [[f32; 9]; 4] = [
            [
                0.057735026,
                -0.06666667,
                0.06882472,
                0.06963106,
                -0.057735026,
                0.06666667,
                -0.06882472,
                0.07001401,
                -0.070224695,
            ],
            [
                -0.03666178,
                0.077022344,
                0.03345411,
                0.04771904,
                0.08533202,
                -0.08758205,
                0.03345411,
                -0.040207546,
                0.054111566,
            ],
            [
                0.0885608,
                -0.03998896,
                -0.059863176,
                -0.039374955,
                0.020857787,
                0.09539087,
                0.0682116,
                0.068724155,
                -0.018594522,
            ],
            [
                0.0720393,
                0.057674613,
                -0.08502728,
                0.028576512,
                -0.08687417,
                0.014048095,
                -0.09418711,
                0.041634664,
                0.051659364,
            ],
        ];

        let optimizer = ScaleByAdadelta::new().with_rho(0.8).unwrap().with_epsilon(1e-3).unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_ADADELTA);
    }

    #[test]
    fn test_scale_by_novo_grad_new() {
        let scale = ScaleByNovoGrad::new();
        assert_eq!(
            (scale.beta_1(), scale.beta_2(), scale.epsilon(), scale.epsilon_root(), scale.weight_decay()),
            (0.9, 0.25, 1e-8, 0.0, 0.0),
        );
        assert_eq!(scale.first_moment_data_type(), None);
        assert_eq!(ScaleByNovoGrad::default(), scale);
    }

    #[test]
    fn test_scale_by_novo_grad_with_beta_1() {
        assert_eq!(ScaleByNovoGrad::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_novo_grad_with_beta_2() {
        assert_eq!(ScaleByNovoGrad::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_novo_grad_with_epsilon() {
        assert_eq!(ScaleByNovoGrad::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_novo_grad_with_epsilon_root() {
        assert_eq!(ScaleByNovoGrad::new().with_epsilon_root(1e-3).unwrap().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_scale_by_novo_grad_with_weight_decay() {
        assert_eq!(ScaleByNovoGrad::new().with_weight_decay(0.5).unwrap().weight_decay(), 0.5);
    }

    #[test]
    fn test_scale_by_novo_grad_with_weight_decay_invalid() {
        assert!(matches!(
            ScaleByNovoGrad::new().with_weight_decay(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`weight_decay` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_novo_grad_with_first_moment_data_type() {
        let novo_grad = ScaleByNovoGrad::new().with_first_moment_data_type(DataType::F64).unwrap();
        assert_eq!(novo_grad.first_moment_data_type(), Some(DataType::F64));
    }

    #[test]
    fn test_scale_by_novo_grad_initialize() {
        // NovoGrad stores one rank-0 second moment per parameter, even for a vector.
        assert_eq!(
            state_paths(&ScaleByNovoGrad::new()),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let state = ScaleByNovoGrad::new().initialize(&parameters).unwrap();
        assert_eq!(state.second_moments()[0].r#type().as_ref(), &ArrayType::scalar(DataType::F32));
    }

    #[test]
    fn test_scale_by_novo_grad_update() {
        // With `β₁ = β₂ = 0.5` and `ε = 0`, the first gradient `[3, 4]` sets `v` directly to its squared norm `25`,
        // giving `m = [3, 4] / 5`. The next gradient `[0, 1]` has squared norm `1`, so `v = 0.5 + 12.5 = 13` and
        // `m = 0.5 · [0.6, 0.8] + [0, 1] / √13`.
        let novo_grad = ScaleByNovoGrad::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap();
        let (updates, state) = vector_updates_with_state(&novo_grad, &[1.0, 1.0], &[&[3.0, 4.0], &[0.0, 1.0]]);
        assert_eq!(
            updates,
            vec![
                vec![3.0f32 / 5.0, 4.0f32 / 5.0],
                vec![0.5f32 * (3.0f32 / 5.0) + 0.0, 0.5f32 * (4.0f32 / 5.0) + 1.0 / 13.0f32.sqrt()],
            ],
        );
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0].elements::<f32>().unwrap(), updates[1]);
        assert_eq!(state.second_moments()[0], Array::scalar(13.0f32).unwrap());

        // Weight decay adds `0.5 · θ` after dividing both gradient elements by `5`.
        let novo_grad = novo_grad.with_weight_decay(0.5).unwrap();
        assert_eq!(
            vector_updates(&novo_grad, &[1.0, 2.0], &[&[3.0, 4.0]]),
            vec![vec![3.0f32 / 5.0 + 0.5, 4.0f32 / 5.0 + 1.0,]],
        );
    }

    #[test]
    fn test_scale_by_novo_grad_update_without_weight_decay() {
        // Converting this parameter to `f32` would overflow. Multiplying the resulting infinity by zero would turn the
        // update into a NaN.
        let parameter = Array::scalar(1e100f64).unwrap();
        let gradient = Array::scalar(1.0f32).unwrap();
        let novo_grad = ScaleByNovoGrad::new();
        let state = novo_grad.initialize(&parameter).unwrap();
        let (update, _) = novo_grad.update(&parameter, gradient.clone(), state).unwrap();
        assert_eq!(update, gradient);
    }

    #[test]
    fn test_scale_by_novo_grad_update_derivative_at_zero() {
        // Either offset can regularize the first scalar update at a zero gradient.
        for (epsilon, epsilon_root, expected) in [(0.0, 1.0, 1f32), (0.5, 0.0, 2.0)] {
            let novo_grad =
                ScaleByNovoGrad::new().with_epsilon(epsilon).unwrap().with_epsilon_root(epsilon_root).unwrap();
            assert_eq!(derivative_at_zero(novo_grad), expected);
        }
    }

    #[test]
    fn test_scale_by_novo_grad_update_mismatched_state() {
        let optimizer = ScaleByNovoGrad::new();
        let parameter = Array::scalar(0.0f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        state.second_moments = Array::vector(vec![0.0f32]).unwrap();

        assert!(matches!(
            optimizer.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `second_moments` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_scale_by_novo_grad_update_reference_trajectory() {
        const SCALE_BY_NOVOGRAD: [[f32; 9]; 4] = [
            [0.31645396, -0.6329079, 0.9993619, 0.5188519, -0.15471296, 0.23442593, -0.5141389, 0.6735648, -0.5532778],
            [
                0.18284416,
                0.090204924,
                1.4033545,
                0.8080867,
                0.17243837,
                -0.24625666,
                -0.542165,
                0.5150883,
                -0.000989998,
            ],
            [1.0962481, -0.36545405, 0.9962599, 0.6813044, 0.15567619, 0.4203881, -0.40959767, 1.2085596, -0.113124676],
            [1.5941248, -0.10250023, 0.4486553, 0.9865061, -0.3300337, 0.47248536, -1.3071405, 1.6378456, 0.33967584],
        ];

        let optimizer = ScaleByNovoGrad::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_weight_decay(0.1)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_NOVOGRAD);
    }
}
