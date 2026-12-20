//! Adam and its variants use a history of gradients to choose a separate scale for each parameter element.
//!
//! [`ScaleByAdam`] divides a moving average of the gradients by an estimate of their root-mean-square. Enable Nesterov
//! momentum for NAdam. If the denominator shrinks too quickly, [`ScaleByAmsgrad`] keeps its largest estimate so far,
//! while [`ScaleByYogi`] limits how much the second moment can change in one step. [`ScaleByRadam`] delays the division
//! until enough gradients have contributed to the estimate.
//!
//! The other variants change what the optimizer measures. [`ScaleByAdamax`] tracks an exponentially weighted infinity
//! norm, [`ScaleByBelief`] measures how closely the moving average predicts each gradient, and [`ScaleByAdan`] uses
//! differences between consecutive gradients to correct the direction and scale of the update.
//!
//! For a gradient `g` and decay rate `β`, the moving average follows `m = β · m + (1 - β) · g`. Starting at zero biases
//! the first few averages toward zero. Bias correction divides `m` by `1 - βᵗ`, where `t` counts updates through the
//! current step.
//!
//! Each transformation returns updates in the data type of the corresponding gradient. Follow it with
//! [`ScaleBySchedule::learning_rate`](crate::ScaleBySchedule::learning_rate) to apply the learning rate and its sign.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Parameter, ParameterPath, Parameterized, Sub};
use ryft_macros::Parameterized;

use crate::transformations::rms::root_denominator;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, ValidationSource,
    bias_corrected, bias_correction, filled_statistics, initial_count, statistic_type, statistic_type_for,
    update_moment, validate_decay_rate, validate_finite, validate_floating_point, validate_non_negative,
    validate_parameters, validate_real, validate_statistics,
};

/// Step count and per-element statistics for [`ScaleByAdam`], [`ScaleByRadam`], [`ScaleByYogi`], [`ScaleByAdamax`] and
/// [`ScaleByBelief`]. The statistics have the same structure `S` and array shapes as the parameters. For example, the
/// first moment of `$.weights` has the path `$.first_moments.weights`.
///
/// By default, `f64` parameters use `f64` statistics and others use `f32`, with one exception. [`ScaleByAdam`] stores
/// both moments in `bf16` for `bf16` parameters. Updates preserve the storage types of the supplied state.
///
/// Adamax uses the second moment field for its exponentially weighted infinity norms. AdaBelief stores its squared
/// prediction error averages, including the offset added at each step.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByAdamState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Moving average of each gradient before bias correction.
    first_moments: S,

    /// Second moments, Adamax infinity norms or AdaBelief prediction error averages, as stored between steps.
    second_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByAdamState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the exponential moving averages of the gradients before bias correction.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the second statistics before bias correction. [`ScaleByAdamax`] stores exponentially weighted infinity
    /// norms and [`ScaleByBelief`] stores averages of squared prediction errors with the added offset.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }
}

/// Divides the moving average of each gradient by its estimated root-mean-square, as in Adam by
/// [Kingma and Ba (2015)](https://arxiv.org/abs/1412.6980).
///
/// At step `t`, starting at `1`, the gradient `g` contributes to two moving averages. The first tracks the gradient,
/// `m = β₁ · m + (1 − β₁) · g`, and the second tracks its square, `v = β₂ · v + (1 − β₂) · g²`. Both start at zero.
/// Adam corrects this initial bias with `m̂ = m / (1 − β₁ᵗ)` and `v̂ = v / (1 − β₂ᵗ)`. The update is
/// `m̂ / (√(v̂ + ε̄) + ε)`.
///
/// With [`Self::with_nesterov`] enabled, the numerator also includes the current gradient directly.
/// This gives the NAdam estimate `m̂ = β₁ · m / (1 − β₁ᵗ⁺¹) + (1 − β₁) · g / (1 − β₁ᵗ)` from
/// [Dozat (2016)](https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ). The stored moments are unchanged by this choice.
///
/// By default, both moments use the parameter's data type for `bf16` and `f64` parameters and `f32` otherwise.
/// [`Self::with_first_moment_data_type`] overrides the storage type of the first moments. Adam computes the update
/// before rounding either moment for the next step.
///
/// Apply the learning rate and its sign in a later transformation such as
/// [`ScaleBySchedule::learning_rate`](crate::ScaleBySchedule::learning_rate).
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByAdam {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Decay rate `β₂` for the moving average of the squared gradients.
    beta_2: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added inside the square root in the denominator.
    epsilon_root: f64,

    /// Whether to use Nesterov momentum in the numerator.
    nesterov: bool,

    /// Storage type for the first moments, or [`None`] to use the default for each parameter.
    first_moment_data_type: Option<DataType>,
}

impl ScaleByAdam {
    /// Creates a [`ScaleByAdam`] with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, `ε̄ = 0` and Nesterov momentum disabled.
    #[inline]
    pub fn new() -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon: 1e-8,
            epsilon_root: 0.0,
            nesterov: false,
            first_moment_data_type: None,
        }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets the decay rate for the average squared gradient. A larger `beta_2` makes the denominator respond more
    /// slowly to changes in gradient magnitude.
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

    /// Sets the term `ε̄` in `√(v̂ + ε̄)`, where `v̂` estimates the second moment. A positive `epsilon_root` keeps the
    /// derivative of the square root finite at zero when differentiating through an update (e.g., in meta-learning).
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

    /// Enables NAdam when `nesterov` is `true`. The numerator then combines the current gradient with the moving
    /// average. Set `nesterov` to `false` to use the Adam estimate.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Stores the first moments in `data_type` between updates. A narrower type saves memory but rounds the values used
    /// on the next step. Adam still computes the moments in `f64` for `f64` gradients and in `f32` otherwise.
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

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` for the average squared gradient.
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

    /// Returns whether the numerator uses Nesterov momentum.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Returns the storage type for first moments, or [`None`] to use the same type as each second moment.
    #[inline]
    pub fn first_moment_data_type(&self) -> Option<DataType> {
        self.first_moment_data_type
    }

    /// Checks the moments against the validated paths and applies Adam without rectification.
    #[inline]
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        gradients: S,
        state: ScaleByAdamState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByAdamState<P, S>), OptimizerError> {
        self.update_with_rectification(parameters, gradients, state, paths, None)
    }

    /// Computes the Adam or RAdam updates and the next state.
    fn update_with_rectification<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByAdamState<P, S>,
        paths: &[ParameterPath],
        threshold: Option<f64>,
    ) -> Result<(S, ScaleByAdamState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let step = count.convert_to(statistic_type_for::<P, _>(&gradients))?;
        let (first_correction, second_correction, gradient_weight) =
            moment_corrections(&step, self.beta_1, self.beta_2, self.nesterov)?;

        // RAdam's effective length approaches its limit from below. Rounding the bias correction to one must never
        // activate rectification when the threshold is at or above that limit.
        let limit = 2.0 / (1.0 - self.beta_2) - 1.0;
        let rectification = if let Some(threshold) = threshold
            && limit > threshold.max(4.0)
        {
            let one = step.fill_like(1f64)?;
            let two = step.fill_like(2f64)?;
            let four = step.fill_like(4f64)?;
            let log_decay = -self.beta_2.ln();
            let power = Mul::mul(&step, &step.fill_like(-log_decay)?)?.exp()?;
            let tail = Div::div(&Mul::mul(&Mul::mul(&two, &step)?, &power)?, &second_correction)?;
            let mut length = Sub::sub(&step.fill_like(limit)?, &tail)?;

            // Near `β₂ = 1`, subtracting two terms close to `2 / (1 − β₂)` loses precision. Expand their difference
            // around `a = −ln(β₂) = 0`. The first omitted term is bounded by `t · (t · a)⁵ / 15120`. The smaller cutoff
            // for double precision keeps the truncation error below machine epsilon times `t`.
            let cutoff = if step.r#type().data_type() == DataType::F64 { 1.0 / 256.0 } else { 0.25 };
            if log_decay <= cutoff {
                let squared = Mul::mul(&step, &step)?;
                let cubic = Mul::mul(&Add::add(&squared, &one)?, &step.fill_like(log_decay.powi(3) / 360.0)?)?;
                let gap = Mul::mul(&Sub::sub(&squared, &one)?, &Sub::sub(&step.fill_like(log_decay / 6.0)?, &cubic)?)?;
                let early = step.compare(&step.fill_like(cutoff / log_decay)?, ComparisonDirection::LessThanOrEqual)?;
                length = early.select(&Sub::sub(&step, &gap)?, &length)?;
            }

            // For `t > 1`, `ρ` is strictly less than `t`. Check `t` separately so rounding `ρ` up to `t` in `f32`
            // cannot enable rectification one step too early. Compute the integer boundary in `f64` to preserve
            // fractional thresholds that would round up to the next integer in statistic precision.
            let last_excluded_step = step.fill_like(threshold.floor())?;
            let threshold = step.fill_like(threshold)?;
            let rectified = length
                .compare(&four, ComparisonDirection::GreaterThan)?
                .and(&length.compare(&threshold, ComparisonDirection::GreaterThanOrEqual)?)?
                .and(&step.compare(&last_excluded_step, ComparisonDirection::GreaterThan)?)?;

            // Select safe inputs before the division and square root so the inactive branch stays finite.
            let numerator = Mul::mul(&Sub::sub(&length, &four)?, &Sub::sub(&length, &two)?)?;
            let denominator = Mul::mul(&length, &step.fill_like((limit - 4.0) * (limit - 2.0) / limit)?)?;
            let scale =
                Div::div(&rectified.select(&numerator, &one)?, &rectified.select(&denominator, &one)?)?.sqrt()?;

            Some((rectified, scale))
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
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let second_moment = update_moment(
                &Mul::mul(&gradient, &gradient)?,
                &stored_second_moment.convert_to(statistic_type)?,
                self.beta_2,
            )?;

            let first_estimate = first_moment_estimate(
                &first_moment,
                &gradient,
                self.beta_1,
                &first_correction,
                gradient_weight.as_ref(),
            )?;
            let update = if let Some((rectified, scale)) = &rectification {
                let second_estimate = bias_corrected(&second_moment, &second_correction)?;

                // Use a positive second moment in the inactive branch so its derivative stays finite even when
                // the gradient and both epsilons are zero.
                let estimate = rectified.select(&second_estimate, &second_estimate.fill_like(1f64)?)?;
                let numerator = Mul::mul(&scale.convert_to(statistic_type)?, &first_estimate)?;
                let denominator = root_denominator(&estimate, self.epsilon_root, self.epsilon)?;
                rectified.select(&Div::div(&numerator, &denominator)?, &first_estimate)?
            } else if threshold.is_some() {
                // When RAdam cannot rectify at any step, only the first moment estimate contributes.
                first_estimate
            } else {
                let second_estimate = bias_corrected(&second_moment, &second_correction)?;
                Div::div(&first_estimate, &root_denominator(&second_estimate, self.epsilon_root, self.epsilon)?)?
            };

            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdamState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByAdam {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByAdam {
    type State<S: Parameterized<P>> = ScaleByAdamState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count(self, parameters)?;
        let parameter_count = parameters.parameter_count();
        let mut first_moments = Vec::with_capacity(parameter_count);
        let mut second_moments = Vec::with_capacity(parameter_count);

        for (path, parameter) in parameters.named_parameters() {
            validate_real(format_args!("the parameter at `{path}`"), parameter, ValidationSource::Input)?;
            let data_type = parameter.r#type().data_type();
            let second_moment_type = if data_type == DataType::BF16 { data_type } else { statistic_type(data_type) };
            let first_moment_type = self.first_moment_data_type.unwrap_or(second_moment_type);
            first_moments.push(parameter.convert_to(first_moment_type)?.fill_like(0f64)?);
            second_moments.push(parameter.convert_to(second_moment_type)?.fill_like(0f64)?);
        }

        let structure = parameters.parameter_structure();
        Ok(ScaleByAdamState {
            count,
            first_moments: S::from_parameters(structure.clone(), first_moments)?,
            second_moments: S::from_parameters(structure, second_moments)?,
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

/// Step count, moving averages and running maxima for [`ScaleByAmsgrad`]. The two averages follow the same recurrences
/// as in [`ScaleByAdam`]. The maxima track the second moment estimates after any bias correction. All three have the
/// same structure `S` and array shapes as the parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByAmsgradState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Moving average of each gradient before bias correction.
    first_moments: S,

    /// Moving average of each squared gradient before bias correction.
    second_moments: S,

    /// Largest second moment estimate seen at each element, after any bias correction.
    maximum_second_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByAmsgradState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the exponential moving averages of the gradients before bias correction.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the exponential moving averages of the squared gradients before bias correction.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }

    /// Returns the largest second moment estimate seen at each element, after any bias correction.
    #[inline]
    pub fn maximum_second_moments(&self) -> &S {
        &self.maximum_second_moments
    }
}

/// Keeps the denominator of [`ScaleByAdam`] from decreasing, as in AMSGrad by
/// [Reddi et al. (2018)](https://openreview.net/forum?id=ryQu7f-RZ).
///
/// At step `t`, AMSGrad corrects the moving averages `mₜ` and `vₜ` for their initial bias with `m̂ₜ = mₜ / (1 − β₁ᵗ)`
/// and `v̂ₜ = vₜ / (1 − β₂ᵗ)`. Starting from `h₀ = 0`, it tracks the running maximum `hₜ = max(hₜ₋₁, v̂ₜ)` at each
/// element and returns `m̂ₜ / (√(hₜ + ε̄) + ε)`. A drop in `v̂ₜ` therefore leaves the denominator unchanged.
///
/// You can disable either correction independently. The first affects the numerator. The second determines which values
/// enter the running maximum. Disable both corrections for the algorithm of Reddi et al.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByAmsgrad {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Decay rate `β₂` for the moving average of the squared gradients.
    beta_2: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added inside the square root in the denominator.
    epsilon_root: f64,

    /// Storage type for the first moments, or [`None`] to use the default for each parameter.
    first_moment_data_type: Option<DataType>,

    /// Whether to correct the first moment for its initial bias before computing the numerator.
    first_moment_bias_correction: bool,

    /// Whether to correct the second moment for its initial bias before taking the running maximum.
    second_moment_bias_correction: bool,
}

impl ScaleByAmsgrad {
    /// Creates a [`ScaleByAmsgrad`] with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, `ε̄ = 0` and both bias corrections
    /// enabled.
    #[inline]
    pub fn new() -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.999,
            epsilon: 1e-8,
            epsilon_root: 0.0,
            first_moment_data_type: None,
            first_moment_bias_correction: true,
            second_moment_bias_correction: true,
        }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets the decay rate for the average squared gradient. A larger `beta_2` makes the denominator respond more
    /// slowly to changes in gradient magnitude.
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

    /// Stores the first moments in `data_type` between updates, with the same effect on precision as
    /// [`ScaleByAdam::with_first_moment_data_type`]. The second moments and their maxima retain their original
    /// precision.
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

    /// When `enabled`, divides the first moment by `1 − β₁ᵗ` at step `t`. Otherwise, the numerator is the moving
    /// average itself.
    #[inline]
    pub fn with_first_moment_bias_correction(mut self, enabled: bool) -> Self {
        self.first_moment_bias_correction = enabled;
        self
    }

    /// When `enabled`, divides the second moment by `1 − β₂ᵗ` at step `t` before taking the running maximum. Otherwise,
    /// the maximum tracks the uncorrected moving average.
    #[inline]
    pub fn with_second_moment_bias_correction(mut self, enabled: bool) -> Self {
        self.second_moment_bias_correction = enabled;
        self
    }

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` for the average squared gradient.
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

    /// Returns the storage type for first moments, or [`None`] to use `f64` for `f64` parameters and `f32` otherwise.
    #[inline]
    pub fn first_moment_data_type(&self) -> Option<DataType> {
        self.first_moment_data_type
    }

    /// Returns whether AMSGrad corrects the first moment for its initial bias.
    #[inline]
    pub fn first_moment_bias_correction(&self) -> bool {
        self.first_moment_bias_correction
    }

    /// Returns whether AMSGrad corrects the second moment for its initial bias before taking the maximum.
    #[inline]
    pub fn second_moment_bias_correction(&self) -> bool {
        self.second_moment_bias_correction
    }
}

impl Default for ScaleByAmsgrad {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByAmsgrad {
    type State<S: Parameterized<P>> = ScaleByAmsgradState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAmsgradState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, self.first_moment_data_type)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
            maximum_second_moments: filled_statistics(parameters, 0.0, None)?,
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
        validate_statistics("second_moments", &paths, &state.second_moments, parameters)?;
        validate_statistics("maximum_second_moments", &paths, &state.maximum_second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let step = count.convert_to(statistic_type_for::<P, _>(&gradients))?;
        let first_correction =
            self.first_moment_bias_correction.then(|| bias_correction(&step, self.beta_1)).transpose()?;
        let second_correction =
            self.second_moment_bias_correction.then(|| bias_correction(&step, self.beta_2)).transpose()?;

        let moments = state
            .first_moments
            .parameters_mut()
            .zip(state.second_moments.parameters_mut())
            .zip(state.maximum_second_moments.parameters_mut());

        for (output, ((stored_first_moment, stored_second_moment), stored_maximum_second_moment)) in
            gradients.parameters_mut().zip(moments)
        {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();
            let maximum_second_moment_type = stored_maximum_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let second_moment = update_moment(
                &Mul::mul(&gradient, &gradient)?,
                &stored_second_moment.convert_to(statistic_type)?,
                self.beta_2,
            )?;

            let first_estimate = if let Some(correction) = &first_correction {
                bias_corrected(&first_moment, correction)?
            } else {
                first_moment.clone()
            };

            let second_estimate = if let Some(correction) = &second_correction {
                bias_corrected(&second_moment, correction)?
            } else {
                second_moment.clone()
            };

            let maximum_second_moment =
                stored_maximum_second_moment.convert_to(statistic_type)?.maximum(&second_estimate)?;

            let denominator = root_denominator(&maximum_second_moment, self.epsilon_root, self.epsilon)?;

            *output = Div::div(&first_estimate, &denominator)?.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
            *stored_maximum_second_moment = maximum_second_moment.convert_to(maximum_second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAmsgradState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure.clone(), state.second_moments.into_parameters())?,
            maximum_second_moments: S::from_parameters(structure, state.maximum_second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

/// Divides the average gradient by an exponentially weighted infinity norm, as in Adamax by
/// [Kingma and Ba (2015)](https://arxiv.org/abs/1412.6980).
///
/// For each gradient element `g`, Adamax updates the moving average `m = β₁ · m + (1 − β₁) · g` and the norm
/// `u = max(|g| + ε, β₂ · u)`. A large gradient sets the scale until the norm decays below a later gradient magnitude
/// plus `ε`. At step `t`, the update is `(m / (1 − β₁ᵗ)) / u`. [`ScaleByAdamState`] stores `u` in its second moment
/// field.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByAdamax {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Decay rate `β₂` of the exponentially weighted infinity norm.
    beta_2: f64,

    /// Offset `ε` added to each gradient magnitude before taking the maximum.
    epsilon: f64,
}

impl ScaleByAdamax {
    /// Creates a [`ScaleByAdamax`] with `β₁ = 0.9`, `β₂ = 0.999` and `ε = 1e-8`.
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-8 }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets the decay rate of the infinity norm. A larger `beta_2` lets a large gradient set the scale for longer.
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

    /// Adds `epsilon` to the current gradient magnitude before comparing it with the decayed infinity norm.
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

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` of the infinity norm.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the offset `ε` added to each gradient magnitude before taking the maximum.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Checks the moments against the validated paths and scales the gradients by the running maxima.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByAdamState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByAdamState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let first_correction =
            bias_correction(&count.convert_to(statistic_type_for::<P, _>(&gradients))?, self.beta_1)?;

        let moments = state.first_moments.parameters_mut().zip(state.second_moments.parameters_mut());

        for (output, (stored_first_moment, stored_norm)) in gradients.parameters_mut().zip(moments) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let norm_type = stored_norm.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let decayed_norm = Mul::mul(&gradient.fill_like(self.beta_2)?, &stored_norm.convert_to(statistic_type)?)?;
            let norm = Add::add(&gradient.abs()?, &gradient.fill_like(self.epsilon)?)?.maximum(&decayed_norm)?;
            let update = Div::div(&bias_corrected(&first_moment, &first_correction)?, &norm)?;

            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_norm = norm.convert_to(norm_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdamState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByAdamax {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByAdamax {
    type State<S: Parameterized<P>> = ScaleByAdamState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdamState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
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

/// Delays adaptive scaling until the second moment estimate is reliable enough to use. RAdam by
/// [Liu et al. (2020)](https://arxiv.org/abs/1908.03265) then rectifies the variance of the adaptive learning rate.
///
/// RAdam uses the same [`ScaleByAdamState`] and estimates `m̂` and `v̂` as [`ScaleByAdam`], including its optional
/// Nesterov momentum. At step `t`, it estimates how many gradients contribute to `v̂` by approximating it with a simple
/// moving average of length `ρ = ρ∞ − 2 · t · β₂ᵗ / (1 − β₂ᵗ)`, where `ρ∞ = 2 / (1 − β₂) − 1`.
///
/// Until `ρ` exceeds four and reaches the configured threshold, the update is just `m̂`. Once both conditions hold, the
/// update is `r · m̂ / (√(v̂ + ε̄) + ε)` with `r = √((ρ − 4) · (ρ − 2) · ρ∞ / ((ρ∞ − 4) · (ρ∞ − 2) · ρ))`. If `ρ∞` is
/// too small, RAdam keeps using `m̂` for every step.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByRadam {
    /// Adam moments, offsets and optional Nesterov correction.
    adam: ScaleByAdam,

    /// Minimum effective length `ρ` for rectification. The length must also exceed four.
    threshold: f64,
}

impl ScaleByRadam {
    /// Creates a [`ScaleByRadam`] with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, `ε̄ = 0`, a threshold of `5` and Nesterov
    /// momentum disabled.
    #[inline]
    pub fn new() -> Self {
        Self { adam: ScaleByAdam::new(), threshold: 5.0 }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta_1(beta_1)?;
        Ok(self)
    }

    /// Sets the decay rate for the average squared gradient. A larger `beta_2` makes the denominator respond more
    /// slowly to changes in gradient magnitude.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta_2(beta_2)?;
        Ok(self)
    }

    /// Adds `epsilon` after taking the square root in the denominator. A positive value prevents division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_epsilon(epsilon)?;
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
        self.adam = self.adam.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Sets the minimum effective length of the moving average for rectification. The length must also exceed four for
    /// the variance to exist. Raising `threshold` delays the first adaptive update and can prevent rectification
    /// entirely.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `threshold` is not finite.
    #[inline]
    pub fn with_threshold(mut self, threshold: f64) -> Result<Self, OptimizerError> {
        validate_finite("threshold", threshold)?;
        self.threshold = threshold;
        Ok(self)
    }

    /// Uses the NAdam estimate for the numerator when `nesterov` is `true`. This also changes the updates before
    /// rectification starts.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.adam = self.adam.with_nesterov(nesterov);
        self
    }

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.adam.beta_1()
    }

    /// Returns the decay rate `β₂` for the average squared gradient.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.adam.beta_2()
    }

    /// Returns the offset `ε` added after taking the square root in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.adam.epsilon()
    }

    /// Returns the offset `ε̄` added inside the square root in the denominator.
    #[inline]
    pub fn epsilon_root(&self) -> f64 {
        self.adam.epsilon_root()
    }

    /// Returns the minimum effective length set by [`Self::with_threshold`].
    #[inline]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Returns whether the numerator uses Nesterov momentum.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.adam.nesterov()
    }
}

impl Default for ScaleByRadam {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByRadam {
    type State<S: Parameterized<P>> = ScaleByAdamState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdamState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, self.adam.first_moment_data_type())?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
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
        self.adam.update_with_rectification(parameters, gradients, state, &paths, Some(self.threshold))
    }
}

/// Limits how far a single gradient can move the second moment, as in Yogi by
/// [Zaheer et al. (2018)](https://proceedings.neurips.cc/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html).
///
/// For a gradient `g`, Yogi updates `v = v − (1 − β₂) · sign(v − g²) · g²`. The sign of `v − g²` determines the
/// direction of the change, and its magnitude is at most `(1 − β₂) · g²`. In particular, a zero gradient leaves `v`
/// unchanged.
///
/// Yogi stores both moments in [`ScaleByAdamState`] and uses the same bias corrections and update
/// `m̂ / (√(v̂ + ε̄) + ε)` as [`ScaleByAdam`]. The second moment starts at a configurable value.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByYogi {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Coefficient `β₂` that limits changes to the second moment.
    beta_2: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added inside the square root in the denominator.
    epsilon_root: f64,

    /// Initial value of the second moments.
    initial_accumulator_value: f64,
}

impl ScaleByYogi {
    /// Creates a [`ScaleByYogi`] with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-3`, `ε̄ = 0` and an initial second moment of
    /// `1e-6`.
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-3, epsilon_root: 0.0, initial_accumulator_value: 1e-6 }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets `β₂` in the bound `(1 − β₂) · g²` on the change in the second moment for a gradient `g`. A larger `beta_2`
    /// reduces the size of each change.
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

    /// Starts every second moment at `initial_accumulator_value`. This sets the scale against which Yogi compares the
    /// first squared gradient.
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

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the coefficient `β₂` that limits changes to the second moment.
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

    /// Returns the initial value of every second moment.
    #[inline]
    pub fn initial_accumulator_value(&self) -> f64 {
        self.initial_accumulator_value
    }
}

impl Default for ScaleByYogi {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByYogi {
    type State<S: Parameterized<P>> = ScaleByAdamState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdamState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, self.initial_accumulator_value, None)?,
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
        validate_statistics("second_moments", &paths, &state.second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let step = count.convert_to(statistic_type_for::<P, _>(&gradients))?;
        let first_correction = bias_correction(&step, self.beta_1)?;
        let second_correction = bias_correction(&step, self.beta_2)?;

        let moments = state.first_moments.parameters_mut().zip(state.second_moments.parameters_mut());

        for (output, (stored_first_moment, stored_second_moment)) in gradients.parameters_mut().zip(moments) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let second_moment = stored_second_moment.convert_to(statistic_type)?;
            let squared = Mul::mul(&gradient, &gradient)?;
            let direction = Sub::sub(&second_moment, &squared)?.sign()?;
            let change = Mul::mul(&Mul::mul(&gradient.fill_like(1.0 - self.beta_2)?, &direction)?, &squared)?;
            let second_moment = Sub::sub(&second_moment, &change)?;

            let first_estimate = bias_corrected(&first_moment, &first_correction)?;
            let second_estimate = bias_corrected(&second_moment, &second_correction)?;
            let update =
                Div::div(&first_estimate, &root_denominator(&second_estimate, self.epsilon_root, self.epsilon)?)?;

            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdamState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

/// Scales an update by how closely the moving average predicts the gradient, as in AdaBelief by
/// [Zhuang et al. (2020)](https://arxiv.org/abs/2010.07468). Smaller prediction errors give a smaller denominator.
///
/// For each gradient `g`, AdaBelief first updates the average `m = β₁ · m + (1 − β₁) · g`. It then uses the new `m` to
/// compute the squared prediction error in `s = β₂ · s + (1 − β₂) · (g − m)² + ε̄`. The offset `ε̄` becomes part of the
/// stored moment and contributes to later updates.
///
/// At step `t`, the update is `m̂ / (√ŝ + ε)`, where `ŝ = s / (1 − β₂ᵗ)`. The numerator `m̂` uses the same bias
/// correction and optional Nesterov momentum as [`ScaleByAdam`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByBelief {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Decay rate `β₂` for the squared prediction errors.
    beta_2: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added to each stored second moment on every step.
    epsilon_root: f64,

    /// Whether to use Nesterov momentum in the numerator.
    nesterov: bool,
}

impl ScaleByBelief {
    /// Creates a [`ScaleByBelief`] with `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-16`, `ε̄ = 1e-16` and Nesterov momentum
    /// disabled.
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.9, beta_2: 0.999, epsilon: 1e-16, epsilon_root: 1e-16, nesterov: false }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets the decay rate for the squared prediction errors. A larger `beta_2` gives past errors more weight.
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

    /// Adds `epsilon_root` to the second moment at every step before bias correction. The state retains this offset,
    /// so it also affects later updates.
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

    /// Uses the NAdam estimate for the numerator when `nesterov` is `true`. The prediction error still uses the moving
    /// average of the gradients.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` for the squared prediction errors.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the offset `ε` added after taking the square root in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the offset `ε̄` added to each stored second moment on every step.
    #[inline]
    pub fn epsilon_root(&self) -> f64 {
        self.epsilon_root
    }

    /// Returns whether the numerator uses Nesterov momentum.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Checks the moments against the validated paths and scales the gradients by the prediction errors.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByAdamState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByAdamState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;

        let count = state.count.increment_count()?;
        let step = count.convert_to(statistic_type_for::<P, _>(&gradients))?;
        let (first_correction, second_correction, gradient_weight) =
            moment_corrections(&step, self.beta_1, self.beta_2, self.nesterov)?;

        let moments = state.first_moments.parameters_mut().zip(state.second_moments.parameters_mut());

        for (output, (stored_first_moment, stored_second_moment)) in gradients.parameters_mut().zip(moments) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let prediction_error = Sub::sub(&gradient, &first_moment)?;
            let second_moment = update_moment(
                &Mul::mul(&prediction_error, &prediction_error)?,
                &stored_second_moment.convert_to(statistic_type)?,
                self.beta_2,
            )?;
            let second_moment = Add::add(&second_moment, &gradient.fill_like(self.epsilon_root)?)?;

            let first_estimate = first_moment_estimate(
                &first_moment,
                &gradient,
                self.beta_1,
                &first_correction,
                gradient_weight.as_ref(),
            )?;
            let second_estimate = bias_corrected(&second_moment, &second_correction)?;

            // The offset inside the square root is already part of the stored prediction error.
            let denominator = root_denominator(&second_estimate, 0.0, self.epsilon)?;

            *output = Div::div(&first_estimate, &denominator)?.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdamState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure, state.second_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByBelief {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByBelief {
    type State<S: Parameterized<P>> = ScaleByAdamState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdamState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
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

/// Step count, three moving averages and the last gradients for [`ScaleByAdan`]. Each average and the saved gradients
/// have the same structure `S` and array shapes as the parameters. Saving the gradients lets the next step measure how
/// much each one changed.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByAdanState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Moving average of each gradient before bias correction.
    first_moments: S,

    /// Exponential moving averages of the changes between consecutive gradients.
    difference_moments: S,

    /// Exponential moving averages of the squared gradients after Nesterov correction.
    second_moments: S,

    /// Gradients from the most recent step, initially zero.
    previous_gradients: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByAdanState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the exponential moving averages of the gradients before bias correction.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the exponential moving averages of the differences between consecutive gradients.
    #[inline]
    pub fn difference_moments(&self) -> &S {
        &self.difference_moments
    }

    /// Returns the exponential moving averages of the squared gradients after Nesterov correction.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }

    /// Returns the gradients from the most recent step, or zeros before the first update.
    #[inline]
    pub fn previous_gradients(&self) -> &S {
        &self.previous_gradients
    }
}

/// Uses changes between consecutive gradients to correct both the direction and scale of an update, as in Adan by
/// [Xie et al. (2022)](https://arxiv.org/abs/2208.06677).
///
/// For a gradient `g`, let `d = g − g₋₁` be the change since the preceding step. The first step uses `d = 0`.
/// Adan tracks the gradient with `m = β₁ · m + (1 − β₁) · g` and the change with `v = β₂ · v + (1 − β₂) · d`.
///
/// Adan squares the corrected gradient `g + (1 − β₂) · d` to update `n = β₃ · n + (1 − β₃) · (g + (1 − β₂) · d)²`.
/// At step `t`, Adan divides each average by `1 − βᵗ` using its decay rate. The estimates `m̂`, `v̂` and `n̂` yield
/// `(m̂ + (1 − β₂) · v̂) / (√(n̂ + ε̄) + ε)`.
///
/// Algorithm 1 and the [authors' implementation][adan-source] scale the gradient difference in the squared term and its
/// average in the numerator by `β₂`. At the default `β₂ = 0.92`, their coefficient is `0.92` and Ryft's is `0.08`.
///
/// [adan-source]: https://github.com/sail-sg/Adan/blob/2c65beaf400775753b155da4082c3819fea689b9/adan.py#L275-L287
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByAdan {
    /// Decay rate `β₁` for the moving average of the gradients.
    beta_1: f64,

    /// Decay rate `β₂` for gradient differences. Its complement also weights the Nesterov correction.
    beta_2: f64,

    /// Decay rate `β₃` for squared gradients after Nesterov correction.
    beta_3: f64,

    /// Offset `ε` added after taking the square root in the denominator.
    epsilon: f64,

    /// Offset `ε̄` added inside the square root in the denominator.
    epsilon_root: f64,
}

impl ScaleByAdan {
    /// Creates a [`ScaleByAdan`] with `β₁ = 0.98`, `β₂ = 0.92`, `β₃ = 0.99`, `ε = 1e-8` and `ε̄ = 0`.
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.98, beta_2: 0.92, beta_3: 0.99, epsilon: 1e-8, epsilon_root: 0.0 }
    }

    /// Sets the decay rate for the average gradient. A larger `beta_1` gives past gradients more weight.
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

    /// Sets the decay rate for gradient differences. A larger `beta_2` gives past differences more weight and reduces
    /// the factor `1 − β₂` in the Nesterov correction.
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

    /// Sets the decay rate for the squared gradients after Nesterov correction. A larger `beta_3` gives past values
    /// more weight in the denominator.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_3` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_3(mut self, beta_3: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_3", beta_3)?;
        self.beta_3 = beta_3;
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

    /// Returns the decay rate `β₁` for the average gradient.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay rate `β₂` for gradient differences.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the decay rate `β₃` for squared gradients after Nesterov correction.
    #[inline]
    pub fn beta_3(&self) -> f64 {
        self.beta_3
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

    /// Checks the histories against the validated paths and computes the difference-corrected direction.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByAdanState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByAdanState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;
        validate_statistics("difference_moments", paths, &state.difference_moments, parameters)?;
        validate_statistics("second_moments", paths, &state.second_moments, parameters)?;
        validate_statistics("previous_gradients", paths, &state.previous_gradients, parameters)?;

        let first_update = state.count.compare(&state.count.fill_like(0i32)?, ComparisonDirection::Equal)?;
        let count = state.count.increment_count()?;
        let step = count.convert_to(statistic_type_for::<P, _>(&gradients))?;
        let first_correction = bias_correction(&step, self.beta_1)?;
        let difference_correction = bias_correction(&step, self.beta_2)?;
        let second_correction = bias_correction(&step, self.beta_3)?;

        let statistics = state
            .first_moments
            .parameters_mut()
            .zip(state.difference_moments.parameters_mut())
            .zip(state.second_moments.parameters_mut())
            .zip(state.previous_gradients.parameters_mut());

        for (
            output,
            (((stored_first_moment, stored_difference_moment), stored_second_moment), stored_previous_gradient),
        ) in gradients.parameters_mut().zip(statistics)
        {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let difference_moment_type = stored_difference_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();
            let previous_gradient_type = stored_previous_gradient.r#type().data_type();

            let gradient = output.convert_to(statistic_type)?;
            let difference = Sub::sub(&gradient, &stored_previous_gradient.convert_to(statistic_type)?)?;
            let difference = first_update.select(&gradient.fill_like(0f64)?, &difference)?;
            let first_moment = update_moment(&gradient, &stored_first_moment.convert_to(statistic_type)?, self.beta_1)?;
            let difference_moment =
                update_moment(&difference, &stored_difference_moment.convert_to(statistic_type)?, self.beta_2)?;
            let difference_weight = gradient.fill_like(1.0 - self.beta_2)?;
            let corrected = Add::add(&gradient, &Mul::mul(&difference_weight, &difference)?)?;
            let second_moment = update_moment(
                &Mul::mul(&corrected, &corrected)?,
                &stored_second_moment.convert_to(statistic_type)?,
                self.beta_3,
            )?;

            let first_estimate = bias_corrected(&first_moment, &first_correction)?;
            let difference_estimate = bias_corrected(&difference_moment, &difference_correction)?;
            let second_estimate = bias_corrected(&second_moment, &second_correction)?;
            let numerator = Add::add(&first_estimate, &Mul::mul(&difference_weight, &difference_estimate)?)?;
            let update = Div::div(&numerator, &root_denominator(&second_estimate, self.epsilon_root, self.epsilon)?)?;

            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_difference_moment = difference_moment.convert_to(difference_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
            *stored_previous_gradient = gradient.convert_to(previous_gradient_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByAdanState {
            count,
            first_moments: S::from_parameters(structure.clone(), state.first_moments.into_parameters())?,
            difference_moments: S::from_parameters(structure.clone(), state.difference_moments.into_parameters())?,
            second_moments: S::from_parameters(structure.clone(), state.second_moments.into_parameters())?,
            previous_gradients: S::from_parameters(structure, state.previous_gradients.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByAdan {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByAdan {
    type State<S: Parameterized<P>> = ScaleByAdanState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByAdanState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            difference_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
            previous_gradients: filled_statistics(parameters, 0.0, None)?,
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

/// Computes both moment corrections once per step. With Nesterov momentum the first moment uses the correction
/// for step `t + 1` and the current gradient contributes with weight `(1 − β₁) / (1 − β₁ᵗ)`.
fn moment_corrections<P: OptimizerValue>(
    step: &P,
    beta_1: f64,
    beta_2: f64,
    nesterov: bool,
) -> Result<(P, P, Option<P>), OptimizerError> {
    let first = bias_correction(step, beta_1)?;
    let second = bias_correction(step, beta_2)?;
    if nesterov {
        // Dividing the gradient first can overflow even when its corrected contribution fits.
        let weight = Div::div(&first.fill_like(1.0 - beta_1)?, &first)?;
        let next = bias_correction(&Add::add(step, &step.fill_like(1f64)?)?, beta_1)?;
        Ok((next, second, Some(weight)))
    } else {
        Ok((first, second, None))
    }
}

/// Returns the bias-corrected first moment, optionally including the current gradient for Nesterov momentum.
fn first_moment_estimate<P: OptimizerValue>(
    first_moment: &P,
    gradient: &P,
    beta_1: f64,
    correction: &P,
    gradient_weight: Option<&P>,
) -> Result<P, OptimizerError> {
    let estimate = bias_corrected(first_moment, correction)?;
    if let Some(weight) = gradient_weight {
        Ok(Add::add(
            &Mul::mul(&first_moment.fill_like(beta_1)?, &estimate)?,
            &Mul::mul(&weight.convert_to(gradient.r#type().data_type())?, gradient)?,
        )?)
    } else {
        Ok(estimate)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayType, FillLike, Typed, bf16, differentiate_at, f16};

    use crate::tests::{
        assert_parity, parity_updates, repeated_parity_updates, state_paths, vector_updates, vector_updates_with_state,
    };

    use super::*;

    #[test]
    fn test_scale_by_adam_state_parameters() {
        // Adam stores a scalar count alongside two nested structures of moments, so this exercises both kinds of
        // fields.
        let parameters = BTreeMap::from([
            ("bias", Array::scalar(1.0f32).unwrap()),
            ("weights", Array::vector(vec![2.0f32, 3.0]).unwrap()),
        ]);
        let mut state = ScaleByAdam::new().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
        assert_eq!(
            state.paths().iter().map(|path| path.to_string()).collect::<Vec<_>>(),
            vec![
                "$",
                "$.count",
                "$.first_moments",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
        assert_eq!(state.parameter_count(), 5);

        // Give each state array a distinct value so swapping first and second moments of the same shape changes the
        // state.
        for (index, parameter) in state.parameters_mut().enumerate() {
            *parameter = parameter.fill_like(index as i32).unwrap();
        }
        let named = state.named_parameters().map(|(path, value)| (path, value.clone())).collect::<Vec<_>>();
        assert_eq!(state.named_parameters_mut().map(|(path, value)| (path, value.clone())).collect::<Vec<_>>(), named);
        assert_eq!(state.clone().into_named_parameters().collect::<Vec<_>>(), named);

        let rebuilt = ScaleByAdamState::from_parameters(state.parameter_structure(), state.clone().into_parameters());
        assert_eq!(rebuilt, Ok(state.clone()));

        // Checkpoint readers can return the state arrays in a different order from the generated field iterators.
        let rebuilt = ScaleByAdamState::from_named_parameters(state.parameter_structure(), named.into_iter().rev());
        assert_eq!(rebuilt, Ok(state.clone()));

        let types = state.map_parameters(|array| array.r#type().into_owned()).unwrap();
        assert_eq!(types.count(), &ArrayType::scalar(DataType::I32));
        assert_eq!(types.first_moments()["weights"], ArrayType::new_static(DataType::F32, [2]));
    }

    #[test]
    fn test_scale_by_adam_new() {
        let adam = ScaleByAdam::new();
        assert_eq!(adam.beta_1(), 0.9);
        assert_eq!(adam.beta_2(), 0.999);
        assert_eq!(adam.epsilon(), 1e-8);
        assert_eq!(ScaleByAdam::default(), adam);
    }

    #[test]
    fn test_scale_by_adam_with_beta_1() {
        assert_eq!(ScaleByAdam::new().with_beta_1(0.0).unwrap().beta_1(), 0.0);
        assert!(matches!(
            ScaleByAdam::new().with_beta_1(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_1` must be in `[0, 1)` but got `1`",
        ));
        assert!(matches!(
            ScaleByAdam::new().with_beta_1(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_1` must be in `[0, 1)` but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_adam_with_beta_2() {
        assert_eq!(ScaleByAdam::new().with_beta_2(0.95).unwrap().beta_2(), 0.95);
        assert!(matches!(
            ScaleByAdam::new().with_beta_2(-0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_2` must be in `[0, 1)` but got `-0.5`",
        ));
    }

    #[test]
    fn test_scale_by_adam_with_epsilon() {
        assert_eq!(ScaleByAdam::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
        assert!(matches!(
            ScaleByAdam::new().with_epsilon(-1e-8),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `-0.00000001`",
        ));
    }

    #[test]
    fn test_scale_by_adam_with_epsilon_root() {
        assert_eq!(ScaleByAdam::new().epsilon_root(), 0.0);
        assert_eq!(ScaleByAdam::new().with_epsilon_root(1e-6).unwrap().epsilon_root(), 1e-6);
        assert!(matches!(
            ScaleByAdam::new().with_epsilon_root(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon_root` must be finite and non-negative but got `-1`",
        ));

        // With `β₁ = β₂ = 0.5` and `ε = 0`, the first gradient `2` gives `m̂ = 2` and `v̂ = 4`. Adding `5` inside the
        // square root gives `2 / √(4 + 5) = 2 / 3`.
        let adam = ScaleByAdam::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_epsilon_root(5.0)
            .unwrap();
        assert_eq!(vector_updates(&adam, &[0.0], &[&[2.0]]), vec![vec![2.0f32 / 3.0]]);
    }

    #[test]
    fn test_scale_by_adam_with_nesterov() {
        assert!(!ScaleByAdam::new().nesterov());
        assert!(ScaleByAdam::new().with_nesterov(true).nesterov());

        // With `β₁ = β₂ = 0.5` and `ε = 0`, the first gradient `2` gives `m = 1`, `v = 2` and `v̂ = 2 / 0.5 = 4`. NAdam
        // uses the next step for the first term of `m̂ = 0.5 · 1 / (1 - 0.5²) + 0.5 · 2 / (1 - 0.5)`. The next gradient
        // `1` gives `m = 1`, `v = 1.5`, `v̂ = 1.5 / 0.75` and `m̂ = 0.5 · 1 / (1 - 0.5³) + 0.5 · 1 / (1 - 0.5²)`.
        let adam = ScaleByAdam::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_nesterov(true);
        let first = (0.5f32 * (1.0 / 0.75) + 0.5 * (2.0 / 0.5)) / 4.0f32.sqrt();
        let second = (0.5f32 * (1.0 / 0.875) + 0.5 * (1.0 / 0.75)) / (1.5f32 / 0.75).sqrt();
        assert_eq!(vector_updates(&adam, &[0.0], &[&[2.0], &[1.0]]), vec![vec![first], vec![second]]);
    }

    #[test]
    fn test_scale_by_adam_with_first_moment_data_type() {
        assert_eq!(ScaleByAdam::new().first_moment_data_type(), None);
        let adam = ScaleByAdam::new().with_first_moment_data_type(DataType::BF16).unwrap();
        assert_eq!(adam.first_moment_data_type(), Some(DataType::BF16));
        assert!(matches!(
            ScaleByAdam::new().with_first_moment_data_type(DataType::I32),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`first_moment_data_type` must be a signed floating-point data type but got `i32`",
        ));

        // Only the first moments use `bf16` storage. The second moments keep their default `f32` precision.
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let state = adam.initialize(&parameters).unwrap();
        assert_eq!(state.first_moments()[0].r#type().data_type(), DataType::BF16);
        let (_, state) = adam.update(&parameters, parameters.clone(), state).unwrap();
        assert_eq!(state.first_moments()[0], Array::vector(vec![bf16::from_f32(0.1), bf16::from_f32(0.2)]).unwrap());
        assert_eq!(state.second_moments()[0].r#type().data_type(), DataType::F32);
    }

    #[test]
    fn test_scale_by_adam_initialize() {
        // Only the `f16` parameter needs wider storage for its moments.
        let parameters = (
            Array::vector(vec![1.0f32, 2.0]).unwrap(),
            Array::scalar(bf16::from_f32(3.0)).unwrap(),
            Array::scalar(4.0f64).unwrap(),
            Array::scalar(f16::from_f32(5.0)).unwrap(),
        );
        let state = ScaleByAdam::new().initialize(&parameters).unwrap();
        let zeros = (
            Array::vector(vec![0f32, 0.0]).unwrap(),
            Array::scalar(bf16::ZERO).unwrap(),
            Array::scalar(0f64).unwrap(),
            Array::scalar(0f32).unwrap(),
        );
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.first_moments(), &zeros);
        assert_eq!(state.second_moments(), &zeros);
    }

    #[test]
    fn test_scale_by_adam_initialize_without_parameters() {
        assert!(matches!(
            Optimizer::<Array>::initialize(&ScaleByAdam::new(), &Vec::<Array>::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`ScaleByAdam` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_scale_by_adam_update() {
        // Both parameters use `f32` arithmetic. The third scalar update changes if either moment stays in `f32` between
        // steps or rounds to `bf16` before bias correction.
        let adam = ScaleByAdam::new().with_beta_1(0.8).unwrap().with_beta_2(0.9).unwrap().with_epsilon(1e-3).unwrap();
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(3.0)).unwrap());
        let gradients = [[1.0f32, -2.0, 0.5], [0.5, 4.0, 2.0], [-1.5, 0.0, -0.375]];
        let mut state = adam.initialize(&parameters).unwrap();

        // The reference recurrence uses double precision and rounds the scalar moments after each update.
        let expected = [
            [0.999001f32, -0.9995003, 0.99609375],
            [0.92713046, 0.415004, 0.89453125],
            [-0.17107663, 0.30830216, 0.52734375],
        ];
        for ([first, second, third], [x, y, z]) in gradients.into_iter().zip(expected) {
            let gradients =
                (Array::vector(vec![first, second]).unwrap(), Array::scalar(bf16::from_f32(third)).unwrap());
            let (step_updates, next_state) = adam.update(&parameters, gradients, state).unwrap();
            let actual = step_updates.0.elements::<f32>().unwrap();
            assert!((actual[0] - x).abs() < 1e-6);
            assert!((actual[1] - y).abs() < 1e-6);
            assert_eq!(step_updates.1, Array::scalar(bf16::from_f32(z)).unwrap());
            state = next_state;
        }

        assert_eq!(state.count(), &Array::scalar(3i32).unwrap());
        assert_eq!(state.first_moments().1, Array::scalar(bf16::from_f32(0.30859375)).unwrap());
        assert_eq!(state.second_moments().1, Array::scalar(bf16::from_f32(0.39453125)).unwrap());
    }

    #[test]
    fn test_scale_by_adam_update_metadata() {
        /// A parameterized structure whose version is excluded from parameter traversal.
        #[derive(Clone, Parameterized)]
        struct VersionedParameters<P: Parameter> {
            /// The only parameter.
            weight: P,

            /// Static metadata that distinguishes structures with the same paths.
            version: usize,
        }

        let adam = ScaleByAdam::new();
        let parameters = VersionedParameters { weight: Array::scalar(1f32).unwrap(), version: 1 };
        let gradients = VersionedParameters { weight: Array::scalar(2f32).unwrap(), version: 2 };
        let state = adam.initialize(&parameters).unwrap();

        let (updates, state) = adam.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates.version, 2);
        assert_eq!(state.first_moments().version, 2);
        assert_eq!(state.second_moments().version, 2);
    }

    #[test]
    fn test_scale_by_adam_update_restored_precision() {
        // A checkpoint can contain `f32` moments for a `bf16` parameter.
        let adam = ScaleByAdam::new();
        let parameter = Array::scalar(bf16::ONE).unwrap();
        let state = adam.initialize(&Array::scalar(0f32).unwrap()).unwrap();
        let (_, state) = adam.update(&parameter, parameter.clone(), state).unwrap();
        assert_eq!(state.first_moments(), &Array::scalar(0.1f32).unwrap());
        assert_eq!(state.second_moments(), &Array::scalar(0.001f32).unwrap());
    }

    #[test]
    fn test_scale_by_adam_update_derivative_at_zero() {
        // At zero the derivative is the reciprocal of the regularized denominator.
        for (epsilon_root, expected) in [(0.0, 1e8f32), (1e-50, 1e8), (0.25, 2.0)] {
            let adam = ScaleByAdam::new().with_epsilon_root(epsilon_root).unwrap();
            let derivative = differentiate_at(Array::scalar(0.0f32).unwrap())
                .gradient(|gradient| {
                    let state = adam.initialize(&gradient).unwrap();
                    Ok(adam.update(&gradient, gradient.clone(), state).unwrap().0)
                })
                .unwrap();
            let actual = derivative.elements::<f32>().unwrap()[0];
            assert!((actual / expected - 1.0).abs() < 1e-6, "expected {expected:e} but got {actual:e}");
        }
    }

    #[test]
    fn test_scale_by_adam_update_with_small_epsilon() {
        // The denominator fits in single precision, but squaring it in the derivative would underflow.
        let adam = ScaleByAdam::new().with_epsilon(1e-30).unwrap();
        let (_, tangent) = differentiate_at(Array::scalar(0f32).unwrap())
            .jvp(Array::scalar(1f32).unwrap(), |gradient| {
                let state = adam.initialize(&gradient).unwrap();
                Ok(adam.update(&gradient, gradient.clone(), state).unwrap().0)
            })
            .unwrap();
        let actual = tangent.elements::<f32>().unwrap()[0];
        assert!((actual / 1e30 - 1.0).abs() < 1e-6, "expected 1e30 but got {actual:e}");
    }

    #[test]
    fn test_scale_by_adam_update_double_precision() {
        let adam = ScaleByAdam::new().with_beta_1(0.0).unwrap().with_beta_2(0.0).unwrap().with_epsilon(1.0).unwrap();
        // This perturbation of the first gradient disappears if the computation rounds to `f32`.
        let value = 1.0 + 2f64.powi(-40);
        let gradient = Array::scalar(value).unwrap();
        let state = adam.initialize(&gradient).unwrap();
        let (update, _) = adam.update(&gradient, gradient.clone(), state).unwrap();
        assert_eq!(update, Array::scalar(value / (value + 1.0)).unwrap());
    }

    #[test]
    fn test_scale_by_adam_update_with_decay_rounding_to_one() {
        let adam = ScaleByAdam::new().with_beta_1(0.99999999).unwrap();
        let update = vector_updates(&adam, &[0.0], &[&[1.0]]);
        assert!((update[0][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_scale_by_adam_update_structure_mismatch() {
        // The state has an extra first moment. Zipping the moments with the gradients would silently drop it.
        let adam = ScaleByAdam::new();
        let state = adam.initialize(&vec![Array::scalar(1f32).unwrap(), Array::scalar(2f32).unwrap()]).unwrap();
        let parameters = vec![Array::scalar(1f32).unwrap()];
        assert!(matches!(
            adam.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `first_moments` to be 1 but got 2",
        ));

        // A scalar moment would silently broadcast to the new parameter shape.
        let state = adam.initialize(&Array::scalar(1f32).unwrap()).unwrap();
        let parameters = Array::vector(vec![1f32, 2.0, 3.0]).unwrap();
        assert!(matches!(
            adam.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `first_moments` at `$` to have shape `[3]` but got `[]`",
        ));

        // Matching parameter counts are insufficient when the paths differ.
        let state = adam.initialize(&BTreeMap::from([("a", Array::scalar(1f32).unwrap())])).unwrap();
        let parameters = BTreeMap::from([("b", Array::scalar(1f32).unwrap())]);
        assert!(matches!(
            adam.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected path `$[\"b\"]` at index 0 of `first_moments` but got `$[\"a\"]`",
        ));

        // Here the state matches the gradients, but the parameters have different paths.
        let gradients = BTreeMap::from([("a", Array::scalar(1f32).unwrap())]);
        let state = adam.initialize(&gradients).unwrap();
        assert!(matches!(
            adam.update(&parameters, gradients, state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected path `$[\"a\"]` at index 0 of `parameters` but got `$[\"b\"]`",
        ));
    }

    #[test]
    fn test_scale_by_adam_update_reference_trajectory() {
        const SCALE_BY_ADAM: [[f32; 9]; 4] = [
            [0.985234, -0.99378985, 0.99612665, 0.9971957, -0.985234, 0.99378985, -0.99612665, 0.9978052, -0.99819803],
            [
                0.20812199,
                0.21906674,
                0.84883475,
                0.9172677,
                0.53816366,
                -0.41691712,
                -0.3495202,
                0.29365784,
                -0.14764397,
            ],
            [0.6995922, -0.059288487, 0.13705069, 0.404963, 0.4987779, 0.28486985, 0.2427534, 0.59381217, -0.20960678],
            [0.8061629, 0.23602392, -0.3823491, 0.44883022, -0.18121804, 0.27271813, -0.3741584, 0.6335372, 0.12355825],
        ];

        let optimizer = ScaleByAdam::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_ADAM);

        const SCALE_BY_ADAM_NESTEROV: [[f32; 9]; 4] = [
            [1.4231157, -1.4354742, 1.4388496, 1.4403938, -1.4231157, 1.4354742, -1.4388496, 1.4412742, -1.4418416],
            [
                -0.22404389,
                0.73780406,
                0.7506089,
                0.8941335,
                1.0514643,
                -0.9409113,
                0.043383054,
                -0.120351575,
                0.3103687,
            ],
            [1.1103735, -0.25094885, -0.290072, 0.0394178, 0.44016427, 0.68523526, 0.6002906, 0.8168078, -0.24135017],
            [0.9174639, 0.44326973, -0.7262771, 0.45880127, -0.5833955, 0.24477282, -0.7586477, 0.6406103, 0.35776362],
        ];

        let optimizer = ScaleByAdam::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_nesterov(true);
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_ADAM_NESTEROV);
    }

    #[test]
    fn test_scale_by_amsgrad_new() {
        let amsgrad = ScaleByAmsgrad::new();
        assert_eq!(amsgrad.beta_1(), 0.9);
        assert_eq!(amsgrad.beta_2(), 0.999);
        assert_eq!(amsgrad.epsilon(), 1e-8);
        assert_eq!(amsgrad.epsilon_root(), 0.0);
        assert_eq!(amsgrad.first_moment_data_type(), None);
        assert!(amsgrad.first_moment_bias_correction());
        assert!(amsgrad.second_moment_bias_correction());
        assert_eq!(ScaleByAmsgrad::default(), amsgrad);
    }

    #[test]
    fn test_scale_by_amsgrad_with_beta_1() {
        assert_eq!(ScaleByAmsgrad::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_amsgrad_with_beta_2() {
        assert_eq!(ScaleByAmsgrad::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_amsgrad_with_beta_2_invalid() {
        assert!(matches!(
            ScaleByAmsgrad::new().with_beta_2(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_2` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_scale_by_amsgrad_with_epsilon() {
        assert_eq!(ScaleByAmsgrad::new().with_epsilon(1e-3).unwrap().epsilon(), 1e-3);
    }

    #[test]
    fn test_scale_by_amsgrad_with_epsilon_root() {
        assert_eq!(ScaleByAmsgrad::new().with_epsilon_root(1e-4).unwrap().epsilon_root(), 1e-4);
    }

    #[test]
    fn test_scale_by_amsgrad_with_first_moment_data_type() {
        let amsgrad = ScaleByAmsgrad::new().with_first_moment_data_type(DataType::BF16).unwrap();
        assert_eq!(amsgrad.first_moment_data_type(), Some(DataType::BF16));

        let parameters = Array::scalar(0.0f32).unwrap();
        let state = amsgrad.initialize(&parameters).unwrap();
        let (update, state) = amsgrad.update(&parameters, Array::scalar(2.0f32).unwrap(), state).unwrap();
        assert_eq!(update.r#type().data_type(), DataType::F32);
        assert_eq!(state.first_moments().r#type().data_type(), DataType::BF16);
        assert_eq!(state.maximum_second_moments().r#type().data_type(), DataType::F32);
    }

    #[test]
    fn test_scale_by_amsgrad_with_first_moment_bias_correction() {
        assert!(!ScaleByAmsgrad::new().with_first_moment_bias_correction(false).first_moment_bias_correction());
    }

    #[test]
    fn test_scale_by_amsgrad_with_second_moment_bias_correction() {
        assert!(!ScaleByAmsgrad::new().with_second_moment_bias_correction(false).second_moment_bias_correction());
    }

    #[test]
    fn test_scale_by_amsgrad_initialize() {
        assert_eq!(
            state_paths(&ScaleByAmsgrad::new()),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
                "$.maximum_second_moments[\"bias\"]",
                "$.maximum_second_moments[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_scale_by_amsgrad_update() {
        // With `β₁ = β₂ = 0.5` and `ε = 0`, the first gradient `2` gives `m̂ = 1 / 0.5 = 2`, `v̂ = 2 / 0.5 = 4` and an
        // update of `2 / √4 = 1`. The next gradient `1` gives `m̂ = 1 / 0.75` and `v̂ = 1.5 / 0.75 = 2`. The maximum
        // stays at `4`, so the second update is `(1 / 0.75) / √4`.
        let amsgrad =
            ScaleByAmsgrad::new().with_beta_1(0.5).unwrap().with_beta_2(0.5).unwrap().with_epsilon(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&amsgrad, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![1.0], vec![1.0f32 / 0.75 / 2.0]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0], Array::vector(vec![1.0f32]).unwrap());
        assert_eq!(state.second_moments()[0], Array::vector(vec![1.5f32]).unwrap());
        assert_eq!(state.maximum_second_moments()[0], Array::vector(vec![4.0f32]).unwrap());

        // Bias correction doubles each moment independently.
        let first = amsgrad.clone().with_second_moment_bias_correction(false);
        let second = amsgrad.clone().with_first_moment_bias_correction(false);
        assert_eq!(vector_updates(&first, &[0.0], &[&[2.0]]), vec![vec![2.0f32 / 2.0f32.sqrt()]]);
        assert_eq!(vector_updates(&second, &[0.0], &[&[2.0]]), vec![vec![0.5]]);

        let amsgrad = amsgrad.with_first_moment_bias_correction(false).with_second_moment_bias_correction(false);
        assert_eq!(vector_updates(&amsgrad, &[0.0], &[&[2.0]]), vec![vec![1.0f32 / 2.0f32.sqrt()]]);
    }

    #[test]
    fn test_scale_by_amsgrad_update_reference_trajectory() {
        const SCALE_BY_AMSGRAD: [[f32; 9]; 4] = [
            [0.985234, -0.99378985, 0.99612665, 0.9971957, -0.985234, 0.99378985, -0.99612665, 0.9978052, -0.99819803],
            [0.16420567, 0.21906674, 0.6271909, 0.7201969, 0.53816366, -0.41691712, -0.2582551, 0.22173451, -0.1201535],
            [
                0.6995922,
                -0.050277628,
                0.09797967,
                0.27177668,
                0.4078334,
                0.28486985,
                0.18779434,
                0.45800892,
                -0.13909319,
            ],
            [0.8061629, 0.1893829, -0.3288927, 0.26416224, -0.17779686, 0.23400132, -0.3741584, 0.4380608, 0.077096574],
        ];

        let optimizer = ScaleByAmsgrad::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_AMSGRAD);

        const SCALE_BY_AMSGRAD_UNCORRECTED: [[f32; 9]; 4] = [
            [0.78447074, -0.8542308, 0.8717978, 0.8791209, -0.78447074, 0.8542308, -0.8717978, 0.88300437, -0.8853721],
            [
                0.21851942,
                0.24797107,
                0.9601645,
                1.0453461,
                0.6090889,
                -0.47524756,
                -0.39536187,
                0.33552572,
                -0.16913296,
            ],
            [0.8888558, -0.07536419, 0.1746234, 0.51796126, 0.6257005, 0.36567962, 0.30977136, 0.7625224, -0.26540864],
            [1.0911834, 0.31914994, -0.5197769, 0.6090913, -0.24586974, 0.36341187, -0.5095288, 0.8635908, 0.16851917],
        ];

        let optimizer = ScaleByAmsgrad::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_first_moment_bias_correction(false)
            .with_second_moment_bias_correction(false);
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_AMSGRAD_UNCORRECTED);
    }

    #[test]
    fn test_scale_by_adamax_new() {
        let adamax = ScaleByAdamax::new();
        assert_eq!((adamax.beta_1(), adamax.beta_2(), adamax.epsilon()), (0.9, 0.999, 1e-8));
        assert_eq!(ScaleByAdamax::default(), adamax);
    }

    #[test]
    fn test_scale_by_adamax_with_beta_1() {
        assert_eq!(ScaleByAdamax::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_adamax_with_beta_2() {
        assert_eq!(ScaleByAdamax::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_adamax_with_epsilon() {
        assert_eq!(ScaleByAdamax::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_adamax_with_epsilon_invalid() {
        assert!(matches!(
            ScaleByAdamax::new().with_epsilon(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_adamax_update() {
        // With `β₁ = β₂ = 0.5` and `ε = 0`, the first element has `m = 1` and `u = max(2, 0) = 2`, giving
        // `(1 / 0.5) / 2 = 1`. The next gradient `-1` gives `m = 0` and `u = max(1, 0.5 · 2) = 1`, so
        // `(0 / 0.75) / 1 = 0`. For the second element, gradients `4` and `1` give `m = 2` and `u = 4`, then `m = 1.5`
        // and `u = max(1, 0.5 · 4) = 2`. Here the decayed norm exceeds the current gradient magnitude.
        let adamax =
            ScaleByAdamax::new().with_beta_1(0.5).unwrap().with_beta_2(0.5).unwrap().with_epsilon(0.0).unwrap();
        assert_eq!(
            vector_updates(&adamax, &[0.0, 0.0], &[&[2.0, 4.0], &[-1.0, 1.0]]),
            vec![vec![1.0, 1.0], vec![0.0, 1.5f32 / 0.75 / 2.0]],
        );
    }

    #[test]
    fn test_scale_by_adamax_update_reference_trajectory() {
        const SCALE_BY_ADAMAX: [[f32; 9]; 4] = [
            [
                0.99009913,
                -0.99502504,
                0.9966779,
                0.99750644,
                -0.99009913,
                0.99502504,
                -0.9966779,
                0.99800414,
                -0.99833626,
            ],
            [
                0.17370161,
                0.19920321,
                0.6605663,
                0.7583382,
                0.40605396,
                -0.33250213,
                -0.27199787,
                0.23345129,
                -0.12649488,
            ],
            [
                0.44115248,
                -0.048125036,
                0.108624816,
                0.3012314,
                0.32391313,
                0.23445167,
                0.20819752,
                0.50759035,
                -0.1541412,
            ],
            [
                0.54399574,
                0.1908154,
                -0.28219798,
                0.30820185,
                -0.13415085,
                0.20272231,
                -0.25507906,
                0.5110344,
                0.089934096,
            ],
        ];

        let optimizer = ScaleByAdamax::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_ADAMAX);
    }

    #[test]
    fn test_scale_by_radam_new() {
        let radam = ScaleByRadam::new();
        assert_eq!(
            (radam.beta_1(), radam.beta_2(), radam.epsilon(), radam.epsilon_root(), radam.threshold()),
            (0.9, 0.999, 1e-8, 0.0, 5.0),
        );
        assert!(!radam.nesterov());
        assert_eq!(ScaleByRadam::default(), radam);
    }

    #[test]
    fn test_scale_by_radam_with_beta_1() {
        assert_eq!(ScaleByRadam::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_radam_with_beta_2() {
        assert_eq!(ScaleByRadam::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_radam_with_epsilon() {
        assert_eq!(ScaleByRadam::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_radam_with_epsilon_root() {
        assert_eq!(ScaleByRadam::new().with_epsilon_root(1e-3).unwrap().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_scale_by_radam_with_threshold() {
        assert_eq!(ScaleByRadam::new().with_threshold(1.5).unwrap().threshold(), 1.5);
    }

    #[test]
    fn test_scale_by_radam_with_threshold_invalid() {
        assert!(matches!(
            ScaleByRadam::new().with_threshold(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`threshold` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_radam_with_nesterov() {
        assert!(ScaleByRadam::new().with_nesterov(true).nesterov());
    }

    #[test]
    fn test_scale_by_radam_update() {
        // With `β₂ = 0.75`, the length first exceeds four at step six, where `ρ ≈ 4.40184`. A lower threshold must
        // still wait for the variance to exist. Unit gradients keep both corrected moments at one.
        let radam = ScaleByRadam::new().with_beta_2(0.75).unwrap().with_threshold(1.5).unwrap();
        let updates = vector_updates(&radam, &[0.0], &[&[1.0][..]; 6]);
        assert_parity(&updates, &[[1.0], [1.0], [1.0], [1.0], [1.0], [0.31987897]]);
    }

    #[test]
    fn test_scale_by_radam_update_at_limiting_threshold() {
        // The length approaches seven from below, even when the bias correction rounds to one.
        let radam = ScaleByRadam::new().with_beta_2(0.75).unwrap().with_threshold(7.0).unwrap();
        let updates = vector_updates(&radam, &[0.0], &[&[2.0][..]; 64]);
        assert!((updates[63][0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_scale_by_radam_update_double_precision() {
        // At step ten the exact length is about 9.6043834357 and the cubic approximation gives 9.6043839616.
        // Only step eleven should use the rectification scale, computed here for a unit gradient.
        let radam = ScaleByRadam::new().with_beta_2(0.9762857097579093).unwrap().with_threshold(9.6043837).unwrap();
        let gradient = Array::scalar(1f64).unwrap();
        let mut state = radam.initialize(&gradient).unwrap();

        for step in 1..=11 {
            let (update, next_state) = radam.update(&gradient, gradient.clone(), state).unwrap();
            let value = update.elements::<f64>().unwrap()[0];
            let expected = if step <= 10 { 1.0 } else { 0.2611518863084761 };
            assert!((value - expected).abs() < 1e-14, "expected {expected} at step {step} but got {value}");
            state = next_state;
        }
    }

    #[test]
    fn test_scale_by_radam_update_with_slow_decay() {
        // Both terms in `ρ` are close to 200,000. Their difference is just below five at step five, so rounding up to
        // five would enable rectification too early.
        let radam = ScaleByRadam::new().with_beta_2(0.99999).unwrap();
        let updates = vector_updates(&radam, &[0.0], &[&[1.0][..]; 6]);
        assert_parity(&updates, &[[1.0], [1.0], [1.0], [1.0], [1.0], [0.00258199]]);

        // The fractional threshold rounds to five in `f32`. Only the exact integer threshold excludes step five.
        let radam = ScaleByRadam::new().with_beta_2(1.0 - 2f64.powi(-40)).unwrap();
        let gradients = [&[1.0][..]; 5];
        assert_parity(&vector_updates(&radam, &[0.0], &gradients), &[[1.0]; 5]);
        let radam = radam.with_threshold(5.0 - 1e-8).unwrap();
        let updates = vector_updates(&radam, &[0.0], &gradients);
        assert_parity(&updates[..4], &[[1.0]; 4]);
        assert!((updates[4][0] / 5.2234894e-7 - 1.0).abs() < 2e-6);
    }

    #[test]
    fn test_scale_by_radam_update_cannot_rectify_below_four() {
        // The effective sample count approaches three when `β₂ = 0.5`.
        let radam =
            ScaleByRadam::new().with_beta_1(0.0).unwrap().with_beta_2(0.5).unwrap().with_threshold(0.0).unwrap();
        assert_eq!(vector_updates(&radam, &[0.0], &[&[2.0][..]; 6]), vec![vec![2.0]; 6]);
    }

    #[test]
    fn test_scale_by_radam_update_derivative_before_rectification() {
        // At step three only the first moment contributes. Repeating the same gradient gives `m̂ = g`.
        let radam = ScaleByRadam::new();
        let derivative = differentiate_at(Array::scalar(0.0f32).unwrap())
            .gradient(|gradient| {
                let mut state = radam.initialize(&gradient).unwrap();
                let mut update = gradient.clone();
                for _ in 0..3 {
                    (update, state) = radam.update(&gradient, gradient.clone(), state).unwrap();
                }
                Ok(update)
            })
            .unwrap();
        assert!((derivative.elements::<f32>().unwrap()[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_scale_by_radam_update_reference_trajectory() {
        const SCALE_BY_RADAM: [[f32; 9]; 8] = [
            [
                0.10000002,
                -0.20000003,
                0.30000004,
                0.40000007,
                -0.10000002,
                0.20000003,
                -0.30000004,
                0.50000006,
                -0.6000001,
            ],
            [
                0.01666667,
                0.050000004,
                0.18888892,
                0.28888893,
                0.12222224,
                -0.13333336,
                -0.077777795,
                0.111111134,
                -0.072222255,
            ],
            [
                0.1327869,
                -0.011475414,
                0.029508201,
                0.109016396,
                0.09262296,
                0.10573769,
                0.056557376,
                0.22950822,
                -0.08360658,
            ],
            [
                0.15555558,
                0.043224934,
                -0.09905149,
                0.10596206,
                -0.040379405,
                0.086856365,
                -0.11504065,
                0.21951221,
                0.046341456,
            ],
            [
                0.13902906,
                -0.02912899,
                0.019657312,
                0.1934317,
                -0.05811518,
                0.120514035,
                -0.17006187,
                0.30295098,
                -0.14593053,
            ],
            [
                0.0994735,
                0.042235684,
                0.030687887,
                0.13292824,
                0.031658154,
                -0.011763777,
                -0.063263066,
                0.08475388,
                -0.0049881735,
            ],
            [
                0.17226613,
                0.011706235,
                -0.019151349,
                0.09965176,
                0.04721911,
                0.06668053,
                -0.007702125,
                0.14376216,
                -0.020447122,
            ],
            [
                0.22274235,
                0.06521326,
                -0.10564284,
                0.12401156,
                -0.050070435,
                0.07535187,
                -0.10337974,
                0.17504594,
                0.034139074,
            ],
        ];

        let optimizer = ScaleByRadam::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_threshold(5.0)
            .unwrap();
        assert_parity(&repeated_parity_updates(&optimizer, SCALE_BY_RADAM.len()), &SCALE_BY_RADAM);

        const SCALE_BY_RADAM_NESTEROV: [[f32; 9]; 8] = [
            [
                0.14444447,
                -0.28888893,
                0.4333334,
                0.57777786,
                -0.14444447,
                0.28888893,
                -0.4333334,
                0.7222223,
                -0.8666668,
            ],
            [
                -0.017941715,
                0.16839711,
                0.16703099,
                0.28160295,
                0.23879784,
                -0.3009108,
                0.009653915,
                -0.045537353,
                0.1518215,
            ],
            [
                0.2107557,
                -0.048571687,
                -0.06245502,
                0.010611307,
                0.08173842,
                0.2543449,
                0.1398574,
                0.31569597,
                -0.09626818,
            ],
            [
                0.177032,
                0.08117951,
                -0.1881496,
                0.10831608,
                -0.12999347,
                0.07795623,
                -0.23325768,
                0.22196296,
                0.13418195,
            ],
            [
                0.13109219,
                -0.080728896,
                0.10357232,
                0.25999194,
                -0.072110474,
                0.14734352,
                -0.21320888,
                0.36957315,
                -0.28486168,
            ],
            [
                0.058943268,
                0.093056194,
                0.042996883,
                0.1362023,
                0.08973298,
                -0.07077958,
                -0.029549189,
                0.035730142,
                0.037403557,
            ],
            [
                0.2232996,
                -0.022464786,
                -0.06383896,
                0.040627565,
                0.050182924,
                0.12773794,
                0.047821887,
                0.17369692,
                -0.030797072,
            ],
            [
                0.24011101,
                0.10453388,
                -0.17094757,
                0.12348973,
                -0.1279025,
                0.0683696,
                -0.17668018,
                0.17293702,
                0.07936459,
            ],
        ];

        let optimizer = ScaleByRadam::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_threshold(5.0)
            .unwrap()
            .with_nesterov(true);
        assert_parity(&repeated_parity_updates(&optimizer, SCALE_BY_RADAM_NESTEROV.len()), &SCALE_BY_RADAM_NESTEROV);
    }

    #[test]
    fn test_scale_by_yogi_new() {
        let yogi = ScaleByYogi::new();
        assert_eq!(
            (yogi.beta_1(), yogi.beta_2(), yogi.epsilon(), yogi.epsilon_root(), yogi.initial_accumulator_value()),
            (0.9, 0.999, 1e-3, 0.0, 1e-6),
        );
        assert_eq!(ScaleByYogi::default(), yogi);
    }

    #[test]
    fn test_scale_by_yogi_with_beta_1() {
        assert_eq!(ScaleByYogi::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_yogi_with_beta_2() {
        assert_eq!(ScaleByYogi::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_yogi_with_epsilon() {
        assert_eq!(ScaleByYogi::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_yogi_with_epsilon_root() {
        assert_eq!(ScaleByYogi::new().with_epsilon_root(1e-3).unwrap().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_scale_by_yogi_with_initial_accumulator_value() {
        assert_eq!(ScaleByYogi::new().with_initial_accumulator_value(1.0).unwrap().initial_accumulator_value(), 1.0);
    }

    #[test]
    fn test_scale_by_yogi_with_initial_accumulator_value_invalid() {
        assert!(matches!(
            ScaleByYogi::new().with_initial_accumulator_value(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_accumulator_value` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_yogi_initialize() {
        let yogi = ScaleByYogi::new().with_initial_accumulator_value(0.5).unwrap();
        let state = yogi.initialize(&Array::scalar(2.0f64).unwrap()).unwrap();
        assert_eq!(state.first_moments(), &Array::scalar(0.0f64).unwrap());
        assert_eq!(state.second_moments(), &Array::scalar(0.5f64).unwrap());
    }

    #[test]
    fn test_scale_by_yogi_update() {
        // With `β₁ = β₂ = 0.5`, `ε = 0` and an initial `v = 1`, the first gradient `2` gives `m = 1` and
        // `v = 1 - 0.5 · sign(1 - 4) · 4 = 3`. The update is `(1 / 0.5) / √(3 / 0.5)`. The next gradient `1` leaves
        // `m = 1` but reverses the sign of the change in `v`, giving `v = 3 - 0.5 · sign(3 - 1) · 1 = 2.5` and an
        // update of `(1 / 0.75) / √(2.5 / 0.75)`.
        let yogi = ScaleByYogi::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_initial_accumulator_value(1.0)
            .unwrap();
        assert_eq!(
            vector_updates(&yogi, &[0.0], &[&[2.0], &[1.0]]),
            vec![vec![2.0f32 / (3.0f32 / 0.5).sqrt()], vec![(1.0f32 / 0.75) / (2.5f32 / 0.75).sqrt()]],
        );
    }

    #[test]
    fn test_scale_by_yogi_update_reference_trajectory() {
        const SCALE_BY_YOGI: [[f32; 9]; 4] = [
            [0.2176911, -0.4073321, 0.5559579, 0.66546535, -0.2176911, 0.4073321, -0.5559579, 0.74416417, -0.8006425],
            [
                0.05091251,
                0.12658548,
                0.49699208,
                0.6362896,
                0.3107137,
                -0.29367214,
                -0.20464382,
                0.22116947,
                -0.121854536,
            ],
            [
                0.40970802,
                -0.035706986,
                0.087799706,
                0.2824348,
                0.28578398,
                0.22951849,
                0.1626822,
                0.47967878,
                -0.17179945,
            ],
            [
                0.5137515,
                0.14774615,
                -0.28585574,
                0.3166817,
                -0.12449585,
                0.21537398,
                -0.2992635,
                0.50768167,
                0.10196876,
            ],
        ];

        let optimizer = ScaleByYogi::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_initial_accumulator_value(1e-2)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_YOGI);
    }

    #[test]
    fn test_scale_by_belief_new() {
        let belief = ScaleByBelief::new();
        assert_eq!(
            (belief.beta_1(), belief.beta_2(), belief.epsilon(), belief.epsilon_root()),
            (0.9, 0.999, 1e-16, 1e-16),
        );
        assert!(!belief.nesterov());
        assert_eq!(ScaleByBelief::default(), belief);
    }

    #[test]
    fn test_scale_by_belief_with_beta_1() {
        assert_eq!(ScaleByBelief::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_belief_with_beta_2() {
        assert_eq!(ScaleByBelief::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_belief_with_epsilon() {
        assert_eq!(ScaleByBelief::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_belief_with_epsilon_root() {
        assert_eq!(ScaleByBelief::new().with_epsilon_root(0.0).unwrap().epsilon_root(), 0.0);
    }

    #[test]
    fn test_scale_by_belief_with_nesterov() {
        assert!(ScaleByBelief::new().with_nesterov(true).nesterov());
    }

    #[test]
    fn test_scale_by_belief_initialize() {
        assert_eq!(
            state_paths(&ScaleByBelief::new()),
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
    fn test_scale_by_belief_update() {
        // With `β₁ = β₂ = 0.5` and `ε = ε̄ = 0`, the first gradient `2` gives `m = 1` and `s = 0.5 · (2 - 1)² = 0.5`.
        // The update is `(1 / 0.5) / √(0.5 / 0.5) = 2`. The next gradient `1` matches `m = 1` exactly, so `s` decays to
        // `0.5 · 0.5 = 0.25` and the update is `(1 / 0.75) / √(0.25 / 0.75)`.
        let belief = ScaleByBelief::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_epsilon_root(0.0)
            .unwrap();
        let (updates, state) = vector_updates_with_state(&belief, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![2.0], vec![(1.0f32 / 0.75) / (0.25f32 / 0.75).sqrt()]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0], Array::vector(vec![1.0f32]).unwrap());
        assert_eq!(state.second_moments()[0], Array::vector(vec![0.25f32]).unwrap());
    }

    #[test]
    fn test_scale_by_belief_update_reference_trajectory() {
        const SCALE_BY_BELIEF: [[f32; 9]; 4] = [
            [1.0793135, -1.1966559, 1.2238351, 1.2341498, -1.0793135, 1.1966559, -1.2238351, 1.2391815, -1.2420336],
            [0.2007715, 0.24257827, 1.073901, 1.2090664, 0.61794066, -0.47566938, -0.3945681, 0.33478463, -0.1667404],
            [0.843601, -0.06465335, 0.15327366, 0.47624275, 0.5724257, 0.3222524, 0.271371, 0.7203175, -0.23751134],
            [1.052211, 0.25924006, -0.43995258, 0.5348233, -0.20093, 0.3085031, -0.42918217, 0.79564875, 0.13894428],
        ];

        let optimizer = ScaleByBelief::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_BELIEF);

        const SCALE_BY_BELIEF_NESTEROV: [[f32; 9]; 4] = [
            [1.5590084, -1.7285029, 1.7677618, 1.7826607, -1.5590084, 1.7285029, -1.7677618, 1.7899289, -1.7940485],
            [
                -0.21613106,
                0.81698954,
                0.9496309,
                1.1785729,
                1.2073326,
                -1.0735053,
                0.048974477,
                -0.13720682,
                0.35051215,
            ],
            [1.3389401, -0.27365658, -0.3244084, 0.046355944, 0.5051574, 0.77515644, 0.67105734, 0.99082, -0.27348065],
            [1.1974821, 0.4868713, -0.8356957, 0.54670477, -0.6468542, 0.2768909, -0.87021446, 0.80453175, 0.40231392],
        ];

        let optimizer = ScaleByBelief::new()
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap()
            .with_nesterov(true);
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_BELIEF_NESTEROV);
    }

    #[test]
    fn test_scale_by_adan_new() {
        let adan = ScaleByAdan::new();
        assert_eq!(
            (adan.beta_1(), adan.beta_2(), adan.beta_3(), adan.epsilon(), adan.epsilon_root()),
            (0.98, 0.92, 0.99, 1e-8, 0.0),
        );
        assert_eq!(ScaleByAdan::default(), adan);
    }

    #[test]
    fn test_scale_by_adan_with_beta_1() {
        assert_eq!(ScaleByAdan::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_adan_with_beta_2() {
        assert_eq!(ScaleByAdan::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_adan_with_beta_3() {
        assert_eq!(ScaleByAdan::new().with_beta_3(0.7).unwrap().beta_3(), 0.7);
    }

    #[test]
    fn test_scale_by_adan_with_beta_3_invalid() {
        assert!(matches!(
            ScaleByAdan::new().with_beta_3(1.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_3` must be in `[0, 1)` but got `1.5`",
        ));
    }

    #[test]
    fn test_scale_by_adan_with_epsilon() {
        assert_eq!(ScaleByAdan::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_adan_with_epsilon_root() {
        assert_eq!(ScaleByAdan::new().with_epsilon_root(1e-3).unwrap().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_scale_by_adan_initialize() {
        assert_eq!(
            state_paths(&ScaleByAdan::new()),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.difference_moments[\"bias\"]",
                "$.difference_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
                "$.previous_gradients[\"bias\"]",
                "$.previous_gradients[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_scale_by_adan_update() {
        // With `β₁ = β₂ = β₃ = 0.5` and `ε = 0`, the first gradient `2` uses a difference of zero. This gives `m = 1`,
        // `v = 0`, `n = 0.5 · 2² = 2` and an update of `(1 / 0.5) / √(2 / 0.5) = 1`. The next gradient `1` gives a
        // difference of `-1`, so `m = 1`, `v = -0.5` and `n = 0.5 · (1 - 0.5)² + 0.5 · 2 = 1.125`. The update is
        // `(1 / 0.75 + 0.5 · (-0.5 / 0.75)) / √(1.125 / 0.75)`.
        let adan = ScaleByAdan::new()
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_beta_3(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap();
        let (updates, state) = vector_updates_with_state(&adan, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![1.0], vec![(1.0f32 / 0.75 + 0.5 * (-0.5f32 / 0.75)) / (1.125f32 / 0.75).sqrt()]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0], Array::vector(vec![1.0f32]).unwrap());
        assert_eq!(state.difference_moments()[0], Array::vector(vec![-0.5f32]).unwrap());
        assert_eq!(state.second_moments()[0], Array::vector(vec![1.125f32]).unwrap());
        assert_eq!(state.previous_gradients()[0], Array::vector(vec![1.0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_adan_update_mismatched_previous_gradients() {
        let adan = ScaleByAdan::new();
        let parameter = Array::scalar(1f32).unwrap();
        let mut state = adan.initialize(&parameter).unwrap();
        state.previous_gradients = Array::scalar(0i32).unwrap();

        assert!(matches!(
            adan.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `previous_gradients` at `$` to be a signed floating-point array but \
                               got `i32[]`",
        ));
    }

    #[test]
    fn test_scale_by_adan_update_reference_trajectory() {
        const SCALE_BY_ADAN: [[f32; 9]; 4] = [
            [
                0.9852337,
                -0.99378955,
                0.99612635,
                0.9971954,
                -0.9852337,
                0.99378955,
                -0.99612635,
                0.9978048,
                -0.99819773,
            ],
            [
                0.04775094,
                0.30812922,
                0.80242556,
                0.8995212,
                0.54932654,
                -0.45749998,
                -0.18223624,
                0.12610163,
                0.009727746,
            ],
            [0.6155227, -0.051589098, 0.048968703, 0.320581, 0.4126659, 0.252486, 0.28632936, 0.5063257, -0.15734862],
            [
                0.69136804,
                0.21702813,
                -0.36411574,
                0.44491658,
                -0.16289216,
                0.17574365,
                -0.3364249,
                0.5210704,
                0.13354705,
            ],
        ];

        let optimizer = ScaleByAdan::new()
            .with_beta_1(0.9)
            .unwrap()
            .with_beta_2(0.8)
            .unwrap()
            .with_beta_3(0.95)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_epsilon_root(1e-4)
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_ADAN);
    }
}
