//! Train without a learning rate decay schedule by averaging the iterates of a base optimizer.
//!
//! [`ScheduleFree`] implements the algorithm of [Defazio et al. (2024)](https://arxiv.org/abs/2405.15682). Start with
//! [`ScheduleFree::sgd`] or [`ScheduleFree::adamw`] and a constant learning rate, optionally with a warmup. To use
//! another optimizer, wrap it with [`ScheduleFree::new`].
//!
//! Compute gradients at the training parameters and apply each update to those parameters as usual. The wrapper keeps a
//! separate copy of the base optimizer's parameters in the state. Training uses a blend of those values and their
//! running average. For evaluation, call [`ScheduleFreeState::evaluation_parameters`] with the training parameters from
//! the same step to recover the average. Keep the training parameters for the next update.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Parameter, Parameterized, Sub};

use crate::macros::parameterized_state;
use crate::{
    AddDecayedWeights, Chain, Optimizer, OptimizerError, OptimizerValue, ScaleByRms, ScaleBySchedule, Schedule, Sgd,
    UpdateArguments, ValidationSource, apply_update, convert_to, increment_count, initial_count, maximum_finite,
    statistic_data_type, statistic_type_for, validate_finite, validate_floating_point, validate_parameters,
    validate_scalar, validate_statistics,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// Keeps the current base iterate `z` and the statistics needed to recover its weighted average from the training
    /// parameters. [`ScheduleFree`] stores `z` with the same structure `S` as the parameters. Paths in the base
    /// optimizer state `I` start with `$.base_optimizer_state`.
    ///
    /// The interpolation coefficient, weight sum and maximum learning rate use `f64` if any parameter uses `f64` and
    /// `f32` otherwise. Restored states retain their stored precision and coefficient.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScheduleFreeState<P, S, I> with family ScheduleFreeStateFamily {
        /// Weight `β₁` of the average in the training parameters, stored as a rank-0 array at `$.beta1`.
        beta1: P,

        /// Sum of the weights of all base iterates so far as a rank-0 array.
        weight_sum: P,

        /// Index of the next update, starting at one, as a rank-0 `i32` array.
        step_count: P,

        /// Running maximum of the learning rates used for weighting as a rank-0 array, initially zero.
        maximum_learning_rate: P,

        /// State of the base optimizer.
        base_optimizer_state: I,

        /// Current base iterate `z` with the same structure as the training parameters.
        z: S,
    }
}

impl<P: Parameter, S, I> ScheduleFreeState<P, S, I> {
    /// Returns the weight `β₁` of the average in the training parameters as a rank-0 array.
    #[inline]
    pub fn beta1(&self) -> &P {
        &self.beta1
    }

    /// Returns the sum of the weights assigned to the base iterates so far as a rank-0 array.
    #[inline]
    pub fn weight_sum(&self) -> &P {
        &self.weight_sum
    }

    /// Returns the index of the next update as a rank-0 `i32` array. The wrapper uses this index to compute the next
    /// weight. It starts at one and saturates at `i32::MAX`.
    #[inline]
    pub fn step_count(&self) -> &P {
        &self.step_count
    }

    /// Returns the running maximum of the learning rates used for weighting as a rank-0 array. The maximum starts at
    /// zero.
    #[inline]
    pub fn maximum_learning_rate(&self) -> &P {
        &self.maximum_learning_rate
    }

    /// Returns the state of the base optimizer.
    #[inline]
    pub fn base_optimizer_state(&self) -> &I {
        &self.base_optimizer_state
    }

    /// Returns the current base iterate `z`. Use [`Self::evaluation_parameters`] to recover the weighted average.
    #[inline]
    pub fn z(&self) -> &S {
        &self.z
    }
}

impl<P: OptimizerValue, S: Parameterized<P>, I> ScheduleFreeState<P, S, I> {
    /// Returns the weighted average `x` for evaluating a model trained with [`ScheduleFree`]. Pass the training
    /// parameters `y` from the same step as this state. For a newly returned state, first apply the corresponding
    /// updates to `y`.
    ///
    /// The function recovers `x = (y − (1 − β₁) · z) / β₁` from the stored base iterate `z` and interpolation
    /// coefficient `β₁`. It computes each result in the [statistic data type](crate#numerics) of the corresponding
    /// training parameter and returns it in that parameter's data type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] if `parameters` and the stored base iterate differ in paths or
    /// shapes or if the stored interpolation coefficient is malformed. A non-floating-point iterate gives
    /// [`OptimizerError::InvalidConfiguration`]. Errors from array operations also propagate.
    pub fn evaluation_parameters(&self, parameters: &S) -> Result<S, OptimizerError> {
        validate_parameters(&self.z, parameters)?;
        validate_scalar("beta1", self.beta1(), ValidationSource::State)?;
        let leaves = parameters
            .parameters()
            .zip(self.z.parameters())
            .map(|(parameter, z)| {
                let data_type = parameter.r#type().data_type();
                let statistic_type = statistic_data_type(data_type);
                let beta1 = convert_to(self.beta1(), statistic_type)?;
                let z = convert_to(z, statistic_type)?;
                let x = interpolate_back(&convert_to(parameter, statistic_type)?, &z, &beta1)?;
                Ok(convert_to(&x, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(S::from_parameters(parameters.parameter_structure(), leaves)?)
    }
}

/// Combines each base optimizer iterate with its weighted average to obtain the next training parameters, following
/// [Defazio et al. (2024)](https://arxiv.org/abs/2405.15682). This allows training with a constant learning rate in
/// place of a decay schedule.
///
/// At step `t ≥ 1`, compute the gradient `gₜ` at the training parameters `yₜ₋₁`. The base optimizer uses `gₜ` and
/// `yₜ₋₁` to produce an update `Δₜ`. The wrapper adds that update to a separate iterate `zₜ₋₁`, updates the average
/// `xₜ` and returns the change `uₜ` to apply to the training parameters.
///
/// All three sequences start at the initial parameters, so `x₀ = y₀ = z₀`. The learning rate [`Schedule`] `η` sets the
/// weight `wₜ` of the new iterate. The equations apply elementwise.
///
/// ```text
/// γₜ    = η(t)
/// γₜᵐᵃˣ = max(γₜ₋₁ᵐᵃˣ, γₜ)
/// wₜ    = (γₜᵐᵃˣ)ʳ
/// cₜ    = wₜ / (w₁ + … + wₜ)
/// zₜ    = zₜ₋₁ + Δₜ
/// xₜ    = (1 − cₜ) · xₜ₋₁ + cₜ · zₜ
/// yₜ    = β₁ · xₜ + (1 − β₁) · zₜ
/// uₜ    = yₜ − yₜ₋₁
/// ```
///
/// The running maximum `γₜᵐᵃˣ` starts at zero and stays fixed when the learning rate falls. The exponent `r` determines
/// how that maximum weights each new iterate. While the total weight is zero, `cₜ = 0` and the average stays fixed.
/// A negative exponent gives zero weight until the first positive rate, avoiding an infinite initial weight. An
/// exponent of zero weights all iterates equally.
///
/// The interpolation coefficient `β₁` sets the contribution of the average to the next training parameters. The
/// defaults are `β₁ = 0.9` and `r = 2`. Set them with [`Self::with_beta1`] and
/// [`Self::with_weight_learning_rate_power`].
///
/// The state stores `zₜ`, so [`ScheduleFreeState::evaluation_parameters`] can recover `xₜ = (yₜ − (1 − β₁) · zₜ) / β₁`
/// without keeping another copy of the parameters. [`Self::with_state_data_type`] changes only the storage type of
/// `zₜ`.
///
/// The wrapper uses `η(t)` for the weight. The base optimizers in [`Self::sgd`] and [`Self::adamw`] use `η(t − 1)` for
/// the update. For a linear warmup, pass [`LinearSchedule::new`](crate::LinearSchedule::new) the arguments `0.0`,
/// `learning_rate` and `warmup_steps` and use the resulting schedule as the learning rate.
///
/// For SGD, [`AddDecayedWeights`] followed by [`Sgd`] gives `Δₜ = −η(t − 1) · (gₜ + λ · yₜ₋₁)`, where `λ` is the weight
/// decay. For AdamW, the base optimizer chains [`ScaleByRms`], [`AddDecayedWeights`] and
/// [`ScaleBySchedule::learning_rate`] to compute the second moment estimate `vₜ` and update `Δₜ`.
///
/// ```text
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// Δₜ = −η(t − 1) · (gₜ / (√(vₜ / (1 − β₂ᵗ)) + ε) + λ · yₜ₋₁)
/// ```
///
/// AdamW starts with `v₀ = 0` and defaults to `β₂ = 0.999` and `ε = 1e-8`. Both base optimizers default to `λ = 0`.
/// The interpolation already carries information from earlier iterates, so neither base rule adds separate first
/// moment momentum.
///
/// # References
///
///   - Defazio et al. (2024). [The Road Less Scheduled](https://arxiv.org/abs/2405.15682).
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleFree<O, LearningRate: Schedule = f64> {
    /// Optimizer whose iterates are averaged.
    base_optimizer: O,

    /// Learning rate [`Schedule`] that determines the weights of the iterates.
    learning_rate: LearningRate,

    /// Weight `β₁` of the average when forming the training parameters.
    beta1: f64,

    /// Exponent `r` applied to the running maximum learning rate to weight each iterate.
    weight_learning_rate_power: f64,

    /// Storage type of `z`, or [`None`] to use each parameter's data type.
    state_data_type: Option<DataType>,
}

impl<O, LearningRate: Schedule> ScheduleFree<O, LearningRate> {
    /// Wraps `base_optimizer` and weights each iterate using `learning_rate`. Supply the same schedule the base
    /// optimizer uses to compute its updates. The wrapper uses it for averaging only.
    #[inline]
    pub fn new(base_optimizer: O, learning_rate: LearningRate) -> Self {
        Self { base_optimizer, learning_rate, beta1: 0.9, weight_learning_rate_power: 2.0, state_data_type: None }
    }

    /// Sets the weight `β₁` of the average in the training parameters. At `1`, training uses the average directly.
    /// Recovering the average for evaluation requires dividing by `β₁`, so the weight must be positive. Initialization
    /// rejects a weight that rounds to zero in any parameter's statistic precision. Very small weights amplify rounding
    /// errors in the stored parameters. Updates and evaluation use the coefficient saved in the initialized or restored
    /// state.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta1` is not in `(0, 1]`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        if !(beta1 > 0.0 && beta1 <= 1.0) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`beta1` must be in `(0, 1]` but got `{beta1}`"),
            });
        }
        self.beta1 = beta1;
        Ok(self)
    }

    /// Sets the exponent applied to the running maximum learning rate to weight each iterate. The default of `2`
    /// weights each iterate by the square of that maximum. A negative exponent assigns zero weight while the maximum
    /// is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_learning_rate_power` is not finite.
    pub fn with_weight_learning_rate_power(mut self, weight_learning_rate_power: f64) -> Result<Self, OptimizerError> {
        validate_finite("weight_learning_rate_power", weight_learning_rate_power)?;
        self.weight_learning_rate_power = weight_learning_rate_power;
        Ok(self)
    }

    /// Stores the base iterate `z` in `data_type`. The training parameters and base optimizer state keep their own data
    /// types.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    pub fn with_state_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("state_data_type", data_type)?;
        self.state_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the base optimizer whose iterates contribute to the average.
    #[inline]
    pub fn base_optimizer(&self) -> &O {
        &self.base_optimizer
    }

    /// Returns the learning rate [`Schedule`] that determines the weights of the iterates.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        &self.learning_rate
    }

    /// Returns the weight `β₁` of the average in the training parameters.
    #[inline]
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Returns the exponent applied to the running maximum learning rate to weight each iterate.
    #[inline]
    pub fn weight_learning_rate_power(&self) -> f64 {
        self.weight_learning_rate_power
    }

    /// Returns the storage type of the base iterate `z`, or [`None`] when each parameter keeps its own data type.
    #[inline]
    pub fn state_data_type(&self) -> Option<DataType> {
        self.state_data_type
    }
}

impl<LearningRate: Schedule + Clone> ScheduleFree<Chain<AddDecayedWeights, Sgd<LearningRate>>, LearningRate> {
    /// Creates [`ScheduleFreeSgd`] with the supplied `learning_rate`, such as `1.0`, and no weight decay by default.
    /// The base optimizer applies [`AddDecayedWeights`] followed by [`Sgd`].
    ///
    /// At step `t ≥ 1`, the gradient `gₜ` at the training parameters `yₜ₋₁`, learning rate schedule `η` and weight
    /// decay `λ` give the base update `Δₜ = −η(t − 1) · (gₜ + λ · yₜ₋₁)`. [`ScheduleFree`] uses `η(t)` to weight the
    /// new iterate.
    pub fn sgd(learning_rate: LearningRate) -> Self {
        Self::new(Chain::new(AddDecayedWeights::new(0.0).unwrap(), Sgd::new(learning_rate.clone())), learning_rate)
    }

    /// Sets the weight decay applied to the training parameters before the SGD step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        let (decay, sgd) = self.base_optimizer.into_parts();
        self.base_optimizer = Chain::new(decay.with_rate(weight_decay)?, sgd);
        Ok(self)
    }
}

impl<LearningRate: Schedule + Clone>
    ScheduleFree<Chain<Chain<ScaleByRms, AddDecayedWeights>, ScaleBySchedule<LearningRate>>, LearningRate>
{
    /// Creates [`ScheduleFreeAdamW`] with the supplied `learning_rate`, such as `0.0025`. The base optimizer applies
    /// [`ScaleByRms`] with decay `β₂ = 0.999`, bias correction and `ε = 1e-8` outside the square root, followed by
    /// [`AddDecayedWeights`] and [`ScaleBySchedule::learning_rate`]. Weight decay defaults to zero.
    ///
    /// At step `t ≥ 1`, let `gₜ` be the gradient at the training parameters `yₜ₋₁` and `v̂ₜ` the moving average of
    /// squared gradients after bias correction. With learning rate schedule `η` and weight decay `λ`, the base update
    /// is `Δₜ = −η(t − 1) · (gₜ / (√v̂ₜ + ε) + λ · yₜ₋₁)`. [`ScheduleFree`] uses `η(t)` to weight the new iterate.
    pub fn adamw(learning_rate: LearningRate) -> Self {
        let rms = ScaleByRms::new()
            .with_decay(0.999)
            .unwrap()
            .with_epsilon(1e-8)
            .unwrap()
            .with_epsilon_in_sqrt(false)
            .with_bias_correction(true);
        let base_optimizer = Chain::new(rms, AddDecayedWeights::new(0.0).unwrap())
            .then(ScaleBySchedule::learning_rate(learning_rate.clone()));
        Self::new(base_optimizer, learning_rate)
    }

    /// Sets the decay `β₂` of the moving average of squared gradients in the base optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        let (direction, learning_rate) = self.base_optimizer.into_parts();
        let (rms, decay) = direction.into_parts();
        self.base_optimizer = Chain::new(rms.with_named_decay("beta2", beta2)?, decay).then(learning_rate);
        Ok(self)
    }

    /// Sets the term `ε` that the base optimizer adds after taking the square root of the second moment estimate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        let (direction, learning_rate) = self.base_optimizer.into_parts();
        let (rms, decay) = direction.into_parts();
        self.base_optimizer = Chain::new(rms.with_epsilon(epsilon)?, decay).then(learning_rate);
        Ok(self)
    }

    /// Sets the weight decay applied to the training parameters after normalizing the gradients.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        let (direction, learning_rate) = self.base_optimizer.into_parts();
        let (rms, decay) = direction.into_parts();
        self.base_optimizer = Chain::new(rms, decay.with_rate(weight_decay)?).then(learning_rate);
        Ok(self)
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, LearningRate: Schedule> Optimizer<P> for ScheduleFree<O, LearningRate> {
    type State<S: Parameterized<P>> = ScheduleFreeState<P, S, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("ScheduleFree", parameters)?;
        let data_type = statistic_type_for(parameters);
        let scalar = convert_to(&count, data_type)?;
        let z = parameters
            .parameters()
            .map(|parameter| {
                let parameter_type = parameter.r#type().data_type();
                if parameter_type != DataType::F64 && self.beta1 as f32 == 0.0 {
                    return Err(OptimizerError::InvalidConfiguration {
                        message: format!("`beta1` must remain positive in `f32` but got `{}`", self.beta1),
                    });
                }
                Ok(convert_to(parameter, self.state_data_type.unwrap_or(parameter_type))?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        Ok(ScheduleFreeState {
            beta1: scalar.fill_like(self.beta1)?,
            weight_sum: scalar.fill_like(0f64)?,
            step_count: count.fill_like(1i32)?,
            maximum_learning_rate: scalar.fill_like(0f64)?,
            base_optimizer_state: self.base_optimizer.initialize(parameters)?,
            z: S::from_parameters(parameters.parameter_structure(), z)?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let paths = validate_parameters(&gradients, parameters)?;
        validate_statistics("z", &paths, &state.z, parameters)?;
        validate_scalar("beta1", &state.beta1, ValidationSource::State)?;
        validate_scalar("weight_sum", &state.weight_sum, ValidationSource::State)?;
        validate_scalar("maximum_learning_rate", &state.maximum_learning_rate, ValidationSource::State)?;

        let ScheduleFreeState { beta1, weight_sum, step_count, maximum_learning_rate, base_optimizer_state, z } = state;
        let data_type = maximum_learning_rate.r#type().data_type();
        let next_step_count = increment_count(&step_count)?;
        let learning_rate = self.learning_rate.value(&step_count)?;
        validate_scalar("learning_rate", &learning_rate, ValidationSource::Input)?;
        let learning_rate = convert_to(&learning_rate, data_type)?;
        let maximum_learning_rate = maximum_learning_rate.maximum(&learning_rate)?;

        let power = maximum_learning_rate.fill_like(self.weight_learning_rate_power)?;
        let weight = if self.weight_learning_rate_power < 0.0 {
            // Before the first positive learning rate, exclude the iterate without raising zero to a negative power.
            let zero = maximum_learning_rate.fill_like(0f64)?;
            let waiting = maximum_learning_rate.compare(&zero, ComparisonDirection::Equal)?;
            let rate = waiting.select(&maximum_learning_rate.fill_like(1f64)?, &maximum_learning_rate)?;
            waiting.select(&zero, &rate.pow(&power)?)?
        } else {
            maximum_learning_rate.pow(&power)?
        };

        let next_weight_sum = Add::add(&weight_sum, &weight)?;

        // Warmup can start with zero total weight. Avoid division by zero even when differentiating the update.
        let empty = next_weight_sum.compare(&next_weight_sum.fill_like(0f64)?, ComparisonDirection::Equal)?;
        let denominator = empty.select(&next_weight_sum.fill_like(1f64)?, &next_weight_sum)?;
        let ratio = Div::div(&weight, &denominator)?;

        // An indeterminate ratio such as infinity divided by infinity gets zero weight. Preserve NaNs in the inputs.
        let ratio = is_nan(&ratio)?.select(&ratio.fill_like(0f64)?, &ratio)?;
        let coefficient =
            is_nan(&weight)?.or(&is_nan(&next_weight_sum)?)?.select(&weight.fill_like(f64::NAN)?, &ratio)?;

        let (base_updates, base_optimizer_state) =
            self.base_optimizer.update(gradients, base_optimizer_state, parameters, arguments)?;

        validate_statistics("base_updates", &paths, &base_updates, parameters)?;
        let structure = base_updates.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut iterates = Vec::with_capacity(paths.len());
        let pairs = base_updates.into_parameters().zip(z.into_parameters()).zip(parameters.parameters());
        for (path, ((base_update, previous_z), parameter)) in paths.iter().zip(pairs) {
            let update_type = base_update.r#type().data_type();
            let statistic_type = statistic_data_type(parameter.r#type().data_type());
            let stored_z = apply_update(path, &previous_z, &base_update)?;
            let y = convert_to(parameter, statistic_type)?;
            let beta1 = convert_to(&beta1, statistic_type)?;
            let one_minus_beta1 = Sub::sub(&beta1.fill_like(1f64)?, &beta1)?;
            let coefficient = convert_to(&coefficient, statistic_type)?;

            // Recover the previous average from the training parameters and the stored iterate. This saves a full copy
            // of the parameters in the optimizer state.
            let previous_x = interpolate_back(&y, &convert_to(&previous_z, statistic_type)?, &beta1)?;
            let next_z = convert_to(&stored_z, statistic_type)?;
            let x = Add::add(
                &Mul::mul(&Sub::sub(&coefficient.fill_like(1f64)?, &coefficient)?, &previous_x)?,
                &Mul::mul(&coefficient, &next_z)?,
            )?;
            let new_y = Add::add(&Mul::mul(&beta1, &x)?, &Mul::mul(&one_minus_beta1, &next_z)?)?;

            updates.push(convert_to(&Sub::sub(&new_y, &y)?, update_type)?);
            iterates.push(stored_z);
        }

        let state = ScheduleFreeState {
            beta1,
            weight_sum: next_weight_sum,
            step_count: next_step_count,
            maximum_learning_rate,
            base_optimizer_state,
            z: S::from_parameters(structure.clone(), iterates)?,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Schedule-free SGD, constructed with [`ScheduleFree::sgd`].
pub type ScheduleFreeSgd<LearningRate = f64> = ScheduleFree<Chain<AddDecayedWeights, Sgd<LearningRate>>, LearningRate>;

/// Schedule-free AdamW, constructed with [`ScheduleFree::adamw`].
pub type ScheduleFreeAdamW<LearningRate = f64> =
    ScheduleFree<Chain<Chain<ScaleByRms, AddDecayedWeights>, ScaleBySchedule<LearningRate>>, LearningRate>;

/// Recovers the weighted average `(y − (1 − β₁) · z) / β₁` from the training parameter `y`, base iterate `z` and rank-0
/// interpolation coefficient `beta1`.
fn interpolate_back<P: OptimizerValue>(y: &P, z: &P, beta1: &P) -> Result<P, OptimizerError> {
    // At small `β₁`, divide the difference before adding the base iterate. This preserves even subnormal base values.
    // If the division would overflow, add the correction to the numerator before dividing.
    let small = beta1.less_than(&beta1.fill_like(0.5f64)?)?;
    let difference = Sub::sub(y, z)?;
    let maximum = maximum_finite(y.r#type().data_type());
    let limit = Mul::mul(beta1, &beta1.fill_like(maximum)?)?;
    let add_after_dividing = small.and(&difference.abs()?.less_than(&limit)?)?;
    let corrected = Add::add(&difference, &Mul::mul(beta1, z)?)?;

    // At larger weights, the direct form avoids overflowing the difference between iterates of opposite signs.
    let complement = Sub::sub(&beta1.fill_like(1f64)?, beta1)?;
    let direct = Sub::sub(y, &Mul::mul(&complement, z)?)?;

    let numerator = add_after_dividing.select(&difference, &small.select(&corrected, &direct)?)?;
    let quotient = Div::div(&numerator, beta1)?;
    Ok(add_after_dividing.select(&Add::add(z, &quotient)?, &quotient)?)
}

/// Returns a Boolean array indicating which elements of `value` are NaN.
fn is_nan<P: OptimizerValue>(value: &P) -> Result<P, OptimizerError> {
    Ok(value.compare(value, ComparisonDirection::NotEqual)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::tests::{
        ArgumentProbe, PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters,
        state_paths,
    };
    use crate::wrappers::tests::argument_probe_update;
    use crate::{LinearSchedule, Scale, apply_updates};

    use super::*;

    /// Returns the updates of `optimizer` for [`PARITY_GRADIENTS`] and the evaluation parameters after each update.
    fn schedule_free_parity_updates<O: Optimizer<Array>, LearningRate: Schedule>(
        optimizer: &ScheduleFree<O, LearningRate>,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let (mut updates, mut evaluation_parameters) = (Vec::new(), Vec::new());
        for gradients in &PARITY_GRADIENTS {
            let (step_updates, next_state) =
                optimizer.update(parity_parameters(gradients), state, &parameters, &UpdateArguments::new()).unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = apply_updates(parameters, step_updates).unwrap();
            evaluation_parameters.push(parity_elements(&next_state.evaluation_parameters(&parameters).unwrap()));
            state = next_state;
        }
        (updates, evaluation_parameters)
    }

    #[test]
    fn test_schedule_free_state_evaluation_parameters() {
        // The stored iterate and training parameter give the average `(-1.55 − 0.1 · -2) / 0.9 = -1.5`.
        let optimizer = ScheduleFree::sgd(1.0);
        let stored_iterate = vec![Array::scalar(-2f32).unwrap()];
        let state = optimizer.initialize(&stored_iterate).unwrap();
        let parameters = vec![Array::scalar(-1.55f32).unwrap()];

        assert_parity(&[state.evaluation_parameters(&parameters).unwrap()[0].elements::<f32>().unwrap()], &[[-1.5]]);
        assert!(matches!(
            state.evaluation_parameters(&Vec::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `parameters` to be 1 but got 0",
        ));
    }

    #[test]
    fn test_schedule_free_state_evaluation_parameters_small_beta1() {
        // The complement of this weight rounds to one in `f32`. Recovery must still preserve identical iterates.
        let optimizer = ScheduleFree::sgd(0.1).with_beta1(1e-8).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert_eq!(state.evaluation_parameters(&parameter), Ok(parameter.clone()));
    }

    #[test]
    fn test_schedule_free_state_evaluation_parameters_subnormal_iterates() {
        // Multiplying the base iterate by `β₁` before dividing would round its contribution to zero.
        let optimizer = ScheduleFree::sgd(1.0).with_beta1(0.2).unwrap();
        let state = optimizer.initialize(&Array::scalar(f32::from_bits(2)).unwrap()).unwrap();
        let parameter = Array::scalar(f32::from_bits(3)).unwrap();

        assert_eq!(state.evaluation_parameters(&parameter), Ok(Array::scalar(f32::from_bits(7)).unwrap()));
    }

    #[test]
    fn test_schedule_free_state_evaluation_parameters_large_iterates() {
        // Dividing the difference by `β₁` before adding the correction would overflow.
        let optimizer = ScheduleFree::sgd(1.0).with_beta1(0.25).unwrap();
        let state = optimizer.initialize(&Array::scalar(2f32.powi(127)).unwrap()).unwrap();
        let parameter = Array::scalar(2f32.powi(126)).unwrap();
        assert_eq!(state.evaluation_parameters(&parameter), Ok(Array::scalar(-2f32.powi(127)).unwrap()));

        // The direct form avoids subtracting these opposite-sign iterates.
        let optimizer = ScheduleFree::sgd(1.0).with_beta1(1.0).unwrap();
        let state = optimizer.initialize(&Array::scalar(-3e38f32).unwrap()).unwrap();
        let parameter = Array::scalar(3e38f32).unwrap();
        assert_eq!(state.evaluation_parameters(&parameter), Ok(parameter));
    }

    #[test]
    fn test_schedule_free_new() {
        let optimizer = ScheduleFree::new(Scale::new(-1.0).unwrap(), 1.0);
        assert_eq!(optimizer.base_optimizer(), &Scale::new(-1.0).unwrap());
        assert_eq!(optimizer.learning_rate(), &1.0);
        assert_eq!(optimizer.beta1(), 0.9);
        assert_eq!(optimizer.weight_learning_rate_power(), 2.0);
        assert_eq!(optimizer.state_data_type(), None);
    }

    #[test]
    fn test_schedule_free_with_beta1() {
        let optimizer = ScheduleFree::sgd(1.0).with_beta1(0.5).unwrap();
        assert_eq!(optimizer.beta1(), 0.5);
        let state = optimizer.initialize(&Array::scalar(1f32).unwrap()).unwrap();
        assert_eq!(state.beta1(), &Array::scalar(0.5f32).unwrap());

        assert!(matches!(
            optimizer.with_beta1(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta1` must be in `(0, 1]` but got `0`",
        ));
    }

    #[test]
    fn test_schedule_free_with_weight_learning_rate_power() {
        let schedule = LinearSchedule::new(0.0, 1.0, 2).unwrap();
        let optimizer = ScheduleFree::sgd(schedule).with_weight_learning_rate_power(1.0).unwrap();
        assert_eq!(optimizer.weight_learning_rate_power(), 1.0);

        // The first weight is the learning rate at step one, `0.5`, raised to the power `1` instead of `2`.
        let parameters = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (_, state) = optimizer.update(parameters.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(state.weight_sum(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_schedule_free_with_state_data_type() {
        let optimizer = ScheduleFree::sgd(1.0).with_state_data_type(DataType::F64).unwrap();
        assert_eq!(optimizer.state_data_type(), Some(DataType::F64));
        let state = optimizer.initialize(&vec![Array::scalar(1.0f32).unwrap()]).unwrap();
        assert_eq!(state.z(), &vec![Array::scalar(1.0f64).unwrap()]);
    }

    #[test]
    fn test_schedule_free_sgd() {
        let schedule = LinearSchedule::new(0.0, 1.0, 10).unwrap();
        let optimizer = ScheduleFree::sgd(schedule.clone());
        assert_eq!(optimizer.learning_rate(), &schedule);
        assert_eq!(optimizer.base_optimizer().second().learning_rate(), &schedule);
        assert_eq!(optimizer.base_optimizer().first().rate(), 0.0);
    }

    #[test]
    fn test_schedule_free_with_weight_decay_sgd() {
        let optimizer = ScheduleFree::sgd(1.0).with_weight_decay(0.1).unwrap();
        assert_eq!(optimizer.base_optimizer().first().rate(), 0.1);
    }

    #[test]
    fn test_schedule_free_adamw() {
        let optimizer = ScheduleFree::adamw(0.0025);
        let rms = optimizer.base_optimizer().first().first();
        assert_eq!(
            (rms.decay(), rms.epsilon(), rms.epsilon_in_sqrt(), rms.bias_correction()),
            (0.999, 1e-8, false, true),
        );
        assert_eq!(optimizer.base_optimizer().first().second().rate(), 0.0);
    }

    #[test]
    fn test_schedule_free_with_beta2() {
        let optimizer = ScheduleFree::adamw(0.0025).with_beta2(0.99).unwrap();
        assert_eq!(optimizer.base_optimizer().first().first().decay(), 0.99);
        assert!(matches!(
            ScheduleFree::adamw(0.0025).with_beta2(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta2` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_schedule_free_with_epsilon() {
        let optimizer = ScheduleFree::adamw(0.0025).with_epsilon(1e-6).unwrap();
        assert_eq!(optimizer.base_optimizer().first().first().epsilon(), 1e-6);
    }

    #[test]
    fn test_schedule_free_with_weight_decay_adamw() {
        let optimizer = ScheduleFree::adamw(0.0025).with_beta2(0.99).unwrap().with_weight_decay(0.1).unwrap();
        assert_eq!(optimizer.base_optimizer().first().second().rate(), 0.1);
        assert_eq!(optimizer.base_optimizer().first().first().decay(), 0.99);
    }

    #[test]
    fn test_schedule_free_initialize() {
        assert_eq!(
            state_paths(&ScheduleFree::sgd(1.0)),
            vec![
                "$.beta1",
                "$.weight_sum",
                "$.step_count",
                "$.maximum_learning_rate",
                "$.base_optimizer_state.1.learning_rate.count",
                "$.z[\"bias\"]",
                "$.z[\"weights\"]",
            ],
        );

        let state = ScheduleFree::sgd(1.0).initialize(&vec![Array::scalar(2.0f32).unwrap()]).unwrap();
        assert_eq!(state.step_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.z(), &vec![Array::scalar(2.0f32).unwrap()]);

        let parameters = (Array::scalar(1f32).unwrap(), Array::scalar(1f64).unwrap());

        let state = ScheduleFree::sgd(1.0).initialize(&parameters).unwrap();
        assert_eq!(state.weight_sum(), &Array::scalar(0f64).unwrap());
        assert_eq!(state.beta1(), &Array::scalar(0.9f64).unwrap());

        // A narrow parameter still needs a nonzero divisor when the shared coefficient is wide.
        let optimizer = ScheduleFree::sgd(1.0).with_beta1(1e-50).unwrap();
        assert!(matches!(
            optimizer.initialize(&parameters),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("`beta1` must remain positive in `f32` but got `{}`", 1e-50),
        ));
    }

    #[test]
    fn test_schedule_free_update() {
        // Starting at `y = z = 1`, SGD with `η = 1` gives both iterates weight `1² = 1`. The first gradient `2` moves
        // `z` to `-1`. Since `c = 1`, both `x` and `y` become `-1` and the update is `-2`.
        //
        // The second gradient `1` moves `z` to `-2`. Recover `x = (-1 + 0.1) / 0.9 = -1`, then average with `-2` using
        // `c = 1 / 2` to get `-1.5`. Now `y = 0.9 · -1.5 + 0.1 · -2 = -1.55`, so the update is `-0.55`.
        let optimizer = ScheduleFree::sgd(1.0);
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, state) =
            optimizer.update(vec![Array::scalar(2.0f32).unwrap()], state, &parameters, &arguments).unwrap();
        assert_parity(&[updates[0].elements::<f32>().unwrap()], &[[-2.0]]);
        assert_eq!(state.weight_sum(), &Array::scalar(1.0f32).unwrap());
        let parameters = apply_updates(parameters, updates).unwrap();

        let (updates, state) =
            optimizer.update(vec![Array::scalar(1.0f32).unwrap()], state, &parameters, &arguments).unwrap();
        assert_parity(&[updates[0].elements::<f32>().unwrap()], &[[-0.55]]);
        assert_eq!(state.z(), &vec![Array::scalar(-2.0f32).unwrap()]);
        assert_eq!(state.step_count(), &Array::scalar(3i32).unwrap());
        assert_eq!(state.maximum_learning_rate(), &Array::scalar(1.0f32).unwrap());
    }

    #[test]
    fn test_schedule_free_update_zero_weight() {
        // SGD uses the rate at step `0` and moves from `1` to `−1`. The wrapper uses the rate at step `1`, so the new
        // iterate has zero weight and the average stays at `1`.
        let schedule = LinearSchedule::new(1.0, 0.0, 1).unwrap();
        let optimizer = ScheduleFree::sgd(schedule).with_beta1(0.5).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let gradient = Array::scalar(2f32).unwrap();

        let (update, state) = optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(state.base_optimizer_state().1.learning_rate().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.z(), &Array::scalar(-1f32).unwrap());
        assert_eq!(state.weight_sum(), &Array::scalar(0f32).unwrap());
        assert_eq!(update, Array::scalar(-1f32).unwrap());
        let parameter = apply_updates(parameter, update).unwrap();
        assert_eq!(state.evaluation_parameters(&parameter), Ok(Array::scalar(1f32).unwrap()));
    }

    #[test]
    fn test_schedule_free_update_negative_weight_power() {
        let schedule = LinearSchedule::new(0.0, 1.0, 1).unwrap().with_transition_begin(1);
        let optimizer = ScheduleFree::sgd(schedule).with_weight_learning_rate_power(-1.0).unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&zero).unwrap();

        // The zero rate at step one must not give the first iterate infinite weight.
        let (_, state) = optimizer.update(zero.clone(), state, &zero, &arguments).unwrap();
        assert_eq!(state.weight_sum(), &zero);

        let (_, state) = optimizer.update(zero.clone(), state, &zero, &arguments).unwrap();
        assert_eq!(state.weight_sum(), &Array::scalar(1f32).unwrap());
    }

    #[test]
    fn test_schedule_free_update_non_finite_weights() {
        let optimizer = ScheduleFree::sgd(1.0);
        let parameter = Array::scalar(1f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        state.weight_sum = Array::scalar(f32::NAN).unwrap();
        let (update, _) = optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()).unwrap();
        assert!(update.elements::<f32>().unwrap()[0].is_nan());

        // An overflowing weight produces an indeterminate ratio. The wrapper keeps the previous average.
        let optimizer = ScheduleFree::new(Scale::new(-1.0).unwrap(), 2.0)
            .with_weight_learning_rate_power(200.0)
            .unwrap()
            .with_beta1(0.5)
            .unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, state) = optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(state.weight_sum(), &Array::scalar(f32::INFINITY).unwrap());
        assert_eq!(update, Array::scalar(-0.5f32).unwrap());
    }

    #[test]
    fn test_schedule_free_update_arguments() {
        let optimizer = ScheduleFree::new(ArgumentProbe, 1.0);
        assert_parity(&[argument_probe_update(&optimizer).elements::<f32>().unwrap()], &[[11.5]]);
    }

    #[test]
    fn test_schedule_free_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.contrib.schedule_free_sgd(0.5, warmup_steps=2, b1=0.9, weight_decay=0.01)`, with the
        // evaluation parameters of `optax.contrib.schedule_free_eval_params` after every step. The warmup is the
        // learning rate schedule that goes from `0` to `0.5` over two steps, as in Optax.
        const SGD: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.1920929e-7, -5.9604645e-8],
            [
                0.009225011,
                -0.04919994,
                -0.02459991,
                -0.04305005,
                -0.06047499,
                0.08148751,
                -0.01639986,
                0.037925124,
                -0.07328743,
            ],
            [
                -0.07537305,
                0.022822976,
                0.042661548,
                0.03090763,
                -0.016998827,
                -0.1053787,
                -0.059059143,
                -0.10014486,
                0.016158164,
            ],
            [
                -0.061632425,
                -0.019681811,
                0.07510018,
                -0.011520922,
                0.051942468,
                -0.04166189,
                0.07042408,
                -0.070931196,
                -0.05342245,
            ],
        ];
        const SGD_EVALUATION: [[f32; 9]; 4] = [
            [0.5, -1.0, 2.0, 1.0, -0.5, 0.25, -2.0, 1.4999999, 0.74999994],
            [0.509, -1.048, 1.9760001, 0.95799994, -0.559, 0.32950002, -2.0159998, 1.537, 0.6785],
            [0.44220173, -1.0287795, 2.0133882, 0.9845401, -0.5754212, 0.23759672, -2.0688524, 1.4488046, 0.69127387],
            [0.3850734, -1.0428851, 2.0785096, 0.9778434, -0.5346948, 0.19420913, -2.0167565, 1.3819021, 0.64896727],
        ];

        let optimizer = ScheduleFree::sgd(LinearSchedule::new(0.0, 0.5, 2).unwrap()).with_weight_decay(0.01).unwrap();
        let (updates, evaluation_parameters) = schedule_free_parity_updates(&optimizer);
        assert_parity(&updates, &SGD);
        assert_parity(&evaluation_parameters, &SGD_EVALUATION);

        // Optax 9ecde04b:
        // `optax.contrib.schedule_free_adamw(0.1, warmup_steps=2, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01)`, with
        // the evaluation parameters after every step.
        const ADAMW: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.1920929e-7, -5.9604645e-8],
            [
                0.025729299,
                -0.04486394,
                -0.019159198,
                -0.026344359,
                -0.054790735,
                0.05175054,
                -0.017519236,
                0.0209229,
                -0.029526591,
            ],
            [
                -0.07887098,
                0.021968603,
                0.04343927,
                0.024491012,
                -0.01859355,
                -0.056516543,
                -0.05441332,
                -0.05036378,
                0.009103835,
            ],
            [
                -0.0641703,
                -0.023972988,
                0.06395006,
                -0.008679986,
                0.045618415,
                -0.023016736,
                0.04004121,
                -0.037437797,
                -0.027338564,
            ],
        ];
        const ADAMW_EVALUATION: [[f32; 9]; 4] = [
            [0.5, -1.0, 2.0, 1.0, -0.5, 0.25, -2.0, 1.4999999, 0.74999994],
            [0.5251018, -1.0437697, 1.9813081, 0.97429824, -0.5534544, 0.30048835, -2.017092, 1.5204124, 0.7211935],
            [0.45555204, -1.0252148, 2.0195055, 0.9954968, -0.57116985, 0.25137338, -2.065839, 1.4760983, 0.7286457],
            [0.39607123, -1.0428911, 2.0756073, 0.99057424, -0.535738, 0.22757247, -2.0381267, 1.4410149, 0.7070889],
        ];

        let optimizer = ScheduleFree::adamw(LinearSchedule::new(0.0, 0.1, 2).unwrap()).with_weight_decay(0.01).unwrap();
        let (updates, evaluation_parameters) = schedule_free_parity_updates(&optimizer);
        assert_parity(&updates, &ADAMW);
        assert_parity(&evaluation_parameters, &ADAMW_EVALUATION);

        // Optax 9ecde04b: `optax.contrib.schedule_free_adamw(0.1)`, without warmup and without weight decay, with the
        // evaluation parameters after every step.
        const ADAMW_DEFAULT: [[f32; 9]; 4] = [
            [
                -0.09999937,
                0.09999943,
                -0.09999931,
                -0.09999943,
                0.09999937,
                -0.09999935,
                0.09999931,
                -0.09999931,
                0.09999931,
            ],
            [
                0.03478995,
                -0.060733438,
                -0.02460134,
                -0.03478992,
                -0.073774755,
                0.06955899,
                -0.02460134,
                0.028892279,
                -0.039196372,
            ],
            [
                -0.05540654,
                0.004095018,
                0.030329823,
                0.012550175,
                -0.030940771,
                -0.030160993,
                -0.049679756,
                -0.03343606,
                -0.00081425905,
            ],
            [
                -0.05401817,
                -0.027076006,
                0.054932714,
                -0.0099666715,
                0.030317545,
                -0.014046103,
                0.02893281,
                -0.030129552,
                -0.027201176,
            ],
        ];
        const ADAMW_DEFAULT_EVALUATION: [[f32; 9]; 4] = [
            [0.40000063, -0.9000006, 1.9000006, 0.9000006, -0.40000063, 0.15000063, -1.9000006, 1.4000007, 0.84999925],
            [0.43162784, -0.95521283, 1.877636, 0.86837333, -0.4670686, 0.21323608, -1.9223654, 1.4262663, 0.8143662],
            [0.38809136, -0.9564012, 1.901047, 0.87619627, -0.49844155, 0.19337155, -1.9656291, 1.4005919, 0.81071824],
            [0.33984098, -0.9774118, 1.9469045, 0.8697331, -0.47994697, 0.17951077, -1.950029, 1.3734654, 0.7892331],
        ];

        let (updates, evaluation_parameters) = schedule_free_parity_updates(&ScheduleFree::adamw(0.1));
        assert_parity(&updates, &ADAMW_DEFAULT);
        assert_parity(&evaluation_parameters, &ADAMW_DEFAULT_EVALUATION);
    }
}
