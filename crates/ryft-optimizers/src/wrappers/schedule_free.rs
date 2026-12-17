//! Schedule-free optimization of [Defazio et al. (2024)](https://arxiv.org/abs/2405.15682), which replaces learning
//! rate schedules with an interpolation between an averaged sequence of iterates and the iterates of a base optimizer.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Parameter, Parameterized, Sub};

use crate::macros::parameterized_state;
use crate::{
    AddDecayedWeights, Chain, Optimizer, OptimizerError, OptimizerValue, ScaleByRms, ScaleBySchedule, Schedule, Sgd,
    UpdateArguments, apply_update, convert_to, increment_count, initial_count, statistic_data_type, validate_finite,
    validate_floating_point, validate_parameters, validate_scalar, validate_structure,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State of [`ScheduleFree`]. It holds the interpolation coefficient, the sum of the weights, the maximum learning
    /// rate so far, the step count, the state `I` of the base optimizer, and its iterates `z` with the structure `S` of
    /// the parameters. The leaf paths of `I` start with `$.base_optimizer_state`. The scalar statistics use the
    /// statistic data type of the first parameter.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScheduleFreeState<P, S, I> with family ScheduleFreeStateFamily {
        /// Rank-0 array that holds the interpolation coefficient `β₁`. Its checkpoint path is `$.b1`.
        b1: P,

        /// Rank-0 array that holds the sum of the weights of the iterates so far.
        weight_sum: P,

        /// Rank-0 `i32` array that holds the number of updates applied so far plus one, at which the learning rate
        /// schedule is evaluated.
        step_count: P,

        /// Rank-0 array that holds the maximum learning rate so far.
        maximum_learning_rate: P,

        /// State of the base optimizer.
        base_optimizer_state: I,

        /// Iterates `z` of the base optimizer, with the structure of the parameters.
        z: S,
    }
}

impl<P: Parameter, S, I> ScheduleFreeState<P, S, I> {
    /// Returns the rank-0 array that holds the interpolation coefficient `β₁`.
    #[inline]
    pub fn beta1(&self) -> &P {
        &self.b1
    }

    /// Returns the rank-0 array that holds the sum of the weights of the iterates so far.
    #[inline]
    pub fn weight_sum(&self) -> &P {
        &self.weight_sum
    }

    /// Returns the rank-0 `i32` array that holds the number of updates applied so far plus one.
    #[inline]
    pub fn step_count(&self) -> &P {
        &self.step_count
    }

    /// Returns the rank-0 array that holds the maximum learning rate so far.
    #[inline]
    pub fn maximum_learning_rate(&self) -> &P {
        &self.maximum_learning_rate
    }

    /// Returns the state of the base optimizer.
    #[inline]
    pub fn base_optimizer_state(&self) -> &I {
        &self.base_optimizer_state
    }

    /// Returns the iterates `z` of the base optimizer, with the structure of the parameters.
    #[inline]
    pub fn z(&self) -> &S {
        &self.z
    }
}

impl<P: OptimizerValue, S: Parameterized<P>, I> ScheduleFreeState<P, S, I> {
    /// Returns the averaged iterates `x` at which to evaluate the model trained with [`ScheduleFree`]. Given the
    /// training parameters `y` in `parameters`, the base iterates `z` and interpolation coefficient `β₁` in this state
    /// determine `x = (y - (1 - β₁) · z) / β₁`. Each leaf is computed in the statistic data type of the corresponding
    /// training parameter and returned in its data type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] when `parameters` does not have the structure of the iterates of
    /// this state, and other [`OptimizerError`]s when the array operations fail.
    pub fn evaluation_parameters(&self, parameters: &S) -> Result<S, OptimizerError> {
        validate_parameters(&self.z, parameters)?;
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

/// Schedule-free wrapper of [Defazio et al. (2024)](https://arxiv.org/abs/2405.15682). It replaces a decaying learning
/// rate schedule with an interpolation between the iterates of a base optimizer (e.g., SGD or Adam with a constant
/// learning rate) and their weighted average. Its update is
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
/// Here `t ≥ 1` counts the updates including the current one. The base optimizer computes `Δₜ` from the gradient `gₜ`
/// at the training parameters `yₜ₋₁`. The wrapper applies `Δₜ` to the base iterates `zₜ₋₁`, computes their weighted
/// average `xₜ`, and returns the update `uₜ` to add to `yₜ₋₁`. All three sequences start at the initial parameters
/// (i.e., `x₀ = y₀ = z₀`). [`ScheduleFreeState::evaluation_parameters`] recovers the averaged iterates for evaluation
/// as `xₜ = (yₜ − (1 − β₁) · zₜ) / β₁`.
///
/// The weight `wₜ` of each iterate is the maximum `γₜᵐᵃˣ` of the learning rate [`Schedule`] `η` so far, raised to the
/// power `r`. The maximum starts at zero and `cₜ = 0` while all weights are zero. All operations are elementwise. The
/// defaults are `β₁ = 0.9` and `r = 2`. [`Self::with_beta1`] sets `β₁`, [`Self::with_weight_learning_rate_power`] sets
/// `r`, and [`Self::with_state_data_type`] only changes the data type in which `zₜ` is stored.
///
/// The wrapper evaluates the schedule at `t` to compute the weight, while the base optimizers that [`Self::sgd`] and
/// [`Self::adamw`] create evaluate the same schedule at `t − 1` to compute the step. For a linear warmup, pass
/// [`LinearSchedule::new(0.0, learning_rate, warmup_steps)`](crate::LinearSchedule::new) as the learning rate.
///
/// [`Self::sgd`] creates schedule-free SGD, whose base update is `Δₜ = −η(t − 1) · (gₜ + λ · yₜ₋₁)` with the weight
/// decay `λ`, and [`Self::adamw`] creates schedule-free AdamW, whose base update is
///
/// ```text
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// Δₜ = −η(t − 1) · (gₜ / (√(vₜ / (1 − β₂ᵗ)) + ε) + λ · yₜ₋₁)
/// ```
///
/// with `v₀ = 0` and the defaults `β₂ = 0.999`, `ε = 1e-8`, and `λ = 0`.
///
/// This optimizer wraps its base optimizer rather than chaining transformations, and the base optimizers of
/// [`Self::sgd`] and [`Self::adamw`] are the chains of [`AddDecayedWeights`] and [`Sgd`] and of [`ScaleByRms`],
/// [`AddDecayedWeights`], and [`ScaleBySchedule::learning_rate`].
///
/// # References
///
///   - Defazio et al. (2024). [The Road Less Scheduled](https://arxiv.org/abs/2405.15682).
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleFree<O, Sc: Schedule = f64> {
    /// Optimizer whose iterates are averaged.
    base_optimizer: O,

    /// Learning rate [`Schedule`] that determines the weights of the iterates.
    learning_rate: Sc,

    /// Interpolation coefficient `β₁` between the averaged iterates and the iterates of the base optimizer.
    beta1: f64,

    /// Power of the maximum learning rate that weights every iterate.
    weight_learning_rate_power: f64,

    /// Data type in which the iterates `z` are stored, or [`None`] for the data type of each parameter.
    state_data_type: Option<DataType>,
}

impl<O, Sc: Schedule> ScheduleFree<O, Sc> {
    /// Creates a new [`ScheduleFree`] that averages the iterates of `base_optimizer` with weights derived from the
    /// learning rate schedule `learning_rate`, which should be the learning rate of `base_optimizer`.
    #[inline]
    pub fn new(base_optimizer: O, learning_rate: Sc) -> Self {
        Self { base_optimizer, learning_rate, beta1: 0.9, weight_learning_rate_power: 2.0, state_data_type: None }
    }

    /// Returns this optimizer with `beta1` as its interpolation coefficient `β₁`.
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

    /// Returns this optimizer with `weight_learning_rate_power` as the power of the maximum learning rate that weights
    /// every iterate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_learning_rate_power` is not finite.
    pub fn with_weight_learning_rate_power(mut self, weight_learning_rate_power: f64) -> Result<Self, OptimizerError> {
        validate_finite("weight_learning_rate_power", weight_learning_rate_power)?;
        self.weight_learning_rate_power = weight_learning_rate_power;
        Ok(self)
    }

    /// Returns this optimizer with the iterates `z` stored in `data_type`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    pub fn with_state_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("state_data_type", data_type)?;
        self.state_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the optimizer whose iterates this optimizer averages.
    #[inline]
    pub fn base_optimizer(&self) -> &O {
        &self.base_optimizer
    }

    /// Returns the learning rate [`Schedule`] that determines the weights of the iterates.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        &self.learning_rate
    }

    /// Returns the interpolation coefficient `β₁` of this optimizer.
    #[inline]
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Returns the power of the maximum learning rate that weights every iterate.
    #[inline]
    pub fn weight_learning_rate_power(&self) -> f64 {
        self.weight_learning_rate_power
    }

    /// Returns the data type in which this optimizer stores the iterates `z`, or [`None`] if it stores them in the data
    /// type of each parameter.
    #[inline]
    pub fn state_data_type(&self) -> Option<DataType> {
        self.state_data_type
    }
}

impl<Sc: Schedule + Clone> ScheduleFree<Chain<AddDecayedWeights, Sgd<Sc>>, Sc> {
    /// Creates a new [`ScheduleFreeSgd`] with learning rate schedule `learning_rate` (e.g., `1.0`) and no weight decay.
    /// Its base optimizer applies [`AddDecayedWeights`] followed by [`Sgd`]. Given the gradient `gₜ` at the training
    /// parameters `yₜ₋₁`, learning rate schedule `η`, and weight decay `λ`, the base update at step `t ≥ 1` is `Δₜ =
    /// −η(t − 1) · (gₜ + λ · yₜ₋₁)`. Refer to [`ScheduleFree`] for the update of the wrapper.
    pub fn sgd(learning_rate: Sc) -> Self {
        Self::new(Chain::new(AddDecayedWeights::new(0.0).unwrap(), Sgd::new(learning_rate.clone())), learning_rate)
    }

    /// Returns this optimizer with `weight_decay` as the rate of the weight decay of its base optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        let sgd = self.base_optimizer.second().clone();
        let decay = self.base_optimizer.first().clone().with_rate(weight_decay)?;
        self.base_optimizer = Chain::new(decay, sgd);
        Ok(self)
    }
}

impl<Sc: Schedule + Clone> ScheduleFree<Chain<Chain<ScaleByRms, AddDecayedWeights>, ScaleBySchedule<Sc>>, Sc> {
    /// Creates a new [`ScheduleFreeAdamW`] with learning rate schedule `learning_rate` (e.g., `0.0025`). Its base
    /// optimizer applies [`ScaleByRms`] with decay `β₂ = 0.999`, bias correction, and `ε = 1e-8` outside the square
    /// root, followed by [`AddDecayedWeights`] with no weight decay by default and [`ScaleBySchedule::learning_rate`].
    ///
    /// Given the gradient `gₜ` at the training parameters `yₜ₋₁`, the bias corrected moving average `v̂ₜ` of squared
    /// gradients, the learning rate schedule `η`, and the weight decay `λ`, the base update at step `t ≥ 1` is `Δₜ =
    /// −η(t − 1) · (gₜ / (√v̂ₜ + ε) + λ · yₜ₋₁)`. Refer to [`ScheduleFree`] for the update of the wrapper.
    pub fn adamw(learning_rate: Sc) -> Self {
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

    /// Returns this optimizer with `beta2` as the decay `β₂` of the second moment estimates of its base optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        let rms = self.base_optimizer.first().first().clone().with_decay(beta2)?;
        self.base_optimizer =
            Chain::new(rms, self.base_optimizer.first().second().clone()).then(self.base_optimizer.second().clone());
        Ok(self)
    }

    /// Returns this optimizer with `epsilon` as the term that its base optimizer adds to the root mean squares.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        let rms = self.base_optimizer.first().first().clone().with_epsilon(epsilon)?;
        self.base_optimizer =
            Chain::new(rms, self.base_optimizer.first().second().clone()).then(self.base_optimizer.second().clone());
        Ok(self)
    }

    /// Returns this optimizer with `weight_decay` as the rate of the weight decay of its base optimizer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        let decay = self.base_optimizer.first().second().clone().with_rate(weight_decay)?;
        self.base_optimizer =
            Chain::new(self.base_optimizer.first().first().clone(), decay).then(self.base_optimizer.second().clone());
        Ok(self)
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, Sc: Schedule> Optimizer<P> for ScheduleFree<O, Sc> {
    type State<S: Parameterized<P>> = ScheduleFreeState<P, S, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("ScheduleFree", parameters)?;
        let data_type = statistic_data_type(parameters.parameters().next().unwrap().r#type().data_type());
        let scalar = convert_to(&count, data_type)?;
        let z = parameters
            .parameters()
            .map(|parameter| {
                convert_to(parameter, self.state_data_type.unwrap_or_else(|| parameter.r#type().data_type()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(ScheduleFreeState {
            b1: scalar.fill_like(self.beta1)?,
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
        validate_structure("z", &paths, &state.z)?;

        let ScheduleFreeState { b1: beta1, weight_sum, step_count, maximum_learning_rate, base_optimizer_state, z } =
            state;
        let data_type = maximum_learning_rate.r#type().data_type();
        let learning_rate = self.learning_rate.value(&step_count)?;
        validate_scalar("learning_rate", &learning_rate)?;
        let learning_rate = convert_to(&learning_rate, data_type)?;
        let maximum_learning_rate = maximum_learning_rate.max(&learning_rate)?;
        let weight = maximum_learning_rate.pow(&maximum_learning_rate.fill_like(self.weight_learning_rate_power)?)?;
        let next_weight_sum = Add::add(&weight_sum, &weight)?;

        // At the start of warmup all weights can be zero. Use a finite denominator even for the derivative.
        let empty = next_weight_sum.compare(&next_weight_sum.fill_like(0f64)?, ComparisonDirection::Equal)?;
        let denominator = empty.select(&next_weight_sum.fill_like(1f64)?, &next_weight_sum)?;
        let ratio = Div::div(&weight, &denominator)?;
        let nan = weight.fill_like(f64::NAN)?;
        let ratio = is_nan(&ratio)?.select(&ratio.fill_like(0f64)?, &ratio)?;
        let coefficient = is_nan(&weight)?.or(&is_nan(&next_weight_sum)?)?.select(&nan, &ratio)?;

        let (base_updates, base_optimizer_state) =
            self.base_optimizer.update(gradients, base_optimizer_state, parameters, arguments)?;

        let structure = base_updates.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut iterates = Vec::with_capacity(paths.len());
        for ((base_update, previous_z), parameter) in
            base_updates.into_parameters().zip(z.into_parameters()).zip(parameters.parameters())
        {
            let update_type = base_update.r#type().data_type();
            let statistic_type = statistic_data_type(parameter.r#type().data_type());
            let next_z = apply_update(&previous_z, &base_update)?;
            let y = convert_to(parameter, statistic_type)?;
            let beta1 = convert_to(&beta1, statistic_type)?;
            let one_minus_beta1 = Sub::sub(&beta1.fill_like(1f64)?, &beta1)?;
            let coefficient = convert_to(&coefficient, statistic_type)?;

            // Recover the previous average from the training parameters and the stored iterate. This saves a full copy
            // of the parameters in the optimizer state.
            let previous_x = interpolate_back(&y, &convert_to(&previous_z, statistic_type)?, &beta1)?;
            let z_next = convert_to(&next_z, statistic_type)?;
            let x = Add::add(
                &Mul::mul(&Sub::sub(&coefficient.fill_like(1f64)?, &coefficient)?, &previous_x)?,
                &Mul::mul(&coefficient, &z_next)?,
            )?;
            let new_y = Add::add(&Mul::mul(&beta1, &x)?, &Mul::mul(&one_minus_beta1, &z_next)?)?;

            updates.push(convert_to(&Sub::sub(&new_y, &y)?, update_type)?);
            iterates.push(next_z);
        }

        let state = ScheduleFreeState {
            b1: beta1,
            weight_sum: next_weight_sum,
            step_count: increment_count(&step_count)?,
            maximum_learning_rate,
            base_optimizer_state,
            z: S::from_parameters(structure.clone(), iterates)?,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Schedule-free SGD, constructed with [`ScheduleFree::sgd`].
pub type ScheduleFreeSgd<Sc = f64> = ScheduleFree<Chain<AddDecayedWeights, Sgd<Sc>>, Sc>;

/// Schedule-free AdamW, constructed with [`ScheduleFree::adamw`].
pub type ScheduleFreeAdamW<Sc = f64> =
    ScheduleFree<Chain<Chain<ScaleByRms, AddDecayedWeights>, ScaleBySchedule<Sc>>, Sc>;

/// Returns the averaged iterate `(y - (1 - β₁) · z) / β₁` of the training parameter `y` and the iterate `z` of the base
/// optimizer, for the rank-0 coefficient `beta1`.
fn interpolate_back<P: OptimizerValue>(y: &P, z: &P, beta1: &P) -> Result<P, OptimizerError> {
    let one_minus_beta1 = Sub::sub(&beta1.fill_like(1f64)?, beta1)?;
    Ok(Div::div(&Sub::sub(y, &Mul::mul(&one_minus_beta1, z)?)?, beta1)?)
}

/// Returns whether the elements of `value` are NaN.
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

    /// Asserts that every element of `actual` is within `1e-5` of the corresponding element of `expected`.
    fn assert_close(actual: &Array, expected: &[f32]) {
        let actual = actual.elements::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().zip(expected).all(|(actual, expected)| (actual - expected).abs() < 1e-5), "{actual:?}");
    }

    /// Returns the updates of `optimizer` for [`PARITY_GRADIENTS`] and the evaluation parameters after each update.
    fn schedule_free_parity_updates<O: Optimizer<Array>, Sc: Schedule>(
        optimizer: &ScheduleFree<O, Sc>,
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
        // With `β₁ = 0.9`, `x = (y - 0.1 · z) / 0.9` (refer to `test_schedule_free_update`).
        let optimizer = ScheduleFree::sgd(1.0);
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, state) = optimizer
            .update(vec![Array::scalar(2.0f32).unwrap()], state, &parameters, &UpdateArguments::new())
            .unwrap();
        let parameters = apply_updates(parameters, updates).unwrap();
        let (updates, state) = optimizer
            .update(vec![Array::scalar(1.0f32).unwrap()], state, &parameters, &UpdateArguments::new())
            .unwrap();
        let parameters = apply_updates(parameters, updates).unwrap();
        assert_close(&state.evaluation_parameters(&parameters).unwrap()[0], &[-1.5]);
        assert!(matches!(
            state.evaluation_parameters(&Vec::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `parameters` to be 1 but got 0",
        ));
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
                if message == "`decay` must be in `[0, 1)` but got `1`",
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
                "$.b1",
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
    }

    #[test]
    fn test_schedule_free_update() {
        // Schedule-free SGD with `η = 1` from `y = z = 1`. The first gradient `2` gives `z = -1`, the weight `1² = 1`
        // with the coefficient `c = 1 / 1`, `x = (1 - 0.1 · 1) / 0.9 = 1` before and `x = -1` after the interpolation,
        // and `y = 0.9 · -1 + 0.1 · -1 = -1`, so the update is `-2`. The second gradient `1` gives `z = -2` and `c = 1
        // / 2`, `x = (-1 + 0.1) / 0.9 = -1` before and `x = 0.5 · -1 + 0.5 · -2 = -1.5` after the interpolation, and `y
        // = 0.9 · -1.5 + 0.1 · -2 = -1.55`, so the update is `-0.55`.
        let optimizer = ScheduleFree::sgd(1.0);
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, state) =
            optimizer.update(vec![Array::scalar(2.0f32).unwrap()], state, &parameters, &arguments).unwrap();
        assert_close(&updates[0], &[-2.0]);
        assert_eq!(state.weight_sum(), &Array::scalar(1.0f32).unwrap());
        let parameters = apply_updates(parameters, updates).unwrap();
        let (updates, state) =
            optimizer.update(vec![Array::scalar(1.0f32).unwrap()], state, &parameters, &arguments).unwrap();
        assert_close(&updates[0], &[-0.55]);
        assert_eq!(state.z(), &vec![Array::scalar(-2.0f32).unwrap()]);
        assert_eq!(state.step_count(), &Array::scalar(3i32).unwrap());
        assert_eq!(state.maximum_learning_rate(), &Array::scalar(1.0f32).unwrap());
    }

    #[test]
    fn test_schedule_free_update_zero_weight() {
        // SGD uses the rate at step 0 and moves from 1 to −1. The wrapper uses the rate at step 1, so the new
        // iterate has zero weight and the average stays at 1.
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
    fn test_schedule_free_update_arguments() {
        let optimizer = ScheduleFree::new(ArgumentProbe, 1.0);
        assert_close(&argument_probe_update(&optimizer), &[11.5]);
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

        let optimizer = ScheduleFree::sgd(LinearSchedule::new(0.0, 0.5, 2).unwrap())
            .with_beta1(0.9)
            .unwrap()
            .with_weight_decay(0.01)
            .unwrap();
        let (updates, evaluation_parameters) = schedule_free_parity_updates(&optimizer);
        assert_parity(&updates, &SGD);
        assert_parity(&evaluation_parameters, &SGD_EVALUATION);

        // Optax 9ecde04b: `optax.contrib.schedule_free_adamw(0.1, warmup_steps=2, b1=0.9, b2=0.999, eps=1e-8,
        // weight_decay=0.01)`, with the evaluation parameters after every step.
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

        let optimizer = ScheduleFree::adamw(LinearSchedule::new(0.0, 0.1, 2).unwrap())
            .with_beta1(0.9)
            .unwrap()
            .with_beta2(0.999)
            .unwrap()
            .with_epsilon(1e-8)
            .unwrap()
            .with_weight_decay(0.01)
            .unwrap();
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
