//! Adapt the step size of Adam as the parameters move away from their initial values.
//!
//! [`Prodigy`] uses gradients and the displacement from the starting parameters to estimate the distance to a solution,
//! following [Mishchenko and Defazio (2023)](https://arxiv.org/abs/2306.06101). All leaves share one estimate. The
//! learning rate you supply multiplies that estimate. Pass `1.0` to [`Prodigy::new`] for a constant multiplier of one
//! or provide a [`Schedule`] for warmup or decay.
//!
//! Initialize once at the starting parameters. Keep [`ProdigyState`] with your parameters when saving a checkpoint.
//! Reinitializing at a later step would change the reference point for every subsequent distance estimate.

use ryft_core::{Add, DataType, Div, Mul, Neg, Parameter, ParameterPath, Parameterized, ReductionKind, Sub};

use crate::macros::parameterized_state;
use crate::transformations::normalization::safe_sqrt;
use crate::{
    AddDecayedWeights, Optimizer, OptimizerError, OptimizerValue, Schedule, UpdateArguments, ValidationSource,
    all_axes, bias_correction, convert_to, filled_statistics, increment_count, initial_count, inner_product,
    maximum_finite, statistic_data_type, statistic_type_for, validate_decay_rate, validate_finite,
    validate_non_negative, validate_parameters, validate_positive, validate_scalar, validate_statistics,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State of [`Prodigy`] for parameters of structure `S`.
    ///
    /// Each leaf keeps the initial parameter, two moments and a decaying gradient sum. Their storage type is `f64` for
    /// an `f64` parameter and `f32` otherwise. The rank-0 learning rate estimate and its weighted numerator use the
    /// widest statistic type across all parameters. Initialization needs at least one leaf for the counter.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ProdigyState<P, S> with family ProdigyStateFamily {
        /// Rank-0 `i32` count of completed updates.
        count: P,

        /// First moments `mₜ` of the scaled gradients `dₜ₋₁ · gₜ`.
        first_moments: S,

        /// Second moments `vₜ` of the same scaled gradients.
        second_moments: S,

        /// Decaying sums `sₜ` whose absolute values form the denominator of the distance estimate.
        gradient_sums: S,

        /// Starting parameters `θ₀` used to measure displacement on every step.
        initial_parameters: S,

        /// Rank-0 distance estimate `dₜ` shared by all leaves.
        learning_rate_estimate: P,

        /// Rank-0 weighted sum `ρₜ` of inner products between gradients and displacement.
        weighted_numerator: P,
    }
}

impl<P: Parameter, S> ProdigyState<P, S> {
    /// Returns the rank-0 `i32` count used to evaluate the schedule for the next update.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the moving averages `mₜ` of the gradients scaled by the previous distance estimate.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the moving averages `vₜ` of the squares of the scaled gradients.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }

    /// Returns the decaying sums `sₜ`. Their absolute values sum to the denominator of the distance estimate.
    #[inline]
    pub fn gradient_sums(&self) -> &S {
        &self.gradient_sums
    }

    /// Returns the starting parameters `θ₀` in the storage types of their statistics.
    #[inline]
    pub fn initial_parameters(&self) -> &S {
        &self.initial_parameters
    }

    /// Returns the shared rank-0 estimate `dₜ` before the next schedule multiplier and bias correction.
    #[inline]
    pub fn learning_rate_estimate(&self) -> &P {
        &self.learning_rate_estimate
    }

    /// Returns the rank-0 numerator `ρₜ` before multiplication by the estimate coefficient `κ`.
    #[inline]
    pub fn weighted_numerator(&self) -> &P {
        &self.weighted_numerator
    }
}

/// Prodigy scales each Adam step by an estimate of the distance from the initial parameters to a solution, following
/// [Mishchenko and Defazio (2023)](https://arxiv.org/abs/2306.06101).
///
/// At step `t ≥ 1`, supply the gradient `gₜ` at the current parameters `θₜ₋₁`. The learning rate [`Schedule`] supplies
/// a multiplier `ηₜ` at count `t − 1`. Prodigy combines it with the previous estimate `dₜ₋₁` and the Adam bias
/// correction to get the step size `γₜ`. Add the returned update to obtain `θₜ = θₜ₋₁ + uₜ`.
///
/// The following equations use the default warmup behavior. Only the inner product and the sum of absolute values
/// combine information across leaves. The remaining operations act element by element or on scalars.
///
/// ```text
/// γₜ = dₜ₋₁ · ηₜ · √(1 − β₂ᵗ) / (1 − β₁ᵗ)
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · dₜ₋₁ · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · dₜ₋₁² · gₜ²
/// sₜ = β₃ · sₜ₋₁ + (γₜ / d₀) · dₜ₋₁ · gₜ
/// ρₜ = β₃ · ρₜ₋₁ + (dₜ₋₁ / d₀) · γₜ · ⟨gₜ, θ₀ − θₜ₋₁⟩
/// dₜ = max(dₜ₋₁, κ · ρₜ / ‖sₜ‖₁)
/// uₜ = −γₜ · (mₜ / (√vₜ + dₜ · ε) + λ · θₜ₋₁)
/// ```
///
/// The moments `mₜ` and `vₜ` track the scaled gradients `dₜ₋₁ · gₜ`. Both start at zero. Their decay rates default to
/// `β₁ = 0.9` and `β₂ = 0.999`. A schedule value of zero still advances the count and updates both moments.
///
/// The sums `sₜ` and `ρₜ` also start at zero and share a decay rate `β₃`, which defaults to `√β₂`. The numerator uses
/// the inner product of the gradient and the vector `θ₀ − θₜ₋₁` pointing back to the starting parameters. The
/// denominator `‖sₜ‖₁` sums the absolute values of `sₜ` across every leaf. Because all leaves contribute to one
/// estimate, Prodigy computes the moments and estimate in a single transformation.
///
/// The estimate starts at `d₀ = 1e-6` by default and never decreases. The coefficient `κ` defaults to one. When
/// `‖sₜ‖₁ = 0`, the previous estimate carries over. To reduce the risk of overestimating the distance during warmup,
/// enable [`Self::with_safeguard_warmup`]. This replaces `γₜ` with `dₜ₋₁` only in the equation for `sₜ`, so gradients
/// can contribute to the denominator even when the schedule starts at zero.
///
/// The new estimate `dₜ` scales the stabilizer `ε`, which defaults to `1e-8`. A zero denominator gives zero direction
/// before weight decay. [`AddDecayedWeights`] adds decoupled weight decay after normalization and before multiplication
/// by `−γₜ`. The decay rate `λ` defaults to zero. Use [`Self::with_weight_decay_mask`] to restrict decay to selected
/// leaves.
///
/// # References
///
///   - Mishchenko and Defazio (2023). [Prodigy: An Expeditiously Adaptive Parameter-Free
///     Learner](https://arxiv.org/abs/2306.06101).
#[derive(Clone, Debug)]
pub struct Prodigy<LearningRate: Schedule = f64> {
    /// Schedule of multipliers `ηₜ` for the shared estimate.
    learning_rate: LearningRate,

    /// Decay `β₁` of the first moments.
    beta1: f64,

    /// Decay `β₂` of the second moments.
    beta2: f64,

    /// Decay of the gradient sum and weighted numerator, or [`None`] to use `√β₂`.
    beta3: Option<f64>,

    /// Stabilizer `ε` multiplied by the new estimate before addition to `√vₜ`.
    epsilon: f64,

    /// Initial learning rate estimate `d₀`.
    initial_learning_rate_estimate: f64,

    /// Multiplier `κ` on the proposed distance estimate.
    learning_rate_estimate_coefficient: f64,

    /// Decoupled weight decay applied after moment normalization.
    weight_decay: AddDecayedWeights,

    /// Whether to use `dₜ₋₁` in place of `γₜ` when accumulating gradients for the denominator.
    safeguard_warmup: bool,
}

impl<LearningRate: Schedule> Prodigy<LearningRate> {
    /// Creates [`Prodigy`] with a learning rate multiplier and the default initial estimate `1e-6`. Pass `1.0` for
    /// `ηₜ = 1` at every step.
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            beta3: None,
            epsilon: 1e-8,
            initial_learning_rate_estimate: 1e-6,
            learning_rate_estimate_coefficient: 1.0,
            weight_decay: AddDecayedWeights::new(0.0).unwrap(),
            safeguard_warmup: false,
        }
    }

    /// Sets the decay `β₁` of the first moments. This also changes the bias correction.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta1", beta1)?;
        self.beta1 = beta1;
        Ok(self)
    }

    /// Sets the decay `β₂` of the second moments. This also changes `β₃` unless you set it explicitly.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta2", beta2)?;
        self.beta2 = beta2;
        Ok(self)
    }

    /// Sets the decay `β₃` for the gradient sums and weighted numerator. Pass [`None`] to use `√β₂` again, including
    /// after later changes to `β₂`. Any finite override is accepted. Values above one amplify older contributions,
    /// while negative values alternate their signs.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if a supplied `beta3` is not finite.
    pub fn with_beta3(mut self, beta3: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(beta3) = beta3 {
            validate_finite("beta3", beta3)?;
        }
        self.beta3 = beta3;
        Ok(self)
    }

    /// Sets the stabilizer `ε`. The denominator of the normalized update is `√vₜ + dₜ · ε`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Sets the starting estimate `d₀`. It also supplies the lower bound for every later estimate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_learning_rate_estimate` is nonpositive or
    /// nonfinite. Initialization and updates require a normal value in the shared statistic data type because the
    /// optimizer divides by this estimate and some backends flush subnormal values to zero.
    pub fn with_initial_learning_rate_estimate(
        mut self,
        initial_learning_rate_estimate: f64,
    ) -> Result<Self, OptimizerError> {
        validate_positive("initial_learning_rate_estimate", initial_learning_rate_estimate)?;
        self.initial_learning_rate_estimate = initial_learning_rate_estimate;
        Ok(self)
    }

    /// Sets the multiplier `κ` applied to the proposed estimate before comparing it with the previous estimate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `learning_rate_estimate_coefficient` is not finite.
    pub fn with_learning_rate_estimate_coefficient(
        mut self,
        learning_rate_estimate_coefficient: f64,
    ) -> Result<Self, OptimizerError> {
        validate_finite("learning_rate_estimate_coefficient", learning_rate_estimate_coefficient)?;
        self.learning_rate_estimate_coefficient = learning_rate_estimate_coefficient;
        Ok(self)
    }

    /// Sets the weight decay rate `λ` without changing which leaves decay.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Selects the leaves that decay by [`ParameterPath`], as in [`AddDecayedWeights::with_mask`]. Every leaf still
    /// contributes to the shared estimate.
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// When enabled, accumulates gradients for the denominator using the previous estimate instead of the step size.
    /// This keeps the denominator responsive during warmup even when the scheduled multiplier is zero. The setting
    /// applies on every step.
    #[inline]
    pub fn with_safeguard_warmup(mut self, safeguard_warmup: bool) -> Self {
        self.safeguard_warmup = safeguard_warmup;
        self
    }

    /// Returns the [`Schedule`] that multiplies the distance estimate.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        &self.learning_rate
    }

    /// Returns the decay `β₁` of the first moments.
    #[inline]
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Returns the decay `β₂` of the second moments.
    #[inline]
    pub fn beta2(&self) -> f64 {
        self.beta2
    }

    /// Returns the decay `β₃` of the gradient sums and numerator, using `√β₂` if no override is set.
    #[inline]
    pub fn beta3(&self) -> f64 {
        self.beta3.unwrap_or_else(|| self.beta2.sqrt())
    }

    /// Returns `ε` before multiplication by the new distance estimate.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the configured initial estimate `d₀`. The running value is in [`ProdigyState::learning_rate_estimate`].
    #[inline]
    pub fn initial_learning_rate_estimate(&self) -> f64 {
        self.initial_learning_rate_estimate
    }

    /// Returns the multiplier `κ` on the proposed estimate.
    #[inline]
    pub fn learning_rate_estimate_coefficient(&self) -> f64 {
        self.learning_rate_estimate_coefficient
    }

    /// Returns the rate and mask configured for [`AddDecayedWeights`].
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns whether the gradient sums use the warmup safeguard.
    #[inline]
    pub fn safeguard_warmup(&self) -> bool {
        self.safeguard_warmup
    }

    /// Checks the configured estimate before storing it or using it as a divisor.
    fn validate_initial_estimate(&self, data_type: DataType) -> Result<(), OptimizerError> {
        let estimate = self.initial_learning_rate_estimate;
        let normal = if data_type == DataType::F32 { (estimate as f32).is_normal() } else { estimate.is_normal() };
        if !normal {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`initial_learning_rate_estimate` must be a normal number in `{data_type}` but got `{estimate:e}`",
                ),
            });
        }
        Ok(())
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Prodigy<LearningRate> {
    type State<S: Parameterized<P>> = ProdigyState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("Prodigy", parameters)?;
        let data_type = statistic_type_for(parameters);
        self.validate_initial_estimate(data_type)?;
        let scalar = convert_to(&count, data_type)?;
        let initial_parameters = parameters
            .parameters()
            .map(|parameter| convert_to(parameter, statistic_data_type(parameter.r#type().data_type())))
            .collect::<Result<Vec<_>, _>>()?;

        Ok(ProdigyState {
            count,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
            gradient_sums: filled_statistics(parameters, 0.0, None)?,
            initial_parameters: S::from_parameters(parameters.parameter_structure(), initial_parameters)?,
            learning_rate_estimate: scalar.fill_like(self.initial_learning_rate_estimate)?,
            weighted_numerator: scalar.fill_like(0f64)?,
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
        validate_statistics("first_moments", &paths, &state.first_moments, parameters)?;
        validate_statistics("second_moments", &paths, &state.second_moments, parameters)?;
        validate_statistics("gradient_sums", &paths, &state.gradient_sums, parameters)?;
        validate_statistics("initial_parameters", &paths, &state.initial_parameters, parameters)?;

        validate_scalar("learning_rate_estimate", &state.learning_rate_estimate, ValidationSource::State)?;
        validate_scalar("weighted_numerator", &state.weighted_numerator, ValidationSource::State)?;
        let storage_type = statistic_type_for(parameters);
        if state.learning_rate_estimate.r#type().data_type() != storage_type
            || state.weighted_numerator.r#type().data_type() != storage_type
        {
            return Err(OptimizerError::StructureMismatch {
                message: format!("expected both shared statistics of `Prodigy` to use `{storage_type}`"),
            });
        }
        self.validate_initial_estimate(storage_type)?;

        let ProdigyState {
            count,
            first_moments,
            second_moments,
            gradient_sums,
            initial_parameters,
            learning_rate_estimate: estimate,
            weighted_numerator,
        } = state;
        let learning_rate = self.learning_rate.value(&count)?;
        validate_scalar("learning_rate", &learning_rate, ValidationSource::Input)?;

        // Wide gradients can require wider reductions than the statistics use for storage.
        let data_type = if storage_type == DataType::F64 { storage_type } else { statistic_type_for(&gradients) };
        let estimate = convert_to(&estimate, data_type)?;
        let weighted_numerator = convert_to(&weighted_numerator, data_type)?;
        let next_count = increment_count(&count)?;
        let step = convert_to(&next_count, data_type)?;
        let learning_rate = convert_to(&learning_rate, data_type)?;
        let correction = Div::div(&bias_correction(&step, self.beta2)?.sqrt()?, &bias_correction(&step, self.beta1)?)?;
        let step_size = Mul::mul(&Mul::mul(&estimate, &learning_rate)?, &correction)?;
        let beta3 = self.beta3();
        let initial_estimate = estimate.fill_like(self.initial_learning_rate_estimate)?;

        let gradient_leaves = gradients
            .parameters()
            .map(|gradient| convert_to(gradient, statistic_data_type(gradient.r#type().data_type())))
            .collect::<Result<Vec<_>, _>>()?;
        let differences = initial_parameters
            .parameters()
            .zip(parameters.parameters())
            .map(|(initial, parameter)| {
                Ok(Sub::sub(&convert_to(initial, data_type)?, &convert_to(parameter, data_type)?)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        let accumulated_numerator = inner_product("numerator", &gradient_leaves, &differences, data_type)?;

        // Divide the estimate first to preserve subnormal step sizes. If that ratio would overflow, divide the
        // step size instead so an overflowing ratio cannot erase a representable product.
        let numerator_weight = if self.initial_learning_rate_estimate < 1.0 {
            let rounded_initial = if data_type == DataType::F64 {
                self.initial_learning_rate_estimate
            } else {
                self.initial_learning_rate_estimate as f32 as f64
            };
            let limit = estimate.fill_like(rounded_initial * maximum_finite(data_type))?;
            let split = estimate.greater_than_or_equal(&limit)?;
            let dividend = split.select(&step_size, &estimate)?;
            let factor = split.select(&estimate, &step_size)?;
            Mul::mul(&Div::div(&dividend, &initial_estimate)?, &factor)?
        } else {
            Mul::mul(&Div::div(&estimate, &initial_estimate)?, &step_size)?
        };
        let sum_weight = if self.safeguard_warmup {
            Mul::mul(&Div::div(&estimate, &initial_estimate)?, &estimate)?
        } else {
            numerator_weight.clone()
        };

        let structure = gradients.parameter_structure();
        let mut next_first_moments = Vec::with_capacity(paths.len());
        let mut next_second_moments = Vec::with_capacity(paths.len());
        let mut next_gradient_sums = Vec::with_capacity(paths.len());
        let mut stored_first_moments = Vec::with_capacity(paths.len());
        let mut stored_second_moments = Vec::with_capacity(paths.len());
        let mut denominator: Option<P> = None;

        for (((gradient, first_moment), second_moment), sum) in gradient_leaves
            .iter()
            .zip(first_moments.into_parameters())
            .zip(second_moments.into_parameters())
            .zip(gradient_sums.into_parameters())
        {
            let leaf_type = gradient.r#type().data_type();
            let first_moment_type = first_moment.r#type().data_type();
            let second_moment_type = second_moment.r#type().data_type();
            let sum_type = sum.r#type().data_type();

            let scaled = Mul::mul(&convert_to(&estimate, leaf_type)?, gradient)?;
            let first_moment = Add::add(
                &Mul::mul(&scaled.fill_like(self.beta1)?, &convert_to(&first_moment, leaf_type)?)?,
                &Mul::mul(&scaled.fill_like(1.0 - self.beta1)?, &scaled)?,
            )?;
            let second_moment = Add::add(
                &Mul::mul(&scaled.fill_like(self.beta2)?, &convert_to(&second_moment, leaf_type)?)?,
                &Mul::mul(&Mul::mul(&scaled.fill_like(1.0 - self.beta2)?, &scaled)?, &scaled)?,
            )?;

            let sum = Add::add(
                &Mul::mul(&estimate.fill_like(beta3)?, &convert_to(&sum, data_type)?)?,
                &Mul::mul(&sum_weight, &convert_to(gradient, data_type)?)?,
            )?;
            let leaf_denominator = sum.abs()?.reduce(&all_axes(&sum), ReductionKind::Sum)?;
            denominator = Some(match denominator {
                None => leaf_denominator,
                Some(denominator) => Add::add(&denominator, &leaf_denominator)?,
            });

            // The current update uses the statistic type of each gradient. Store separate copies in the types chosen
            // from the parameters at initialization so that mixed precision does not change the state layout.
            stored_first_moments.push(convert_to(&first_moment, first_moment_type)?);
            stored_second_moments.push(convert_to(&second_moment, second_moment_type)?);
            next_first_moments.push(first_moment);
            next_second_moments.push(second_moment);
            next_gradient_sums.push(convert_to(&sum, sum_type)?);
        }

        let weighted_numerator = Add::add(
            &Mul::mul(&weighted_numerator.fill_like(beta3)?, &weighted_numerator)?,
            &Mul::mul(&numerator_weight, &accumulated_numerator)?,
        )?;

        // A zero gradient sum gives no distance estimate. Guard the division itself because both branches run even when
        // we keep the old estimate. This also keeps the inactive branch finite during differentiation.
        let denominator = denominator.unwrap();
        let zero = denominator.equal(&denominator.fill_like(0f64)?)?;
        let estimated = Div::div(
            &Mul::mul(&weighted_numerator.fill_like(self.learning_rate_estimate_coefficient)?, &weighted_numerator)?,
            &zero.select(&denominator.fill_like(1f64)?, &denominator)?,
        )?;
        let estimate = zero.select(&estimate, &estimate.maximum(&estimated)?)?;

        let ascent = next_first_moments
            .iter()
            .zip(&next_second_moments)
            .map(|(first_moment, second_moment)| {
                let leaf_type = first_moment.r#type().data_type();
                let epsilon = Mul::mul(&convert_to(&estimate, leaf_type)?, &first_moment.fill_like(self.epsilon)?)?;
                let denominator = Add::add(&safe_sqrt(second_moment)?, &epsilon)?;
                let zero = denominator.fill_like(0f64)?;
                let singular = denominator.equal(&zero)?;
                let safe = singular.select(&denominator.fill_like(1f64)?, &denominator)?;
                Ok(singular.select(&zero, &Div::div(first_moment, &safe)?)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        let (ascent, ()) =
            self.weight_decay
                .update(S::from_parameters(structure.clone(), ascent)?, (), parameters, arguments)?;
        let factor = Neg::neg(&step_size)?;
        let updates = ascent
            .into_parameters()
            .zip(gradients.parameters())
            .map(|(ascent, gradient)| {
                let leaf_type = ascent.r#type().data_type();
                Ok(convert_to(&Mul::mul(&convert_to(&factor, leaf_type)?, &ascent)?, gradient.r#type().data_type())?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        let state = ProdigyState {
            count: next_count,
            first_moments: S::from_parameters(structure.clone(), stored_first_moments)?,
            second_moments: S::from_parameters(structure.clone(), stored_second_moments)?,
            gradient_sums: S::from_parameters(structure.clone(), next_gradient_sums)?,
            initial_parameters,
            learning_rate_estimate: convert_to(&estimate, storage_type)?,
            weighted_numerator: convert_to(&weighted_numerator, storage_type)?,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Typed};

    use crate::optimizers::tests::assert_non_root_decay;
    use crate::tests::{
        PARITY_PARAMETERS, VectorSchedule, assert_parity, parity_elements, parity_parameters, parity_quadratic,
        state_data_types, state_paths,
    };
    use crate::{LinearSchedule, apply_updates};

    use super::*;

    /// Reads the first `f32` element from a scalar or single-element array.
    fn element(value: &Array) -> f32 {
        value.elements::<f32>().unwrap()[0]
    }

    /// Runs four steps on [`parity_quadratic`](crate::tests::parity_quadratic) and records each update and its new
    /// learning rate estimate.
    fn prodigy_parity_updates<LearningRate: Schedule>(optimizer: &Prodigy<LearningRate>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let (mut updates, mut estimates) = (Vec::new(), Vec::new());

        for _ in 0..4 {
            let (_, gradients) = parity_quadratic(&parameters).unwrap();
            let (step_updates, next_state) =
                optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
            updates.push(parity_elements(&step_updates));
            estimates.push(next_state.learning_rate_estimate().elements::<f32>().unwrap()[0]);
            parameters = apply_updates(parameters, step_updates).unwrap();
            state = next_state;
        }
        (updates, estimates)
    }

    #[test]
    fn test_prodigy_new() {
        let optimizer = Prodigy::new(1.0);
        assert_eq!(optimizer.learning_rate(), &1.0);
        assert_eq!((optimizer.beta1(), optimizer.beta2(), optimizer.beta3()), (0.9, 0.999, 0.999f64.sqrt()));
        assert_eq!(optimizer.epsilon(), 1e-8);
        assert_eq!(optimizer.initial_learning_rate_estimate(), 1e-6);
        assert_eq!(optimizer.learning_rate_estimate_coefficient(), 1.0);
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
        assert!(!optimizer.safeguard_warmup());
    }

    #[test]
    fn test_prodigy_with_beta1() {
        let optimizer = Prodigy::new(1.0).with_beta1(0.8).unwrap();
        assert_eq!(optimizer.beta1(), 0.8);
        assert!(matches!(
            optimizer.with_beta1(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta1` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_prodigy_with_beta2() {
        let optimizer = Prodigy::new(1.0).with_beta2(0.25).unwrap();
        assert_eq!((optimizer.beta2(), optimizer.beta3()), (0.25, 0.5));
    }

    #[test]
    fn test_prodigy_with_beta3() {
        // An explicit `β₃` stays fixed when `β₂` changes. Clearing the override restores `β₃ = √β₂`.
        let optimizer = Prodigy::new(1.0).with_beta3(Some(0.5)).unwrap().with_beta2(0.99).unwrap();
        assert_eq!((optimizer.beta2(), optimizer.beta3()), (0.99, 0.5));
        assert_eq!(optimizer.with_beta3(None).unwrap().beta3(), 0.99f64.sqrt());
        assert!(matches!(
            Prodigy::new(1.0).with_beta3(Some(f64::NAN)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta3` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_prodigy_with_epsilon() {
        assert_eq!(Prodigy::new(1.0).with_epsilon(1e-6).unwrap().epsilon(), 1e-6);
    }

    #[test]
    fn test_prodigy_with_initial_learning_rate_estimate() {
        let optimizer = Prodigy::new(1.0).with_initial_learning_rate_estimate(1e-3).unwrap();
        assert_eq!(optimizer.initial_learning_rate_estimate(), 1e-3);
        assert!(matches!(
            optimizer.with_initial_learning_rate_estimate(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_learning_rate_estimate` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_prodigy_with_learning_rate_estimate_coefficient() {
        let optimizer = Prodigy::new(1.0).with_learning_rate_estimate_coefficient(2.0).unwrap();
        assert_eq!(optimizer.learning_rate_estimate_coefficient(), 2.0);
        assert!(matches!(
            optimizer.with_learning_rate_estimate_coefficient(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`learning_rate_estimate_coefficient` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_prodigy_with_weight_decay() {
        assert_eq!(Prodigy::new(1.0).with_weight_decay(0.1).unwrap().weight_decay().rate(), 0.1);
    }

    #[test]
    fn test_prodigy_with_weight_decay_mask() {
        let optimizer =
            Prodigy::new(1.0).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_prodigy_with_safeguard_warmup() {
        assert!(Prodigy::new(1.0).with_safeguard_warmup(true).safeguard_warmup());
    }

    #[test]
    fn test_prodigy_initialize() {
        assert_eq!(
            state_paths(&Prodigy::new(1.0)),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
                "$.gradient_sums[\"bias\"]",
                "$.gradient_sums[\"weights\"]",
                "$.initial_parameters[\"bias\"]",
                "$.initial_parameters[\"weights\"]",
                "$.learning_rate_estimate",
                "$.weighted_numerator",
            ],
        );
    }

    #[test]
    fn test_prodigy_initial_estimate_must_fit_shared_precision() {
        // This divisor is subnormal in `f32` but normal in `f64`.
        let estimate = 1e-40;
        let default_optimizer = Prodigy::new(1.0);
        let optimizer = default_optimizer.clone().with_initial_learning_rate_estimate(estimate).unwrap();
        let parameter = Array::scalar(0f32).unwrap();
        let expected = "`initial_learning_rate_estimate` must be a normal number in `f32` but got `1e-40`";

        assert!(matches!(
            optimizer.initialize(&parameter),
            Err(OptimizerError::InvalidConfiguration { message }) if message == expected,
        ));
        let state = default_optimizer.initialize(&parameter).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message }) if message == expected,
        ));

        let state = optimizer.initialize(&Array::scalar(0f64).unwrap()).unwrap();
        assert_eq!(state.learning_rate_estimate(), &Array::scalar(estimate).unwrap());
    }

    #[test]
    fn test_prodigy_update() {
        // At `θ₀ = 0`, a gradient of `1` with `η = 1` and `d = 1e-6` gives `b = √0.001 / 0.1` and a corrected step size
        // `dη = 3.16228e-7`. The moments are `m = 1e-7` and `v = 1e-15`, and `s = dη`. The numerator is zero because
        // `θ = θ₀`, so `d` stays at `1e-6` and the update is `-dη · m / (√v + 1e-14) = -1e-6`.
        let optimizer = Prodigy::new(1.0);
        let arguments = UpdateArguments::new();
        let initial = vec![Array::scalar(0.0f32).unwrap()];
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let state = optimizer.initialize(&initial).unwrap();
        let (updates, state) = optimizer.update(gradients.clone(), state, &initial, &arguments).unwrap();
        assert!((element(&updates[0]) + 1e-6).abs() < 1e-10);
        assert!((element(&state.first_moments()[0]) - 1e-7).abs() < 1e-12);
        assert!((element(&state.second_moments()[0]) - 1e-15).abs() < 1e-20);
        assert_eq!(element(state.weighted_numerator()), 0.0);
        assert_eq!(state.learning_rate_estimate(), &Array::scalar(1e-6f32).unwrap());
        assert!((element(&state.gradient_sums()[0]) - 3.16228e-7).abs() < 1e-11);

        // Move to `θ = -10` to force the estimate to grow. The second step uses `b = √0.001999 / 0.19` and
        // `dη = 2.35317e-7`. The numerator `r = dη · 1 · 10 = 2.35317e-6` and denominator
        // `Σ|s| = 0.9995 · 3.16228e-7 + 2.35317e-7 = 5.51387e-7` give `d = 4.26774`. With `m = 1.9e-7` and
        // `v = 1.999e-15`, the update uses the old step size and the new stabilizer, giving
        // `-dη · m / (√v + 4.26774e-8) = -5.1163e-7`.
        let parameters = vec![Array::scalar(-10.0f32).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert!((element(state.weighted_numerator()) - 2.35317e-6).abs() < 1e-10);
        assert!((element(state.learning_rate_estimate()) - 4.26774).abs() < 1e-3);
        assert!((element(&updates[0]) + 5.1163e-7).abs() < 1e-10);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.initial_parameters(), &initial);

        // With `f64` parameters and `f32` gradients, the stored statistics must stay in `f64`.
        let (initial_data_types, updated_data_types) = state_data_types(&optimizer);
        assert_eq!(updated_data_types, initial_data_types);
    }

    #[test]
    fn test_prodigy_update_zero_gradient() {
        let optimizer = Prodigy::new(1.0).with_epsilon(0.0).unwrap();
        let parameters = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);

        // Only the second gradient contributes to the moments, but both steps count toward the bias correction.
        let (update, state) = optimizer.update(Array::scalar(1f32).unwrap(), state, &parameters, &arguments).unwrap();
        assert!((element(&update) + 1e-6 * 1.999f32.sqrt() / 1.9).abs() < 1e-10);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);
    }

    #[test]
    fn test_prodigy_update_learning_rate_warmup() {
        let optimizer = Prodigy::new(LinearSchedule::new(0.0, 1.0, 1).unwrap());
        let parameters = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(gradient.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);

        assert_eq!(element(state.gradient_sums()), 0.0);

        // The safeguard keeps accumulating gradients even when the schedule sets the learning rate to zero.
        let guarded = optimizer.clone().with_safeguard_warmup(true);
        let initial = guarded.initialize(&parameters).unwrap();
        let (update, guarded_state) = guarded.update(gradient.clone(), initial, &parameters, &arguments).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(guarded_state.gradient_sums()), 1e-6);

        // The warmup holds the parameters still on the first step, but both gradients enter the moments.
        let (update, state) = optimizer.update(gradient, state, &parameters, &arguments).unwrap();
        assert!((element(&update) + 1e-6).abs() < 1e-10);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);
    }

    #[test]
    fn test_prodigy_update_distance_estimate() {
        // With both Adam decays zero, γ is 0.5 on both steps. The safeguard replaces it with 1 in the gradient
        // sum, giving s₂ = 0.5 · 1 + 1. Only step two contributes to ρ₂ = 0.5 · 10. The coefficient doubles ρ₂.
        let optimizer = Prodigy::new(0.5)
            .with_beta1(0.0)
            .unwrap()
            .with_beta2(0.0)
            .unwrap()
            .with_beta3(Some(0.5))
            .unwrap()
            .with_initial_learning_rate_estimate(1.0)
            .unwrap()
            .with_learning_rate_estimate_coefficient(2.0)
            .unwrap()
            .with_safeguard_warmup(true);
        let parameter = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameter).unwrap();
        let (_, state) = optimizer.update(gradient.clone(), state, &parameter, &arguments).unwrap();
        let (_, state) = optimizer.update(gradient, state, &Array::scalar(-10f32).unwrap(), &arguments).unwrap();
        assert_eq!(element(state.gradient_sums()), 1.5);
        assert_eq!(element(state.weighted_numerator()), 5.0);
        assert_eq!(element(state.learning_rate_estimate()), 10.0 / 1.5);
    }

    #[test]
    fn test_prodigy_update_mixed_precision() {
        // The displacement and gradient each fit in single precision. Their inner product does not.
        let optimizer = Prodigy::new(1.0);
        let bias = Array::scalar(0f32).unwrap();
        let weight = Array::scalar(0f64).unwrap();
        for (index, mut parameters) in [vec![weight.clone(), bias.clone()], vec![bias, weight]].into_iter().enumerate()
        {
            let state = optimizer.initialize(&parameters).unwrap();
            assert_eq!(state.learning_rate_estimate().r#type().data_type(), DataType::F64);
            let mut gradients = parameters.clone();
            parameters[index] = Array::scalar(-1e20f64).unwrap();
            gradients[index] = Array::scalar(1e20f64).unwrap();
            let (_, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
            assert!((state.learning_rate_estimate().elements::<f64>().unwrap()[0] / 1e20 - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_prodigy_update_shared_precision() {
        // The estimates cancel in the gradient sum. Dividing the step by 1e-10 first would overflow.
        let optimizer = Prodigy::new(1e38)
            .with_beta1(0.999)
            .unwrap()
            .with_beta2(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(1e-10)
            .unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(Array::scalar(1f32).unwrap(), state, &zero, &UpdateArguments::new()).unwrap();
        assert!((element(state.gradient_sums()) / 1e31 - 1.0).abs() < 1e-5);

        // An f64 gradient makes the unweighted numerator 1e40. The weighted numerator and the estimate both fit
        // in the f32 state of the parameter.
        let optimizer = Prodigy::new(1.0);
        let zero = Array::scalar(0f32).unwrap();
        let parameter = Array::scalar(-1e20f32).unwrap();
        let gradient = Array::scalar(1e20f64).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap();
        assert!((element(state.learning_rate_estimate()) / 1e20 - 1.0).abs() < 1e-6);

        // Four contributions of 1e38 overflow if the leaf is reduced before promotion. The displacement is 2, so
        // the numerator is twice the denominator.
        let optimizer = Prodigy::new(1e19)
            .with_beta1(0.0)
            .unwrap()
            .with_beta2(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(1.0)
            .unwrap();
        let zero = Array::scalar(0f64).unwrap();
        let initial = (Array::vector(vec![0f32; 4]).unwrap(), zero.clone());
        let parameters = (Array::vector(vec![-2f32; 4]).unwrap(), zero.clone());
        let gradients = (Array::vector(vec![1e19f32; 4]).unwrap(), zero);
        let state = optimizer.initialize(&initial).unwrap();
        let (_, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(state.learning_rate_estimate(), &Array::scalar(2f64).unwrap());
    }

    #[test]
    fn test_prodigy_update_large_estimate_ratio() {
        // The estimate ratio is `2¹³²` and would overflow `f32`. After applying the step size `2⁻³⁴` and
        // gradient `2⁻⁹⁸`, the weighted gradient is exactly one.
        let optimizer = Prodigy::new(2f64.powi(-100))
            .with_beta1(0.0)
            .unwrap()
            .with_beta2(0.0)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(2f64.powi(-66))
            .unwrap();
        let parameter = Array::scalar(0f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        state.learning_rate_estimate = Array::scalar(2f32.powi(66)).unwrap();
        let gradient = Array::scalar(2f32.powi(-98)).unwrap();

        let (update, state) = optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(element(state.gradient_sums()), 1.0);
        assert_eq!(element(&update), -2f32.powi(-34));
        assert_eq!(element(state.learning_rate_estimate()), 2f32.powi(66));
    }

    #[test]
    fn test_prodigy_update_restored_precision() {
        let optimizer = Prodigy::new(1.0);
        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(0f64).unwrap());
        let mut state = optimizer.initialize(&parameters).unwrap();
        state.learning_rate_estimate = Array::scalar(1e-6f32).unwrap();
        state.weighted_numerator = Array::scalar(0f32).unwrap();
        assert!(matches!(
            optimizer.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected both shared statistics of `Prodigy` to use `f64`",
        ));
    }

    #[test]
    fn test_prodigy_update_invalid_schedule() {
        let optimizer = Prodigy::new(VectorSchedule);
        let parameter = Array::scalar(0f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `learning_rate` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_prodigy_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.contrib.prodigy(1.0, estim_lr0=0.1)` on the parity quadratic. These gradients stay
        // correlated with the displacement, so the estimate grows on step four. The four fixed parity gradients leave
        // the estimate unchanged.
        const DEFAULT: [[f32; 9]; 4] = [
            [0.09999927, 0.09999933, -0.09999932, -0.0, 0.099999316, 0.09999931, 0.09999932, -0.09999931, 0.09999929],
            [0.09881156, 0.099832505, -0.09958677, -0.0, 0.099759914, 0.09937341, 0.09989628, -0.09881158, 0.09574808],
            [0.09631489, 0.099541746, -0.098824635, -0.0, 0.099334836, 0.09816761, 0.09971983, -0.0963149, 0.08445845],
            [0.09195509, 0.09911754, -0.097646296, -0.0, 0.098702975, 0.09622519, 0.09946704, -0.09195511, 0.062929966],
        ];
        const DEFAULT_ESTIMATES: [f32; 4] = [0.1, 0.1, 0.1, 0.11452645];

        let (updates, estimates) =
            prodigy_parity_updates(&Prodigy::new(1.0).with_initial_learning_rate_estimate(0.1).unwrap());
        assert_parity(&updates, &DEFAULT);
        assert_parity(&[estimates], &[DEFAULT_ESTIMATES]);

        // Optax 9ecde04b: `optax.contrib.prodigy(0.5, betas=(0.8, 0.99), beta3=0.9, estim_lr0=0.1, estim_lr_coef=2.0,
        // weight_decay=0.01, safeguard_warmup=True)` on the gradients of the parity quadratic.
        const VARIANT: [[f32; 9]; 4] = [
            [
                0.049874973,
                0.050249983,
                -0.05049998,
                -0.0002499999,
                0.050124977,
                0.049937475,
                0.05049998,
                -0.050374974,
                0.04981247,
            ],
            [
                0.04954531,
                0.050114516,
                -0.05022778,
                0.038958147,
                0.04999076,
                0.049728967,
                0.0503351,
                -0.04993269,
                0.048955962,
            ],
            [
                0.048917037,
                0.049966536,
                -0.049915228,
                -0.035315543,
                0.04980762,
                0.049353316,
                0.050210066,
                -0.049258377,
                0.047162503,
            ],
            [
                0.047959108,
                0.049779978,
                -0.049506925,
                -0.029907929,
                0.04956027,
                0.04880146,
                0.050075583,
                -0.048272505,
                0.044144697,
            ],
        ];
        const VARIANT_ESTIMATES: [f32; 4] = [0.1, 0.1, 0.1, 0.1];

        let optimizer = Prodigy::new(0.5)
            .with_beta1(0.8)
            .unwrap()
            .with_beta2(0.99)
            .unwrap()
            .with_beta3(Some(0.9))
            .unwrap()
            .with_initial_learning_rate_estimate(0.1)
            .unwrap()
            .with_learning_rate_estimate_coefficient(2.0)
            .unwrap()
            .with_weight_decay(0.01)
            .unwrap()
            .with_safeguard_warmup(true);
        let (updates, estimates) = prodigy_parity_updates(&optimizer);
        assert_parity(&updates, &VARIANT);
        assert_parity(&[estimates], &[VARIANT_ESTIMATES]);
    }
}
