//! Adapt the step size of Adam as the parameters move away from their initial values.
//!
//! [`Prodigy`] uses gradients and the displacement from the starting parameters to estimate the distance to a solution,
//! following [Mishchenko and Defazio (2023)](https://arxiv.org/abs/2306.06101). All parameters share one estimate. The
//! learning rate you supply multiplies that estimate. Pass `1.0` to [`Prodigy::new`] for a constant multiplier of one
//! or provide a [`Schedule`] for warmup or decay.
//!
//! Initialize once at the starting parameters. Keep [`ProdigyState`] with your parameters when saving a checkpoint.
//! Reinitializing at a later step would change the reference point for every subsequent distance estimate.

use ryft_core::{
    Add, ArrayType, DataType, Div, Mul, Neg, Parameter, ParameterPath, Parameterized, ReductionKind, Sub, Typed,
};
use ryft_macros::Parameterized;

use crate::optimizers::{initial_learning_rate, learning_rate_value};
use crate::transformations::normalization::safe_sqrt;
use crate::{
    AddDecayedWeights, Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, Schedule, UpdateContext,
    ValidationSource, bias_correction, filled_statistics, initial_count, inner_product, maximum_finite,
    promote_gradients, restore_precision, statistic_type, statistic_type_for, validate_decay_rate, validate_finite,
    validate_non_negative, validate_parameters, validate_positive, validate_scalar, validate_statistics,
};

/// State of [`Prodigy`] for parameters of structure `S`.
///
/// For each parameter, the state stores its initial value, two moments and a decaying gradient sum. Their storage type
/// is `f64` for an `f64` parameter and `f32` otherwise. The rank-0 learning rate estimate and its weighted numerator
/// use the widest statistic type across all parameters. Initialization needs at least one parameter for the counter.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ProdigyState<P: Parameter, S: Parameterized<P>> {
    /// Rank-0 `i32` count of completed updates.
    count: P,

    /// Multiplier of the distance estimate when adjustable, otherwise empty.
    learning_rate: Vec<P>,

    /// First moments `mₜ` of the scaled gradients `dₜ₋₁ · gₜ`.
    first_moments: S,

    /// Second moments `vₜ` of the same scaled gradients.
    second_moments: S,

    /// Decaying sums `sₜ` whose absolute values form the denominator of the distance estimate.
    gradient_sums: S,

    /// Starting parameters `θ₀` used to measure displacement on every step.
    initial_parameters: S,

    /// Rank-0 distance estimate `dₜ` shared by all parameters.
    learning_rate_estimate: P,

    /// Rank-0 weighted sum `ρₜ` of inner products between gradients and displacement.
    weighted_numerator: P,
}

impl<P: Parameter, S: Parameterized<P>> ProdigyState<P, S> {
    /// Changes the multiplier of the distance estimate for subsequent steps. The estimate itself keeps evolving.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the rate is adjustable and `learning_rate` is a rank-0
    /// signed floating-point array. See [`AdjustableSchedule`](crate::AdjustableSchedule).
    pub fn with_learning_rate(mut self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let Some(rate) = self.learning_rate.first_mut() else {
            return Err(OptimizerError::InvalidConfiguration {
                message: "the learning rate of `Prodigy` is not adjustable".to_string(),
            });
        };
        validate_scalar("learning_rate", &learning_rate, ValidationSource::Input)?;
        *rate = learning_rate;
        Ok(self)
    }

    /// Returns the rank-0 `i32` count used to evaluate the schedule for the next update.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the adjustable multiplier of the distance estimate, or [`None`] for a schedule based on the step count.
    #[inline]
    pub fn learning_rate(&self) -> Option<&P> {
        self.learning_rate.first()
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
/// combine information across parameters. The remaining operations act element by element or on scalars.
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
/// denominator `‖sₜ‖₁` sums the absolute values of `sₜ` across all parameters. Because the estimate depends on every
/// parameter, Prodigy computes the moments and estimate in a single transformation.
///
/// The estimate starts at `d₀ = 1e-6` by default and never decreases. The coefficient `κ` defaults to one. When
/// `‖sₜ‖₁ = 0`, the previous estimate carries over. To reduce the risk of overestimating the distance during warmup,
/// enable [`Self::with_safeguard_warmup`]. This replaces `γₜ` with `dₜ₋₁` only in the equation for `sₜ`, so gradients
/// can contribute to the denominator even when the schedule starts at zero.
///
/// The new estimate `dₜ` scales the stabilizer `ε`, which defaults to `1e-8`. A zero denominator gives zero direction
/// before weight decay. [`AddDecayedWeights`] adds decoupled weight decay after normalization and before multiplication
/// by `−γₜ`. The decay rate `λ` defaults to zero. Use [`Self::with_weight_decay_mask`] to restrict decay to selected
/// parameters.
///
/// # References
///
///   - Mishchenko and Defazio (2023).
///     [Prodigy: An Expeditiously Adaptive Parameter-Free Learner](https://arxiv.org/abs/2306.06101).
#[derive(Clone, Debug)]
pub struct Prodigy<LearningRate: Schedule = f64> {
    /// Schedule of multipliers `ηₜ` for the shared estimate.
    learning_rate: LearningRate,

    /// Decay `β₁` of the first moments.
    beta_1: f64,

    /// Decay `β₂` of the second moments.
    beta_2: f64,

    /// Decay of the gradient sum and weighted numerator, or [`None`] to use `√β₂`.
    beta_3: Option<f64>,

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
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            learning_rate,
            beta_1: 0.9,
            beta_2: 0.999,
            beta_3: None,
            epsilon: 1e-8,
            initial_learning_rate_estimate: 1e-6,
            learning_rate_estimate_coefficient: 1.0,
            weight_decay: AddDecayedWeights::default(),
            safeguard_warmup: false,
        }
    }

    /// Sets the decay `β₁` of the first moments. This also changes the bias correction.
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

    /// Sets the decay `β₂` of the second moments. This also changes `β₃` unless you set it explicitly.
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

    /// Sets the decay `β₃` for the gradient sums and weighted numerator. Pass [`None`] to use `√β₂` again, including
    /// after later changes to `β₂`. Any finite override is accepted. Values above one amplify older contributions,
    /// while negative values alternate their signs.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if a supplied `beta_3` is not finite.
    #[inline]
    pub fn with_beta_3(mut self, beta_3: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(beta_3) = beta_3 {
            validate_finite("beta_3", beta_3)?;
        }
        self.beta_3 = beta_3;
        Ok(self)
    }

    /// Sets the stabilizer `ε`. The denominator of the normalized update is `√vₜ + dₜ · ε`.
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

    /// Sets the starting estimate `d₀`. It also supplies the lower bound for every later estimate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_learning_rate_estimate` is non-positive or
    /// non-finite. Initialization and updates require a normal value in the shared statistic data type because the
    /// optimizer divides by this estimate and some backends flush subnormal values to zero.
    #[inline]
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
    #[inline]
    pub fn with_learning_rate_estimate_coefficient(
        mut self,
        learning_rate_estimate_coefficient: f64,
    ) -> Result<Self, OptimizerError> {
        validate_finite("learning_rate_estimate_coefficient", learning_rate_estimate_coefficient)?;
        self.learning_rate_estimate_coefficient = learning_rate_estimate_coefficient;
        Ok(self)
    }

    /// Sets the weight decay rate `λ` without changing which parameters decay.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Selects parameters for weight decay by [`ParameterPath`], as in [`AddDecayedWeights::with_mask`]. Every
    /// parameter still contributes to the shared estimate.
    #[inline]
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
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the decay `β₂` of the second moments.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the decay `β₃` of the gradient sums and numerator, using `√β₂` if no override is set.
    #[inline]
    pub fn beta_3(&self) -> f64 {
        self.beta_3.unwrap_or_else(|| self.beta_2.sqrt())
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
        let count = initial_count(self, parameters)?;
        let data_type = statistic_type_for(parameters);
        self.validate_initial_estimate(data_type)?;
        let scalar = count.convert_to(data_type)?;
        let initial_parameters = parameters
            .parameters()
            .map(|parameter| parameter.convert_to(statistic_type(parameter.r#type().data_type())))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ProdigyState {
            learning_rate: initial_learning_rate(&self.learning_rate, &count)?,
            count,
            first_moments: filled_statistics(parameters, 0.0, None)?,
            second_moments: filled_statistics(parameters, 0.0, None)?,
            gradient_sums: filled_statistics(parameters, 0.0, None)?,
            initial_parameters: S::from_parameters(parameters.parameter_structure(), initial_parameters)?,
            learning_rate_estimate: scalar.fill_like(self.initial_learning_rate_estimate)?,
            weighted_numerator: scalar.fill_like(0f64)?,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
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
            learning_rate: stored_rate,
            mut first_moments,
            mut second_moments,
            mut gradient_sums,
            initial_parameters,
            learning_rate_estimate: estimate,
            weighted_numerator,
        } = state;
        let learning_rate = learning_rate_value(&self.learning_rate, &count, &stored_rate)?;

        // Wide gradients can require wider reductions than the statistics use for storage.
        let data_type = if storage_type == DataType::F64 { storage_type } else { statistic_type_for(&gradients) };
        let estimate = estimate.convert_to(data_type)?;
        let weighted_numerator = weighted_numerator.convert_to(data_type)?;
        let next_count = count.increment_count()?;
        let step = next_count.convert_to(data_type)?;
        let learning_rate = learning_rate.convert_to(data_type)?;
        let correction =
            Div::div(&bias_correction(&step, self.beta_2)?.sqrt()?, &bias_correction(&step, self.beta_1)?)?;
        let step_size = Mul::mul(&Mul::mul(&estimate, &learning_rate)?, &correction)?;
        let beta_3 = self.beta_3();
        let initial_estimate = estimate.fill_like(self.initial_learning_rate_estimate)?;

        let (mut gradients, data_types) = promote_gradients(gradients)?;
        let differences = initial_parameters
            .parameters()
            .zip(parameters.parameters())
            .map(|(initial, parameter)| {
                Ok(Sub::sub(&initial.convert_to(data_type)?, &parameter.convert_to(data_type)?)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        let accumulated_numerator = inner_product("numerator", &gradients, &differences, data_type)?;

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

        let mut moments = Vec::with_capacity(paths.len());
        let mut denominator: Option<P> = None;
        let statistics = first_moments
            .parameters_mut()
            .zip(second_moments.parameters_mut())
            .zip(gradient_sums.parameters_mut());
        for (gradient, ((stored_first_moment, stored_second_moment), stored_sum)) in
            gradients.parameters().zip(statistics)
        {
            let gradient_type = gradient.r#type().data_type();
            let first_moment_type = stored_first_moment.r#type().data_type();
            let second_moment_type = stored_second_moment.r#type().data_type();
            let sum_type = stored_sum.r#type().data_type();

            let scaled = Mul::mul(&estimate.convert_to(gradient_type)?, gradient)?;
            let first_moment = Add::add(
                &Mul::mul(&scaled.fill_like(self.beta_1)?, &stored_first_moment.convert_to(gradient_type)?)?,
                &Mul::mul(&scaled.fill_like(1.0 - self.beta_1)?, &scaled)?,
            )?;
            let second_moment = Add::add(
                &Mul::mul(&scaled.fill_like(self.beta_2)?, &stored_second_moment.convert_to(gradient_type)?)?,
                &Mul::mul(&Mul::mul(&scaled.fill_like(1.0 - self.beta_2)?, &scaled)?, &scaled)?,
            )?;

            let sum = Add::add(
                &Mul::mul(&estimate.fill_like(beta_3)?, &stored_sum.convert_to(data_type)?)?,
                &Mul::mul(&sum_weight, &gradient.convert_to(data_type)?)?,
            )?;
            let sum_of_absolute_values = sum.abs()?.reduce(&sum.all_axes(), ReductionKind::Sum)?;
            denominator = Some(match denominator {
                None => sum_of_absolute_values,
                Some(denominator) => Add::add(&denominator, &sum_of_absolute_values)?,
            });

            // The current update uses the statistic type of each gradient. Store separate copies in the types chosen
            // from the parameters at initialization so that mixed precision does not change the state layout.
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
            *stored_second_moment = second_moment.convert_to(second_moment_type)?;
            *stored_sum = sum.convert_to(sum_type)?;
            moments.push((first_moment, second_moment));
        }

        let weighted_numerator = Add::add(
            &Mul::mul(&weighted_numerator.fill_like(beta_3)?, &weighted_numerator)?,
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

        for (update, (first_moment, second_moment)) in gradients.parameters_mut().zip(moments) {
            let moment_type = first_moment.r#type().data_type();
            let epsilon = Mul::mul(&estimate.convert_to(moment_type)?, &first_moment.fill_like(self.epsilon)?)?;
            let denominator = Add::add(&safe_sqrt(&second_moment)?, &epsilon)?;
            let zero = denominator.fill_like(0f64)?;
            let singular = denominator.equal(&zero)?;
            let safe = singular.select(&denominator.fill_like(1f64)?, &denominator)?;
            *update = singular.select(&zero, &Div::div(&first_moment, &safe)?)?;
        }

        let mut updates = self.weight_decay.apply_to_validated(parameters, gradients, &paths)?;
        let factor = Neg::neg(&step_size)?;
        for update in updates.parameters_mut() {
            *update = Mul::mul(&factor.convert_to(update.r#type().data_type())?, update)?;
        }
        let updates = restore_precision(updates, &data_types)?;

        let structure = updates.parameter_structure();
        let state = ProdigyState {
            count: next_count,
            learning_rate: stored_rate,
            first_moments: S::from_parameters(structure.clone(), first_moments.into_parameters())?,
            second_moments: S::from_parameters(structure.clone(), second_moments.into_parameters())?,
            gradient_sums: S::from_parameters(structure, gradient_sums.into_parameters())?,
            initial_parameters,
            learning_rate_estimate: estimate.convert_to(storage_type)?,
            weighted_numerator: weighted_numerator.convert_to(storage_type)?,
        };

        Ok((updates, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::Array;

    use crate::optimizers::tests::{assert_learning_rate_replacement, assert_non_root_decay};
    use crate::tests::{
        PARITY_PARAMETERS, VectorSchedule, assert_parity, parity_elements, parity_parameters, parity_quadratic,
        state_data_types, state_paths,
    };
    use crate::{AdjustableSchedule, Optimizable, PolynomialSchedule};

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
            let (step_updates, next_state) = optimizer.update(&parameters, gradients, state).unwrap();
            updates.push(parity_elements(&step_updates));
            estimates.push(next_state.learning_rate_estimate().elements::<f32>().unwrap()[0]);
            parameters = parameters.apply_update(step_updates).unwrap();
            state = next_state;
        }
        (updates, estimates)
    }

    #[test]
    fn test_prodigy_state_with_learning_rate() {
        let parameter = Array::scalar(1f32).unwrap();
        let optimizer = Prodigy::new(AdjustableSchedule::new(1.0).unwrap());
        let state = optimizer
            .initialize(&parameter)
            .unwrap()
            .with_learning_rate(Array::scalar(0.5f32).unwrap())
            .unwrap();
        assert_eq!(state.learning_rate(), Some(&Array::scalar(0.5f32).unwrap()));
        assert_eq!(state.learning_rate_estimate(), &Array::scalar(1e-6f32).unwrap());

        let state = Prodigy::new(1.0).initialize(&parameter).unwrap();
        assert!(matches!(
            state.with_learning_rate(parameter),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the learning rate of `Prodigy` is not adjustable",
        ));
    }

    #[test]
    fn test_prodigy_state_with_learning_rate_updates() {
        assert_learning_rate_replacement(Prodigy::new, ProdigyState::with_learning_rate);
    }

    #[test]
    fn test_prodigy_new() {
        let optimizer = Prodigy::new(1.0);
        assert_eq!(optimizer.learning_rate(), &1.0);
        assert_eq!((optimizer.beta_1(), optimizer.beta_2(), optimizer.beta_3()), (0.9, 0.999, 0.999f64.sqrt()));
        assert_eq!(optimizer.epsilon(), 1e-8);
        assert_eq!(optimizer.initial_learning_rate_estimate(), 1e-6);
        assert_eq!(optimizer.learning_rate_estimate_coefficient(), 1.0);
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
        assert!(!optimizer.safeguard_warmup());
    }

    #[test]
    fn test_prodigy_with_beta_1() {
        let optimizer = Prodigy::new(1.0).with_beta_1(0.8).unwrap();
        assert_eq!(optimizer.beta_1(), 0.8);
        assert!(matches!(
            optimizer.with_beta_1(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_1` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_prodigy_with_beta_2() {
        let optimizer = Prodigy::new(1.0).with_beta_2(0.25).unwrap();
        assert_eq!((optimizer.beta_2(), optimizer.beta_3()), (0.25, 0.5));
    }

    #[test]
    fn test_prodigy_with_beta_3() {
        // An explicit `β₃` stays fixed when `β₂` changes. Clearing the override restores `β₃ = √β₂`.
        let optimizer = Prodigy::new(1.0).with_beta_3(Some(0.5)).unwrap().with_beta_2(0.99).unwrap();
        assert_eq!((optimizer.beta_2(), optimizer.beta_3()), (0.99, 0.5));
        assert_eq!(optimizer.with_beta_3(None).unwrap().beta_3(), 0.99f64.sqrt());
        assert!(matches!(
            Prodigy::new(1.0).with_beta_3(Some(f64::NAN)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_3` must be finite but got `NaN`",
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
            optimizer.update(&parameter, parameter.clone(), state),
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
        let initial = vec![Array::scalar(0.0f32).unwrap()];
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let state = optimizer.initialize(&initial).unwrap();
        let (updates, state) = optimizer.update(&initial, gradients.clone(), state).unwrap();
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
        let (updates, state) = optimizer.update(&parameters, gradients, state).unwrap();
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
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(&parameters, parameters.clone(), state).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);

        // Only the second gradient contributes to the moments, but both steps count toward the bias correction.
        let (update, state) = optimizer.update(&parameters, Array::scalar(1f32).unwrap(), state).unwrap();
        assert!((element(&update) + 1e-6 * 1.999f32.sqrt() / 1.9).abs() < 1e-10);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);
    }

    #[test]
    fn test_prodigy_update_learning_rate_warmup() {
        let optimizer = Prodigy::new(PolynomialSchedule::linear(0.0, 1.0, 1).unwrap());
        let parameters = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(&parameters, gradient.clone(), state).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);

        assert_eq!(element(state.gradient_sums()), 0.0);

        // The safeguard keeps accumulating gradients even when the schedule sets the learning rate to zero.
        let guarded = optimizer.clone().with_safeguard_warmup(true);
        let initial = guarded.initialize(&parameters).unwrap();
        let (update, guarded_state) = guarded.update(&parameters, gradient.clone(), initial).unwrap();
        assert_eq!(element(&update), 0.0);
        assert_eq!(element(guarded_state.gradient_sums()), 1e-6);

        // The warmup holds the parameters still on the first step, but both gradients enter the moments.
        let (update, state) = optimizer.update(&parameters, gradient, state).unwrap();
        assert!((element(&update) + 1e-6).abs() < 1e-10);
        assert_eq!(element(state.learning_rate_estimate()), 1e-6);
    }

    #[test]
    fn test_prodigy_update_distance_estimate() {
        // With both Adam decays zero, γ is 0.5 on both steps. The safeguard replaces it with 1 in the gradient
        // sum, giving s₂ = 0.5 · 1 + 1. Only step two contributes to ρ₂ = 0.5 · 10. The coefficient doubles ρ₂.
        let optimizer = Prodigy::new(0.5)
            .with_beta_1(0.0)
            .unwrap()
            .with_beta_2(0.0)
            .unwrap()
            .with_beta_3(Some(0.5))
            .unwrap()
            .with_initial_learning_rate_estimate(1.0)
            .unwrap()
            .with_learning_rate_estimate_coefficient(2.0)
            .unwrap()
            .with_safeguard_warmup(true);
        let parameter = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (_, state) = optimizer.update(&parameter, gradient.clone(), state).unwrap();
        let (_, state) = optimizer.update(&Array::scalar(-10f32).unwrap(), gradient, state).unwrap();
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
            let (_, state) = optimizer.update(&parameters, gradients, state).unwrap();
            assert!((state.learning_rate_estimate().elements::<f64>().unwrap()[0] / 1e20 - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_prodigy_update_shared_precision() {
        // The estimates cancel in the gradient sum. Dividing the step by 1e-10 first would overflow.
        let optimizer = Prodigy::new(1e38)
            .with_beta_1(0.999)
            .unwrap()
            .with_beta_2(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(1e-10)
            .unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(&zero, Array::scalar(1f32).unwrap(), state).unwrap();
        assert!((element(state.gradient_sums()) / 1e31 - 1.0).abs() < 1e-5);

        // An f64 gradient makes the unweighted numerator 1e40. The weighted numerator and the estimate both fit
        // in the f32 state of the parameter.
        let optimizer = Prodigy::new(1.0);
        let zero = Array::scalar(0f32).unwrap();
        let parameter = Array::scalar(-1e20f32).unwrap();
        let gradient = Array::scalar(1e20f64).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(&parameter, gradient, state).unwrap();
        assert!((element(state.learning_rate_estimate()) / 1e20 - 1.0).abs() < 1e-6);

        // Summing four contributions of `1e38` in `f32` would overflow before promotion to `f64`. The displacement is
        // 2, so the numerator is twice the denominator.
        let optimizer = Prodigy::new(1e19)
            .with_beta_1(0.0)
            .unwrap()
            .with_beta_2(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(1.0)
            .unwrap();
        let zero = Array::scalar(0f64).unwrap();
        let initial = (Array::vector(vec![0f32; 4]).unwrap(), zero.clone());
        let parameters = (Array::vector(vec![-2f32; 4]).unwrap(), zero.clone());
        let gradients = (Array::vector(vec![1e19f32; 4]).unwrap(), zero);
        let state = optimizer.initialize(&initial).unwrap();
        let (_, state) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(state.learning_rate_estimate(), &Array::scalar(2f64).unwrap());
    }

    #[test]
    fn test_prodigy_update_large_estimate_ratio() {
        // The estimate ratio is `2¹³²` and would overflow `f32`. After applying the step size `2⁻³⁴` and
        // gradient `2⁻⁹⁸`, the weighted gradient is exactly one.
        let optimizer = Prodigy::new(2f64.powi(-100))
            .with_beta_1(0.0)
            .unwrap()
            .with_beta_2(0.0)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_initial_learning_rate_estimate(2f64.powi(-66))
            .unwrap();
        let parameter = Array::scalar(0f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        state.learning_rate_estimate = Array::scalar(2f32.powi(66)).unwrap();
        let gradient = Array::scalar(2f32.powi(-98)).unwrap();

        let (update, state) = optimizer.update(&parameter, gradient, state).unwrap();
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
            optimizer.update(&parameters, parameters.clone(), state),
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
            optimizer.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `learning_rate` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_prodigy_update_reference_trajectory() {
        // On the quadratic objective the gradients stay correlated with the displacement, so the estimate grows on
        // step four. The four fixed gradients leave the estimate unchanged.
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
            .with_beta_1(0.8)
            .unwrap()
            .with_beta_2(0.99)
            .unwrap()
            .with_beta_3(Some(0.9))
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
