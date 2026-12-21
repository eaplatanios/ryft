//! Scale each update relative to the size of its parameter.
//!
//! [`ScaleByTrustRatio`] compares the norm of each parameter with that of its proposed update. For example, a layer
//! with separate weights and biases gets two ratios, even when both parameters use the same learning rate.
//!
//! [`Lamb`] computes the ratio after Adam rescaling. [`Lars`] computes it before accumulating momentum. Both include
//! weight decay in the direction whose norm they measure. [`Fromage`] works directly with the gradient and shrinks the
//! parameter as part of each update. It uses a constant learning rate and keeps no state.
//!
//! Each rule computes directions in at least `f32` precision and rounds the final update to the gradient data type.
//! This lets the learning rate shrink a direction that would otherwise overflow in `f16`.

use std::fmt::{Debug, Formatter, Result as FormattingResult};
use std::sync::Arc;

use ryft_core::{ArrayType, DataType, Parameter, ParameterPath, Parameterized, Typed};
use ryft_macros::Parameterized;

use crate::{
    AddDecayedWeights, Momentum, MomentumState, Optimizer, OptimizerError, OptimizerValue, Scale, ScaleByAdam,
    ScaleByAdamState, ScaleBySchedule, ScaleByScheduleState, ScaleByTrustRatio, Schedule, UpdateContext,
    promote_gradients, restore_precision, validate_finite, validate_parameters,
};

/// Adam moments and step counts for [`Lamb`] for parameters of type `S`. Weight decay and the trust ratio need no
/// state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct LambState<P: Parameter, S: Parameterized<P>> {
    /// Moments and bias correction count for [`ScaleByAdam`].
    adam: ScaleByAdamState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> LambState<P, S> {
    /// Sets the learning rate for subsequent updates without resetting the optimizer state.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the rate is adjustable and `learning_rate` is a rank-0
    /// signed floating-point array. See [`AdjustableSchedule`](crate::AdjustableSchedule).
    #[inline]
    pub fn with_learning_rate(self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        Ok(Self { learning_rate: self.learning_rate.with_value(learning_rate)?, ..self })
    }

    /// Returns the moments and step count tracked by [`ScaleByAdam`].
    #[inline]
    pub fn adam(&self) -> &ScaleByAdamState<P, S> {
        &self.adam
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// LAMB rescales each Adam update to match the norm of its parameter before applying the learning rate, following
/// [You et al. (2020)](https://arxiv.org/abs/1904.00962).
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. LAMB computes the norms `‖·‖` separately for each parameter.
/// The remaining operations act element by element. Add the returned update `uₜ` to obtain `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// aₜ = m̂ₜ / (√(v̂ₜ + ε̄) + ε) + λ · θₜ₋₁
/// rₜ = ‖θₜ₋₁‖ / ‖aₜ‖   if ‖θₜ₋₁‖ > 0 and ‖aₜ‖ > 0
/// rₜ = 1               otherwise
/// uₜ = −ηₜ · rₜ · aₜ
/// ```
///
/// [`ScaleByAdam`] starts both moments at zero and corrects for that initial bias to obtain `m̂ₜ` and `v̂ₜ`. The
/// default decay rates are `β₁ = 0.9` and `β₂ = 0.999`. The stabilizers default to `ε = 1e-6` outside the square root
/// and `ε̄ = 0` inside it. Use [`Self::with_nesterov`] to enable Nesterov momentum.
///
/// [`AddDecayedWeights`] adds the decay term after the moment calculation. Its rate `λ` defaults to zero.
/// [`Self::with_weight_decay_mask`] limits decay to selected parameters. Because the trust ratio uses the resulting
/// direction `aₜ`, weight decay affects the norm without entering the Adam moments.
///
/// [`ScaleByTrustRatio`] uses `rₜ = 1` when either norm is zero. Otherwise, the direction after rescaling has the same
/// norm as the parameter. [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1` and
/// applies `−ηₜ` last.
///
/// # References
///
///   - You et al. (2020). [Large Batch Optimization for Deep Learning: Training BERT in 76
///     minutes](https://arxiv.org/abs/1904.00962).
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
#[derive(Clone, Debug)]
pub struct Lamb<LearningRate: Schedule> {
    /// Estimates gradient moments and forms the Adam direction.
    adam: ScaleByAdam,

    /// Adds weight decay before the trust ratio calculation.
    weight_decay: AddDecayedWeights,

    /// Rescales each direction relative to its parameter norm.
    trust_ratio: ScaleByTrustRatio,

    /// Applies the negative learning rate after the trust ratio.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Lamb<LearningRate> {
    /// Creates [`Lamb`] with zero weight decay and an Adam denominator offset of `1e-6`. Pass an `f64` for a constant
    /// learning rate or a [`Schedule`] that varies it by step.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            adam: ScaleByAdam::new().with_epsilon(1e-6).unwrap(),
            weight_decay: AddDecayedWeights::default(),
            trust_ratio: ScaleByTrustRatio::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta_1` gives older gradients more influence.
    /// See [`ScaleByAdam::with_beta_1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta_1(beta_1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradients. A larger `beta_2` retains the influence of large
    /// gradients for longer. See [`ScaleByAdam::with_beta_2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta_2(beta_2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero.
    /// See [`ScaleByAdam::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment. See [`ScaleByAdam::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    #[inline]
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Stores first moments in `data_type` between steps. The second moments and the precision of the current
    /// calculation stay unchanged. See [`ScaleByAdam::with_first_moment_data_type`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Enables Nesterov momentum when `nesterov` is `true`. See [`ScaleByAdam::with_nesterov`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.adam = self.adam.with_nesterov(nesterov);
        self
    }

    /// Sets the weight decay rate without changing the mask. Decay contributes to the trust ratio but stays out of the
    /// Adam moments.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Selects parameters for weight decay by [`ParameterPath`], as in [`AddDecayedWeights::with_mask`]. All parameters
    /// still use the trust ratio.
    #[inline]
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByAdam`] settings used to form the direction before weight decay.
    #[inline]
    pub fn adam(&self) -> &ScaleByAdam {
        &self.adam
    }

    /// Returns the [`AddDecayedWeights`] rate and mask applied before the trust ratio.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns the learning rate [`Schedule`] applied after the trust ratio.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Lamb<LearningRate> {
    type State<S: Parameterized<P>> = LambState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adam = self.adam.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(LambState { adam, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;
        let (updates, adam) = self.adam.apply_to_validated(parameters, gradients, state.adam, &paths)?;
        let updates = self.weight_decay.apply_to_validated(parameters, updates, &paths)?;
        let updates = self.trust_ratio.apply_to_validated(parameters, updates)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, LambState { adam, learning_rate }))
    }
}

/// Step count and momentum for [`Lars`] for parameters of type `S`. Weight decay and the trust ratio need no state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct LarsState<P: Parameter, S: Parameterized<P>> {
    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,

    /// The [`MomentumState`] for directions scaled by the trust ratio and learning rate.
    momentum: MomentumState<P, S>,
}

impl<P: Parameter, S: Parameterized<P>> LarsState<P, S> {
    /// Sets the learning rate for subsequent updates without resetting the optimizer state.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the rate is adjustable and `learning_rate` is a rank-0
    /// signed floating-point array. See [`AdjustableSchedule`](crate::AdjustableSchedule).
    #[inline]
    pub fn with_learning_rate(self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        Ok(Self { learning_rate: self.learning_rate.with_value(learning_rate)?, ..self })
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }

    /// Returns the [`MomentumState`] that accumulates directions scaled by the learning rate in effect at each step.
    #[inline]
    pub fn momentum(&self) -> &MomentumState<P, S> {
        &self.momentum
    }
}

/// LARS scales each gradient by a trust ratio before accumulating momentum, following
/// [You et al. (2017)](https://arxiv.org/abs/1708.03888).
///
/// At step `t ≥ 1`, supply the gradient `gₜ` at `θₜ₋₁` and add the returned update `uₜ` to get `θₜ = θₜ₋₁ + uₜ`. LARS
/// computes the norms `‖·‖` separately for each parameter. The remaining operations act element by element.
///
/// ```text
/// dₜ = gₜ + λ · θₜ₋₁
/// rₜ = c · ‖θₜ₋₁‖ / (‖dₜ‖ + ε)   if ‖θₜ₋₁‖ > 0 and ‖dₜ‖ > 0
/// rₜ = 1                         otherwise
/// mₜ = −ηₜ · rₜ · dₜ + μ · mₜ₋₁
/// uₜ = mₜ
/// ```
///
/// [`AddDecayedWeights`] adds weight decay at rate `λ`, which defaults to zero. [`ScaleByTrustRatio`] compares the norm
/// of that direction with the parameter norm. The trust coefficient `c` defaults to `1e-3`, the denominator offset `ε`
/// defaults to zero and a zero norm gives `rₜ = 1`.
///
/// [`Self::with_weight_decay_mask`] and [`Self::with_trust_ratio_mask`] select parameters independently by
/// [`ParameterPath`]. For example, you can exclude a bias from the trust ratio while still applying decay. The bias
/// then uses `rₜ = 1`.
///
/// [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1`. [`Momentum`] accumulates the
/// scaled directions, starting at zero with decay `μ = 0.9` by default. Changing the learning rate therefore affects
/// only the new contribution to `mₜ`. With [`Self::with_nesterov`] enabled, the update is `uₜ = −ηₜ · rₜ · dₜ + μ ·
/// mₜ`.
///
/// # References
///
///   - You, Gitman, and Ginsburg (2017).
///     [Large Batch Training of Convolutional Networks](https://arxiv.org/abs/1708.03888).
#[derive(Clone)]
pub struct Lars<LearningRate: Schedule> {
    /// Adds weight decay before the trust ratio calculation.
    weight_decay: AddDecayedWeights,

    /// Rescales selected directions relative to their parameter norms.
    trust_ratio: ScaleByTrustRatio,

    /// Selects parameters by path for trust ratio scaling. [`None`] selects every parameter.
    trust_ratio_mask: Option<Arc<dyn Fn(&ParameterPath) -> bool + Send + Sync>>,

    /// Applies the negative learning rate before momentum.
    learning_rate: ScaleBySchedule<LearningRate>,

    /// Accumulates the scaled directions across steps.
    momentum: Momentum,
}

impl<LearningRate: Schedule> Lars<LearningRate> {
    /// Creates [`Lars`] with a trust coefficient of `1e-3`, momentum decay `0.9` and no weight decay. Pass an `f64` for
    /// a constant learning rate or a [`Schedule`] that varies it by step.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            weight_decay: AddDecayedWeights::default(),
            trust_ratio: ScaleByTrustRatio::new().with_trust_coefficient(1e-3).unwrap(),
            trust_ratio_mask: None,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            momentum: Momentum::new(0.9).unwrap(),
        }
    }

    /// Sets the weight decay rate and preserves the mask. The decay term contributes to the trust ratio.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Selects parameters for weight decay by [`ParameterPath`], as in [`AddDecayedWeights::with_mask`]. This does not
    /// change the trust ratio mask.
    #[inline]
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Sets the factor `c` multiplying the parameter norm in the trust ratio.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `trust_coefficient` is negative or not finite.
    #[inline]
    pub fn with_trust_coefficient(mut self, trust_coefficient: f64) -> Result<Self, OptimizerError> {
        self.trust_ratio = self.trust_ratio.with_trust_coefficient(trust_coefficient)?;
        Ok(self)
    }

    /// Adds `epsilon` to the norm in the denominator of the trust ratio. A zero norm still gives a ratio of one.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.trust_ratio = self.trust_ratio.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Applies the trust ratio only to parameters whose [`ParameterPath`] passes `mask`. Paths come from
    /// [`Parameterized::named_parameters`]. Excluded parameters still use the learning rate and momentum.
    #[inline]
    pub fn with_trust_ratio_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.trust_ratio_mask = Some(Arc::new(mask));
        self
    }

    /// Sets the momentum decay and preserves the Nesterov setting.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `momentum` is not finite.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_finite("momentum", momentum)?;
        self.momentum = self.momentum.with_decay(momentum)?;
        Ok(self)
    }

    /// Uses the Nesterov update when `true`. Otherwise the update is the momentum accumulator itself.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.momentum = self.momentum.with_nesterov(nesterov);
        self
    }

    /// Returns the [`AddDecayedWeights`] rate and mask applied before the trust ratio.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns the [`ScaleByTrustRatio`] settings used for selected parameters.
    #[inline]
    pub fn trust_ratio(&self) -> &ScaleByTrustRatio {
        &self.trust_ratio
    }

    /// Returns whether `path` passes the trust ratio mask. Without a mask, every path passes.
    #[inline]
    pub fn scales_by_trust_ratio(&self, path: &ParameterPath) -> bool {
        self.trust_ratio_mask.as_ref().is_none_or(|mask| mask(path))
    }

    /// Returns the learning rate [`Schedule`] applied before momentum.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }

    /// Returns the [`Momentum`] that accumulates the scaled directions.
    #[inline]
    pub fn momentum(&self) -> &Momentum {
        &self.momentum
    }
}

impl<LearningRate: Debug + Schedule> Debug for Lars<LearningRate> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        // The mask is an opaque function, so report only whether it is present.
        formatter
            .debug_struct("Lars")
            .field("weight_decay", &self.weight_decay)
            .field("trust_ratio", &self.trust_ratio)
            .field("trust_ratio_masked", &self.trust_ratio_mask.is_some())
            .field("learning_rate", &self.learning_rate)
            .field("momentum", &self.momentum)
            .finish()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Lars<LearningRate> {
    type State<S: Parameterized<P>> = LarsState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let learning_rate = self.learning_rate.initialize(parameters)?;
        let momentum = self.momentum.initialize(parameters)?;
        Ok(LarsState { learning_rate, momentum })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;
        let mut updates = self.weight_decay.apply_to_validated(parameters, gradients, &paths)?;

        // The trust ratio has no state to partition, so excluded updates can pass through unchanged.
        for ((update, parameter), path) in updates.parameters_mut().zip(parameters.parameters()).zip(&paths) {
            if self.scales_by_trust_ratio(path) {
                *update = self.trust_ratio.scale_update(update, parameter)?;
            }
        }

        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        let (updates, momentum) = self.momentum.apply_to_validated(parameters, updates, state.momentum, &paths)?;

        Ok((restore_precision(updates, &data_types)?, LarsState { learning_rate, momentum }))
    }
}

/// Fromage scales each gradient relative to the parameter norm and shrinks the parameter to limit growth, following
/// [Bernstein et al. (2020)](https://arxiv.org/abs/2002.03432).
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁` and `η` the constant learning rate. [`ScaleByTrustRatio`]
/// computes the norms separately for each parameter. The remaining operations act element by element.
///
/// ```text
/// rₜ = max(‖θₜ₋₁‖, δ) / max(‖gₜ‖, δ)
/// uₜ = −η / √(1 + η²) · rₜ · gₜ + (1 / √(1 + η²) − 1) · θₜ₋₁
/// ```
///
/// [`Self::with_minimum_norm`] sets the lower bound `δ` for both norms. The default is `1e-6`. If you set `δ = 0` and
/// either norm is zero, the trust ratio `rₜ` is one.
///
/// [`Scale`] multiplies the rescaled gradient by `−η / √(1 + η²)`. [`AddDecayedWeights`] then adds the parameter term
/// with rate `1 / √(1 + η²) − 1`. Adding `uₜ` to the parameters gives `θₜ = (θₜ₋₁ − η · rₜ · gₜ) / √(1 + η²)`. Even
/// with a zero gradient, a non-zero learning rate can shrink the parameter.
///
/// Fromage keeps no state and accepts only a constant learning rate. A schedule would need to change both the factor
/// `1 / √(1 + η²)` and the weight decay at each step.
///
/// # References
///
///   - Bernstein et al. (2020).
///     [On the distance between two neural networks and the stability of learning](https://arxiv.org/abs/2002.03432).
#[derive(Clone, Debug, PartialEq)]
pub struct Fromage {
    /// Constant learning rate `η`.
    learning_rate: f64,

    /// Compares the gradient and parameter norms after applying the lower bound.
    trust_ratio: ScaleByTrustRatio,
}

impl Fromage {
    /// Creates [`Fromage`] with a constant learning rate and a minimum norm of `1e-6`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `learning_rate` is not finite.
    #[inline]
    pub fn new(learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_finite("learning_rate", learning_rate)?;
        Ok(Self { learning_rate, trust_ratio: ScaleByTrustRatio::new().with_minimum_norm(1e-6)? })
    }

    /// Sets a lower bound for both norms in the trust ratio. Use zero to disable clamping.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_norm` is negative or not finite.
    #[inline]
    pub fn with_minimum_norm(mut self, minimum_norm: f64) -> Result<Self, OptimizerError> {
        self.trust_ratio = self.trust_ratio.with_minimum_norm(minimum_norm)?;
        Ok(self)
    }

    /// Returns the constant learning rate `η` used for both scaling and shrinkage.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the [`ScaleByTrustRatio`] settings, including the minimum norm.
    #[inline]
    pub fn trust_ratio(&self) -> &ScaleByTrustRatio {
        &self.trust_ratio
    }
}

impl<P: OptimizerValue> Optimizer<P> for Fromage {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        // Compute both coefficients on the host with `hypot` because squaring a large finite rate can overflow.
        let denominator = self.learning_rate.hypot(1.0);
        let scale = -self.learning_rate / denominator;

        // Rationalize `1 / denominator − 1` to preserve the shrinkage when the denominator rounds to one.
        let decay = scale * (self.learning_rate / (denominator + 1.0));

        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;
        let updates = self.trust_ratio.apply_to_validated(parameters, gradients)?;
        let updates = Scale::new(scale)?.apply_to_validated(parameters, updates)?;
        let updates = AddDecayedWeights::new(decay)?.apply_to_validated(parameters, updates, &paths)?;

        Ok((restore_precision(updates, &data_types)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, f16};

    use crate::PolynomialSchedule;
    use crate::optimizers::tests::{assert_learning_rate_replacement, assert_non_root_decay};
    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates, vector_updates_with_state};

    use super::*;

    /// The unit gradient acquires a norm of `√2 · 49,984`, above the largest finite `f16`. The learning rate brings it
    /// back into range before the result is rounded.
    fn scaled_direction(optimizer: &impl Optimizer<Array>) -> Array {
        let parameters = Array::vector(vec![49_984f32; 2]).unwrap();
        let gradient = Array::vector(vec![f16::ONE, f16::ZERO]).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        optimizer.update(&parameters, gradient, state).unwrap().0
    }

    #[test]
    fn test_lamb_state_with_learning_rate() {
        assert_learning_rate_replacement(Lamb::new, LambState::with_learning_rate);
    }

    #[test]
    fn test_lamb_new() {
        let optimizer = Lamb::new(0.1f64);
        assert_eq!(optimizer.adam(), &ScaleByAdam::new().with_epsilon(1e-6).unwrap());
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_lamb_with_beta_1() {
        let optimizer = Lamb::new(0.1).with_beta_1(0.95).unwrap();
        assert_eq!(optimizer.adam(), &ScaleByAdam::new().with_epsilon(1e-6).unwrap().with_beta_1(0.95).unwrap());
    }

    #[test]
    fn test_lamb_with_beta_2() {
        assert_eq!(Lamb::new(0.1).with_beta_2(0.8).unwrap().adam().beta_2(), 0.8);
    }

    #[test]
    fn test_lamb_with_epsilon() {
        assert_eq!(Lamb::new(0.1).with_epsilon(0.01).unwrap().adam().epsilon(), 0.01);
    }

    #[test]
    fn test_lamb_with_epsilon_root() {
        assert_eq!(Lamb::new(0.1).with_epsilon_root(1e-3).unwrap().adam().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_lamb_with_first_moment_data_type() {
        let optimizer = Lamb::new(0.1).with_first_moment_data_type(DataType::F64).unwrap();
        assert_eq!(optimizer.adam().first_moment_data_type(), Some(DataType::F64));
    }

    #[test]
    fn test_lamb_with_nesterov() {
        let optimizer = Lamb::new(0.1).with_nesterov(true);
        assert_eq!(optimizer.adam(), &ScaleByAdam::new().with_epsilon(1e-6).unwrap().with_nesterov(true));
    }

    #[test]
    fn test_lamb_with_weight_decay() {
        assert_eq!(Lamb::new(0.1).with_weight_decay(0.5).unwrap().weight_decay().rate(), 0.5);
    }

    #[test]
    fn test_lamb_with_weight_decay_mask() {
        let optimizer = Lamb::new(0.1).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_lamb_initialize() {
        assert_eq!(
            state_paths(&Lamb::new(0.1)),
            vec![
                "$.adam.count",
                "$.adam.first_moments[\"bias\"]",
                "$.adam.first_moments[\"weights\"]",
                "$.adam.second_moments[\"bias\"]",
                "$.adam.second_moments[\"weights\"]",
                "$.learning_rate.count",
            ],
        );
    }

    #[test]
    fn test_lamb_update() {
        // The first Adam direction lies along the first axis. The trust ratio sets its norm to five, then the signed
        // learning rate scales it to `−2.5`.
        let (updates, state) = vector_updates_with_state(&Lamb::new(0.5), &[3.0, 4.0], &[&[2.0, 0.0]]);
        assert_eq!(updates, vec![vec![-2.5, 0.0]]);
        assert_eq!(state.adam().count(), state.learning_rate().count());
    }

    #[test]
    fn test_lamb_update_narrows_after_scaling() {
        let updates = scaled_direction(&Lamb::new(0.1));
        assert_eq!(updates.elements::<f16>().unwrap(), [f16::from_f32(-7068.0), f16::ZERO]);
    }

    #[test]
    fn test_lamb_update_reference_trajectory() {
        const LAMB: [[f32; 9]; 4] = [
            [
                -0.13228706,
                0.13228773,
                -0.13228793,
                -0.11636885,
                0.116367996,
                -0.116368584,
                0.11636876,
                -0.11636891,
                0.116368964,
            ],
            [
                -0.0602159,
                -0.03679229,
                -0.19693966,
                -0.1991637,
                -0.10558541,
                0.07821941,
                0.0855081,
                -0.07384002,
                0.043504175,
            ],
            [
                -0.18138193,
                0.019075235,
                -0.06146837,
                -0.12502842,
                -0.1243333,
                -0.06614035,
                -0.040079083,
                -0.15518649,
                0.06433649,
            ],
            [
                -0.17013043,
                -0.0406222,
                0.057471436,
                -0.13773641,
                0.030679528,
                -0.068976365,
                0.09517611,
                -0.1727818,
                -0.011660854,
            ],
        ];

        const LAMB_WEIGHT_DECAY: [[f32; 9]; 4] = [
            [
                -0.13228706,
                0.13228773,
                -0.13228793,
                -0.11665306,
                0.1160747,
                -0.11578653,
                0.11780795,
                -0.11723061,
                0.11463191,
            ],
            [
                -0.0602159,
                -0.03679229,
                -0.19693966,
                -0.198785,
                -0.10358433,
                0.07705428,
                0.08852046,
                -0.07592886,
                0.04118732,
            ],
            [
                -0.18138193,
                0.019075235,
                -0.06146837,
                -0.1258911,
                -0.12216898,
                -0.06620643,
                -0.035147868,
                -0.15743987,
                0.06152587,
            ],
            [
                -0.17013043,
                -0.0406222,
                0.057471436,
                -0.13567962,
                0.03151053,
                -0.06758847,
                0.09758787,
                -0.17139342,
                -0.013931001,
            ],
        ];

        assert_parity(&parity_updates(&Lamb::new(0.1)), &LAMB);
        assert_parity(
            &parity_updates(
                &Lamb::new(0.1)
                    .with_weight_decay(0.01)
                    .unwrap()
                    .with_weight_decay_mask(|path| path == &ParameterPath::root().key("weights")),
            ),
            &LAMB_WEIGHT_DECAY,
        );
    }

    #[test]
    fn test_lars_state_with_learning_rate() {
        assert_learning_rate_replacement(Lars::new, LarsState::with_learning_rate);
    }

    #[test]
    fn test_lars_new() {
        let optimizer = Lars::new(0.1f64);
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
        assert_eq!(optimizer.trust_ratio(), &ScaleByTrustRatio::new().with_trust_coefficient(1e-3).unwrap());
        assert_eq!(optimizer.momentum(), &Momentum::new(0.9).unwrap());
        assert!(optimizer.scales_by_trust_ratio(&ParameterPath::root()));
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_lars_with_weight_decay() {
        assert_eq!(Lars::new(0.1).with_weight_decay(0.5).unwrap().weight_decay().rate(), 0.5);
    }

    #[test]
    fn test_lars_with_weight_decay_mask() {
        assert!(!Lars::new(0.1).with_weight_decay_mask(|_| false).weight_decay().decays(&ParameterPath::root()));
    }

    #[test]
    fn test_lars_with_trust_coefficient() {
        assert_eq!(Lars::new(0.1).with_trust_coefficient(0.5).unwrap().trust_ratio().trust_coefficient(), 0.5);
    }

    #[test]
    fn test_lars_with_epsilon() {
        assert_eq!(Lars::new(0.1).with_epsilon(1e-3).unwrap().trust_ratio().epsilon(), 1e-3);
    }

    #[test]
    fn test_lars_with_trust_ratio_mask() {
        assert!(!Lars::new(0.1).with_trust_ratio_mask(|_| false).scales_by_trust_ratio(&ParameterPath::root()));
    }

    #[test]
    fn test_lars_with_momentum() {
        // Replacing the momentum decay keeps the Nesterov setting.
        let optimizer = Lars::new(0.1f64).with_nesterov(true).with_momentum(0.5).unwrap();
        assert_eq!(optimizer.momentum(), &Momentum::new(0.5).unwrap().with_nesterov(true));
        assert!(matches!(
            optimizer.with_momentum(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`momentum` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_lars_with_nesterov() {
        assert!(Lars::new(0.1).with_nesterov(true).momentum().nesterov());
    }

    #[test]
    fn test_lars_debug() {
        let optimizer = Lars::new(0.1f64)
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|_| false)
            .with_trust_coefficient(1.0)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap()
            .with_trust_ratio_mask(|_| false);
        assert_eq!(
            format!("{optimizer:?}"),
            "Lars { weight_decay: AddDecayedWeights { rate: 0.5, masked: true }, trust_ratio: ScaleByTrustRatio { \
             minimum_norm: 0.0, trust_coefficient: 1.0, epsilon: 0.001 }, trust_ratio_masked: true, learning_rate: \
             ScaleBySchedule { schedule: 0.1, negated: true, record_value: false }, momentum: Momentum { decay: 0.9, \
             nesterov: false, accumulator_data_type: None } }",
        );
    }

    #[test]
    fn test_lars_initialize() {
        assert_eq!(
            state_paths(&Lars::new(0.1)),
            vec!["$.learning_rate.count", "$.momentum.accumulator[\"bias\"]", "$.momentum.accumulator[\"weights\"]"],
        );
    }

    #[test]
    fn test_lars_update() {
        // The trust ratio gives `[0, 5]`. The second rate applies only to the current gradient, so the second momentum
        // is `-0.25 · 5 + 0.5 · (-2.5) = -2.5`.
        let schedule = PolynomialSchedule::linear(0.5, 0.25, 1).unwrap();
        let optimizer = Lars::new(schedule).with_trust_coefficient(1.0).unwrap().with_momentum(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[3.0, 4.0], &[&[0.0, 2.0], &[0.0, 2.0]]);
        assert_eq!(updates, vec![vec![-0.0, -2.5], vec![-0.0, -2.5]]);
        assert_eq!(state.momentum().accumulator()[0].elements::<f32>().unwrap(), updates[1]);
        assert_eq!(state.learning_rate().count().elements::<i32>().unwrap(), [2]);
    }

    #[test]
    fn test_lars_update_narrows_after_scaling() {
        let optimizer = Lars::new(0.1).with_trust_coefficient(1.0).unwrap();
        assert_eq!(scaled_direction(&optimizer).elements::<f16>().unwrap(), [f16::from_f32(-7068.0), f16::ZERO]);
    }

    #[test]
    fn test_lars_update_independent_masks() {
        // Only the first parameter decays. Only the second uses the trust ratio, giving an update of size `4 · 1e−3`.
        let optimizer = Lars::new(1.0)
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| path == &ParameterPath::root().index(0))
            .with_trust_ratio_mask(|path| path == &ParameterPath::root().index(1));
        let parameters = vec![Array::scalar(2f32).unwrap(), Array::scalar(4f32).unwrap()];
        let gradients = vec![Array::scalar(-0.5f32).unwrap(); 2];
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, _) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, [Array::scalar(-0.5f32).unwrap(), Array::scalar(0.004f32).unwrap()]);
    }

    #[test]
    fn test_lars_update_reference_trajectory() {
        const LARS: [[f32; 9]; 4] = [
            [
                -6.1237246e-5,
                0.00012247449,
                -0.00018371175,
                -0.000119522854,
                2.9880714e-5,
                -5.9761427e-5,
                8.964215e-5,
                -0.00014940357,
                0.0001792843,
            ],
            [
                -1.3284658e-5,
                -9.891726e-5,
                -0.0002489983,
                -0.00019139363,
                -9.884195e-5,
                0.00011386083,
                3.87664e-5,
                -5.064015e-5,
                1.46655075e-5,
            ],
            [
                -0.0001956355,
                -2.7799098e-5,
                -0.00010164558,
                -0.00010921835,
                -0.00010996972,
                -8.663297e-5,
                -7.0170085e-5,
                -0.00021367188,
                5.5222896e-5,
            ],
            [
                -0.00028259034,
                -0.00010490797,
                9.492615e-5,
                -0.00014151003,
                3.0667812e-5,
                -9.957643e-5,
                0.00013130775,
                -0.00027873172,
                -7.993995e-5,
            ],
        ];

        const LARS_VARIANT: [[f32; 9]; 4] = [
            [
                -0.054418165,
                0.10883633,
                -0.16584584,
                -0.10844278,
                0.027771933,
                -0.053560153,
                0.08463828,
                -0.1362147,
                0.15671305,
            ],
            [
                0.011945255,
                -0.12695725,
                -0.14028126,
                -0.113940224,
                -0.09667029,
                0.12457918,
                0.0009218957,
                0.01881296,
                -0.07384162,
            ],
            [
                -0.15341409,
                0.025982145,
                0.013506308,
                -0.0067561828,
                -0.045839,
                -0.12634307,
                -0.06890529,
                -0.16291729,
                0.031312846,
            ],
            [
                -0.14438456,
                -0.063824885,
                0.11512089,
                -0.06589008,
                0.07800563,
                -0.047259595,
                0.14676592,
                -0.13912031,
                -0.09803556,
            ],
        ];

        // Normalize both sides by the default trust coefficient. At the original scale the shared absolute tolerance
        // would allow a relative error of several percent in the smallest entries.
        let mut updates = parity_updates(&Lars::new(0.1));
        for update in updates.iter_mut().flatten() {
            *update *= 1e3;
        }
        assert_parity(&updates, &LARS.map(|row| row.map(|value| value * 1e3)));

        assert_parity(
            &parity_updates(
                &Lars::new(0.1)
                    .with_weight_decay(0.01)
                    .unwrap()
                    .with_trust_coefficient(0.5)
                    .unwrap()
                    .with_epsilon(1e-3)
                    .unwrap()
                    .with_momentum(0.8)
                    .unwrap()
                    .with_nesterov(true),
            ),
            &LARS_VARIANT,
        );
    }

    #[test]
    fn test_fromage_new() {
        let optimizer = Fromage::new(1.0).unwrap();
        assert_eq!(optimizer.learning_rate(), 1.0);
        assert_eq!(optimizer.trust_ratio().minimum_norm(), 1e-6);
        assert!(matches!(
            Fromage::new(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`learning_rate` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_fromage_with_minimum_norm() {
        assert_eq!(Fromage::new(1.0).unwrap().with_minimum_norm(0.0).unwrap().trust_ratio().minimum_norm(), 0.0);
    }

    #[test]
    fn test_fromage_update() {
        // At `η = 1`, let `μ = 1 / √2`. The trust ratio rescales `[0, 2]` to match the norm of `[3, 4]`, giving
        // `[0, 5]`. Fromage then multiplies by `-μ` and adds `(μ - 1) · [3, 4]`.
        let factor = 1.0 / 2.0f64.sqrt();
        let (scale, decay) = ((-factor) as f32, (factor - 1.0) as f32);
        let expected = vec![scale * 0.0 + decay * 3.0, scale * 5.0 + decay * 4.0];
        assert_eq!(vector_updates(&Fromage::new(1.0).unwrap(), &[3.0, 4.0], &[&[0.0, 2.0]]), vec![expected]);

        // At a tiny rate the shrinkage still contributes even though `√(1 + η²)` rounds to one.
        assert_eq!(vector_updates(&Fromage::new(1e-10).unwrap(), &[1e20], &[&[0.0]]), vec![vec![-0.5]]);

        // At this rate both coefficients round to `−1` even though squaring the rate would overflow.
        assert_eq!(vector_updates(&Fromage::new(f64::MAX).unwrap(), &[1.0], &[&[1.0]]), vec![vec![-2.0]]);
    }

    #[test]
    fn test_fromage_update_narrows_after_scaling() {
        // Shrinkage contributes to both coordinates even though the gradient points along the first axis.
        let updates = scaled_direction(&Fromage::new(0.1).unwrap());
        assert_eq!(updates.elements::<f16>().unwrap(), [f16::from_f32(-7280.0), f16::from_f32(-248.0)]);
    }

    #[test]
    fn test_fromage_update_reference_trajectory() {
        const FROMAGE: [[f32; 9]; 4] = [
            [
                -0.06341474,
                0.12682948,
                -0.19272563,
                -0.12389249,
                0.032213826,
                -0.060705546,
                0.09912289,
                -0.15610632,
                0.17467244,
            ],
            [
                0.03514953,
                -0.1822477,
                -0.083601594,
                -0.08339295,
                -0.116245955,
                0.15715055,
                -0.030088805,
                0.0723755,
                -0.14291771,
            ],
            [
                -0.16792141,
                0.06043126,
                0.10183258,
                0.056071974,
                -0.017103583,
                -0.18173753,
                -0.09042709,
                -0.16704485,
                0.036124345,
            ],
            [
                -0.098723724,
                -0.06797403,
                0.16106828,
                -0.045320407,
                0.12630744,
                -0.021371434,
                0.19501798,
                -0.08841575,
                -0.1273831,
            ],
        ];

        assert_parity(&parity_updates(&Fromage::new(0.1).unwrap()), &FROMAGE);
    }
}
