//! These optimizers use squared gradients to decide how far each parameter moves. The choice of which squares to keep
//! determines how long a large gradient affects later steps.
//!
//! [`Adagrad`] accumulates every squared gradient. [`RmsProp`] gradually forgets older gradients and can also account
//! for a non-zero mean. [`Adadelta`] compares the recent sizes of gradients and updates to choose a scale in parameter
//! units.
//!
//! Those three optimizers keep a scale for each element. [`NovoGrad`] uses one scale per parameter, then accumulates
//! the normalized gradients with momentum. Splitting a parameter into two arrays can therefore change the result.

use ryft_core::{ArrayType, Parameter, ParameterPath, Parameterized, Typed};
use ryft_macros::Parameterized;

use crate::optimizers::take_optional_state;
use crate::{
    AddDecayedWeights, Momentum, MomentumState, Optimizer, OptimizerError, OptimizerValue, ScaleByAdadelta,
    ScaleByAdadeltaState, ScaleByNovoGrad, ScaleByNovoGradState, ScaleByRms, ScaleByRmsState, ScaleByRss,
    ScaleByRssState, ScaleBySchedule, ScaleByScheduleState, ScaleByStdDev, ScaleByStdDevState, Schedule, UpdateContext,
    promote_gradients, restore_precision, validate_finite, validate_parameters,
};

/// [`RmsProp`] keeps a step count for the learning rate schedule and one set of statistics for the gradients.
/// Centered RMSProp tracks the mean and variance. The default tracks only the mean square.
///
/// Enabling momentum adds an accumulator for the scaled updates. When restoring state, the centering and momentum
/// settings must agree with the saved state or [`Optimizer::update`] returns [`OptimizerError::StructureMismatch`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct RmsPropState<P: Parameter, S: Parameterized<P>> {
    /// One [`ScaleByRms`] state for uncentered RMSProp or an empty vector for centered RMSProp.
    rms: Vec<ScaleByRmsState<P, S>>,

    /// One [`ScaleByStdDev`] state for centered RMSProp or an empty vector for uncentered RMSProp.
    std_dev: Vec<ScaleByStdDevState<P, S>>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,

    /// One [`MomentumState`] when momentum is enabled or an empty vector otherwise.
    momentum: Vec<MomentumState<P, S>>,
}

impl<P: Parameter, S: Parameterized<P>> RmsPropState<P, S> {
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

    /// Returns the mean squares tracked by [`ScaleByRms`], or [`None`] for centered RMSProp.
    #[inline]
    pub fn rms(&self) -> Option<&ScaleByRmsState<P, S>> {
        self.rms.first()
    }

    /// Returns the means and variances tracked by [`ScaleByStdDev`], or [`None`] for uncentered RMSProp.
    #[inline]
    pub fn std_dev(&self) -> Option<&ScaleByStdDevState<P, S>> {
        self.std_dev.first()
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }

    /// Returns the [`MomentumState`] that accumulates updates after learning rate scaling, or [`None`] when momentum is
    /// disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&MomentumState<P, S>> {
        self.momentum.first()
    }
}

/// RMSProp divides each gradient element by the root-mean-square of its recent values. A large gradient increases the
/// denominator, reducing the effect of subsequent gradients until the moving average decays.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁` and `ηₜ` the value of the learning rate [`Schedule`] at `t − 1`.
/// [`ScaleByRms`] tracks the mean square `vₜ` with decay `β` and produces the rescaled gradient `aₜ`.
/// [`ScaleBySchedule::learning_rate`] multiplies it by `−ηₜ`. By default, that gives the update `uₜ` in
/// `θₜ = θₜ₋₁ + uₜ`.
///
/// With [`Self::with_bias_correction`] and [`Self::with_momentum`] enabled, RMSProp corrects the mean square for its
/// initial bias. [`Momentum`] accumulates the scaled gradients with decay `μ`, starting at `τ₀ = 0`.
///
/// ```text
/// vₜ = β · vₜ₋₁ + (1 − β) · gₜ²
/// v̂ₜ = vₜ / (1 − βᵗ)
/// aₜ = gₜ / √(v̂ₜ + ε)
/// τₜ = −ηₜ · aₜ + μ · τₜ₋₁
/// uₜ = τₜ
/// ```
///
/// Since RMSProp applies the learning rate before momentum, a change of rate affects only the new contribution to `τₜ`.
/// [`Self::with_nesterov`] uses the updated accumulator to give `uₜ = −ηₜ · aₜ + μ · τₜ`.
///
/// [`Self::with_centered`] selects the variant of [Graves (2013)](https://arxiv.org/abs/1308.0850). It divides by the
/// standard deviation, so even a large gradient can have a small denominator when its value varies little between
/// steps. The mean `mₜ` starts at zero. [`ScaleByStdDev`] tracks the variance directly to avoid cancellation in the
/// subtraction below.
///
/// ```text
/// mₜ = β · mₜ₋₁ + (1 − β) · gₜ
/// m̂ₜ = mₜ / (1 − βᵗ)
/// aₜ = gₜ / √(v̂ₜ − m̂ₜ² + ε)
/// ```
///
/// The defaults are `β = 0.9`, `v₀ = 0`, and `ε = 1e-8` inside the square root. Centering, bias correction, and
/// momentum are off by default, so `v̂ₜ = vₜ`, `m̂ₜ = mₜ`, and `uₜ = −ηₜ · aₜ`. [`Self::with_epsilon_in_sqrt`] can move
/// `ε` outside the root, matching the placement in
/// [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html).
///
/// # References
///
///   - Hinton (2012). [Lecture 6e on RMSProp](https://www.cs.toronto.edu/~hinton/coursera/lecture6/lec6.pdf#page=26) in
///     *Neural Networks for Machine Learning*.
///   - Graves (2013). [Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850).
#[derive(Clone, Debug)]
pub struct RmsProp<LearningRate: Schedule> {
    /// The centered rule also holds the root-mean-square rule used when centering is disabled.
    std_dev: ScaleByStdDev,

    /// Whether to use the standard deviation as the denominator.
    centered: bool,

    /// Scales each new contribution before it enters the momentum accumulator.
    learning_rate: ScaleBySchedule<LearningRate>,

    /// Momentum settings, including any Nesterov choice made before enabling momentum.
    momentum: Momentum,

    /// Distinguishes disabled momentum from an explicit zero decay.
    momentum_enabled: bool,
}

impl<LearningRate: Schedule> RmsProp<LearningRate> {
    /// Creates [`RmsProp`] without centering, bias correction, or momentum. Pass a learning rate [`Schedule`] or an
    /// `f64` for a constant rate.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            std_dev: ScaleByStdDev::new(),
            centered: false,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            momentum: Momentum::new(0.0).unwrap(),
            momentum_enabled: false,
        }
    }

    /// Sets the weight of previous observations in the moving averages. A larger `decay` gives older gradients more
    /// influence.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `decay` is not in `[0, 1)`.
    #[inline]
    pub fn with_decay(mut self, decay: f64) -> Result<Self, OptimizerError> {
        self.std_dev = self.std_dev.with_decay(decay)?;
        Ok(self)
    }

    /// Sets the stability term in the denominator. [`Self::with_epsilon_in_sqrt`] controls whether to add it before or
    /// after taking the square root.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.std_dev = self.std_dev.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Sets the initial mean square to `initial_scale` for every element. Centered RMSProp uses this value for the
    /// initial variance and starts the mean at zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_scale` is negative or not finite.
    #[inline]
    pub fn with_initial_scale(mut self, initial_scale: f64) -> Result<Self, OptimizerError> {
        self.std_dev = self.std_dev.with_initial_scale(initial_scale)?;
        Ok(self)
    }

    /// Adds `ε` inside the square root by default. Pass `false` to use `√v + ε` instead of `√(v + ε)`, where `v` is the
    /// mean square or, with centering, the variance.
    #[inline]
    pub fn with_epsilon_in_sqrt(mut self, epsilon_in_sqrt: bool) -> Self {
        self.std_dev = self.std_dev.with_epsilon_in_sqrt(epsilon_in_sqrt);
        self
    }

    /// Enables bias correction for the moving averages when `bias_correction` is `true`. With the default initial
    /// scale, the first corrected mean square equals the first squared gradient.
    #[inline]
    pub fn with_bias_correction(mut self, bias_correction: bool) -> Self {
        self.std_dev = self.std_dev.with_bias_correction(bias_correction);
        self
    }

    /// Selects standard deviation scaling when `centered` is `true` and root mean square scaling otherwise. Changing
    /// modes requires a new state.
    #[inline]
    pub fn with_centered(mut self, centered: bool) -> Self {
        self.centered = centered;
        self
    }

    /// Enables momentum. Each step multiplies the accumulator by `momentum` and adds the update after learning rate
    /// scaling.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `momentum` is not finite.
    #[inline]
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_finite("momentum", momentum)?;
        self.momentum = self.momentum.with_decay(momentum)?;
        self.momentum_enabled = true;
        Ok(self)
    }

    /// Uses the updated accumulator for Nesterov momentum when `nesterov` is `true`. This setting takes effect only
    /// with [`Self::with_momentum`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.momentum = self.momentum.with_nesterov(nesterov);
        self
    }

    /// Returns the [`ScaleByRms`] configuration. Centered RMSProp keeps the same settings for [`ScaleByStdDev`].
    #[inline]
    pub fn rms(&self) -> &ScaleByRms {
        self.std_dev.rms()
    }

    /// Returns whether RMSProp normalizes gradients by their standard deviation.
    #[inline]
    pub fn centered(&self) -> bool {
        self.centered
    }

    /// Returns the [`Momentum`] configuration, or [`None`] when momentum is disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&Momentum> {
        self.momentum_enabled.then_some(&self.momentum)
    }

    /// Returns the configured learning rate [`Schedule`].
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for RmsProp<LearningRate> {
    type State<S: Parameterized<P>> = RmsPropState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let (rms, std_dev) = if self.centered {
            (Vec::new(), vec![self.std_dev.initialize(parameters)?])
        } else {
            (vec![self.rms().initialize(parameters)?], Vec::new())
        };
        let learning_rate = self.learning_rate.initialize(parameters)?;
        let momentum = self.momentum().map(|rule| rule.initialize(parameters)).into_iter().collect::<Result<_, _>>()?;
        Ok(RmsPropState { rms, std_dev, learning_rate, momentum })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let RmsPropState { mut rms, mut std_dev, learning_rate, mut momentum } = state;
        let mismatch = "the state of `RmsProp` does not match its configuration";
        let uncentered = take_optional_state((!self.centered).then_some(self.rms()), &mut rms, mismatch)?;
        let centered = take_optional_state(self.centered.then_some(&self.std_dev), &mut std_dev, mismatch)?;
        let transform = take_optional_state(self.momentum(), &mut momentum, mismatch)?;

        // Normalization can exceed the range of a narrow gradient even when the scaled update fits.
        let (mut updates, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&updates, parameters)?;
        if let Some((scale, state)) = uncentered {
            let (scaled, state) = scale.apply_to_validated(parameters, updates, state, &paths)?;
            updates = scaled;
            rms.push(state);
        } else if let Some((scale, state)) = centered {
            let (scaled, state) = scale.apply_to_validated(parameters, updates, state, &paths)?;
            updates = scaled;
            std_dev.push(state);
        }

        let (mut updates, learning_rate) = self.learning_rate.apply_to_validated(updates, learning_rate)?;
        if let Some((rule, state)) = transform {
            let (accumulated, state) = rule.apply_to_validated(parameters, updates, state, &paths)?;
            updates = accumulated;
            momentum.push(state);
        }

        Ok((restore_precision(updates, &data_types)?, RmsPropState { rms, std_dev, learning_rate, momentum }))
    }
}

/// [`Adagrad`] stores a running sum of squares per parameter element and a step count for the learning rate schedule.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct AdagradState<P: Parameter, S: Parameterized<P>> {
    /// Sums of squared gradients for [`ScaleByRss`].
    rss: ScaleByRssState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> AdagradState<P, S> {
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

    /// Returns the sums of squared gradients tracked by [`ScaleByRss`].
    #[inline]
    pub fn rss(&self) -> &ScaleByRssState<P, S> {
        &self.rss
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Adagrad divides each gradient element by the square root of its accumulated sum of squares. Elements with frequent
/// large gradients build up larger denominators, so a gradient of the same size has less effect on later steps.
///
/// At step `t ≥ 1`, [`ScaleByRss`] adds the squared gradient `gₜ²` at `θₜ₋₁` to the running sum before dividing.
/// [`ScaleBySchedule::learning_rate`] applies the negative learning rate `−ηₜ`, where `ηₜ` is the value of the
/// [`Schedule`] at `t − 1`. Add `uₜ` to the parameters to obtain `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// sₜ = sₜ₋₁ + gₜ²
/// uₜ = −ηₜ · gₜ / √(sₜ + ε)   where sₜ + ε > 0
/// uₜ = 0                      where sₜ + ε = 0
/// ```
///
/// Each sum starts at `s₀ = 0.1` by default. The stability term `ε = 1e-7` goes inside the square root. If you set both
/// values to zero, elements that have only seen zero gradients still receive zero updates.
///
/// # References
///
///   - Duchi, Hazan, and Singer (2011).
///     [Adaptive Subgradient Methods for Online Learning and Stochastic Optimization](https://jmlr.org/papers/v12/duchi11a.html).
#[derive(Clone, Debug)]
pub struct Adagrad<LearningRate: Schedule> {
    /// Divides each gradient by the root of its accumulated sum of squares.
    rss: ScaleByRss,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Adagrad<LearningRate> {
    /// Creates [`Adagrad`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self { rss: ScaleByRss::new(), learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Sets the starting sum of squares for every element. A larger value reduces the first steps. See
    /// [`ScaleByRss::with_initial_accumulator_value`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_accumulator_value` is negative or not finite.
    #[inline]
    pub fn with_initial_accumulator_value(mut self, initial_accumulator_value: f64) -> Result<Self, OptimizerError> {
        self.rss = self.rss.with_initial_accumulator_value(initial_accumulator_value)?;
        Ok(self)
    }

    /// Adds `epsilon` to each sum of squares before taking its square root. See [`ScaleByRss::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.rss = self.rss.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Returns the [`ScaleByRss`] configuration used to rescale gradients.
    #[inline]
    pub fn rss(&self) -> &ScaleByRss {
        &self.rss
    }

    /// Returns the configured learning rate [`Schedule`].
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Adagrad<LearningRate> {
    type State<S: Parameterized<P>> = AdagradState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let rss = self.rss.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdagradState { rss, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, rss) = self.rss.transform(context, parameters, gradients, state.rss)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, AdagradState { rss, learning_rate }))
    }
}

/// [`NovoGrad`] stores one momentum value per parameter element, one average squared gradient norm per parameter,
/// and the step counts for normalization and scheduling.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct NovoGradState<P: Parameter, S: Parameterized<P>> {
    /// Momentum, squared norm averages, and step count for [`ScaleByNovoGrad`].
    novo_grad: ScaleByNovoGradState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> NovoGradState<P, S> {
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

    /// Returns the momentum, squared norm averages, and step count tracked by [`ScaleByNovoGrad`].
    #[inline]
    pub fn novo_grad(&self) -> &ScaleByNovoGradState<P, S> {
        &self.novo_grad
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// NovoGrad normalizes all the elements of a gradient array by the same running estimate of its norm. It needs one
/// scalar per parameter for that estimate and one momentum value per element.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient for one parameter at `θₜ₋₁`. [`ScaleByNovoGrad`] initializes `v₁` from the
/// first squared norm, then averages squared norms with decay `β₂`. The stability terms `ε̄` and `ε` go inside and
/// outside the square root, respectively.
///
/// ```text
/// vₜ = ‖gₜ‖²                          if t = 1
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · ‖gₜ‖²   if t > 1
/// aₜ = gₜ / (√(vₜ + ε̄) + ε) + λ · θₜ₋₁
/// mₜ = aₜ                             if t = 1
/// mₜ = β₁ · mₜ₋₁ + aₜ                 if t > 1
/// uₜ = −ηₜ · mₜ
/// ```
///
/// The normalized gradient and the weight decay term `λ · θₜ₋₁` both enter the momentum `mₜ`. Each step retains a
/// fraction `β₁` of the previous momentum and adds all of `aₜ`. [`ScaleBySchedule::learning_rate`] then scales the
/// accumulated momentum by `−ηₜ`, where `ηₜ` is the value of the [`Schedule`] at `t − 1`. The resulting update gives
/// `θₜ = θₜ₋₁ + uₜ`.
///
/// The defaults are `β₁ = 0.9`, `β₂ = 0.25`, `ε = 1e-6`, `ε̄ = 0`, and `λ = 0`. The standalone [`ScaleByNovoGrad::new`]
/// uses `ε = 1e-8`.
///
/// # References
///
///   - Ginsburg et al. (2019).
///     [Stochastic Gradient Methods with Layer-wise Adaptive Moments for Training of Deep Networks](https://arxiv.org/abs/1905.11286).
#[derive(Clone, Debug)]
pub struct NovoGrad<LearningRate: Schedule> {
    /// Normalizes each gradient and accumulates the result with momentum.
    novo_grad: ScaleByNovoGrad,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> NovoGrad<LearningRate> {
    /// Creates [`NovoGrad`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            novo_grad: ScaleByNovoGrad::new().with_epsilon(1e-6).unwrap(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the fraction of previous momentum to retain. [`ScaleByNovoGrad::with_beta_1`] leaves the weight of the new
    /// contribution at one.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        self.novo_grad = self.novo_grad.with_beta_1(beta_1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradient norms. [`ScaleByNovoGrad::with_beta_2`] takes effect
    /// after the first step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        self.novo_grad = self.novo_grad.with_beta_2(beta_2)?;
        Ok(self)
    }

    /// Adds `epsilon` after taking the square root of the average squared norm. See [`ScaleByNovoGrad::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.novo_grad = self.novo_grad.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` to the average squared norm before taking the square root. See
    /// [`ScaleByNovoGrad::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    #[inline]
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.novo_grad = self.novo_grad.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Adds `weight_decay` times the parameter to the normalized gradient before accumulating momentum. See
    /// [`ScaleByNovoGrad::with_weight_decay`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.novo_grad = self.novo_grad.with_weight_decay(weight_decay)?;
        Ok(self)
    }

    /// Returns the [`ScaleByNovoGrad`] configuration used to rescale gradients.
    #[inline]
    pub fn novo_grad(&self) -> &ScaleByNovoGrad {
        &self.novo_grad
    }

    /// Returns the configured learning rate [`Schedule`].
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for NovoGrad<LearningRate> {
    type State<S: Parameterized<P>> = NovoGradState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let novo_grad = self.novo_grad.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(NovoGradState { novo_grad, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, novo_grad) = self.novo_grad.transform(context, parameters, gradients, state.novo_grad)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, NovoGradState { novo_grad, learning_rate }))
    }
}

/// [`Adadelta`] stores moving averages for each parameter element and a step count for the learning rate schedule.
/// Weight decay needs no additional state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct AdadeltaState<P: Parameter, S: Parameterized<P>> {
    /// Averages of squared gradients and squared rescaled updates for [`ScaleByAdadelta`].
    adadelta: ScaleByAdadeltaState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> AdadeltaState<P, S> {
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

    /// Returns the averages of squared gradients and squared rescaled updates tracked by [`ScaleByAdadelta`].
    #[inline]
    pub fn adadelta(&self) -> &ScaleByAdadeltaState<P, S> {
        &self.adadelta
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Adadelta rescales each gradient element by the ratio of two root mean squares. The numerator measures the size of
/// previous updates. The denominator measures the size of gradients through the current step.
///
/// At step `t ≥ 1`, [`AddDecayedWeights`] adds L2 regularization at rate `λ` to the gradient `gₜ` at `θₜ₋₁`.
/// [`Self::with_weight_decay_mask`] selects which parameters receive this term. Because regularization comes first, it
/// also affects the moving averages in [`ScaleByAdadelta`].
///
/// ```text
/// dₜ = gₜ + λ · θₜ₋₁
/// Gₜ = ρ · Gₜ₋₁ + (1 − ρ) · dₜ²
/// aₜ = √(Dₜ₋₁ + ε) / √(Gₜ + ε) · dₜ
/// Dₜ = ρ · Dₜ₋₁ + (1 − ρ) · aₜ²
/// uₜ = −ηₜ · aₜ
/// ```
///
/// The averages of squared regularized gradients `Gₜ` and squared rescaled updates `Dₜ` start at zero and decay at rate
/// `ρ`. The stability term `ε` goes inside both square roots. The defaults are `ρ = 0.9`, `ε = 1e-6`, and `λ = 0`.
///
/// [`ScaleBySchedule::learning_rate`] multiplies `aₜ` by `−ηₜ` after updating `Dₜ`, so the learning rate does not enter
/// either average directly. Here `ηₜ` is the value of the [`Schedule`] at `t − 1` and `θₜ = θₜ₋₁ + uₜ`. Use a constant
/// rate of `1` for the original Adadelta update of Zeiler (2012).
///
/// # References
///
///   - Zeiler (2012). [ADADELTA: An Adaptive Learning Rate Method](https://arxiv.org/abs/1212.5701).
#[derive(Clone, Debug)]
pub struct Adadelta<LearningRate: Schedule> {
    /// Adds L2 regularization to the gradients before rescaling.
    weight_decay: AddDecayedWeights,

    /// Scales gradients by the relative sizes of recent updates and gradients.
    adadelta: ScaleByAdadelta,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Adadelta<LearningRate> {
    /// Creates [`Adadelta`] with the given learning rate [`Schedule`]. Pass `1.0f64` to use the original step size.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            weight_decay: AddDecayedWeights::default(),
            adadelta: ScaleByAdadelta::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay rate of both moving averages. A larger `rho` gives older gradients and updates more influence.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `rho` is not in `[0, 1)`.
    #[inline]
    pub fn with_rho(mut self, rho: f64) -> Result<Self, OptimizerError> {
        self.adadelta = self.adadelta.with_rho(rho)?;
        Ok(self)
    }

    /// Adds `epsilon` inside both square roots. A positive value lets the first gradient produce a step even though the
    /// average of squared updates starts at zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is not positive and finite. The update also
    /// rejects a value that rounds to zero or infinity in the statistic data type.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adadelta = self.adadelta.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Sets the L2 regularization rate and keeps the current mask. The regularized gradient enters both moving averages
    /// through the rescaling step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to parameters whose [`ParameterPath`] satisfies `mask`. Other parameters still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`].
    #[inline]
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByAdadelta`] settings for both moving averages.
    #[inline]
    pub fn adadelta(&self) -> &ScaleByAdadelta {
        &self.adadelta
    }

    /// Returns the [`AddDecayedWeights`] configuration, including the rate and mask.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns the configured learning rate [`Schedule`].
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Adadelta<LearningRate> {
    type State<S: Parameterized<P>> = AdadeltaState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adadelta = self.adadelta.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdadeltaState { adadelta, learning_rate })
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
        let updates = self.weight_decay.apply_to_validated(parameters, gradients, &paths)?;
        let (updates, adadelta) = self.adadelta.apply_to_validated(parameters, updates, state.adadelta, &paths)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, AdadeltaState { adadelta, learning_rate }))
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

    #[test]
    fn test_rms_prop_state_with_learning_rate() {
        assert_learning_rate_replacement(RmsProp::new, RmsPropState::with_learning_rate);
    }

    #[test]
    fn test_rms_prop_new() {
        let optimizer = RmsProp::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.rms(), &ScaleByRms::new());
        assert!(!optimizer.centered());
        assert_eq!(optimizer.momentum(), None);
    }

    #[test]
    fn test_rms_prop_with_decay() {
        assert_eq!(RmsProp::new(0.1f64).with_decay(0.5).unwrap().rms().decay(), 0.5);
    }

    #[test]
    fn test_rms_prop_with_epsilon() {
        assert_eq!(RmsProp::new(0.1f64).with_epsilon(0.0).unwrap().rms().epsilon(), 0.0);
    }

    #[test]
    fn test_rms_prop_with_initial_scale() {
        assert_eq!(RmsProp::new(0.1f64).with_initial_scale(1.0).unwrap().rms().initial_scale(), 1.0);
    }

    #[test]
    fn test_rms_prop_with_epsilon_in_sqrt() {
        assert!(!RmsProp::new(0.1f64).with_epsilon_in_sqrt(false).rms().epsilon_in_sqrt());
    }

    #[test]
    fn test_rms_prop_with_bias_correction() {
        assert!(RmsProp::new(0.1f64).with_bias_correction(true).rms().bias_correction());
    }

    #[test]
    fn test_rms_prop_with_centered() {
        assert!(RmsProp::new(0.1f64).with_centered(true).centered());
    }

    #[test]
    fn test_rms_prop_with_momentum() {
        assert_eq!(RmsProp::new(0.1f64).with_momentum(0.9).unwrap().momentum(), Some(&Momentum::new(0.9).unwrap()));
    }

    #[test]
    fn test_rms_prop_with_momentum_invalid() {
        assert!(matches!(
            RmsProp::new(0.1f64).with_momentum(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`momentum` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_rms_prop_with_nesterov() {
        let optimizer = RmsProp::new(0.1).with_nesterov(true).with_momentum(0.9).unwrap();
        assert_eq!(optimizer.momentum(), Some(&Momentum::new(0.9).unwrap().with_nesterov(true)));
    }

    #[test]
    fn test_rms_prop_initialize() {
        assert_eq!(
            state_paths(&RmsProp::new(0.1f64)),
            vec![
                "$.rms[0].count",
                "$.rms[0].second_moments[\"bias\"]",
                "$.rms[0].second_moments[\"weights\"]",
                "$.learning_rate.count",
            ],
        );

        let optimizer = RmsProp::new(0.1f64).with_centered(true).with_momentum(0.9).unwrap();
        assert_eq!(
            state_paths(&optimizer),
            vec![
                "$.std_dev[0].count",
                "$.std_dev[0].first_moments[\"bias\"]",
                "$.std_dev[0].first_moments[\"weights\"]",
                "$.std_dev[0].second_moments[\"bias\"]",
                "$.std_dev[0].second_moments[\"weights\"]",
                "$.learning_rate.count",
                "$.momentum[0].accumulator[\"bias\"]",
                "$.momentum[0].accumulator[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_rms_prop_update() {
        // The learning rate halves between updates. Momentum must retain the first update at its original rate.
        let optimizer = RmsProp::new(PolynomialSchedule::linear(0.5, 0.25, 1).unwrap())
            .with_decay(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_epsilon_in_sqrt(false);
        let first = -0.5 * (1.0f32 / 2.0f32.sqrt() * 2.0);
        let second = -0.25 * (1.0f32 / 1.5f32.sqrt());
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![first], vec![second]]);
        assert_eq!(state.rms().unwrap().count(), state.learning_rate().count());

        let with_momentum = optimizer.with_momentum(0.5).unwrap();
        assert_eq!(
            vector_updates(&with_momentum, &[0.0], &[&[2.0], &[1.0]]),
            vec![vec![first], vec![second + 0.5 * first]],
        );
    }

    #[test]
    fn test_rms_prop_update_narrow_gradient() {
        // Centering gives zero variance. The direction 80,000 overflows half precision before learning rate scaling.
        let optimizer = RmsProp::new(0.001).with_centered(true).with_bias_correction(true);
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let gradient = Array::scalar(f16::from_f32(8.0)).unwrap();
        let (update, _) = optimizer.update(&parameter, gradient, state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-80.0)).unwrap());
    }

    #[test]
    fn test_rms_prop_update_mismatched_state() {
        let parameters = Array::scalar(1f32).unwrap();
        let optimizer = RmsProp::new(0.1);
        let state = optimizer.initialize(&parameters).unwrap();
        assert!(state.rms().is_some() && state.std_dev().is_none() && state.momentum().is_none());

        // The state lacks both the variance required for centering and the accumulator required for momentum.
        let centered = optimizer.clone().with_centered(true);
        let momentum = optimizer.with_momentum(0.9).unwrap();
        let expected = Err(OptimizerError::StructureMismatch {
            message: "the state of `RmsProp` does not match its configuration".to_string(),
        });
        assert_eq!(centered.update(&parameters, parameters.clone(), state.clone()), expected);
        assert_eq!(momentum.update(&parameters, parameters.clone(), state), expected);
    }

    #[test]
    fn test_rms_prop_update_reference_trajectory() {
        const RMSPROP: [[f32; 9]; 4] = [
            [
                -0.31622618,
                0.3162274,
                -0.3162276,
                -0.31622767,
                0.31622618,
                -0.3162274,
                0.3162276,
                -0.3162277,
                0.31622776,
            ],
            [
                0.14744131,
                -0.25189623,
                -0.10482843,
                -0.14744191,
                -0.30151117,
                0.28571424,
                -0.10482843,
                0.122859016,
                -0.16563697,
            ],
            [
                -0.29947624,
                0.10068186,
                0.18114567,
                0.109369636,
                -0.052242268,
                -0.23117995,
                -0.20804451,
                -0.20037603,
                0.04927543,
            ],
            [
                -0.1751994,
                -0.14219122,
                0.22968228,
                -0.07468302,
                0.22845577,
                -0.02697741,
                0.24679866,
                -0.100169174,
                -0.13977472,
            ],
        ];

        const RMSPROP_CENTERED: [[f32; 9]; 4] = [
            [
                -0.3333315,
                0.33333287,
                -0.33333313,
                -0.33333322,
                0.3333315,
                -0.33333287,
                0.33333313,
                -0.33333325,
                0.33333328,
            ],
            [
                0.14847781,
                -0.25252512,
                -0.113731794,
                -0.16188091,
                -0.3084597,
                0.28930864,
                -0.10653373,
                0.124333955,
                -0.16631065,
            ],
            [
                -0.31789133,
                0.10075181,
                0.18247445,
                0.11320563,
                -0.053951528,
                -0.23314194,
                -0.20872565,
                -0.21098338,
                0.049720738,
            ],
            [
                -0.19511078,
                -0.14306936,
                0.23235111,
                -0.07862385,
                0.22893476,
                -0.027283395,
                0.2518313,
                -0.10838407,
                -0.13982248,
            ],
        ];

        const RMSPROP_MOMENTUM: [[f32; 9]; 4] = [
            [
                -0.31622618,
                0.3162274,
                -0.3162276,
                -0.31622767,
                0.31622618,
                -0.3162274,
                0.3162276,
                -0.3162277,
                0.31622776,
            ],
            [
                -0.13716225,
                0.032708436,
                -0.38943326,
                -0.43204683,
                -0.016907603,
                0.0011095703,
                0.17977642,
                -0.16174592,
                0.118967995,
            ],
            [
                -0.42292225,
                0.13011946,
                -0.16934425,
                -0.2794725,
                -0.06745911,
                -0.23018134,
                -0.04624574,
                -0.34594736,
                0.15634662,
            ],
            [
                -0.5558294,
                -0.025083706,
                0.07727246,
                -0.32620826,
                0.16774258,
                -0.2341406,
                0.2051775,
                -0.4115218,
                0.00093722343,
            ],
        ];

        const RMSPROP_NESTEROV: [[f32; 9]; 4] = [
            [
                -0.63332987,
                0.63333243,
                -0.63333297,
                -0.6333331,
                0.63332987,
                -0.63333243,
                0.63333297,
                -0.6333332,
                0.6333332,
            ],
            [
                0.012109324,
                -0.20979813,
                -0.48609024,
                -0.57757366,
                -0.3160749,
                0.2796868,
                0.06758573,
                -0.033765413,
                -0.04599029,
            ],
            [
                -0.72672516,
                0.22988275,
                0.011578858,
                -0.15903275,
                -0.109361604,
                -0.45162934,
                -0.23987122,
                -0.5431579,
                0.20275772,
            ],
            [
                -0.73866093,
                -0.15561394,
                0.28766108,
                -0.39439985,
                0.38510698,
                -0.24847712,
                0.45044845,
                -0.50488675,
                -0.12792943,
            ],
        ];

        const RMSPROP_BIAS_CORRECTION: [[f32; 9]; 4] = [
            [
                -0.007048484,
                0.013993004,
                -0.020737091,
                -0.027198046,
                0.007048484,
                -0.013993004,
                0.020737091,
                -0.033311125,
                0.039031267,
            ],
            [
                0.005280402,
                -0.025739972,
                -0.010334137,
                -0.020159844,
                -0.030856147,
                0.04004905,
                -0.010334137,
                0.019761866,
                -0.033085786,
            ],
            [
                -0.039861266,
                0.013349133,
                0.026505133,
                0.019521238,
                -0.0066860663,
                -0.054887373,
                -0.032865997,
                -0.04884995,
                0.01226363,
            ],
            [
                -0.032093775,
                -0.024367435,
                0.054116376,
                -0.0159304,
                0.047400985,
                -0.0074905343,
                0.066967584,
                -0.029579267,
                -0.043738592,
            ],
        ];

        assert_parity(&parity_updates(&RmsProp::new(0.1)), &RMSPROP);
        assert_parity(&parity_updates(&RmsProp::new(0.1).with_centered(true)), &RMSPROP_CENTERED);
        assert_parity(&parity_updates(&RmsProp::new(0.1).with_momentum(0.9).unwrap()), &RMSPROP_MOMENTUM);
        assert_parity(
            &parity_updates(&RmsProp::new(0.1).with_centered(true).with_momentum(0.9).unwrap().with_nesterov(true)),
            &RMSPROP_NESTEROV,
        );
        assert_parity(
            &parity_updates(
                &RmsProp::new(0.1)
                    .with_decay(0.8)
                    .unwrap()
                    .with_epsilon(1e-3)
                    .unwrap()
                    .with_initial_scale(0.5)
                    .unwrap()
                    .with_epsilon_in_sqrt(false)
                    .with_bias_correction(true),
            ),
            &RMSPROP_BIAS_CORRECTION,
        );
    }

    #[test]
    fn test_adagrad_state_with_learning_rate() {
        assert_learning_rate_replacement(Adagrad::new, AdagradState::with_learning_rate);
    }

    #[test]
    fn test_adagrad_new() {
        let optimizer = Adagrad::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.rss(), &ScaleByRss::new());
    }

    #[test]
    fn test_adagrad_with_initial_accumulator_value() {
        let optimizer = Adagrad::new(0.1f64).with_initial_accumulator_value(0.5).unwrap();
        assert_eq!(optimizer.rss().initial_accumulator_value(), 0.5);
    }

    #[test]
    fn test_adagrad_with_initial_accumulator_value_invalid() {
        assert!(matches!(
            Adagrad::new(0.1f64).with_initial_accumulator_value(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`initial_accumulator_value` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_adagrad_with_epsilon() {
        assert_eq!(Adagrad::new(0.1f64).with_epsilon(1e-5).unwrap().rss().epsilon(), 1e-5);
    }

    #[test]
    fn test_adagrad_initialize() {
        assert_eq!(state_paths(&Adagrad::new(0.5))[0], "$.rss.sum_of_squares[\"bias\"]");
    }

    #[test]
    fn test_adagrad_update() {
        // The schedule advances after normalizing the gradient, including on zero gradients.
        let optimizer = Adagrad::new(0.5).with_initial_accumulator_value(0.0).unwrap().with_epsilon(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[0.0], &[2.0]]);
        assert_eq!(updates, vec![vec![0.0], vec![-0.5]]);
        assert_eq!(state.learning_rate().count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_adagrad_update_reference_trajectory() {
        const ADAGRAD: [[f32; 9]; 4] = [
            [
                -0.030151123,
                0.053452224,
                -0.06882471,
                -0.07844644,
                0.030151123,
                -0.053452224,
                0.06882471,
                -0.084515415,
                0.08846517,
            ],
            [
                0.014907114,
                -0.05555554,
                -0.022360673,
                -0.036514834,
                -0.067082025,
                0.07302967,
                -0.022360673,
                0.03202563,
                -0.04585852,
            ],
            [
                -0.066666655,
                0.02169304,
                0.04082482,
                0.026413525,
                -0.011111109,
                -0.06348109,
                -0.048794996,
                -0.053935982,
                0.012991396,
            ],
            [
                -0.04061384,
                -0.030942632,
                0.058131825,
                -0.017342197,
                0.05547001,
                -0.0070359753,
                0.0659912,
                -0.02603778,
                -0.03631365,
            ],
        ];

        assert_parity(&parity_updates(&Adagrad::new(0.1)), &ADAGRAD);
    }

    #[test]
    fn test_novo_grad_state_with_learning_rate() {
        assert_learning_rate_replacement(NovoGrad::new, NovoGradState::with_learning_rate);
    }

    #[test]
    fn test_novo_grad_new() {
        let optimizer = NovoGrad::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.novo_grad(), &ScaleByNovoGrad::new().with_epsilon(1e-6).unwrap());
    }

    #[test]
    fn test_novo_grad_with_beta_1() {
        assert_eq!(NovoGrad::new(0.1f64).with_beta_1(0.5).unwrap().novo_grad().beta_1(), 0.5);
    }

    #[test]
    fn test_novo_grad_with_beta_2() {
        assert_eq!(NovoGrad::new(0.1f64).with_beta_2(0.6).unwrap().novo_grad().beta_2(), 0.6);
    }

    #[test]
    fn test_novo_grad_with_epsilon() {
        assert_eq!(NovoGrad::new(0.1f64).with_epsilon(1e-4).unwrap().novo_grad().epsilon(), 1e-4);
    }

    #[test]
    fn test_novo_grad_with_epsilon_root() {
        assert_eq!(NovoGrad::new(0.1f64).with_epsilon_root(1e-3).unwrap().novo_grad().epsilon_root(), 1e-3);
    }

    #[test]
    fn test_novo_grad_with_weight_decay() {
        assert_eq!(NovoGrad::new(0.1f64).with_weight_decay(0.5).unwrap().novo_grad().weight_decay(), 0.5);
    }

    #[test]
    fn test_novo_grad_initialize() {
        assert_eq!(state_paths(&NovoGrad::new(0.5))[0], "$.novo_grad.count");
    }

    #[test]
    fn test_novo_grad_update() {
        let optimizer = NovoGrad::new(0.5).with_epsilon(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[1.0, 1.0], &[&[3.0, 4.0]]);
        assert_eq!(updates, vec![vec![-0.3, -0.4]]);
        assert_eq!(state.novo_grad().count(), state.learning_rate().count());
    }

    #[test]
    fn test_novo_grad_update_reference_trajectory() {
        const NOVOGRAD: [[f32; 9]; 4] = [
            [
                -0.02672605,
                0.0534521,
                -0.08017816,
                -0.041931346,
                0.0104828365,
                -0.020965673,
                0.03144851,
                -0.052414186,
                0.06289702,
            ],
            [
                -0.007501382,
                -0.03465342,
                -0.10526446,
                -0.06412774,
                -0.030149743,
                0.033909958,
                0.015108894,
                -0.020783236,
                0.010425641,
            ],
            [
                -0.090665035,
                -0.0032168177,
                -0.03879549,
                -0.03625561,
                -0.03428789,
                -0.033859108,
                -0.022167588,
                -0.07592986,
                0.023689313,
            ],
            [
                -0.13000554,
                -0.03920039,
                0.049796317,
                -0.047563743,
                0.013941991,
                -0.037940044,
                0.047250804,
                -0.09820426,
                -0.023480708,
            ],
        ];

        const NOVOGRAD_WEIGHT_DECAY: [[f32; 9]; 4] = [
            [
                -0.02722605,
                0.0544521,
                -0.08217815,
                -0.042931344,
                0.010982837,
                -0.021215674,
                0.033448514,
                -0.053914186,
                0.06214702,
            ],
            [
                -0.0084241545,
                -0.032807875,
                -0.10898228,
                -0.06598481,
                -0.029210726,
                0.033456173,
                0.018875446,
                -0.02357932,
                0.008938496,
            ],
            [
                -0.091959886,
                -0.00057746813,
                -0.043950364,
                -0.038818058,
                -0.032924544,
                -0.034529757,
                -0.016830014,
                -0.079868846,
                0.0215298,
            ],
            [
                -0.13154328,
                -0.035846047,
                0.043392044,
                -0.05072221,
                0.015720155,
                -0.03877134,
                0.054019123,
                -0.10309198,
                -0.026266888,
            ],
        ];

        assert_parity(&parity_updates(&NovoGrad::new(0.1)), &NOVOGRAD);
        assert_parity(&parity_updates(&NovoGrad::new(0.1).with_weight_decay(0.01).unwrap()), &NOVOGRAD_WEIGHT_DECAY);
    }

    #[test]
    fn test_adadelta_state_with_learning_rate() {
        assert_learning_rate_replacement(Adadelta::new, AdadeltaState::with_learning_rate);
    }

    #[test]
    fn test_adadelta_new() {
        let optimizer = Adadelta::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.adadelta(), &ScaleByAdadelta::new());
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
    }

    #[test]
    fn test_adadelta_with_rho() {
        assert_eq!(Adadelta::new(0.1f64).with_rho(0.5).unwrap().adadelta().rho(), 0.5);
    }

    #[test]
    fn test_adadelta_with_epsilon() {
        assert_eq!(Adadelta::new(0.1f64).with_epsilon(1.0).unwrap().adadelta().epsilon(), 1.0);
    }

    #[test]
    fn test_adadelta_with_weight_decay() {
        assert_eq!(Adadelta::new(0.1f64).with_weight_decay(0.5).unwrap().weight_decay().rate(), 0.5);
    }

    #[test]
    fn test_adadelta_with_weight_decay_mask() {
        let optimizer =
            Adadelta::new(0.1f64).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_adadelta_initialize() {
        assert_eq!(state_paths(&Adadelta::new(0.5)).len(), 5);
    }

    #[test]
    fn test_adadelta_update() {
        // Decay contributes to the gradient average only for the selected parameter. Scaling happens afterward.
        let optimizer = Adadelta::new(0.5)
            .with_rho(0.5)
            .unwrap()
            .with_epsilon(1.0)
            .unwrap()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().tuple_index(0))
            .with_weight_decay(0.5)
            .unwrap();
        let parameters = (Array::scalar(2f32).unwrap(), Array::scalar(2f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let gradients = (zero.clone(), zero.clone());
        let (updates, state) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, (Array::scalar(-0.5f32 / 1.5f32.sqrt()).unwrap(), zero.clone()));
        assert_eq!(state.adadelta().squared_gradient_averages(), &(Array::scalar(0.5f32).unwrap(), zero));
    }

    #[test]
    fn test_adadelta_update_reference_trajectory() {
        const ADADELTA: [[f32; 9]; 4] = [
            [
                -0.00031606978,
                0.0003161883,
                -0.0003162102,
                -0.0003162179,
                0.00031606978,
                -0.0003161883,
                0.0003162102,
                -0.00031622147,
                0.00031622342,
            ],
            [
                0.00020837177,
                -0.00035619488,
                -0.0001482376,
                -0.0002085055,
                -0.0004262734,
                0.0004040255,
                -0.0001482376,
                0.0001737439,
                -0.00023424183,
            ],
            [
                -0.00045743055,
                0.0001792082,
                0.0002637192,
                0.000167109,
                -0.000100704194,
                -0.00043447368,
                -0.00030288156,
                -0.00029732584,
                7.710636e-5,
            ],
            [
                -0.00036296566,
                -0.00025722606,
                0.0003776191,
                -0.00011761893,
                0.00043018776,
                -6.1319195e-5,
                0.0004220881,
                -0.0001725006,
                -0.00021487172,
            ],
        ];

        const ADADELTA_WEIGHT_DECAY: [[f32; 9]; 4] = [
            [
                -0.0021870255,
                0.0022234987,
                -0.0022306286,
                -0.0022327497,
                0.0021870255,
                -0.0022225592,
                0.0022306286,
                -0.0022339632,
                0.0022344773,
            ],
            [
                0.0013219694,
                -0.0024767325,
                -0.0012178723,
                -0.0015679734,
                -0.0029726815,
                0.002865228,
                -0.0008480446,
                0.0011769217,
                -0.0017668443,
            ],
            [
                -0.0031023358,
                0.0014494241,
                0.0017562017,
                0.001173642,
                -0.00067186326,
                -0.0031333168,
                -0.0020338036,
                -0.0021982389,
                0.0005554406,
            ],
            [
                -0.0025440431,
                -0.0018256874,
                0.0026242116,
                -0.0009891967,
                0.0030434926,
                -0.00048345464,
                0.0029825221,
                -0.0013815857,
                -0.001691835,
            ],
        ];

        assert_parity(&parity_updates(&Adadelta::new(0.1)), &ADADELTA);
        assert_parity(
            &parity_updates(
                &Adadelta::new(0.1)
                    .with_rho(0.8)
                    .unwrap()
                    .with_epsilon(1e-4)
                    .unwrap()
                    .with_weight_decay(0.01)
                    .unwrap(),
            ),
            &ADADELTA_WEIGHT_DECAY,
        );
    }
}
