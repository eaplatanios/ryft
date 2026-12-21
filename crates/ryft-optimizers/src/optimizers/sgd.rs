//! Choose a stochastic gradient descent rule based on the information available at each step.
//!
//! [`Sgd`] follows the current gradient and can use momentum to accumulate past gradients.
//! [`OptimisticGradientDescent`] extrapolates from the current and previous gradients. [`NoisySgd`] adds Gaussian noise
//! before applying the learning rate, so its parameters need the [`Random`] capability.
//!
//! If you also know the current objective value, [`PolyakSgd`] can choose a step size from the gap to a target minimum.
//! Pass that value to [`UpdateArguments::with_value`](crate::UpdateArguments::with_value) on each step. All four
//! rules take a [`Schedule`], which can be an `f64` for a constant rate. For Polyak SGD, this schedule scales the
//! gradient before the step size calculation.

use std::marker::PhantomData;

use ryft_core::{ArrayType, DataType, Parameter, Parameterized, Random, Typed};
use ryft_macros::Parameterized;

use crate::optimizers::take_optional_state;
use crate::{
    AddNoise, AddNoiseState, Momentum, MomentumState, Optimizer, OptimizerError, OptimizerValue, PolyakVariant,
    ScaleByOptimisticGradient, ScaleByOptimisticGradientState, ScaleByPolyak, ScaleBySchedule, ScaleByScheduleState,
    Schedule, UpdateContext, promote_gradients, restore_precision, validate_finite, validate_parameters,
};

/// State of [`Sgd`] for parameters of type `S`. The schedule always has a step count. Enabling momentum adds a gradient
/// accumulator.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct SgdState<P: Parameter, S: Parameterized<P>> {
    /// One [`MomentumState`] when momentum is enabled or an empty vector otherwise.
    momentum: Vec<MomentumState<P, S>>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> SgdState<P, S> {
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

    /// Returns the [`MomentumState`] that accumulates gradients, or [`None`] when momentum is disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&MomentumState<P, S>> {
        self.momentum.first()
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Stochastic gradient descent with optional heavy ball momentum from
/// [Polyak (1964)](https://doi.org/10.1016/0041-5553(64)90137-5) or Nesterov momentum from
/// [Sutskever et al. (2013)](https://proceedings.mlr.press/v28/sutskever13.html).
///
/// At step `t ≥ 1`, supply the gradient `gₜ` at `θₜ₋₁` and add the returned update `uₜ` to get `θₜ = θₜ₋₁ + uₜ`.
/// [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1`. Without momentum this gives
/// `uₜ = −ηₜ · gₜ`.
///
/// With [`Self::with_momentum`] enabled, [`Momentum`] accumulates the gradients with decay `μ`, starting at `m₀ = 0`.
/// Both rules use the same element-wise recurrence.
///
/// ```text
/// mₜ = gₜ + μ · mₜ₋₁
/// uₜ = −ηₜ · mₜ              with heavy ball momentum
/// uₜ = −ηₜ · (gₜ + μ · mₜ)   with Nesterov momentum
/// ```
///
/// Momentum defaults to the heavy ball rule when enabled. [`Self::with_nesterov`] changes how the accumulator
/// contributes to the update. [`Self::with_accumulator_data_type`] changes only the storage type of `mₜ`.
///
/// SGD applies the learning rate after accumulating the current gradient. Changing the rate therefore rescales the
/// contributions of past gradients too. SGD rounds to the gradient data type after applying the rate. If you enable or
/// disable momentum, initialize a matching state. Reusing the old state returns [`OptimizerError::StructureMismatch`].
///
/// # References
///
///   - Polyak (1964).
///     [Some methods of speeding up the convergence of iteration methods](https://doi.org/10.1016/0041-5553(64)90137-5).
///   - Sutskever et al. (2013).
///     [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html).
#[derive(Clone, Debug)]
pub struct Sgd<LearningRate: Schedule> {
    /// Momentum settings, including any Nesterov choice made before enabling momentum.
    momentum: Momentum,

    /// Distinguishes disabled momentum from an explicit zero decay.
    momentum_enabled: bool,

    /// Applies the negative learning rate after any momentum calculation.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Sgd<LearningRate> {
    /// Creates [`Sgd`] without momentum. Pass an `f64` for a constant learning rate or a [`Schedule`] that varies it by
    /// step.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            momentum: Momentum::new(0.0).unwrap(),
            momentum_enabled: false,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Enables momentum. Each step multiplies the accumulator by `momentum` and adds the current gradient.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `momentum` is not finite.
    #[inline]
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_finite("momentum", momentum)?;
        self.momentum = self.momentum.with_decay(momentum)?;
        self.momentum_enabled = true;
        Ok(self)
    }

    /// Selects Nesterov momentum when `true` and heavy ball momentum when `false`. Neither takes effect until you call
    /// [`Self::with_momentum`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.momentum = self.momentum.with_nesterov(nesterov);
        self
    }

    /// Sets the storage type of the gradient accumulator through [`Momentum::with_accumulator_data_type`]. This does
    /// not enable momentum on its own.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.momentum = self.momentum.with_accumulator_data_type(data_type)?;
        Ok(self)
    }

    /// Returns the [`Momentum`] configuration, or [`None`] when momentum is disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&Momentum> {
        self.momentum_enabled.then_some(&self.momentum)
    }

    /// Returns whether Nesterov momentum is selected, even if momentum is currently disabled.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.momentum.nesterov()
    }

    /// Returns the learning rate [`Schedule`] applied after any momentum calculation.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Sgd<LearningRate> {
    type State<S: Parameterized<P>> = SgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let momentum = self.momentum().map(|rule| rule.initialize(parameters)).into_iter().collect::<Result<_, _>>()?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(SgdState { momentum, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let SgdState { mut momentum, learning_rate } = state;

        let transform = take_optional_state(
            self.momentum(),
            &mut momentum,
            "the momentum state of `Sgd` does not match its momentum configuration",
        )?;

        let (updates, data_types) = if let Some((rule, state)) = transform {
            let (gradients, data_types) = promote_gradients(gradients)?;
            let (updates, state) = rule.transform(context, parameters, gradients, state)?;
            momentum.push(state);
            (updates, data_types)
        } else {
            validate_parameters(&gradients, parameters)?;
            (gradients, Vec::new())
        };

        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, learning_rate)?;

        Ok((restore_precision(updates, &data_types)?, SgdState { momentum, learning_rate }))
    }
}

/// State of [`NoisySgd`] for parameters of type `S`. To resume the noise sequence, restore the generator state as
/// well as both step counts.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct NoisySgdState<P: Parameter, S: Parameterized<P>> {
    /// Generator state and step count used by [`AddNoise`].
    noise: AddNoiseState<P>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,

    /// Associates the state with the parameterized structure `S` without storing it.
    structure: PhantomData<fn() -> S>,
}

impl<P: Parameter, S: Parameterized<P>> NoisySgdState<P, S> {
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

    /// Returns the [`AddNoise`] state used to draw and scale the next noise sample.
    #[inline]
    pub fn noise(&self) -> &AddNoiseState<P> {
        &self.noise
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Noisy SGD adds Gaussian noise to the gradient before scaling it by the learning rate, following
/// [Neelakantan et al. (2015)](https://arxiv.org/abs/1511.06807). Consequently, changing the rate scales
/// both the gradient and the noise.
///
/// At step `t ≥ 1`, each parameter receives independent standard normal samples `ξₜ` with the shape of its gradient
/// `gₜ` at `θₜ₋₁`. The standard deviation `σₜ` depends on the variance scale `ν` and decay exponent `γ`.
///
/// ```text
/// σₜ = √(ν / tᵞ)
/// uₜ = −ηₜ · (gₜ + σₜ · ξₜ)
/// ```
///
/// Use [`Self::from_seed`] for the default variance scale and decay exponent, or pass [`AddNoise`] to [`Self::new`] to
/// specify all three settings. Parameters must support [`Random`]. A zero variance scale gives the ordinary SGD update
/// without sampling, and the generator and step count still advance. A non-zero variance scale requires each gradient
/// to have a static shape.
///
/// [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1` and multiplies each noisy
/// gradient by `−ηₜ`. The rule rounds to the gradient data type after this scaling. Add the elementwise update to
/// the parameters, giving `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Neelakantan et al. (2015).
///     [Adding Gradient Noise Improves Learning for Very Deep Networks](https://arxiv.org/abs/1511.06807).
#[derive(Clone, Debug)]
pub struct NoisySgd<LearningRate: Schedule> {
    /// Adds independent noise to each gradient.
    noise: AddNoise,

    /// Scales the noisy gradients by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> NoisySgd<LearningRate> {
    /// Creates [`NoisySgd`] with the given rate and noise settings. For example, use `0.1f64` for a constant learning
    /// rate and `AddNoise::new(0.01, 0.55, seed)?` for noise with initial standard deviation `0.1`.
    #[inline]
    pub fn new(learning_rate: LearningRate, noise: AddNoise) -> Self {
        Self { noise, learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Creates [`NoisySgd`] using [`AddNoise`] with initial variance `0.01`, decay exponent `0.55` and the given seed.
    #[inline]
    pub fn from_seed(learning_rate: LearningRate, seed: u64) -> Self {
        Self::new(learning_rate, AddNoise::new(0.01, 0.55, seed).unwrap())
    }

    /// Returns the [`AddNoise`] transformation that sets the variance scale, decay exponent, and seed.
    #[inline]
    pub fn noise(&self) -> &AddNoise {
        &self.noise
    }

    /// Returns the learning rate [`Schedule`] applied to the noisy gradients.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue + Random, LearningRate: Schedule> Optimizer<P> for NoisySgd<LearningRate> {
    type State<S: Parameterized<P>> = NoisySgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let noise = self.noise.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(NoisySgdState { noise, learning_rate, structure: PhantomData })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, noise) = self.noise.transform(context, parameters, gradients, state.noise)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, NoisySgdState { noise, learning_rate, structure: PhantomData }))
    }
}

/// State of [`OptimisticGradientDescent`] for parameters of type `S`. The first step has no previous gradient,
/// so it needs a separate flag.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct OptimisticGradientDescentState<P: Parameter, S: Parameterized<P>> {
    /// First-step flag and previous gradients for [`ScaleByOptimisticGradient`].
    optimistic: ScaleByOptimisticGradientState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> OptimisticGradientDescentState<P, S> {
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

    /// Returns the [`ScaleByOptimisticGradient`] state used to extrapolate the next direction.
    #[inline]
    pub fn optimistic(&self) -> &ScaleByOptimisticGradientState<P, S> {
        &self.optimistic
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Optimistic gradient descent for min-max problems, following
/// [Mokhtari et al. (2019)](https://arxiv.org/abs/1901.08511). [`ScaleByOptimisticGradient`] combines the current
/// gradient with its change since the previous step.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. The coefficient `α` weights that gradient and `β` weights the
/// difference `gₜ − gₜ₋₁`. [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1` and
/// scales the result element by element.
///
/// ```text
/// uₜ = −ηₜ · (α · gₜ + β · (gₜ − gₜ₋₁))
/// ```
///
/// The first step uses `g₀ = g₁`, so the difference vanishes. With the defaults `α = 1` and `β = 1`, the first step is
/// ordinary SGD. Later steps use the direction `2 · gₜ − gₜ₋₁`. Each call stores the current gradient for the next
/// step. The rule rounds to the gradient data type after applying the learning rate. Add the returned update to the
/// parameters, giving `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Mokhtari, Ozdaglar, and Pattathil (2019).
///     [A Unified Analysis of Extra-gradient and Optimistic Gradient Methods for Saddle Point Problems: Proximal Point Approach](https://arxiv.org/abs/1901.08511).
#[derive(Clone, Debug)]
pub struct OptimisticGradientDescent<LearningRate: Schedule> {
    /// Combines the current gradient with its change since the previous step.
    optimistic: ScaleByOptimisticGradient,

    /// Applies the negative learning rate to the extrapolated direction.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> OptimisticGradientDescent<LearningRate> {
    /// Creates [`OptimisticGradientDescent`] with `α = β = 1`. Pass an `f64` for a constant learning rate or a
    /// [`Schedule`] that varies it by step.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            optimistic: ScaleByOptimisticGradient::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the weight of the current gradient through [`ScaleByOptimisticGradient::with_alpha`]. On the first step
    /// this is the only active coefficient.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `alpha` is not finite.
    #[inline]
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self, OptimizerError> {
        self.optimistic = self.optimistic.with_alpha(alpha)?;
        Ok(self)
    }

    /// Sets the weight of the gradient difference through [`ScaleByOptimisticGradient::with_beta`]. Set it to zero to
    /// turn off extrapolation.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta` is not finite.
    #[inline]
    pub fn with_beta(mut self, beta: f64) -> Result<Self, OptimizerError> {
        self.optimistic = self.optimistic.with_beta(beta)?;
        Ok(self)
    }

    /// Returns the [`ScaleByOptimisticGradient`] transformation with the configured coefficients.
    #[inline]
    pub fn optimistic(&self) -> &ScaleByOptimisticGradient {
        &self.optimistic
    }

    /// Returns the learning rate [`Schedule`] applied after extrapolation.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for OptimisticGradientDescent<LearningRate> {
    type State<S: Parameterized<P>> = OptimisticGradientDescentState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let optimistic = self.optimistic.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(OptimisticGradientDescentState { optimistic, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, optimistic) = self.optimistic.transform(context, parameters, gradients, state.optimistic)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, OptimisticGradientDescentState { optimistic, learning_rate }))
    }
}

/// State of [`PolyakSgd`] for parameters of type `S`. Only the scaling schedule needs a step count. Each update
/// recomputes the Polyak step size from the objective and gradients.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct PolyakSgdState<P: Parameter, S: Parameterized<P>> {
    /// Step count and optional adjustable scale applied before the Polyak calculation.
    scaling: ScaleByScheduleState<P>,

    /// Associates the state with the parameterized structure `S` without storing it.
    structure: PhantomData<fn() -> S>,
}

impl<P: Parameter, S: Parameterized<P>> PolyakSgdState<P, S> {
    /// Sets the gradient scale used before computing the Polyak step size.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the scale is adjustable and `scaling` is a rank-0 signed
    /// floating-point array. See [`AdjustableSchedule`](crate::AdjustableSchedule).
    #[inline]
    pub fn with_scaling(self, scaling: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        Ok(Self { scaling: self.scaling.with_value(scaling)?, ..self })
    }

    /// Returns the [`ScaleBySchedule`] state used to select the next gradient scale.
    #[inline]
    pub fn scaling(&self) -> &ScaleByScheduleState<P> {
        &self.scaling
    }
}

/// SGD with the Polyak step size of [Loizou et al. (2021)](https://arxiv.org/abs/2002.10542). The gap between the
/// current objective and its minimum determines one step size for all parameters.
///
/// At step `t ≥ 1`, supply the gradient `gₜ` and the objective value `f(θₜ₋₁)` at the same parameters.
/// [`UpdateArguments::with_value`](crate::UpdateArguments::with_value) returns [`OptimizerError::InvalidConfiguration`]
/// unless the value is a rank-0 signed floating-point array. The update returns [`OptimizerError::MissingArgument`] if
/// you omit the value.
///
/// [`ScaleBySchedule::learning_rate`] evaluates the scaling [`Schedule`] passed to [`Self::new`] at `t − 1` and
/// multiplies the gradient by `−sₜ`. [`ScaleByPolyak`] then uses the global norm `‖dₜ‖` of this scaled direction across
/// all parameters. The rule rounds to the gradient data type after applying the step size. Add the resulting update
/// `uₜ` to the parameters.
///
/// ```text
/// dₜ = −sₜ · gₜ
/// γₜ = min((f(θₜ₋₁) − f*) / (‖dₜ‖² + ε), γ_max)  if ‖dₜ‖² + ε > ε₆₄
/// γₜ = 0                                         otherwise
/// uₜ = γₜ · dₜ
/// ```
///
/// The default [`PolyakVariant::Sps`] uses `f* = 0`, `ε = 0` and `γ_max = 1`. [`Self::with_minimum_value`] sets the
/// target minimum `f*`, [`Self::with_epsilon`] sets the denominator offset `ε` and [`Self::with_maximum_learning_rate`]
/// caps the step size at `γ_max`. If the denominator is at most `ε₆₄`, the machine epsilon of `f64`, the step size is
/// zero.
///
/// When the objective falls below `f*`, the default rule can give a negative step size. Pass [`PolyakVariant::SpsPlus`]
/// to [`Self::with_variant`] to clamp the gap to zero in that case.
///
/// Changing the schedule affects the denominator as well as the direction. When the denominator exceeds `ε₆₄`, the full
/// update for [`PolyakVariant::Sps`] is `−min((f(θₜ₋₁) − f*) / (sₜ² · ‖gₜ‖² + ε), γ_max) · sₜ · gₜ`.
///
/// # References
///
///   - Loizou et al. (2021).
///     [Stochastic Polyak Step-size for SGD: An Adaptive Learning Rate for Fast Convergence](https://arxiv.org/abs/2002.10542).
///   - Berrada, Zisserman, and Kumar (2020).
///     [Training Neural Networks for and by Interpolation](https://arxiv.org/abs/1906.05661).
#[derive(Clone, Debug)]
pub struct PolyakSgd<Scaling: Schedule> {
    /// Forms the descent direction before computing its squared norm.
    scaling: ScaleBySchedule<Scaling>,

    /// Scales the descent direction by the Polyak step size.
    polyak: ScaleByPolyak,
}

impl<Scaling: Schedule> PolyakSgd<Scaling> {
    /// Creates a new [`PolyakSgd`] with the scaling schedule `scaling`. Use `1.0` to leave the gradient magnitude
    /// unchanged before computing the Polyak step size.
    #[inline]
    pub fn new(scaling: Scaling) -> Self {
        Self { scaling: ScaleBySchedule::learning_rate(scaling), polyak: ScaleByPolyak::new() }
    }

    /// Caps the Polyak step size at `maximum_learning_rate` after accounting for the gradient scale.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is negative or not finite.
    #[inline]
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: f64) -> Result<Self, OptimizerError> {
        self.polyak = self.polyak.with_maximum_learning_rate(maximum_learning_rate)?;
        Ok(self)
    }

    /// Sets the target minimum subtracted from the current objective value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_value` is not finite.
    #[inline]
    pub fn with_minimum_value(mut self, minimum_value: f64) -> Result<Self, OptimizerError> {
        self.polyak = self.polyak.with_minimum_value(minimum_value)?;
        Ok(self)
    }

    /// Adds `epsilon` to the squared global norm of the scaled gradients in the denominator.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.polyak = self.polyak.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Selects how to handle an objective below the target minimum. [`PolyakVariant::SpsPlus`] clamps a negative gap to
    /// zero.
    #[inline]
    pub fn with_variant(mut self, variant: PolyakVariant) -> Self {
        self.polyak = self.polyak.with_variant(variant);
        self
    }

    /// Returns the [`ScaleByPolyak`] settings for computing the step size.
    #[inline]
    pub fn polyak(&self) -> &ScaleByPolyak {
        &self.polyak
    }

    /// Returns the [`Schedule`] applied to gradients before computing the Polyak step size.
    #[inline]
    pub fn scaling(&self) -> &Scaling {
        self.scaling.schedule()
    }
}

impl<P: OptimizerValue, Scaling: Schedule> Optimizer<P> for PolyakSgd<Scaling> {
    type State<S: Parameterized<P>> = PolyakSgdState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(PolyakSgdState { scaling: self.scaling.initialize(parameters)?, structure: PhantomData })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, scaling) = self.scaling.transform(context, parameters, gradients, state.scaling)?;
        let updates = self.polyak.apply_to_validated(updates, context.require_value(&self.polyak)?)?;
        Ok((restore_precision(updates, &data_types)?, PolyakSgdState { scaling, structure: PhantomData }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, f16};

    use crate::optimizers::tests::assert_learning_rate_replacement;
    use crate::tests::{
        assert_parity, parity_quadratic_updates, state_paths, vector_updates, vector_updates_with_state,
    };
    use crate::{AdjustableSchedule, PolynomialSchedule, UpdateArguments};

    use super::*;

    #[test]
    fn test_sgd_state_with_learning_rate() {
        assert_learning_rate_replacement(Sgd::new, SgdState::with_learning_rate);
    }

    #[test]
    fn test_sgd_new() {
        let optimizer = Sgd::new(0.1f64);
        assert_eq!(optimizer.momentum(), None);
        assert!(!optimizer.nesterov());
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_sgd_with_momentum() {
        assert_eq!(Sgd::new(0.1f64).with_momentum(0.9).unwrap().momentum(), Some(&Momentum::new(0.9).unwrap()));
    }

    #[test]
    fn test_sgd_with_momentum_invalid() {
        assert!(matches!(
            Sgd::new(0.1f64).with_momentum(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`momentum` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_sgd_with_nesterov() {
        assert!(Sgd::new(0.1f64).with_nesterov(true).nesterov());
    }

    #[test]
    fn test_sgd_with_accumulator_data_type() {
        let optimizer = Sgd::new(0.1).with_nesterov(true).with_accumulator_data_type(DataType::BF16).unwrap();
        assert_eq!(optimizer.momentum(), None);
        assert_eq!(
            optimizer.with_momentum(0.9).unwrap().momentum(),
            Some(&Momentum::new(0.9).unwrap().with_nesterov(true).with_accumulator_data_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_sgd_initialize() {
        assert_eq!(state_paths(&Sgd::new(0.1f64)), vec!["$.learning_rate.count"]);

        // An explicit zero decay still allocates the momentum accumulator.
        assert_eq!(
            state_paths(&Sgd::new(0.1f64).with_momentum(0.0).unwrap()),
            vec![
                "$.momentum[0].accumulator[\"bias\"]",
                "$.momentum[0].accumulator[\"weights\"]",
                "$.learning_rate.count"
            ],
        );
    }

    #[test]
    fn test_sgd_update() {
        let sgd = Sgd::new(PolynomialSchedule::linear(0.5, 0.25, 1).unwrap());
        let gradients: [&[f32]; 2] = [&[2.0], &[1.0]];
        let (updates, state) = vector_updates_with_state(&sgd, &[0.0], &gradients);
        assert_eq!(updates, vec![vec![-1.0], vec![-0.25]]);
        assert!(state.momentum().is_none());
        assert_eq!(state.learning_rate().count(), &Array::scalar(2i32).unwrap());

        // The second learning rate scales the entire accumulator, including the previous gradient's contribution.
        let optimizer = sgd.clone().with_momentum(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &gradients);
        assert_eq!(updates, vec![vec![-1.0], vec![-0.5]]);
        assert_eq!(state.momentum().unwrap().accumulator()[0], Array::vector(vec![2f32]).unwrap());

        let optimizer = optimizer.with_nesterov(true);
        assert_eq!(vector_updates(&optimizer, &[0.0], &gradients), vec![vec![-1.5], vec![-0.5]]);
    }

    #[test]
    fn test_sgd_update_mismatched_shape_without_momentum() {
        let optimizer = Sgd::new(0.5);
        let parameter = Array::scalar(1f32).unwrap();
        let gradient = Array::vector(vec![1f32]).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert!(matches!(
            optimizer.update(&parameter, gradient, state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the gradient at `$` to have shape `[]` but got `[1]`",
        ));
    }

    #[test]
    fn test_sgd_update_scales_nesterov_before_rounding() {
        let optimizer = Sgd::new(0.5)
            .with_momentum(1.0)
            .unwrap()
            .with_nesterov(true)
            .with_accumulator_data_type(DataType::BF16)
            .unwrap();
        let parameters = Array::scalar(1.0f64).unwrap();
        let gradients = Array::scalar(f16::from_f32(32_768.0)).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();

        // The first Nesterov direction is 65,536, which only fits in f16 after applying the learning rate.
        let (update, state) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-32_768.0)).unwrap());
        let (update, _) = optimizer.update(&parameters, Array::scalar(f16::from_bits(0)).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-16_384.0)).unwrap());
    }

    #[test]
    fn test_sgd_update_mismatched_momentum_state() {
        let sgd = Sgd::new(0.5);
        let optimizer = sgd.clone().with_momentum(0.5).unwrap();
        let parameters = Array::scalar(1f32).unwrap();
        let state = sgd.initialize(&parameters).unwrap();
        assert!(matches!(
            optimizer.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the momentum state of `Sgd` does not match its momentum configuration",
        ));
    }

    #[test]
    fn test_noisy_sgd_state_with_learning_rate() {
        let noise = AddNoise::new(0.01, 0.55, 3).unwrap();
        assert_learning_rate_replacement(|rate| NoisySgd::new(rate, noise.clone()), NoisySgdState::with_learning_rate);
    }

    #[test]
    fn test_noisy_sgd_new() {
        let noise = AddNoise::new(0.02, 0.6, 3).unwrap();
        let optimizer = NoisySgd::new(0.1f64, noise.clone());
        assert_eq!(optimizer.noise(), &noise);
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_noisy_sgd_from_seed() {
        let optimizer = NoisySgd::from_seed(0.1f64, 3);
        assert_eq!(optimizer.noise(), &AddNoise::new(0.01, 0.55, 3).unwrap());
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_noisy_sgd_initialize() {
        let optimizer = NoisySgd::new(0.5f64, AddNoise::new(0.0, 0.55, 3).unwrap());
        assert_eq!(state_paths(&optimizer), vec!["$.noise.count", "$.noise.random_state", "$.learning_rate.count"]);
    }

    #[test]
    fn test_noisy_sgd_update() {
        // The learning rate scales the noise as well as the gradient.
        let noise = AddNoise::new(1.0, 0.55, 3).unwrap();
        let noisy_gradient = vector_updates(&noise, &[0.0], &[&[2.0]])[0][0];
        let optimizer = NoisySgd::new(0.5, noise);
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0]]);
        assert_eq!(updates, vec![vec![-0.5 * noisy_gradient]]);
        assert_eq!(state.noise().count(), state.learning_rate().count());

        // Zero variance gives the same updates as ordinary SGD.
        let optimizer = NoisySgd::new(0.5, AddNoise::new(0.0, 0.55, 3).unwrap());
        assert_eq!(vector_updates(&optimizer, &[0.0], &[&[2.0], &[1.0]]), vec![vec![-1.0], vec![-0.5]]);
    }

    #[test]
    fn test_noisy_sgd_update_scales_before_rounding() {
        let noise = AddNoise::new(2.0f64.powi(32), 0.0, 7).unwrap();
        let parameter = Array::scalar(1.0f32).unwrap();
        let state = noise.initialize(&parameter).unwrap();
        let (sample, _) = noise.update(&parameter, Array::scalar(0.0f32).unwrap(), state).unwrap();
        let sample = sample.elements::<f32>().unwrap()[0];
        let gradient = f16::MAX.to_f32().copysign(sample);
        assert!((gradient + sample).abs() > f16::MAX.to_f32());

        let optimizer = NoisySgd::new(0.125, noise);
        let state = optimizer.initialize(&parameter).unwrap();
        let gradient_array = Array::scalar(f16::from_f32(gradient)).unwrap();
        let (update, _) = optimizer.update(&parameter, gradient_array, state).unwrap();
        let expected = f16::from_f32(-0.125 * (gradient + sample));
        assert!(expected.is_finite());
        assert_eq!(update, Array::scalar(expected).unwrap());
    }

    #[test]
    fn test_optimistic_gradient_descent_state_with_learning_rate() {
        assert_learning_rate_replacement(
            OptimisticGradientDescent::new,
            OptimisticGradientDescentState::with_learning_rate,
        );
    }

    #[test]
    fn test_optimistic_gradient_descent_new() {
        let optimizer = OptimisticGradientDescent::new(0.1);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.optimistic(), &ScaleByOptimisticGradient::new());
    }

    #[test]
    fn test_optimistic_gradient_descent_with_alpha() {
        assert_eq!(OptimisticGradientDescent::new(0.1).with_alpha(0.5).unwrap().optimistic().alpha(), 0.5);
    }

    #[test]
    fn test_optimistic_gradient_descent_with_beta() {
        assert_eq!(OptimisticGradientDescent::new(0.1).with_beta(2.0).unwrap().optimistic().beta(), 2.0);
    }

    #[test]
    fn test_optimistic_gradient_descent_initialize() {
        assert_eq!(
            state_paths(&OptimisticGradientDescent::new(0.5)),
            vec![
                "$.optimistic.initial_step",
                "$.optimistic.previous_gradients[\"bias\"]",
                "$.optimistic.previous_gradients[\"weights\"]",
                "$.learning_rate.count",
            ],
        );
    }

    #[test]
    fn test_optimistic_gradient_descent_update() {
        // The first difference vanishes, giving `0.5 · 2 = 1`. The next direction is `0.5 · 1 + 2 · (1 - 2) = -1.5`.
        // The learning rate multiplies both by `-0.5`.
        let optimizer = OptimisticGradientDescent::new(0.5f64).with_alpha(0.5).unwrap().with_beta(2.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![-0.5], vec![0.75]]);
        assert_eq!(state.optimistic().previous_gradients()[0], Array::vector(vec![1f32]).unwrap());
        assert_eq!(state.learning_rate().count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_optimistic_gradient_descent_update_scales_before_rounding() {
        let optimizer = OptimisticGradientDescent::new(0.5).with_alpha(2.0).unwrap();
        let parameters = Array::scalar(1.0f32).unwrap();
        let gradients = Array::scalar(f16::from_f32(32_768.0)).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (update, _) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-32_768.0)).unwrap());
    }

    #[test]
    fn test_polyak_sgd_state_with_scaling() {
        let optimizer = PolyakSgd::new(AdjustableSchedule::new(1.0).unwrap());
        let parameter = Array::scalar(0f32).unwrap();
        let scale = Array::scalar(2f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap().with_scaling(scale.clone()).unwrap();

        // Scaling the gradient from `4` to `8` gives a step size of `4 / 64` and an update of `−0.5`.
        let value = Array::scalar(4f32).unwrap();
        let arguments = UpdateArguments::new(Array::scalar(4f32).unwrap()).with_value(&value).unwrap();
        let (update, state) = optimizer.update(&parameter, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(-0.5f32).unwrap());
        assert_eq!(state.scaling().value(), Some(&scale));
    }

    #[test]
    fn test_polyak_sgd_new() {
        let optimizer = PolyakSgd::new(1.0);
        assert_eq!(optimizer.scaling(), &1.0);
        assert_eq!(optimizer.polyak(), &ScaleByPolyak::new());
    }

    #[test]
    fn test_polyak_sgd_with_maximum_learning_rate() {
        assert_eq!(PolyakSgd::new(1.0).with_maximum_learning_rate(0.5).unwrap().polyak().maximum_learning_rate(), 0.5);
    }

    #[test]
    fn test_polyak_sgd_with_minimum_value() {
        assert_eq!(PolyakSgd::new(1.0).with_minimum_value(-1.0).unwrap().polyak().minimum_value(), -1.0);
    }

    #[test]
    fn test_polyak_sgd_with_epsilon() {
        assert_eq!(PolyakSgd::new(1.0).with_epsilon(1e-3).unwrap().polyak().epsilon(), 1e-3);
    }

    #[test]
    fn test_polyak_sgd_with_variant() {
        assert_eq!(PolyakSgd::new(1.0).with_variant(PolyakVariant::SpsPlus).polyak().variant(), PolyakVariant::SpsPlus);
    }

    #[test]
    fn test_polyak_sgd_initialize() {
        assert_eq!(state_paths(&PolyakSgd::new(1.0)), vec!["$.scaling.count"]);
    }

    #[test]
    fn test_polyak_sgd_update() {
        // Step one uses the schedule at count `0`. The scaled direction is `−8`, so a gap of `4` gives a Polyak step
        // size of `4 / 64` and an update of `−0.5`.
        let schedule = PolynomialSchedule::linear(2.0, 4.0, 1).unwrap();
        let optimizer = PolyakSgd::new(schedule).with_minimum_value(4.0).unwrap();
        let parameters = Array::scalar(0f32).unwrap();
        let gradients = Array::scalar(4f32).unwrap();
        let value = Array::scalar(8f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();

        let arguments = UpdateArguments::new(gradients).with_value(&value).unwrap();
        let (updates, state) = optimizer.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, Array::scalar(-0.5f32).unwrap());
        assert_eq!(state.scaling().count(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_polyak_sgd_update_keeps_the_scaled_direction_wide() {
        let optimizer = PolyakSgd::new(2.0);
        let parameters = Array::scalar(1.0f32).unwrap();
        let gradients = Array::scalar(f16::from_f32(32_768.0)).unwrap();
        let value = Array::scalar(65_536.0f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let arguments = UpdateArguments::new(gradients).with_value(&value).unwrap();
        let (update, _) = optimizer.update(&parameters, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-1.0)).unwrap());
    }

    #[test]
    fn test_polyak_sgd_update_reference_trajectory() {
        const POLYAK_SGD: [[f32; 9]; 4] = [
            [0.12391964, 0.99135715, -0.7435179, -0.0, 0.37175894, 0.2788192, 1.4870358, -0.3097991, 0.18587947],
            [0.10181439, 0.5461299, -0.20830844, -0.0, 0.30544317, 0.1913407, 0.8191948, -0.12873042, 0.05207711],
            [0.08315254, 0.28045136, -0.043816186, -0.0, 0.24945764, 0.1272638, 0.42067704, -0.046591904, 0.010954047],
            [0.06926876, 0.1319759, -0.004738061, -0.0, 0.2078063, 0.08295159, 0.19796385, -0.013481842, 0.0011845477],
        ];

        const POLYAK_SGD_PLUS: [[f32; 9]; 4] = [
            [0.125, 1.0, -0.75, -0.0, 0.375, 0.28125, 1.5, -0.3125, 0.1875],
            [0.09375, 0.5, -0.1875, -0.0, 0.28125, 0.17578125, 0.75, -0.1171875, 0.046875],
            [0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0],
            [0.0, 0.0, -0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0],
        ];

        assert_parity(&parity_quadratic_updates(&PolyakSgd::new(1.0), 4), &POLYAK_SGD);
        assert_parity(
            &parity_quadratic_updates(
                &PolyakSgd::new(0.5)
                    .with_maximum_learning_rate(0.5)
                    .unwrap()
                    .with_minimum_value(2.0)
                    .unwrap()
                    .with_epsilon(1e-3)
                    .unwrap()
                    .with_variant(PolyakVariant::SpsPlus),
                4,
            ),
            &POLYAK_SGD_PLUS,
        );
    }
}
