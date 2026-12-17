//! Choose a stochastic gradient descent rule based on the information available at each step.
//!
//! [`Sgd`] follows the current gradient and can carry a running trace of past gradients. [`OptimisticGradientDescent`]
//! uses just the previous gradient to extrapolate the next direction. [`NoisySgd`] adds Gaussian noise before applying
//! the learning rate, so its leaves need the [`Random`] capability.
//!
//! If you also know the current objective value, [`PolyakSgd`] can choose a step size from the gap to a target minimum.
//! Pass that value to [`UpdateArguments::with_value`] on each step. All four rules take a [`Schedule`], which can be an
//! `f64` for a constant rate. For Polyak SGD, this schedule scales the gradient before the step size calculation.

use std::marker::PhantomData;

use ryft_core::{DataType, Parameter, Parameterized, Random};

use crate::macros::parameterized_state;
use crate::{
    AddNoise, AddNoiseState, Optimizer, OptimizerError, OptimizerValue, PolyakVariant, ScaleByOptimisticGradient,
    ScaleByOptimisticGradientState, ScaleByPolyak, ScaleBySchedule, ScaleByScheduleState, Schedule, Trace, TraceState,
    UpdateArguments, validate_finite, validate_floating_point,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State of [`Sgd`] for parameter structure `S`. The schedule always has a step count. Only optimizers with
    /// momentum keep a trace of past gradients.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct SgdState<P, S> with family SgdStateFamily {
        /// One [`Trace`] state when momentum is enabled, otherwise empty.
        momentum: Vec<TraceState<P, S>>,

        /// Step count for [`ScaleBySchedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> SgdState<P, S> {
    /// Returns the [`Trace`] state, or [`None`] when momentum is disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&TraceState<P, S>> {
        self.momentum.first()
    }

    /// Returns the [`ScaleBySchedule`] state used to select the next learning rate.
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
/// Enable momentum with [`Self::with_momentum`] to keep a [`Trace`] of gradients. The trace `mₜ` starts at zero and
/// decays at rate `μ`. Both rules use the same element-wise recurrence.
///
/// ```text
/// mₜ = gₜ + μ · mₜ₋₁
/// uₜ = −ηₜ · mₜ              with heavy ball momentum
/// uₜ = −ηₜ · (gₜ + μ · mₜ)   with Nesterov momentum
/// ```
///
/// Momentum defaults to the heavy ball rule when enabled. [`Self::with_nesterov`] changes how the new trace contributes
/// to the update. [`Self::with_accumulator_data_type`] changes only the storage type of `mₜ`.
///
/// The learning rate scales the trace after it accumulates the current gradient. Changing the rate therefore rescales
/// the contributions of past gradients too. Use a state initialized with the same momentum setting. If only one of the
/// optimizer and its state has momentum, the update returns [`OptimizerError::StructureMismatch`].
///
/// # References
///
///   - Polyak (1964). [Some methods of speeding up the convergence of iteration
///     methods](https://doi.org/10.1016/0041-5553(64)90137-5).
///   - Sutskever et al. (2013). [On the importance of initialization and momentum in deep
///     learning](https://proceedings.mlr.press/v28/sutskever13.html).
#[derive(Clone, Debug)]
pub struct Sgd<Sc: Schedule> {
    /// Trace decay, or [`None`] to follow only the current gradient.
    momentum: Option<f64>,

    /// Whether to use the Nesterov rule when momentum is enabled.
    nesterov: bool,

    /// Trace storage type, or [`None`] to use the default statistic type of each parameter leaf.
    accumulator_data_type: Option<DataType>,

    /// Applies the negative learning rate after any momentum calculation.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Sgd<Sc> {
    /// Creates [`Sgd`] without momentum. Pass an `f64` for a constant learning rate or a [`Schedule`] that varies it by
    /// step.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            momentum: None,
            nesterov: false,
            accumulator_data_type: None,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Enables a gradient trace with decay `momentum`. Each step adds the new gradient to the decayed trace.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `momentum` is not finite.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_finite("momentum", momentum)?;
        self.momentum = Some(momentum);
        Ok(self)
    }

    /// Selects Nesterov momentum when `true` and heavy ball momentum when `false`. Neither takes effect until you call
    /// [`Self::with_momentum`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Sets the storage type of the gradient trace through [`Trace::with_accumulator_data_type`]. This does not enable
    /// momentum on its own.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("accumulator_data_type", data_type)?;
        self.accumulator_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the configured [`Trace`], or [`None`] when momentum is disabled.
    pub fn momentum(&self) -> Option<Trace> {
        // The builders already checked both the decay and the optional storage type.
        self.momentum.map(|momentum| {
            let trace = Trace::new(momentum).unwrap().with_nesterov(self.nesterov);
            match self.accumulator_data_type {
                Some(data_type) => trace.with_accumulator_data_type(data_type).unwrap(),
                None => trace,
            }
        })
    }

    /// Returns whether Nesterov momentum is selected, even if momentum is currently disabled.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Returns the learning rate [`Schedule`] applied after any momentum calculation.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Sgd<Sc> {
    type State<S: Parameterized<P>> = SgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let momentum =
            self.momentum().map(|trace| trace.initialize(parameters)).into_iter().collect::<Result<_, _>>()?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(SgdState { momentum, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let SgdState { momentum: momentum_states, learning_rate } = state;
        let (updates, momentum) = match (self.momentum(), momentum_states.into_iter().next()) {
            (Some(trace), Some(momentum_state)) => {
                let (updates, momentum_state) = trace.update(gradients, momentum_state, parameters, arguments)?;
                (updates, vec![momentum_state])
            }
            (None, None) => (gradients, Vec::new()),
            _ => {
                return Err(OptimizerError::StructureMismatch {
                    message: "the momentum state of `Sgd` does not match its momentum configuration".to_string(),
                });
            }
        };

        let (updates, learning_rate) = self.learning_rate.update(updates, learning_rate, parameters, arguments)?;
        Ok((updates, SgdState { momentum, learning_rate }))
    }
}

parameterized_state! {
    /// State of [`NoisySgd`] for parameter structure `S`. To resume the noise sequence, restore the generator state as
    /// well as both step counts.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct NoisySgdState<P, S> with family NoisySgdStateFamily and marker leaf {
        /// Generator state and step count used by [`AddNoise`].
        noise: AddNoiseState<P>,

        /// Step count for [`ScaleBySchedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> NoisySgdState<P, S> {
    /// Returns the [`AddNoise`] state used to draw and scale the next noise sample.
    #[inline]
    pub fn noise(&self) -> &AddNoiseState<P> {
        &self.noise
    }

    /// Returns the [`ScaleBySchedule`] state used to select the next learning rate.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Noisy SGD adds Gaussian noise to the gradient before scaling it by the learning rate, following
/// [Neelakantan et al. (2015)](https://arxiv.org/abs/1511.06807). Consequently, changing the rate scales both the
/// gradient and the noise.
///
/// At step `t ≥ 1`, each leaf receives independent standard normal samples `ξₜ` with the shape of its gradient `gₜ` at
/// `θₜ₋₁`. The standard deviation `σₜ` depends on the variance scale `ν` and decay exponent `γ`.
///
/// ```text
/// σₜ = √(ν / tᵞ)
/// uₜ = −ηₜ · (gₜ + σₜ · ξₜ)
/// ```
///
/// Pass [`AddNoise`] to [`Self::new`] to specify `ν`, `γ` and the seed. Leaf values must support [`Random`]. A zero
/// variance scale skips sampling and gives the ordinary SGD update, but the generator and step count still advance.
///
/// [`ScaleBySchedule::learning_rate`] evaluates the learning rate [`Schedule`] at `t − 1` and multiplies each noisy
/// gradient by `−ηₜ`. Add the element-wise update to the parameters, giving `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Neelakantan et al. (2015). [Adding Gradient Noise Improves Learning for Very Deep
///     Networks](https://arxiv.org/abs/1511.06807).
#[derive(Clone, Debug)]
pub struct NoisySgd<Sc: Schedule> {
    /// Draws noise for each leaf and adds it to the gradient.
    noise: AddNoise,

    /// Scales the noisy gradients by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> NoisySgd<Sc> {
    /// Creates [`NoisySgd`] with the given rate and noise settings. For example, use `0.1f64` for a constant learning
    /// rate and `AddNoise::new(0.01, 0.55, seed)?` for noise with initial standard deviation `0.1`.
    pub fn new(learning_rate: Sc, noise: AddNoise) -> Self {
        Self { noise, learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Returns the [`AddNoise`] transformation that sets the variance scale, decay exponent, and seed.
    #[inline]
    pub fn noise(&self) -> &AddNoise {
        &self.noise
    }

    /// Returns the learning rate [`Schedule`] applied to the noisy gradients.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue + Random, Sc: Schedule> Optimizer<P> for NoisySgd<Sc> {
    type State<S: Parameterized<P>> = NoisySgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let noise = self.noise.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(NoisySgdState { noise, learning_rate, leaf: PhantomData })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (updates, noise) = self.noise.update(gradients, state.noise, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((updates, NoisySgdState { noise, learning_rate, leaf: PhantomData }))
    }
}

parameterized_state! {
    /// State of [`OptimisticGradientDescent`] for parameter structure `S`. The first step has no previous gradient, so
    /// it needs a separate flag.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct OptimisticGradientDescentState<P, S> with family OptimisticGradientDescentStateFamily {
        /// First-step flag and previous gradients for [`ScaleByOptimisticGradient`].
        optimistic: ScaleByOptimisticGradientState<P, S>,

        /// Step count for [`ScaleBySchedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> OptimisticGradientDescentState<P, S> {
    /// Returns the [`ScaleByOptimisticGradient`] state used to extrapolate the next direction.
    #[inline]
    pub fn optimistic(&self) -> &ScaleByOptimisticGradientState<P, S> {
        &self.optimistic
    }

    /// Returns the [`ScaleBySchedule`] state used to select the next learning rate.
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
/// uₜ = −ηₜ · ((α + β) · gₜ − β · gₜ₋₁)
/// ```
///
/// The first step uses `g₀ = g₁`, so the difference vanishes. With the defaults `α = 1` and `β = 1`, the first step is
/// ordinary SGD. Later steps use the direction `2 · gₜ − gₜ₋₁`. Each call stores the current gradient for the next
/// step. Add the returned update to the parameters, giving `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Mokhtari, Ozdaglar, and Pattathil (2019). [A Unified Analysis of Extra-gradient and Optimistic Gradient Methods
///     for Saddle Point Problems: Proximal Point Approach](https://arxiv.org/abs/1901.08511).
#[derive(Clone, Debug)]
pub struct OptimisticGradientDescent<Sc: Schedule> {
    /// Combines the current gradient with its change since the previous step.
    optimistic: ScaleByOptimisticGradient,

    /// Applies the negative learning rate to the extrapolated direction.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> OptimisticGradientDescent<Sc> {
    /// Creates [`OptimisticGradientDescent`] with `α = β = 1`. Pass an `f64` for a constant learning rate or a
    /// [`Schedule`] that varies it by step.
    pub fn new(learning_rate: Sc) -> Self {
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
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for OptimisticGradientDescent<Sc> {
    type State<S: Parameterized<P>> = OptimisticGradientDescentState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let optimistic = self.optimistic.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(OptimisticGradientDescentState { optimistic, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (updates, optimistic) = self.optimistic.update(gradients, state.optimistic, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((updates, OptimisticGradientDescentState { optimistic, learning_rate }))
    }
}

parameterized_state! {
    /// State of [`PolyakSgd`] for parameter structure `S`. Only the scaling schedule needs a step count. Each update
    /// recomputes the Polyak step size from the objective and gradients.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct PolyakSgdState<P, S> with family PolyakSgdStateFamily and marker leaf {
        /// Step count for the [`ScaleBySchedule`] transformation applied before the Polyak calculation.
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> PolyakSgdState<P, S> {
    /// Returns the [`ScaleBySchedule`] state used to select the next gradient scale.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// SGD with the Polyak step size of [Loizou et al. (2021)](https://arxiv.org/abs/2002.10542). The gap between the
/// current objective and its minimum determines one step size for all leaves.
///
/// At step `t ≥ 1`, supply the gradient `gₜ` and the objective value `f(θₜ₋₁)` at the same parameters. Pass the value
/// as a rank-0 floating-point array through [`UpdateArguments::with_value`]. The update returns
/// [`OptimizerError::MissingArgument`] if [`UpdateArguments`] lacks the value and
/// [`OptimizerError::InvalidConfiguration`] if its rank or data type is wrong.
///
/// [`ScaleBySchedule::learning_rate`] evaluates the scaling [`Schedule`] passed to [`Self::new`] at `t − 1` and
/// multiplies the gradient by `−sₜ`. [`ScaleByPolyak`] then uses the global norm `‖dₜ‖` of this scaled direction across
/// all leaves. Add the resulting update `uₜ` to the parameters.
///
/// ```text
/// dₜ = −sₜ · gₜ
/// γₜ = min((f(θₜ₋₁) − f*) / (‖dₜ‖² + ε), γₘₐₓ)   if ‖dₜ‖² + ε > ε₆₄
/// γₜ = 0                                         otherwise
/// uₜ = γₜ · dₜ
/// ```
///
/// The default [`PolyakVariant::Sps`] uses `f* = 0`, `ε = 0` and `γₘₐₓ = 1`. [`Self::with_minimum_value`] sets the
/// target minimum `f*`, [`Self::with_epsilon`] sets the denominator offset `ε` and [`Self::with_maximum_learning_rate`]
/// caps the step size at `γₘₐₓ`. If the denominator is at most `ε₆₄`, the machine epsilon of `f64`, the step size is
/// zero.
///
/// When the objective falls below `f*`, the default rule can give a negative step size. Pass [`PolyakVariant::SpsPlus`]
/// to [`Self::with_variant`] to clamp the gap to zero in that case.
///
/// Changing the schedule affects the denominator as well as the direction. When the denominator exceeds `ε₆₄`, the full
/// update for [`PolyakVariant::Sps`] is `−min((f(θₜ₋₁) − f*) / (sₜ² · ‖gₜ‖² + ε), γₘₐₓ) · sₜ · gₜ`.
///
/// # References
///
///   - Loizou et al. (2021). [Stochastic Polyak Step-size for SGD: An Adaptive Learning Rate for Fast
///     Convergence](https://arxiv.org/abs/2002.10542).
///   - Berrada, Zisserman, and Kumar (2020). [Training Neural Networks for and by
///     Interpolation](https://arxiv.org/abs/1906.05661).
#[derive(Clone, Debug)]
pub struct PolyakSgd<Sc: Schedule> {
    /// Forms the descent direction before computing its squared norm.
    learning_rate: ScaleBySchedule<Sc>,

    /// Scales the descent direction by the Polyak step size.
    polyak: ScaleByPolyak,
}

impl<Sc: Schedule> PolyakSgd<Sc> {
    /// Creates a new [`PolyakSgd`] with the scaling schedule `scaling`. Use `1.0` to leave the gradient magnitude
    /// unchanged before computing the Polyak step size.
    pub fn new(scaling: Sc) -> Self {
        Self { learning_rate: ScaleBySchedule::learning_rate(scaling), polyak: ScaleByPolyak::new() }
    }

    /// Caps the Polyak step size at `maximum_learning_rate` after accounting for the gradient scale.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is negative or not finite.
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: f64) -> Result<Self, OptimizerError> {
        self.polyak = self.polyak.with_maximum_learning_rate(maximum_learning_rate)?;
        Ok(self)
    }

    /// Sets the target minimum subtracted from the current objective value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_value` is not finite.
    pub fn with_minimum_value(mut self, minimum_value: f64) -> Result<Self, OptimizerError> {
        self.polyak = self.polyak.with_minimum_value(minimum_value)?;
        Ok(self)
    }

    /// Adds `epsilon` to the squared global norm of the scaled gradients in the denominator.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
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
    pub fn scaling(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for PolyakSgd<Sc> {
    type State<S: Parameterized<P>> = PolyakSgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(PolyakSgdState { learning_rate: self.learning_rate.initialize(parameters)?, leaf: PhantomData })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (updates, learning_rate) =
            self.learning_rate.update(gradients, state.learning_rate, parameters, arguments)?;
        let (updates, ()) = self.polyak.update(updates, (), parameters, arguments)?;
        Ok((updates, PolyakSgdState { learning_rate, leaf: PhantomData }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::LinearSchedule;
    use crate::macros::check_optimizer_builders;
    use crate::tests::{
        assert_parity, parity_quadratic_updates, parity_updates, state_paths, vector_updates, vector_updates_with_state,
    };

    use super::*;

    #[test]
    fn test_sgd_new() {
        let optimizer = Sgd::new(0.1f64);
        assert_eq!(optimizer.momentum(), None);
        assert!(!optimizer.nesterov());
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    check_optimizer_builders! {
        let optimizer = Sgd::new(0.1f64);
        test_sgd_with_momentum =>
            assert_eq!(optimizer.with_momentum(0.9).unwrap().momentum(), Some(Trace::new(0.9).unwrap()));
        test_sgd_with_momentum_invalid => assert!(matches!(
            optimizer.with_momentum(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`momentum` must be finite but got `inf`",
        ));
        test_sgd_with_nesterov => assert!(optimizer.with_nesterov(true).nesterov());
    }

    #[test]
    fn test_sgd_with_accumulator_data_type() {
        let optimizer = Sgd::new(0.1)
            .with_momentum(0.9)
            .unwrap()
            .with_nesterov(true)
            .with_accumulator_data_type(DataType::BF16)
            .unwrap();
        assert_eq!(
            optimizer.momentum(),
            Some(Trace::new(0.9).unwrap().with_nesterov(true).with_accumulator_data_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_sgd_initialize() {
        assert_eq!(state_paths(&Sgd::new(0.1f64)), vec!["$.learning_rate.count"]);
        assert_eq!(
            state_paths(&Sgd::new(0.1f64).with_momentum(0.9).unwrap()),
            vec!["$.momentum[0].trace[\"bias\"]", "$.momentum[0].trace[\"weights\"]", "$.learning_rate.count"],
        );
    }

    #[test]
    fn test_sgd_update() {
        let sgd = Sgd::new(LinearSchedule::new(0.5, 0.25, 1).unwrap());
        let gradients: [&[f32]; 2] = [&[2.0], &[1.0]];
        let (updates, state) = vector_updates_with_state(&sgd, &[0.0], &gradients);
        assert_eq!(updates, vec![vec![-1.0], vec![-0.25]]);
        assert!(state.momentum().is_none());
        assert_eq!(state.learning_rate().count(), &Array::scalar(2i32).unwrap());

        // The second learning rate scales the entire trace, including the previous gradient's contribution.
        let optimizer = sgd.clone().with_momentum(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &gradients);
        assert_eq!(updates, vec![vec![-1.0], vec![-0.5]]);
        assert_eq!(state.momentum().unwrap().trace()[0], Array::vector(vec![2f32]).unwrap());

        let optimizer = optimizer.with_nesterov(true);
        assert_eq!(vector_updates(&optimizer, &[0.0], &gradients), vec![vec![-1.5], vec![-0.5]]);
    }

    #[test]
    fn test_sgd_update_mismatched_momentum_state() {
        let sgd = Sgd::new(0.5);
        let optimizer = sgd.clone().with_momentum(0.5).unwrap();
        let parameters = Array::scalar(1f32).unwrap();
        let state = sgd.initialize(&parameters).unwrap();
        assert!(matches!(
            optimizer.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the momentum state of `Sgd` does not match its momentum configuration",
        ));
    }

    #[test]
    fn test_sgd_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.sgd(0.1)`.
        const SGD: [[f32; 9]; 4] = [
            [
                -0.010000001,
                0.020000001,
                -0.030000001,
                -0.040000003,
                0.010000001,
                -0.020000001,
                0.030000001,
                -0.05,
                0.060000002,
            ],
            [
                0.0050000004,
                -0.025,
                -0.010000001,
                -0.020000001,
                -0.030000001,
                0.040000003,
                -0.010000001,
                0.020000001,
                -0.035,
            ],
            [
                -0.030000001,
                0.010000001,
                0.020000001,
                0.015000001,
                -0.0050000004,
                -0.044999998,
                -0.025,
                -0.040000003,
                0.010000001,
            ],
            [
                -0.020000001,
                -0.015000001,
                0.035,
                -0.010000001,
                0.030000001,
                -0.0050000004,
                0.044999998,
                -0.020000001,
                -0.030000001,
            ],
        ];

        // Optax 9ecde04b: `optax.sgd(0.1, momentum=0.9)`.
        const SGD_MOMENTUM: [[f32; 9]; 4] = [
            [
                -0.010000001,
                0.020000001,
                -0.030000001,
                -0.040000003,
                0.010000001,
                -0.020000001,
                0.030000001,
                -0.05,
                0.060000002,
            ],
            [
                -0.0039999997,
                -0.0070000007,
                -0.037,
                -0.056,
                -0.021000002,
                0.022000002,
                0.017000003,
                -0.024999999,
                0.019000003,
            ],
            [-0.0336, 0.0036999993, -0.013300001, -0.0354, -0.0239, -0.025199998, -0.009699999, -0.0625, 0.027100002],
            [-0.05024, -0.011670001, 0.02303, -0.04186, 0.008490003, -0.027679998, 0.03627, -0.07625, -0.00561],
        ];

        // Optax 9ecde04b: `optax.sgd(0.1, momentum=0.9, nesterov=True)`.
        const SGD_NESTEROV: [[f32; 9]; 4] = [
            [-0.019, 0.038, -0.057000007, -0.076, 0.019, -0.038, 0.057000007, -0.095, 0.114000015],
            [
                0.0014000006,
                -0.031300005,
                -0.0433,
                -0.0704,
                -0.048900004,
                0.059800006,
                0.0053000012,
                -0.0024999976,
                -0.017899998,
            ],
            [-0.06024, 0.0133299995, 0.00803, -0.016859999, -0.02651, -0.067679994, -0.03373, -0.09625, 0.034390002],
            [
                -0.065216,
                -0.025503,
                0.055727,
                -0.047673997,
                0.037641004,
                -0.029911999,
                0.077643,
                -0.088625,
                -0.035049003,
            ],
        ];

        assert_parity(&parity_updates(&Sgd::new(0.1)), &SGD);
        assert_parity(&parity_updates(&Sgd::new(0.1).with_momentum(0.9).unwrap()), &SGD_MOMENTUM);
        assert_parity(&parity_updates(&Sgd::new(0.1).with_momentum(0.9).unwrap().with_nesterov(true)), &SGD_NESTEROV);
    }

    #[test]
    fn test_noisy_sgd_new() {
        let optimizer = NoisySgd::new(0.1f64, AddNoise::new(0.01, 0.55, 3).unwrap());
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
    fn test_optimistic_gradient_descent_new() {
        let optimizer = OptimisticGradientDescent::new(0.1);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.optimistic(), &ScaleByOptimisticGradient::new());
    }

    check_optimizer_builders! {
        let optimizer = OptimisticGradientDescent::new(0.1);
        test_optimistic_gradient_descent_with_alpha =>
            assert_eq!(optimizer.with_alpha(0.5).unwrap().optimistic().alpha(), 0.5);
        test_optimistic_gradient_descent_with_alpha_invalid => assert!(matches!(
            optimizer.with_alpha(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`alpha` must be finite but got `NaN`",
        ));
        test_optimistic_gradient_descent_with_beta =>
            assert_eq!(optimizer.with_beta(2.0).unwrap().optimistic().beta(), 2.0);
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
    fn test_optimistic_gradient_descent_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.optimistic_gradient_descent(0.1)`.
        const OPTIMISTIC_GRADIENT_DESCENT: [[f32; 9]; 4] = [
            [
                -0.010000001,
                0.020000001,
                -0.030000001,
                -0.040000003,
                0.010000001,
                -0.020000001,
                0.030000001,
                -0.05,
                0.060000002,
            ],
            [0.020000001, -0.07, 0.010000001, -0.0, -0.07000001, 0.1, -0.05, 0.089999996, -0.13],
            [-0.065000005, 0.044999998, 0.05, 0.05, 0.020000001, -0.13, -0.040000003, -0.1, 0.055000003],
            [-0.01, -0.040000003, 0.05, -0.035000004, 0.065000005, 0.035, 0.115, -0.0, -0.07000001],
        ];

        // Optax 9ecde04b: `optax.optimistic_gradient_descent(0.1, alpha=0.5, beta=0.25)`.
        const OPTIMISTIC_GRADIENT_DESCENT_VARIANT: [[f32; 9]; 4] = [
            [
                -0.0050000004,
                0.010000001,
                -0.015000001,
                -0.020000001,
                0.0050000004,
                -0.010000001,
                0.015000001,
                -0.025,
                0.030000001,
            ],
            [0.00625, -0.02375, -0.0, -0.0050000004, -0.025, 0.035000004, -0.015000001, 0.027500002, -0.04125],
            [
                -0.023750002,
                0.013750001,
                0.017500002,
                0.016250001,
                0.0037500001,
                -0.04375,
                -0.01625,
                -0.035000004,
                0.01625,
            ],
            [-0.0075000003, -0.013750001, 0.02125, -0.01125, 0.023750002, 0.0075, 0.04, -0.0050000004, -0.025],
        ];

        assert_parity(&parity_updates(&OptimisticGradientDescent::new(0.1)), &OPTIMISTIC_GRADIENT_DESCENT);
        assert_parity(
            &parity_updates(&OptimisticGradientDescent::new(0.1).with_alpha(0.5).unwrap().with_beta(0.25).unwrap()),
            &OPTIMISTIC_GRADIENT_DESCENT_VARIANT,
        );
    }

    #[test]
    fn test_polyak_sgd_new() {
        let optimizer = PolyakSgd::new(1.0);
        assert_eq!(optimizer.scaling(), &1.0);
        assert_eq!(optimizer.polyak(), &ScaleByPolyak::new());
    }

    check_optimizer_builders! {
        let optimizer = PolyakSgd::new(1.0);
        test_polyak_sgd_with_maximum_learning_rate =>
            assert_eq!(optimizer.with_maximum_learning_rate(0.5).unwrap().polyak().maximum_learning_rate(), 0.5);
        test_polyak_sgd_with_minimum_value =>
            assert_eq!(optimizer.with_minimum_value(-1.0).unwrap().polyak().minimum_value(), -1.0);
        test_polyak_sgd_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-3).unwrap().polyak().epsilon(), 1e-3);
        test_polyak_sgd_with_variant =>
            assert_eq!(optimizer.with_variant(PolyakVariant::SpsPlus).polyak().variant(), PolyakVariant::SpsPlus);
    }

    #[test]
    fn test_polyak_sgd_initialize() {
        assert_eq!(state_paths(&PolyakSgd::new(1.0)), vec!["$.learning_rate.count"]);
    }

    #[test]
    fn test_polyak_sgd_update() {
        // At both steps, `-[3, 4]` has squared norm `25`, so the objective `5` gives a step size of `0.2`.
        let optimizer = PolyakSgd::new(1.0f64);
        let parameters = vec![Array::vector(vec![0.0f32, 0.0]).unwrap()];
        let gradients = vec![Array::vector(vec![3.0f32, 4.0]).unwrap()];
        let value = Array::scalar(5.0f32).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);
        let state = optimizer.initialize(&parameters).unwrap();

        let expected = vec![Array::vector(vec![0.2f32 * -3.0, 0.2f32 * -4.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, expected);
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, expected);
        assert_eq!(state.learning_rate().count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_polyak_sgd_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.polyak_sgd()` on the parity quadratic.
        const POLYAK_SGD: [[f32; 9]; 4] = [
            [0.12391964, 0.99135715, -0.7435179, -0.0, 0.37175894, 0.2788192, 1.4870358, -0.3097991, 0.18587947],
            [0.10181439, 0.5461299, -0.20830844, -0.0, 0.30544317, 0.1913407, 0.8191948, -0.12873042, 0.05207711],
            [0.08315254, 0.28045136, -0.043816186, -0.0, 0.24945764, 0.1272638, 0.42067704, -0.046591904, 0.010954047],
            [0.06926876, 0.1319759, -0.004738061, -0.0, 0.2078063, 0.08295159, 0.19796385, -0.013481842, 0.0011845477],
        ];

        // Optax 9ecde04b: `optax.polyak_sgd(max_learning_rate=0.5, scaling=0.5, f_min=2.0, eps=1e-3, variant='sps+')`
        // on the parity quadratic.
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
