//! [`Adam`] averages each gradient element and its square over time. The first average gives a direction and the second
//! sets the scale. [`ScaleByAdam`] corrects both averages for their initial zeros before dividing the first by the
//! square root of the second. The learning rate then scales the result.
//!
//! [`AdamW`] adds decoupled weight decay between normalization and learning rate scaling. With L2 regularization, the
//! penalty enters the gradient and changes both averages. [Decoupled weight decay](https://arxiv.org/abs/1711.05101)
//! leaves the averages alone, so the decay term shrinks each selected parameter by the same fraction. Both optimizers
//! support Nesterov momentum for NAdam and NAdamW.
//!
//! The other variants change which gradients influence a step. [`Amsgrad`] keeps the largest second moment estimate so
//! far, [`Adamax`] tracks a decaying maximum of gradient magnitudes, and [`Yogi`] limits how much the second moment can
//! change. [`Radam`] waits for enough observations before using the second moment to scale updates.
//!
//! [`AdaBelief`] measures how closely the gradient follows its moving average. [`Adan`] tracks the change between
//! consecutive gradients. For min-max problems, [`OptimisticAdam`] extrapolates from successive Adam directions.
//!
//! Each optimizer combines a rescaling from [`adam`](crate::transformations::adam) with a learning rate [`Schedule`].
//! The state keeps the statistics and schedule count under separate checkpoint paths. For example, the first moment for
//! `$.weights` in [`AdamState`] has the path `$.adam.first_moments.weights`.

use ryft_core::{DataType, Parameter, ParameterPath, Parameterized};

use crate::macros::parameterized_state;
use crate::optimizers::OptionalWeightDecay;
use crate::{
    AddDecayedWeights, Optimizer, OptimizerError, OptimizerValue, ScaleByAdam, ScaleByAdamState, ScaleByAdamax,
    ScaleByAdan, ScaleByAdanState, ScaleByAmsgrad, ScaleByAmsgradState, ScaleByBelief, ScaleByOptimisticGradient,
    ScaleByOptimisticGradientState, ScaleByRadam, ScaleBySchedule, ScaleByScheduleState, ScaleByYogi, Schedule,
    UpdateArguments, promote_gradients, restore_precision,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// [`AdamW`] stores two moments per parameter element and separate step counts for bias correction and scheduling.
    /// Decoupled weight decay needs no additional state.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdamWState<P, S> with family AdamWStateFamily {
        /// Uncorrected moments and step count for [`ScaleByAdam`].
        adam: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AdamWState<P, S> {
    /// Returns the uncorrected moments and step count tracked by [`ScaleByAdam`].
    #[inline]
    pub fn adam(&self) -> &ScaleByAdamState<P, S> {
        &self.adam
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// [`Adam`] with decoupled weight decay. The decay term bypasses the moment estimates, so it shrinks each selected
/// parameter by the same fraction even when their gradients differ in scale.
///
/// At step `t ≥ 1`, [`ScaleByAdam`] computes the bias-corrected moments `m̂ₜ` and `v̂ₜ`. [`AddDecayedWeights`] adds `λ`
/// times the parameters `θₜ₋₁` to the normalized direction. [`ScaleBySchedule::learning_rate`] scales both terms by
/// `−ηₜ`, where `ηₜ` is the value of the [`Schedule`] at `t − 1`. The update gives `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// uₜ = −ηₜ · (m̂ₜ / (√(v̂ₜ + ε̄) + ε) + λ · θₜ₋₁)
/// ```
///
/// The default decay rate is `λ = 1e-4` for every leaf. [`Self::with_weight_decay_mask`] restricts decay to selected
/// leaves. All other defaults match Adam, including `ε = 1e-8` outside the square root and `ε̄ = 0` inside.
/// [`Self::with_nesterov`] selects the Nesterov estimate of `m̂ₜ` for NAdamW. [`Self::with_first_moment_data_type`]
/// changes only the storage type of the first moment.
///
/// # References
///
///   - Loshchilov and Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
///   - Dozat (2016). [Incorporating Nesterov Momentum into Adam](https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ).
#[derive(Clone, Debug)]
pub struct AdamW<Sc: Schedule> {
    /// Adam with a weight decay rate set at construction.
    optimizer: Adam<Sc>,
}

impl<Sc: Schedule> AdamW<Sc> {
    /// Creates [`AdamW`] with the given learning rate [`Schedule`] and weight decay of `1e-4`. Pass an `f64` for a
    /// constant learning rate, as in `AdamW::new(1e-3)`.
    pub fn new(learning_rate: Sc) -> Self {
        Self { optimizer: Adam::new(learning_rate).with_weight_decay(1e-4).unwrap() }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
    /// gradients for longer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Stores first moments in `data_type` between steps. By default, `f64` parameters use `f64` storage and others use
    /// `f32`. The second moments and the precision of the current calculation stay unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Enables NAdamW when `nesterov` is `true`. Only the first moment estimate changes.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.optimizer = self.optimizer.with_nesterov(nesterov);
        self
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.optimizer = self.optimizer.with_weight_decay(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to leaves whose [`ParameterPath`] satisfies `mask`. Other leaves still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`].
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.optimizer = self.optimizer.with_weight_decay_mask(mask);
        self
    }

    /// Replaces only the schedule so a Muon fallback can retain its decay mask and momentum settings.
    pub(super) fn with_learning_rate<Learning: Schedule>(self, learning_rate: Learning) -> AdamW<Learning> {
        let Adam { adam, weight_decay, .. } = self.optimizer;
        AdamW { optimizer: Adam { adam, weight_decay, learning_rate: ScaleBySchedule::learning_rate(learning_rate) } }
    }

    /// Returns the [`ScaleByAdam`] configuration for the moments and normalization.
    #[inline]
    pub fn adam(&self) -> &ScaleByAdam {
        self.optimizer.adam()
    }

    /// Returns the [`AddDecayedWeights`] configuration, including the rate and mask.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.optimizer.weight_decay.decay
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.optimizer.learning_rate()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for AdamW<Sc> {
    type State<S: Parameterized<P>> = AdamWState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let AdamState { adam, learning_rate } = self.optimizer.initialize(parameters)?;
        Ok(AdamWState { adam, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let state = AdamState { adam: state.adam, learning_rate: state.learning_rate };
        let (updates, AdamState { adam, learning_rate }) =
            self.optimizer.update(gradients, state, parameters, arguments)?;
        Ok((updates, AdamWState { adam, learning_rate }))
    }
}

parameterized_state! {
    /// [`Adam`] stores two moments per parameter element and separate step counts for bias correction and scheduling.
    /// Enabling decoupled weight decay leaves the state unchanged.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdamState<P, S> with family AdamStateFamily {
        /// Uncorrected moments and step count for [`ScaleByAdam`].
        adam: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AdamState<P, S> {
    /// Returns the uncorrected moments and step count tracked by [`ScaleByAdam`].
    #[inline]
    pub fn adam(&self) -> &ScaleByAdamState<P, S> {
        &self.adam
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Adam divides a moving average of each gradient element by the root mean square of its recent values. The averages
/// start at zero, so [`ScaleByAdam`] corrects their initial bias before dividing. The corrections affect the current
/// update while the state carries the uncorrected averages forward.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. The first and second moments `mₜ` and `vₜ` decay at rates `β₁`
/// and `β₂`. Their corrected estimates are `m̂ₜ` and `v̂ₜ`. Add `uₜ` to the parameters to obtain `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// uₜ = −ηₜ · (m̂ₜ / (√(v̂ₜ + ε̄) + ε) + λ · θₜ₋₁)
/// ```
///
/// By default, `β₁ = 0.9`, `β₂ = 0.999`, and `λ = 0`, so weight decay is off. The stability terms are `ε = 1e-8`
/// outside the square root and `ε̄ = 0` inside. [`Self::with_first_moment_data_type`] selects the storage precision of
/// `mₜ`.
///
/// [`Self::with_nesterov`] enables NAdam by replacing the corrected first moment with a combination of the moving
/// average and the current gradient.
///
/// ```text
/// m̂ₜ = β₁ · mₜ / (1 − β₁ᵗ⁺¹) + (1 − β₁) · gₜ / (1 − β₁ᵗ)
/// ```
///
/// [`Self::with_weight_decay`] enables decoupled weight decay at rate `λ`, giving AdamW or NAdamW.
/// [`AddDecayedWeights`] adds the decay term after normalization on leaves selected by
/// [`Self::with_weight_decay_mask`]. [`ScaleBySchedule::learning_rate`] then multiplies the result by `−ηₜ`, where `ηₜ`
/// is the value of the [`Schedule`] at `t − 1`. [`AdamW`] defaults to a decay rate of `1e-4`.
///
/// # References
///
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
///   - Dozat (2016). [Incorporating Nesterov Momentum into Adam](https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ).
///   - Loshchilov and Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
#[derive(Clone, Debug)]
pub struct Adam<Sc: Schedule> {
    /// Computes the direction from the bias-corrected gradient moments.
    adam: ScaleByAdam,

    /// Adds weight decay after rescaling and before applying the learning rate.
    weight_decay: OptionalWeightDecay,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Adam<Sc> {
    /// Creates [`Adam`] without Nesterov momentum or weight decay. Pass a learning rate [`Schedule`] or an `f64` for a
    /// constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            adam: ScaleByAdam::new(),
            weight_decay: OptionalWeightDecay::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
    /// gradients for longer.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Stores first moments in `data_type` between steps. By default, `f64` parameters use `f64` storage and others use
    /// `f32`. The second moments and the precision of the current calculation stay unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.adam = self.adam.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Enables Nesterov momentum when `nesterov` is `true`, giving NAdam or, with decoupled weight decay, NAdamW.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.adam = self.adam.with_nesterov(nesterov);
        self
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to leaves whose [`ParameterPath`] satisfies `mask`. Other leaves still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`]. You can set the mask before or after
    /// [`Self::with_weight_decay`].
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByAdam`] configuration for the moments and normalization.
    #[inline]
    pub fn adam(&self) -> &ScaleByAdam {
        &self.adam
    }

    /// Returns the [`AddDecayedWeights`] configuration, or [`None`] until [`Self::with_weight_decay`] sets a rate.
    #[inline]
    pub fn weight_decay(&self) -> Option<&AddDecayedWeights> {
        self.weight_decay.transformation()
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Adam<Sc> {
    type State<S: Parameterized<P>> = AdamState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adam = self.adam.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdamState { adam, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, adam) = self.adam.update(gradients, state.adam, parameters, arguments)?;
        let updates = self.weight_decay.apply(updates, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AdamState { adam, learning_rate }))
    }
}

parameterized_state! {
    /// [`Amsgrad`] keeps two moments and a running maximum per parameter element, along with the step counts for bias
    /// correction and scheduling.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AmsgradState<P, S> with family AmsgradStateFamily {
        /// Gradient moments, running maxima, and step count for [`ScaleByAmsgrad`].
        amsgrad: ScaleByAmsgradState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AmsgradState<P, S> {
    /// Returns the gradient moments, running maxima, and step count tracked by [`ScaleByAmsgrad`].
    #[inline]
    pub fn amsgrad(&self) -> &ScaleByAmsgradState<P, S> {
        &self.amsgrad
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// AMSGrad keeps the largest second moment estimate seen for each gradient element, so the denominator never decreases.
/// Storing the running maximum takes one more array per parameter leaf than [`Adam`] uses.
///
/// At step `t ≥ 1`, [`ScaleByAmsgrad`] updates the first and second moments `mₜ` and `vₜ` of the gradient `gₜ` at
/// `θₜ₋₁`. Both moments and the maximum start at zero. The decay rates default to `β₁ = 0.9` and `β₂ = 0.999`. The
/// stability terms default to `ε = 1e-8` outside the square root and `ε̄ = 0` inside.
///
/// ```text
/// mₜ    = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ    = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// m̂ₜ    = mₜ / (1 − β₁ᵗ)
/// v̂ₜ    = vₜ / (1 − β₂ᵗ)
/// v̂ₜᵐᵃˣ = max(v̂ₜ₋₁ᵐᵃˣ, v̂ₜ)
/// uₜ    = −ηₜ · m̂ₜ / (√(v̂ₜᵐᵃˣ + ε̄) + ε)
/// ```
///
/// By default, AMSGrad corrects both moments for initialization bias and takes the maximum over the corrected estimates
/// `v̂ₜ`. Pass `false` to [`Self::with_first_moment_bias_correction`] to use `m̂ₜ = mₜ` and to
/// [`Self::with_second_moment_bias_correction`] to use `v̂ₜ = vₜ`. Disabling both reproduces the uncorrected moments
/// used by Reddi et al. (2018).
///
/// [`ScaleBySchedule::learning_rate`] uses the value `ηₜ` of the [`Schedule`] at `t − 1` to produce the update `uₜ` in
/// `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Reddi, Kale, and Kumar (2018). [On the Convergence of Adam and Beyond](https://arxiv.org/abs/1904.09237).
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
#[derive(Clone, Debug)]
pub struct Amsgrad<Sc: Schedule> {
    /// Uses the largest second moment estimate seen for each element.
    amsgrad: ScaleByAmsgrad,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Amsgrad<Sc> {
    /// Creates [`Amsgrad`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self { amsgrad: ScaleByAmsgrad::new(), learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByAmsgrad::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.amsgrad = self.amsgrad.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
    /// gradients for longer. See [`ScaleByAmsgrad::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.amsgrad = self.amsgrad.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero. See
    /// [`ScaleByAmsgrad::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.amsgrad = self.amsgrad.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment. See [`ScaleByAmsgrad::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.amsgrad = self.amsgrad.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Stores first moments in `data_type` between steps. By default, `f64` parameters use `f64` storage and others use
    /// `f32`. The second moments and the precision of the current calculation stay unchanged. See
    /// [`ScaleByAmsgrad::with_first_moment_data_type`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.amsgrad = self.amsgrad.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Controls whether the numerator corrects for the initial zero first moment. The default is `true`. See
    /// [`ScaleByAmsgrad::with_first_moment_bias_correction`].
    #[inline]
    pub fn with_first_moment_bias_correction(mut self, enabled: bool) -> Self {
        self.amsgrad = self.amsgrad.with_first_moment_bias_correction(enabled);
        self
    }

    /// Controls whether to correct the second moment before taking the running maximum. The default is `true`. See
    /// [`ScaleByAmsgrad::with_second_moment_bias_correction`].
    #[inline]
    pub fn with_second_moment_bias_correction(mut self, enabled: bool) -> Self {
        self.amsgrad = self.amsgrad.with_second_moment_bias_correction(enabled);
        self
    }

    /// Returns the [`ScaleByAmsgrad`] configuration used to rescale gradients.
    #[inline]
    pub fn amsgrad(&self) -> &ScaleByAmsgrad {
        &self.amsgrad
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Amsgrad<Sc> {
    type State<S: Parameterized<P>> = AmsgradState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let amsgrad = self.amsgrad.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AmsgradState { amsgrad, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, amsgrad) = self.amsgrad.update(gradients, state.amsgrad, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AmsgradState { amsgrad, learning_rate }))
    }
}

parameterized_state! {
    /// [`Adamax`] stores the first moment and infinity norm estimate for each parameter element. The norm occupies the
    /// second moment field of [`ScaleByAdamState`]. Weight decay needs no additional state.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdamaxState<P, S> with family AdamaxStateFamily {
        /// First moments, infinity norm estimates, and step count for [`ScaleByAdamax`].
        adamax: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AdamaxState<P, S> {
    /// Returns the first moments, infinity norm estimates, and step count tracked by [`ScaleByAdamax`].
    #[inline]
    pub fn adamax(&self) -> &ScaleByAdamState<P, S> {
        &self.adamax
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Adamax replaces the root mean square in [`Adam`] with an exponentially weighted infinity norm. Each denominator is
/// the larger of the gradient magnitude plus `ε` and the previous denominator times `β₂`.
///
/// At step `t ≥ 1`, [`ScaleByAdamax`] updates the first moment `mₜ` and the norm estimate `vₜ` from the gradient `gₜ`
/// at `θₜ₋₁`. Both start at zero. The defaults are `β₁ = 0.9`, `β₂ = 0.999`, and `ε = 1e-8`. Kingma and Ba (2015) omit
/// `ε` from the maximum. Including it keeps the denominator positive even when all gradients so far have been zero.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = max(|gₜ| + ε, β₂ · vₜ₋₁)
/// uₜ = −ηₜ · ((mₜ / (1 − β₁ᵗ)) / vₜ + λ · θₜ₋₁)
/// ```
///
/// Decoupled weight decay is off by default, so `λ = 0`. Set a rate such as `1e-4` with [`Self::with_weight_decay`] for
/// AdamaxW. [`AddDecayedWeights`] then adds the decay term on leaves selected by [`Self::with_weight_decay_mask`].
/// [`ScaleBySchedule::learning_rate`] uses the value `ηₜ` of the [`Schedule`] at `t − 1` to produce the update `uₜ` in
/// `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
///   - Loshchilov and Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
#[derive(Clone, Debug)]
pub struct Adamax<Sc: Schedule> {
    /// Divides the corrected first moment by the decaying infinity norm estimate.
    adamax: ScaleByAdamax,

    /// Adds weight decay after rescaling and before applying the learning rate.
    weight_decay: OptionalWeightDecay,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Adamax<Sc> {
    /// Creates [`Adamax`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            adamax: ScaleByAdamax::new(),
            weight_decay: OptionalWeightDecay::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByAdamax::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.adamax = self.adamax.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the factor applied to the previous infinity norm estimate before comparing it with the new gradient
    /// magnitude. See [`ScaleByAdamax::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.adamax = self.adamax.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the absolute gradient before taking the maximum. See [`ScaleByAdamax::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adamax = self.adamax.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to leaves whose [`ParameterPath`] satisfies `mask`. Other leaves still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`]. You can set the mask before or after
    /// [`Self::with_weight_decay`].
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByAdamax`] configuration used to rescale gradients.
    #[inline]
    pub fn adamax(&self) -> &ScaleByAdamax {
        &self.adamax
    }

    /// Returns the [`AddDecayedWeights`] configuration, or [`None`] until [`Self::with_weight_decay`] sets a rate.
    #[inline]
    pub fn weight_decay(&self) -> Option<&AddDecayedWeights> {
        self.weight_decay.transformation()
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Adamax<Sc> {
    type State<S: Parameterized<P>> = AdamaxState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adamax = self.adamax.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdamaxState { adamax, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, adamax) = self.adamax.update(gradients, state.adamax, parameters, arguments)?;
        let updates = self.weight_decay.apply(updates, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AdamaxState { adamax, learning_rate }))
    }
}

parameterized_state! {
    /// [`Radam`] stores both moments from the first step onward, including the initial steps that use only the first
    /// moment. The step count determines when adaptive scaling starts.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct RadamState<P, S> with family RadamStateFamily {
        /// Gradient moments and step count for [`ScaleByRadam`].
        radam: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> RadamState<P, S> {
    /// Returns the gradient moments and step count tracked by [`ScaleByRadam`].
    #[inline]
    pub fn radam(&self) -> &ScaleByAdamState<P, S> {
        &self.radam
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// RAdam starts with momentum steps while it collects gradient statistics. As the second moment estimate becomes more
/// reliable, [`ScaleByRadam`] starts dividing by its square root and applies a factor `rₜ` to reduce the variance of
/// the adaptive learning rate.
///
/// At step `t ≥ 1`, `gₜ` is the gradient at `θₜ₋₁`. As in [`Adam`], each element has two moments `mₜ` and `vₜ` that
/// start at zero and decay at rates `β₁` and `β₂`. The estimates `m̂ₜ` and `v̂ₜ` correct for that initialization.
/// [`ScaleBySchedule::learning_rate`] applies the learning rate `ηₜ` from the [`Schedule`] at `t − 1`, to obtain the
/// update `uₜ` in `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// ρ∞ = 2 / (1 − β₂) − 1
/// ρₜ = ρ∞ − 2 · t · β₂ᵗ / (1 − β₂ᵗ)
/// rₜ = √((ρₜ − 4) · (ρₜ − 2) · ρ∞ / ((ρ∞ − 4) · (ρ∞ − 2) · ρₜ))
/// uₜ = −ηₜ · rₜ · m̂ₜ / (√(v̂ₜ + ε̄) + ε)   if ρₜ > 4 and ρₜ ≥ ρ₀
/// uₜ = −ηₜ · m̂ₜ                          otherwise
/// ```
///
/// The scalar `ρₜ` estimates the length of an equivalent simple moving average and approaches `ρ∞`. All elements switch
/// to adaptive scaling together when `ρₜ` reaches the threshold `ρ₀` and exceeds `4`. The second condition keeps `rₜ`
/// well defined even if you lower the threshold.
///
/// The defaults are `β₁ = 0.9`, `β₂ = 0.999`, `ρ₀ = 5`, `ε = 1e-8` outside the square root, and `ε̄ = 0` inside.
/// Nesterov momentum is off by default. [`Self::with_nesterov`] replaces `m̂ₜ` with
/// `β₁ · mₜ / (1 − β₁ᵗ⁺¹) + (1 − β₁) · gₜ / (1 − β₁ᵗ)` in both branches.
///
/// # References
///
///   - Liu et al. (2020). [On the Variance of the Adaptive Learning Rate and Beyond](https://arxiv.org/abs/1908.03265).
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
#[derive(Clone, Debug)]
pub struct Radam<Sc: Schedule> {
    /// Switches from momentum to adaptive scaling once the variance estimate is reliable.
    radam: ScaleByRadam,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Radam<Sc> {
    /// Creates [`Radam`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self { radam: ScaleByRadam::new(), learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByRadam::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.radam = self.radam.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
    /// gradients for longer. See [`ScaleByRadam::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.radam = self.radam.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero. See
    /// [`ScaleByRadam::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.radam = self.radam.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment. See [`ScaleByRadam::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.radam = self.radam.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Sets the minimum effective moving average length for adaptive scaling. [`ScaleByRadam::with_threshold`] still
    /// requires that length to exceed `4`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `threshold` is not finite.
    pub fn with_threshold(mut self, threshold: f64) -> Result<Self, OptimizerError> {
        self.radam = self.radam.with_threshold(threshold)?;
        Ok(self)
    }

    /// Enables the Nesterov first moment estimate both before and after rectification. See
    /// [`ScaleByRadam::with_nesterov`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.radam = self.radam.with_nesterov(nesterov);
        self
    }

    /// Returns the [`ScaleByRadam`] configuration used to rescale gradients.
    #[inline]
    pub fn radam(&self) -> &ScaleByRadam {
        &self.radam
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Radam<Sc> {
    type State<S: Parameterized<P>> = RadamState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let radam = self.radam.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(RadamState { radam, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, radam) = self.radam.update(gradients, state.radam, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, RadamState { radam, learning_rate }))
    }
}

parameterized_state! {
    /// [`Yogi`] keeps two moments per parameter element and separate step counts for bias correction and scheduling.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct YogiState<P, S> with family YogiStateFamily {
        /// Gradient moments and step count for [`ScaleByYogi`].
        yogi: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> YogiState<P, S> {
    /// Returns the gradient moments and step count tracked by [`ScaleByYogi`].
    #[inline]
    pub fn yogi(&self) -> &ScaleByAdamState<P, S> {
        &self.yogi
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Yogi limits how much each second moment can change in a single step. The sign of the difference between the previous
/// estimate and the current squared gradient determines whether to increase or decrease it. The change is at most
/// `(1 − β₂) · gₜ²`, so a zero gradient leaves the stored second moment unchanged.
///
/// At step `t ≥ 1`, [`ScaleByYogi`] uses the gradient `gₜ` at `θₜ₋₁` to update the first moment `mₜ` and the second
/// moment `vₜ` element by element. As in [`Adam`], `m̂ₜ` and `v̂ₜ` correct for initialization bias.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = vₜ₋₁ − (1 − β₂) · sign(vₜ₋₁ − gₜ²) · gₜ²
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// uₜ = −ηₜ · m̂ₜ / (√(v̂ₜ + ε̄) + ε)
/// ```
///
/// The first moment starts at zero and decays at rate `β₁ = 0.9` by default. The second starts at `v₀ = 1e-6` and uses
/// `β₂ = 0.999`. The stability terms default to `ε = 1e-3` outside the square root and `ε̄ = 0` inside.
///
/// [`ScaleBySchedule::learning_rate`] uses the value `ηₜ` of the [`Schedule`] at `t − 1` to produce the update `uₜ` in
/// `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Zaheer et al. (2018). [Adaptive Methods for Nonconvex
///     Optimization](https://proceedings.neurips.cc/paper/2018/hash/90365351ccc7437a1309dc64e4db32a3-Abstract.html).
#[derive(Clone, Debug)]
pub struct Yogi<Sc: Schedule> {
    /// Limits changes to the second moment before normalizing the first moment.
    yogi: ScaleByYogi,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Yogi<Sc> {
    /// Creates [`Yogi`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self { yogi: ScaleByYogi::new(), learning_rate: ScaleBySchedule::learning_rate(learning_rate) }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByYogi::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.yogi = self.yogi.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the size of each additive change to the second moment. A larger `beta2` reduces the change. See
    /// [`ScaleByYogi::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.yogi = self.yogi.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero. See
    /// [`ScaleByYogi::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.yogi = self.yogi.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment. See [`ScaleByYogi::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.yogi = self.yogi.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Sets the starting value of every second moment. The first moments still start at zero. See
    /// [`ScaleByYogi::with_initial_accumulator_value`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `initial_accumulator_value` is negative or not finite.
    pub fn with_initial_accumulator_value(mut self, initial_accumulator_value: f64) -> Result<Self, OptimizerError> {
        self.yogi = self.yogi.with_initial_accumulator_value(initial_accumulator_value)?;
        Ok(self)
    }

    /// Returns the [`ScaleByYogi`] configuration used to rescale gradients.
    #[inline]
    pub fn yogi(&self) -> &ScaleByYogi {
        &self.yogi
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Yogi<Sc> {
    type State<S: Parameterized<P>> = YogiState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let yogi = self.yogi.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(YogiState { yogi, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, yogi) = self.yogi.update(gradients, state.yogi, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, YogiState { yogi, learning_rate }))
    }
}

parameterized_state! {
    /// [`AdaBelief`] keeps the gradient mean and mean squared prediction error for each parameter element. Weight decay
    /// needs no additional state.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdaBeliefState<P, S> with family AdaBeliefStateFamily {
        /// Gradient means, mean squared errors, and step count for [`ScaleByBelief`].
        belief: ScaleByAdamState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AdaBeliefState<P, S> {
    /// Returns the gradient means, mean squared prediction errors, and step count tracked by [`ScaleByBelief`].
    #[inline]
    pub fn belief(&self) -> &ScaleByAdamState<P, S> {
        &self.belief
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// AdaBelief measures how closely each gradient follows its moving average. A gradient near that average contributes
/// little to the denominator, so a consistent direction can produce a larger step than it would with [`Adam`].
///
/// At step `t ≥ 1`, [`ScaleByBelief`] first updates the mean `mₜ` with the gradient `gₜ` at `θₜ₋₁`. It then updates the
/// mean squared prediction error `sₜ` using the new mean. Both averages start at zero and decay at rates `β₁` and `β₂`.
/// The estimates `m̂ₜ` and `ŝₜ` correct for initialization bias.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// sₜ = β₂ · sₜ₋₁ + (1 − β₂) · (gₜ − mₜ)² + ε̄
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// ŝₜ = sₜ / (1 − β₂ᵗ)
/// uₜ = −ηₜ · (m̂ₜ / (√ŝₜ + ε) + λ · θₜ₋₁)
/// ```
///
/// The defaults are `β₁ = 0.9`, `β₂ = 0.999`, and `ε = ε̄ = 1e-16`. The stability term `ε̄` accumulates in the stored
/// `sₜ`. Only `ε` goes outside the square root. To stabilize just the denominator, set `ε̄ = 0` and use a positive `ε`
/// such as `1e-8`.
///
/// Nesterov momentum and weight decay are off by default, so `λ = 0`. [`Self::with_nesterov`] replaces `m̂ₜ` with
/// `β₁ · mₜ / (1 − β₁ᵗ⁺¹) + (1 − β₁) · gₜ / (1 − β₁ᵗ)`. [`Self::with_weight_decay`] enables [`AddDecayedWeights`] at
/// rate `λ` on leaves selected by [`Self::with_weight_decay_mask`].
///
/// [`ScaleBySchedule::learning_rate`] multiplies both terms by `−ηₜ`, where `ηₜ` is the value of the [`Schedule`] at
/// `t − 1`. The resulting update gives `θₜ = θₜ₋₁ + uₜ`.
///
/// # References
///
///   - Zhuang et al. (2020). [AdaBelief Optimizer: Adapting Stepsizes by the Belief in Observed
///     Gradients](https://arxiv.org/abs/2010.07468).
#[derive(Clone, Debug)]
pub struct AdaBelief<Sc: Schedule> {
    /// Normalizes the gradient mean using the size of recent prediction errors.
    belief: ScaleByBelief,

    /// Adds weight decay after rescaling and before applying the learning rate.
    weight_decay: OptionalWeightDecay,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> AdaBelief<Sc> {
    /// Creates [`AdaBelief`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            belief: ScaleByBelief::new(),
            weight_decay: OptionalWeightDecay::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByBelief::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.belief = self.belief.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared prediction errors. See [`ScaleByBelief::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.belief = self.belief.with_beta2(beta2)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero. See
    /// [`ScaleByBelief::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.belief = self.belief.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` to the moving average of squared prediction errors at every step. The term accumulates in
    /// the state before bias correction. See [`ScaleByBelief::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.belief = self.belief.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Uses the Nesterov estimate in the numerator when `nesterov` is `true`. The prediction error still uses the
    /// ordinary moving average. See [`ScaleByBelief::with_nesterov`].
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.belief = self.belief.with_nesterov(nesterov);
        self
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to leaves whose [`ParameterPath`] satisfies `mask`. Other leaves still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`]. You can set the mask before or after
    /// [`Self::with_weight_decay`].
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByBelief`] configuration used to rescale gradients.
    #[inline]
    pub fn belief(&self) -> &ScaleByBelief {
        &self.belief
    }

    /// Returns the [`AddDecayedWeights`] configuration, or [`None`] until [`Self::with_weight_decay`] sets a rate.
    #[inline]
    pub fn weight_decay(&self) -> Option<&AddDecayedWeights> {
        self.weight_decay.transformation()
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for AdaBelief<Sc> {
    type State<S: Parameterized<P>> = AdaBeliefState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let belief = self.belief.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdaBeliefState { belief, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, belief) = self.belief.update(gradients, state.belief, parameters, arguments)?;
        let updates = self.weight_decay.apply(updates, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AdaBeliefState { belief, learning_rate }))
    }
}

parameterized_state! {
    /// [`Adan`] stores the previous gradient alongside three moving averages for each parameter element. Weight decay
    /// needs no additional state.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdanState<P, S> with family AdanStateFamily {
        /// Gradient history, moving averages, and step count for [`ScaleByAdan`].
        adan: ScaleByAdanState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> AdanState<P, S> {
    /// Returns the previous gradients, moving averages, and step count tracked by [`ScaleByAdan`].
    #[inline]
    pub fn adan(&self) -> &ScaleByAdanState<P, S> {
        &self.adan
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Adan uses changes between successive gradients to estimate Nesterov momentum without evaluating a gradient at an
/// extrapolated point. It keeps the previous gradient and three moving averages for each parameter element.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. [`ScaleByAdan`] averages the gradient in `mₜ`, the gradient
/// difference `dₜ` in `vₜ`, and the squared corrected gradient in `nₜ`. The first difference is `d₁ = 0`. The averages
/// start at zero and decay at rates `β₁`, `β₂`, and `β₃`, respectively. The estimates `m̂ₜ`, `v̂ₜ`, and `n̂ₜ` correct
/// for initialization bias.
///
/// ```text
/// dₜ = gₜ − gₜ₋₁
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · dₜ
/// nₜ = β₃ · nₜ₋₁ + (1 − β₃) · (gₜ + (1 − β₂) · dₜ)²
/// m̂ₜ = mₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// n̂ₜ = nₜ / (1 − β₃ᵗ)
/// uₜ = −ηₜ · ((m̂ₜ + (1 − β₂) · v̂ₜ) / (√(n̂ₜ + ε̄) + ε) + λ · θₜ₋₁)
/// ```
///
/// The difference enters the squared term and the numerator with Optax's coefficient `1 − β₂`. The paper and
/// the authors' implementation use `β₂` for those terms. See [`ScaleByAdan`] for the equations and source links.
///
///
/// The defaults are `β₁ = 0.98`, `β₂ = 0.92`, and `β₃ = 0.99`. Both stability terms default to `1e-8`, with `ε̄` inside
/// the square root and `ε` outside. The standalone [`ScaleByAdan::new`] defaults to `ε̄ = 0`.
///
/// [`AddDecayedWeights`] adds decoupled weight decay at rate `λ` on leaves selected by
/// [`Self::with_weight_decay_mask`]. The default is `λ = 0`. [`ScaleBySchedule::learning_rate`] applies the learning
/// rate `ηₜ` from the [`Schedule`] at `t − 1`, giving `θₜ = θₜ₋₁ + uₜ`. Ryft does not support the variant that
/// initializes the moments from the first gradient and applies proximal weight decay by dividing by `1 + λ · ηₜ`.
///
/// # References
///
///   - Xie et al. (2022). [Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep
///     Models](https://arxiv.org/abs/2208.06677).
#[derive(Clone, Debug)]
pub struct Adan<Sc: Schedule> {
    /// Combines the gradient and its change since the previous step.
    adan: ScaleByAdan,

    /// Adds weight decay after rescaling and before applying the learning rate.
    weight_decay: AddDecayedWeights,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Adan<Sc> {
    /// Creates [`Adan`] with the given learning rate [`Schedule`]. Pass an `f64` for a constant rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            adan: ScaleByAdan::new().with_epsilon_root(1e-8).unwrap(),
            weight_decay: AddDecayedWeights::new(0.0).unwrap(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence. See
    /// [`ScaleByAdan::with_beta1`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.adan = self.adan.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of gradient differences. The factor `1 − beta2` also weights the difference
    /// in the corrected gradient and update. See [`ScaleByAdan::with_beta2`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        self.adan = self.adan.with_beta2(beta2)?;
        Ok(self)
    }

    /// Sets the decay of the moving average of squared corrected gradients used in the denominator. See
    /// [`ScaleByAdan::with_beta3`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta3` is not in `[0, 1)`.
    pub fn with_beta3(mut self, beta3: f64) -> Result<Self, OptimizerError> {
        self.adan = self.adan.with_beta3(beta3)?;
        Ok(self)
    }

    /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero. See
    /// [`ScaleByAdan::with_epsilon`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.adan = self.adan.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
    /// finite at a zero second moment. See [`ScaleByAdan::with_epsilon_root`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
    pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, OptimizerError> {
        self.adan = self.adan.with_epsilon_root(epsilon_root)?;
        Ok(self)
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay only to leaves whose [`ParameterPath`] satisfies `mask`. Other leaves still receive
    /// gradient updates. See [`AddDecayedWeights::with_mask`].
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByAdan`] configuration used to rescale gradients.
    #[inline]
    pub fn adan(&self) -> &ScaleByAdan {
        &self.adan
    }

    /// Returns the [`AddDecayedWeights`] configuration, including the rate and mask.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Adan<Sc> {
    type State<S: Parameterized<P>> = AdanState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adan = self.adan.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(AdanState { adan, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (mut updates, adan) = self.adan.update(gradients, state.adan, parameters, arguments)?;
        if self.weight_decay.rate() != 0.0 {
            (updates, ()) = self.weight_decay.update(updates, (), parameters, arguments)?;
        }
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AdanState { adan, learning_rate }))
    }
}

parameterized_state! {
    /// [`OptimisticAdam`] keeps the previous Adam direction for extrapolation alongside the moments and the step counts
    /// for bias correction and scheduling.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct OptimisticAdamState<P, S> with family OptimisticAdamStateFamily {
        /// Uncorrected moments and step count for [`ScaleByAdam`].
        adam: ScaleByAdamState<P, S>,

        /// Previous Adam direction and first-step flag for [`ScaleByOptimisticGradient`].
        optimistic: ScaleByOptimisticGradientState<P, S>,

        /// Step count for the learning rate [`Schedule`].
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> OptimisticAdamState<P, S> {
    /// Returns the uncorrected moments and step count tracked by [`ScaleByAdam`].
    #[inline]
    pub fn adam(&self) -> &ScaleByAdamState<P, S> {
        &self.adam
    }

    /// Returns the [`ScaleByOptimisticGradient`] state with the previous unscaled Adam direction.
    #[inline]
    pub fn optimistic(&self) -> &ScaleByOptimisticGradientState<P, S> {
        &self.optimistic
    }

    /// Returns the [`ScaleBySchedule`] state. Its count selects the learning rate for the next step.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Optimistic Adam extrapolates from successive Adam directions for min-max problems such as training generative
/// adversarial networks. [`ScaleByOptimisticGradient`] adds a multiple `β` of the change in direction to `α` times the
/// current direction. The first step uses `a₀ = a₁`, so the extrapolation term starts at zero.
///
/// At step `t ≥ 1`, [`ScaleByAdam`] updates the first and second moments `mₜ` and `vₜ` of the gradient `gₜ` at `θₜ₋₁`.
/// Both start at zero and decay at rates `β₁` and `β₂`. By default, the direction `aₜ` uses the Nesterov estimate `m̂ₜ`
/// and the bias-corrected second moment `v̂ₜ`.
///
/// ```text
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · gₜ
/// vₜ = β₂ · vₜ₋₁ + (1 − β₂) · gₜ²
/// m̂ₜ = β₁ · mₜ / (1 − β₁ᵗ⁺¹) + (1 − β₁) · gₜ / (1 − β₁ᵗ)
/// v̂ₜ = vₜ / (1 − β₂ᵗ)
/// aₜ = m̂ₜ / (√(v̂ₜ + ε̄) + ε)
/// uₜ = −ηₜ · (α · aₜ + β · (aₜ − aₜ₋₁))
/// ```
///
/// [`ScaleBySchedule::learning_rate`] applies the learning rate `ηₜ` from the [`Schedule`] at `t − 1` after
/// extrapolation, giving `θₜ = θₜ₋₁ + uₜ`. A change in learning rate therefore scales both directions together and
/// leaves the optimism coefficient `β` unchanged.
///
/// The defaults are `α = β = 1`, `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8` outside the square root, and `ε̄ = 0` inside.
/// To change the decay rates while keeping Nesterov momentum, start from `optimizer.adam().clone()` and pass the
/// adjusted configuration to [`Self::with_adam`]. Passing [`ScaleByAdam::new`] gives `m̂ₜ = mₜ / (1 − β₁ᵗ)`.
///
/// # References
///
///   - Daskalakis et al. (2017). [Training GANs with Optimism](https://arxiv.org/abs/1711.00141).
///   - Mokhtari, Ozdaglar, and Pattathil (2019). [A Unified Analysis of Extra-gradient and Optimistic Gradient Methods
///     for Saddle Point Problems: Proximal Point Approach](https://arxiv.org/abs/1901.08511).
///   - Kingma and Ba (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980).
#[derive(Clone, Debug)]
pub struct OptimisticAdam<Sc: Schedule> {
    /// Computes the direction to extrapolate before learning rate scaling.
    adam: ScaleByAdam,

    /// Extrapolates from the difference between successive Adam directions.
    optimistic: ScaleByOptimisticGradient,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> OptimisticAdam<Sc> {
    /// Creates [`OptimisticAdam`] with Nesterov momentum. Pass a [`Schedule`] or an `f64` for a constant learning rate.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            adam: ScaleByAdam::new().with_nesterov(true),
            optimistic: ScaleByOptimisticGradient::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Replaces the entire Adam configuration. [`ScaleByAdam::new`] disables Nesterov momentum. To adjust one setting,
    /// start from `optimizer.adam().clone()`.
    #[inline]
    pub fn with_adam(mut self, adam: ScaleByAdam) -> Self {
        self.adam = adam;
        self
    }

    /// Sets the weight of the current Adam direction. On the first step this is the only term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `alpha` is not finite.
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self, OptimizerError> {
        self.optimistic = self.optimistic.with_alpha(alpha)?;
        Ok(self)
    }

    /// Weights the change in Adam direction by `beta`. Zero disables extrapolation.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta` is not finite.
    pub fn with_beta(mut self, beta: f64) -> Result<Self, OptimizerError> {
        self.optimistic = self.optimistic.with_beta(beta)?;
        Ok(self)
    }

    /// Returns the [`ScaleByAdam`] configuration used before extrapolation.
    #[inline]
    pub fn adam(&self) -> &ScaleByAdam {
        &self.adam
    }

    /// Returns the [`ScaleByOptimisticGradient`] settings for extrapolation.
    #[inline]
    pub fn optimistic(&self) -> &ScaleByOptimisticGradient {
        &self.optimistic
    }

    /// Returns the learning rate [`Schedule`], which starts at step zero.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for OptimisticAdam<Sc> {
    type State<S: Parameterized<P>> = OptimisticAdamState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let adam = self.adam.initialize(parameters)?;
        let optimistic = self.optimistic.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(OptimisticAdamState { adam, optimistic, learning_rate })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, adam) = self.adam.update(gradients, state.adam, parameters, arguments)?;
        let (updates, optimistic) = self.optimistic.update(updates, state.optimistic, parameters, arguments)?;
        let (updates, learning_rate) =
            self.learning_rate.update(updates, state.learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, OptimisticAdamState { adam, optimistic, learning_rate }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ProgramError, Typed, bf16, trace};

    use crate::macros::check_optimizer_builders;
    use crate::optimizers::tests::assert_non_root_decay;
    use crate::tests::{
        assert_parity, assert_parity_with_tolerance, parity_updates, state_paths, vector_updates,
        vector_updates_with_state,
    };
    use crate::{LinearSchedule, apply_updates};

    use super::*;

    const ROUNDING_LEARNING_RATE: f64 = 0.083;

    /// At [`ROUNDING_LEARNING_RATE`], premature rounding changes the second update for each rule under test. Compare
    /// two leaves whose gradients have the same values in different precisions.
    fn assert_rounds_once(optimizer: &impl Optimizer<Array>) {
        let parameter = Array::scalar(0f32).unwrap();
        let parameters = (parameter.clone(), parameter);
        let state = optimizer.initialize(&parameters).unwrap();
        let arguments = UpdateArguments::new();
        let first = (Array::scalar(1f32).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap());
        let second = (Array::scalar(-1.625f32).unwrap(), Array::scalar(bf16::from_f32(-1.625)).unwrap());
        let (_, state) = optimizer.update(first, state, &parameters, &arguments).unwrap();
        let ((wide, narrow), _) = optimizer.update(second, state, &parameters, &arguments).unwrap();

        assert_eq!(narrow, Array::scalar(bf16::from_f32(wide.elements::<f32>().unwrap()[0])).unwrap());
    }

    #[test]
    fn test_adamw_new() {
        let optimizer = AdamW::new(0.1f64);
        assert_eq!(optimizer.adam(), &ScaleByAdam::new());
        assert_eq!(optimizer.weight_decay().rate(), 1e-4);
        assert!(optimizer.weight_decay().decays(&ParameterPath::root()));
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    check_optimizer_builders! {
        let optimizer = AdamW::new(0.1);
        test_adamw_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().adam().beta1(), 0.5);
        test_adamw_with_beta2 => assert_eq!(optimizer.with_beta2(0.5).unwrap().adam().beta2(), 0.5);
        test_adamw_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-6).unwrap().adam().epsilon(), 1e-6);
        test_adamw_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().adam().epsilon_root(), 1e-3);
        test_adamw_with_first_moment_data_type => assert_eq!(
            optimizer.with_first_moment_data_type(DataType::F64).unwrap().adam().first_moment_data_type(),
            Some(DataType::F64),
        );
        test_adamw_with_nesterov => assert!(optimizer.with_nesterov(true).adam().nesterov());
        test_adamw_with_weight_decay =>
            assert_eq!(optimizer.with_weight_decay(0.5).unwrap().weight_decay().rate(), 0.5);
    }

    #[test]
    fn test_adamw_with_weight_decay_mask() {
        let optimizer = AdamW::new(0.1f64).with_weight_decay_mask(|path| !path.is_root());
        assert!(!optimizer.weight_decay().decays(&ParameterPath::root()));
        assert_eq!(optimizer.weight_decay().rate(), 1e-4);
    }

    #[test]
    fn test_adamw_with_learning_rate() {
        let schedule = LinearSchedule::new(0.1, 0.0, 10).unwrap();
        let optimizer = AdamW::new(0.5)
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| !path.is_root())
            .with_nesterov(true)
            .with_learning_rate(schedule.clone());
        assert_eq!(optimizer.learning_rate(), &schedule);
        assert!(optimizer.adam().nesterov());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_adamw_initialize() {
        assert_eq!(state_paths(&AdamW::new(0.1)), state_paths(&Adam::new(0.1)));
    }

    #[test]
    fn test_adamw_update() {
        // The default decay contributes even when the gradient is zero.
        assert_eq!(vector_updates(&AdamW::new(0.5), &[2.0], &[&[0.0]]), vec![vec![-1e-4]]);
    }

    #[test]
    fn test_adamw_update_staged() {
        // Interpreting the traced program must reproduce the eager update exactly.
        let optimizer = AdamW::new(0.1f64).with_weight_decay(0.5).unwrap();
        let mut parameters =
            vec![Array::vector(vec![1.0f32, -2.0]).unwrap(), Array::scalar(bf16::from_f32(3.0)).unwrap()];
        let gradients = vec![Array::vector(vec![0.5f32, -1.0]).unwrap(), Array::scalar(bf16::from_f32(2.0)).unwrap()];
        let mut state = optimizer.initialize(&parameters).unwrap();

        let initial_signature = state
            .named_parameters()
            .map(|(path, value)| (path, value.r#type().into_owned()))
            .collect::<Vec<_>>();

        let (_, program) = trace(
            |(gradients, state, parameters)| {
                optimizer
                    .update(gradients, state, &parameters, &UpdateArguments::new())
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
            },
            (gradients.clone(), state.clone(), parameters.clone()),
        )
        .unwrap();

        for _ in 0..2 {
            let staged = program.interpret((gradients.clone(), state.clone(), parameters.clone())).unwrap();
            let eager = optimizer.update(gradients.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
            assert_eq!(staged, eager);
            let (updates, next_state) = staged;
            assert_eq!(
                next_state
                    .named_parameters()
                    .map(|(path, value)| (path, value.r#type().into_owned()))
                    .collect::<Vec<_>>(),
                initial_signature,
            );

            parameters = apply_updates(parameters, updates).unwrap();
            state = next_state;
        }
    }

    #[test]
    fn test_adamw_update_reference_trajectory() {
        // Optax 9ecde04b:
        // `optax.adamw(0.1, b1=0.8, b2=0.99, eps=1e-6, eps_root=1e-8, weight_decay=0.05, nesterov=True)`.
        const ADAMW_NESTEROV: [[f32; 9]; 4] = [
            [
                -0.14694288,
                0.14944366,
                -0.1544439,
                -0.14944403,
                0.14694288,
                -0.14569366,
                0.1544439,
                -0.15194412,
                0.14069414,
            ],
            [
                0.020963354,
                -0.07009123,
                -0.0840765,
                -0.093437634,
                -0.104813755,
                0.0944913,
                0.004901739,
                0.0052401903,
                -0.03540172,
            ],
            [
                -0.11544323,
                0.029719232,
                0.020155348,
                -0.0076941266,
                -0.0419479,
                -0.07029202,
                -0.05093959,
                -0.088360146,
                0.019568393,
            ],
            [
                -0.094794735,
                -0.039820317,
                0.06444699,
                -0.04890251,
                0.06163767,
                -0.025152862,
                0.08646823,
                -0.06990867,
                -0.039676674,
            ],
        ];

        assert_parity(
            &parity_updates(
                &AdamW::new(0.1)
                    .with_beta1(0.8)
                    .unwrap()
                    .with_beta2(0.99)
                    .unwrap()
                    .with_epsilon(1e-6)
                    .unwrap()
                    .with_epsilon_root(1e-8)
                    .unwrap()
                    .with_weight_decay(0.05)
                    .unwrap()
                    .with_nesterov(true),
            ),
            &ADAMW_NESTEROV,
        );
    }

    #[test]
    fn test_adam_new() {
        let optimizer = Adam::new(0.1f64);
        assert_eq!(optimizer.adam(), &ScaleByAdam::new());
        assert!(optimizer.weight_decay().is_none());
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    check_optimizer_builders! {
        let optimizer = Adam::new(0.1f64);
        test_adam_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().adam().beta1(), 0.5);
        test_adam_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().adam().beta2(), 0.6);
        test_adam_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-3).unwrap().adam().epsilon(), 1e-3);
        test_adam_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-4).unwrap().adam().epsilon_root(), 1e-4);
        test_adam_with_first_moment_data_type => assert_eq!(
            optimizer.with_first_moment_data_type(DataType::BF16).unwrap().adam().first_moment_data_type(),
            Some(DataType::BF16),
        );
        test_adam_with_nesterov => assert!(optimizer.with_nesterov(true).adam().nesterov());
        test_adam_with_weight_decay =>
            assert_eq!(optimizer.with_weight_decay(0.5).unwrap().weight_decay().unwrap().rate(), 0.5);
        test_adam_with_weight_decay_invalid => assert!(matches!(
            optimizer.with_weight_decay(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`weight_decay` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_adam_with_weight_decay_mask() {
        let optimizer =
            Adam::new(0.1f64).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay().unwrap());
    }

    #[test]
    fn test_adam_initialize() {
        assert_eq!(
            state_paths(&Adam::new(0.1f64)),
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
    fn test_adam_update() {
        // The parameter contributes only to decoupled decay. The moment sees a zero gradient.
        let optimizer = Adam::new(0.5).with_weight_decay(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[2.0], &[&[0.0]]);
        assert_eq!(updates, vec![vec![-0.5]]);
        assert_eq!(state.adam().count(), state.learning_rate().count());
        assert_eq!(state.adam().second_moments()[0], Array::vector(vec![0.0f32]).unwrap());
    }

    #[test]
    fn test_adam_update_rounds_once() {
        assert_rounds_once(&Adam::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_adam_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.adam(0.1)`.
        const ADAM: [[f32; 9]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.09999934,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999933,
                0.09999933,
            ],
            [
                -0.026633432,
                -0.016273059,
                -0.087105505,
                -0.09321702,
                -0.04941849,
                0.036609985,
                0.040021453,
                -0.03456023,
                0.020361768,
            ],
            [
                -0.06704981,
                0.007051367,
                -0.022722436,
                -0.047980227,
                -0.047713544,
                -0.025381634,
                -0.015380538,
                -0.05955345,
                0.024689391,
            ],
            [
                -0.07737498,
                -0.018474897,
                0.026137862,
                -0.05051261,
                0.011251225,
                -0.025295947,
                0.034904275,
                -0.063364856,
                -0.0042764237,
            ],
        ];

        // Optax 9ecde04b: `optax.adamw(0.1, weight_decay=0.5, mask={'bias': False, 'weights': True})`.
        const ADAMW_MASKED: [[f32; 9]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.14999934,
                0.12499934,
                -0.112499334,
                0.19999933,
                -0.17499934,
                0.062499333,
            ],
            [
                -0.026633432,
                -0.016273059,
                -0.087105505,
                -0.13571706,
                -0.030668456,
                0.029734952,
                0.1300215,
                -0.10081027,
                -0.0202632,
            ],
            [
                -0.06704981,
                0.007051367,
                -0.022722436,
                -0.083694406,
                -0.027430087,
                -0.033743415,
                0.06811842,
                -0.12076297,
                -0.014922417,
            ],
            [
                -0.07737498,
                -0.018474897,
                0.026137862,
                -0.08204206,
                0.032906186,
                -0.031970557,
                0.11499732,
                -0.118536234,
                -0.04314211,
            ],
        ];

        assert_parity(&parity_updates(&Adam::new(0.1)), &ADAM);
        assert_parity(
            &parity_updates(
                &Adam::new(0.1)
                    .with_weight_decay(0.5)
                    .unwrap()
                    .with_weight_decay_mask(|path| *path == ParameterPath::root().key("weights")),
            ),
            &ADAMW_MASKED,
        );
    }

    #[test]
    fn test_amsgrad_new() {
        let optimizer = Amsgrad::new(0.1f64);
        assert_eq!(optimizer.amsgrad(), &ScaleByAmsgrad::new());
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    check_optimizer_builders! {
        let optimizer = Amsgrad::new(0.1f64);
        test_amsgrad_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().amsgrad().beta1(), 0.5);
        test_amsgrad_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().amsgrad().beta2(), 0.6);
        test_amsgrad_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-4).unwrap().amsgrad().epsilon(), 1e-4);
        test_amsgrad_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().amsgrad().epsilon_root(), 1e-3);
        test_amsgrad_with_first_moment_data_type => assert_eq!(
            optimizer.with_first_moment_data_type(DataType::F64).unwrap().amsgrad().first_moment_data_type(),
            Some(DataType::F64),
        );
        test_amsgrad_with_first_moment_bias_correction =>
            assert!(!optimizer.with_first_moment_bias_correction(false).amsgrad().first_moment_bias_correction());
        test_amsgrad_with_second_moment_bias_correction =>
            assert!(!optimizer.with_second_moment_bias_correction(false).amsgrad().second_moment_bias_correction());
    }

    #[test]
    fn test_amsgrad_initialize() {
        assert_eq!(state_paths(&Amsgrad::new(0.5))[0], "$.amsgrad.count");
    }

    #[test]
    fn test_amsgrad_update() {
        // The corrected second moment falls from `4` to `2`, but the running maximum keeps both denominators at `√4`.
        let optimizer =
            Amsgrad::new(0.5f64).with_beta1(0.5).unwrap().with_beta2(0.5).unwrap().with_epsilon(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![-0.5], vec![-0.5 * (1.0f32 / 0.75 / 2.0)]]);
        assert_eq!(state.amsgrad().count(), state.learning_rate().count());
        assert_eq!(state.amsgrad().maximum_second_moments()[0], Array::vector(vec![4f32]).unwrap());
    }

    #[test]
    fn test_amsgrad_update_rounds_once() {
        assert_rounds_once(&Amsgrad::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_amsgrad_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.amsgrad(0.1)`.
        const AMSGRAD: [[f32; 9]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.09999934,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999933,
                0.09999933,
            ],
            [
                -0.021052489,
                -0.016273059,
                -0.064911835,
                -0.07368372,
                -0.04941849,
                0.036609985,
                0.029824361,
                -0.026315609,
                0.016666556,
            ],
            [
                -0.06704981,
                0.006030557,
                -0.016359052,
                -0.032656606,
                -0.039432324,
                -0.025381634,
                -0.011931038,
                -0.04612515,
                0.016666554,
            ],
            [
                -0.07737498,
                -0.014988683,
                0.022322232,
                -0.030430153,
                0.011038225,
                -0.021969607,
                0.034904275,
                -0.04434399,
                -0.0027187965,
            ],
        ];

        assert_parity(&parity_updates(&Amsgrad::new(0.1)), &AMSGRAD);
    }

    #[test]
    fn test_adamax_new() {
        let optimizer = Adamax::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.adamax(), &ScaleByAdamax::new());
        assert!(optimizer.weight_decay().is_none());
    }

    check_optimizer_builders! {
        let optimizer = Adamax::new(0.1f64);
        test_adamax_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().adamax().beta1(), 0.5);
        test_adamax_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().adamax().beta2(), 0.6);
        test_adamax_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-4).unwrap().adamax().epsilon(), 1e-4);
        test_adamax_with_weight_decay =>
            assert_eq!(optimizer.with_weight_decay(1e-4).unwrap().weight_decay().unwrap().rate(), 1e-4);
    }

    #[test]
    fn test_adamax_with_weight_decay_mask() {
        let optimizer =
            Adamax::new(0.1f64).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay().unwrap());
    }

    #[test]
    fn test_adamax_initialize() {
        assert_eq!(state_paths(&Adamax::new(0.5))[0], "$.adamax.count");
    }

    #[test]
    fn test_adamax_update() {
        // A unit direction and unit decay contribution precede the learning rate.
        let optimizer =
            Adamax::new(0.5).with_beta1(0.5).unwrap().with_epsilon(0.0).unwrap().with_weight_decay(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[2.0], &[&[2.0]]);
        assert_eq!(updates, vec![vec![-1.0]]);
        assert_eq!(state.adamax().count(), state.learning_rate().count());

        let masked = optimizer.with_weight_decay_mask(|path| *path != ParameterPath::root().index(0));
        assert_eq!(vector_updates(&masked, &[2.0], &[&[2.0]]), vec![vec![-0.5]]);
    }

    #[test]
    fn test_adamax_update_rounds_once() {
        assert_rounds_once(&Adamax::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_adamax_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.adamax(0.1)`.
        const ADAMAX: [[f32; 9]; 4] = [
            [
                -0.09999998,
                0.09999998,
                -0.09999999,
                -0.09999999,
                0.09999998,
                -0.09999998,
                0.09999999,
                -0.09999998,
                0.09999999,
            ],
            [
                -0.021073699,
                -0.014736836,
                -0.064977236,
                -0.073757954,
                -0.036842097,
                0.028947363,
                0.029854408,
                -0.026342122,
                0.016683346,
            ],
            [
                -0.0413284,
                0.0054667215,
                -0.016391924,
                -0.032722227,
                -0.029426713,
                -0.020664198,
                -0.0119550135,
                -0.046217836,
                0.016700044,
            ],
            [
                -0.048745062,
                -0.013600896,
                0.019133467,
                -0.030521825,
                0.008229134,
                -0.017904233,
                0.023437042,
                -0.044477575,
                -0.0027269865,
            ],
        ];

        // Optax 9ecde04b: `optax.adamaxw(0.1, weight_decay=0.01)`.
        const ADAMAXW: [[f32; 9]; 4] = [
            [
                -0.10049998,
                0.10099997,
                -0.10199999,
                -0.10099999,
                0.10049998,
                -0.10024998,
                0.10199999,
                -0.101499975,
                0.09924998,
            ],
            [
                -0.0214732,
                -0.013837836,
                -0.06687524,
                -0.074656956,
                -0.036442596,
                0.028797612,
                0.031752408,
                -0.027740622,
                0.015834097,
            ],
            [
                -0.041706428,
                0.0063795596,
                -0.01822305,
                -0.03354657,
                -0.02899077,
                -0.020842744,
                -0.010088766,
                -0.047588594,
                0.015834961,
            ],
            [
                -0.04908138,
                -0.012694438,
                0.017320564,
                -0.031312622,
                0.008694067,
                -0.018061938,
                0.025313377,
                -0.04580074,
                -0.0036079057,
            ],
        ];

        assert_parity(&parity_updates(&Adamax::new(0.1)), &ADAMAX);
        assert_parity(&parity_updates(&Adamax::new(0.1).with_weight_decay(0.01).unwrap()), &ADAMAXW);
    }

    #[test]
    fn test_radam_new() {
        let optimizer = Radam::new(0.1);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.radam(), &ScaleByRadam::new());
    }

    check_optimizer_builders! {
        let optimizer = Radam::new(0.1);
        test_radam_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().radam().beta1(), 0.5);
        test_radam_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().radam().beta2(), 0.6);
        test_radam_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-5).unwrap().radam().epsilon(), 1e-5);
        test_radam_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().radam().epsilon_root(), 1e-3);
        test_radam_with_threshold => assert_eq!(optimizer.with_threshold(1.5).unwrap().radam().threshold(), 1.5);
        test_radam_with_nesterov => assert!(optimizer.with_nesterov(true).radam().nesterov());
    }

    #[test]
    fn test_radam_initialize() {
        assert_eq!(state_paths(&Radam::new(0.5))[0], "$.radam.count");
    }

    #[test]
    fn test_radam_update() {
        // Before rectification the learning rate scales the bias-corrected first moment directly.
        let optimizer = Radam::new(0.5).with_beta1(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![-1.0], vec![-0.5 * (1.0f32 / 0.75)]]);
        assert_eq!(state.radam().count(), state.learning_rate().count());
    }

    #[test]
    fn test_radam_update_rounds_once() {
        assert_rounds_once(&Radam::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_radam_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.radam(0.1)`.
        const RADAM: [[f32; 9]; 4] = [
            [
                -0.009999999,
                0.019999998,
                -0.029999996,
                -0.039999995,
                0.009999999,
                -0.019999998,
                0.029999996,
                -0.04999999,
                0.05999999,
            ],
            [
                -0.0021052628,
                -0.003684209,
                -0.019473678,
                -0.029473677,
                -0.01105263,
                0.011578945,
                0.008947367,
                -0.013157889,
                0.009999998,
            ],
            [
                -0.012398521,
                0.0013653138,
                -0.0049077473,
                -0.013062726,
                -0.008819186,
                -0.009298889,
                -0.003579335,
                -0.023062725,
                0.009999997,
            ],
            [
                -0.014608896,
                -0.0033934272,
                0.006696713,
                -0.01217214,
                0.0024687403,
                -0.008048848,
                0.010546668,
                -0.022172138,
                -0.0016312884,
            ],
        ];

        assert_parity(&parity_updates(&Radam::new(0.1)), &RADAM);
    }

    #[test]
    fn test_yogi_new() {
        let optimizer = Yogi::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.yogi(), &ScaleByYogi::new());
    }

    check_optimizer_builders! {
        let optimizer = Yogi::new(0.1f64);
        test_yogi_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().yogi().beta1(), 0.5);
        test_yogi_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().yogi().beta2(), 0.6);
        test_yogi_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-4).unwrap().yogi().epsilon(), 1e-4);
        test_yogi_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().yogi().epsilon_root(), 1e-3);
        test_yogi_with_initial_accumulator_value =>
            assert_eq!(optimizer.with_initial_accumulator_value(1.0).unwrap().yogi().initial_accumulator_value(), 1.0);
    }

    #[test]
    fn test_yogi_initialize() {
        assert_eq!(state_paths(&Yogi::new(0.5))[0], "$.yogi.count");
    }

    #[test]
    fn test_yogi_update() {
        // With a unit gradient the unregularized first direction is one.
        let optimizer = Yogi::new(0.5)
            .with_beta1(0.5)
            .unwrap()
            .with_beta2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_initial_accumulator_value(0.0)
            .unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[1.0]]);
        assert_eq!(updates, vec![vec![-0.5]]);
        assert_eq!(state.yogi().count(), state.learning_rate().count());
    }

    #[test]
    fn test_yogi_update_rounds_once() {
        assert_rounds_once(&Yogi::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_yogi_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.yogi(0.1)`.
        const YOGI: [[f32; 9]; 4] = [
            [
                -0.09444513,
                0.0982869,
                -0.0991198,
                -0.09944048,
                0.09444513,
                -0.0982869,
                0.0991198,
                -0.09960113,
                0.09969481,
            ],
            [
                -0.025309801,
                -0.016120251,
                -0.08625051,
                -0.092655465,
                -0.048952993,
                0.03640036,
                0.039628614,
                -0.03439578,
                0.02029185,
            ],
            [
                -0.066360705,
                0.0069799223,
                -0.02252252,
                -0.047659513,
                -0.047203,
                -0.02527373,
                -0.015259138,
                -0.059298843,
                0.02458269,
            ],
            [
                -0.07666664,
                -0.018290352,
                0.025970718,
                -0.050133865,
                0.011165198,
                -0.025165806,
                0.03472503,
                -0.063056536,
                -0.0042567262,
            ],
        ];

        assert_parity(&parity_updates(&Yogi::new(0.1)), &YOGI);
    }

    #[test]
    fn test_ada_belief_new() {
        let optimizer = AdaBelief::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.belief(), &ScaleByBelief::new());
        assert!(optimizer.weight_decay().is_none());
    }

    check_optimizer_builders! {
        let optimizer = AdaBelief::new(0.1f64);
        test_ada_belief_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().belief().beta1(), 0.5);
        test_ada_belief_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().belief().beta2(), 0.6);
        test_ada_belief_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-4).unwrap().belief().epsilon(), 1e-4);
        test_ada_belief_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().belief().epsilon_root(), 1e-3);
        test_ada_belief_with_nesterov => assert!(optimizer.with_nesterov(true).belief().nesterov());
        test_ada_belief_with_weight_decay =>
            assert_eq!(optimizer.with_weight_decay(0.5).unwrap().weight_decay().unwrap().rate(), 0.5);
    }

    #[test]
    fn test_ada_belief_with_weight_decay_mask() {
        let optimizer = AdaBelief::new(0.1f64)
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay().unwrap());
    }

    #[test]
    fn test_ada_belief_initialize() {
        assert_eq!(state_paths(&AdaBelief::new(0.5))[0], "$.belief.count");
    }

    #[test]
    fn test_ada_belief_update() {
        let optimizer = AdaBelief::new(0.5)
            .with_beta1(0.5)
            .unwrap()
            .with_beta2(0.5)
            .unwrap()
            .with_epsilon(0.0)
            .unwrap()
            .with_epsilon_root(0.0)
            .unwrap()
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| *path != ParameterPath::root().index(0));
        let (updates, state) = vector_updates_with_state(&optimizer, &[2.0], &[&[2.0]]);
        assert_eq!(updates, vec![vec![-1.0]]);
        assert_eq!(state.belief().count(), state.learning_rate().count());
    }

    #[test]
    fn test_ada_belief_update_rounds_once() {
        assert_rounds_once(&AdaBelief::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_ada_belief_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.adabelief(0.1)`.
        const ADABELIEF: [[f32; 9]; 4] = [
            [
                -0.11111038,
                0.11111038,
                -0.11111037,
                -0.11111038,
                0.11111038,
                -0.11111038,
                0.11111037,
                -0.11111037,
                0.11111037,
            ],
            [
                -0.028369794,
                -0.01722796,
                -0.099352896,
                -0.10752074,
                -0.053307462,
                0.03910571,
                0.043007966,
                -0.03699088,
                0.021624671,
            ],
            [
                -0.07497136,
                0.007452087,
                -0.024302995,
                -0.052657563,
                -0.05190291,
                -0.026998153,
                -0.016319294,
                -0.06594329,
                0.026328186,
            ],
            [
                -0.09039627,
                -0.019607054,
                0.027966678,
                -0.056159277,
                0.011916401,
                -0.026971666,
                0.037542302,
                -0.071737655,
                -0.004527089,
            ],
        ];

        // Optax 9ecde04b: `optax.adabelief(0.1, weight_decay=0.01, nesterov=True)`.
        const ADABELIEF_VARIANT: [[f32; 9]; 4] = [
            [
                -0.1642416,
                0.16474159,
                -0.1657416,
                -0.16474159,
                0.1642416,
                -0.1639916,
                0.1657416,
                -0.16524158,
                0.16299158,
            ],
            [
                0.017225249,
                -0.07156396,
                -0.0913777,
                -0.10708071,
                -0.109454565,
                0.09569084,
                0.0036733225,
                0.0049168426,
                -0.027102819,
            ],
            [
                -0.120462716,
                0.026332745,
                0.017566858,
                -0.01576133,
                -0.04722361,
                -0.067540266,
                -0.051803388,
                -0.09031155,
                0.027501727,
            ],
            [
                -0.1045403,
                -0.039140504,
                0.061879475,
                -0.056573898,
                0.051606346,
                -0.02537155,
                0.07683562,
                -0.07428553,
                -0.028544014,
            ],
        ];

        assert_parity(&parity_updates(&AdaBelief::new(0.1)), &ADABELIEF);
        assert_parity(
            &parity_updates(&AdaBelief::new(0.1).with_weight_decay(0.01).unwrap().with_nesterov(true)),
            &ADABELIEF_VARIANT,
        );
    }

    #[test]
    fn test_adan_new() {
        let optimizer = Adan::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.adan().epsilon_root(), 1e-8);
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
    }

    check_optimizer_builders! {
        let optimizer = Adan::new(0.1f64);
        test_adan_with_beta1 => assert_eq!(optimizer.with_beta1(0.5).unwrap().adan().beta1(), 0.5);
        test_adan_with_beta2 => assert_eq!(optimizer.with_beta2(0.6).unwrap().adan().beta2(), 0.6);
        test_adan_with_beta3 => assert_eq!(optimizer.with_beta3(0.5).unwrap().adan().beta3(), 0.5);
        test_adan_with_epsilon => assert_eq!(optimizer.with_epsilon(1e-4).unwrap().adan().epsilon(), 1e-4);
        test_adan_with_epsilon_root =>
            assert_eq!(optimizer.with_epsilon_root(1e-3).unwrap().adan().epsilon_root(), 1e-3);
        test_adan_with_weight_decay => assert_eq!(optimizer.with_weight_decay(0.5).unwrap().weight_decay().rate(), 0.5);
    }

    #[test]
    fn test_adan_with_weight_decay_mask() {
        let optimizer =
            Adan::new(0.1f64).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_adan_initialize() {
        assert_eq!(state_paths(&Adan::new(0.5))[0], "$.adan.count");
    }

    #[test]
    fn test_adan_update() {
        let optimizer = Adan::new(0.5)
            .with_weight_decay(0.25)
            .unwrap()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().tuple_index(1));
        let parameters = (Array::scalar(2f32).unwrap(), Array::scalar(4f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();

        // Zero gradients isolate the decay term. Only the selected parameter receives the update `-0.5 · 0.25 · 4`.
        let zero = Array::scalar(0f32).unwrap();
        let gradients = (zero.clone(), zero.clone());
        let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, (zero, Array::scalar(-0.5f32).unwrap()));
    }

    #[test]
    fn test_adan_update_rounds_once() {
        assert_rounds_once(&Adan::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_adan_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.adan(0.1)`.
        const ADAN: [[f32; 9]; 4] = [
            [
                -0.099999994,
                0.100000024,
                -0.10000004,
                -0.100000046,
                0.099999994,
                -0.100000024,
                0.10000004,
                -0.100000046,
                0.10000004,
            ],
            [
                -0.021650082,
                -0.01863359,
                -0.08673416,
                -0.09351189,
                -0.04830747,
                0.03684333,
                0.035145007,
                -0.029574683,
                0.015506779,
            ],
            [
                -0.06146347,
                0.0066038542,
                -0.022284517,
                -0.047859456,
                -0.043683637,
                -0.022688309,
                -0.014598309,
                -0.055813145,
                0.023465795,
            ],
            [
                -0.07081819,
                -0.016527355,
                0.021431094,
                -0.052881796,
                0.008402775,
                -0.020513235,
                0.032104205,
                -0.059150703,
                -0.0026923318,
            ],
        ];

        // Optax 9ecde04b: `optax.adan(0.1, weight_decay=0.01)`.
        const ADAN_WEIGHT_DECAY: [[f32; 9]; 4] = [
            [
                -0.1005,
                0.101000026,
                -0.102000035,
                -0.10100005,
                0.1005,
                -0.10025003,
                0.102000035,
                -0.10150005,
                0.09925004,
            ],
            [
                -0.022049582,
                -0.017734589,
                -0.08863216,
                -0.09441089,
                -0.04790797,
                0.03669358,
                0.037043005,
                -0.030973185,
                0.014657529,
            ],
            [
                -0.06184092,
                0.0075205886,
                -0.024093885,
                -0.048664045,
                -0.04323623,
                -0.022874752,
                -0.0127373515,
                -0.057180673,
                0.022601886,
            ],
            [
                -0.0711338,
                -0.015618141,
                0.01964582,
                -0.05363772,
                0.00889342,
                -0.020676803,
                0.033977903,
                -0.06046105,
                -0.0035788415,
            ],
        ];

        assert_parity(&parity_updates(&Adan::new(0.1)), &ADAN);
        assert_parity(&parity_updates(&Adan::new(0.1).with_weight_decay(0.01).unwrap()), &ADAN_WEIGHT_DECAY);
    }

    #[test]
    fn test_optimistic_adam_new() {
        let optimizer = OptimisticAdam::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert!(optimizer.adam().nesterov());
        assert_eq!((optimizer.optimistic().alpha(), optimizer.optimistic().beta()), (1.0, 1.0));
    }

    check_optimizer_builders! {
        let optimizer = OptimisticAdam::new(0.1f64);
        test_optimistic_adam_with_adam => assert!(!optimizer.with_adam(ScaleByAdam::new()).adam().nesterov());
        test_optimistic_adam_with_alpha => assert_eq!(optimizer.with_alpha(0.5).unwrap().optimistic().alpha(), 0.5);
        test_optimistic_adam_with_beta => assert_eq!(optimizer.with_beta(2.0).unwrap().optimistic().beta(), 2.0);
    }

    #[test]
    fn test_optimistic_adam_initialize() {
        assert_eq!(state_paths(&OptimisticAdam::new(0.5))[5], "$.optimistic.initial_step");
    }

    #[test]
    fn test_optimistic_adam_update() {
        // Without Nesterov momentum, the Adam directions are `a₁ = 1` and `a₂ = (1 / 0.75) / √2`. Extrapolation leaves
        // the first direction unchanged and gives `2 · a₂ − 1` on the second step, before scaling by `-0.5`.
        let adam = ScaleByAdam::new().with_beta1(0.5).unwrap().with_beta2(0.5).unwrap().with_epsilon(0.0).unwrap();
        let optimizer = OptimisticAdam::new(0.5f64).with_adam(adam);
        let second = (1.0f32 / 0.75) / (1.5f32 / 0.75).sqrt();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![-0.5], vec![-0.5 * (2.0 * second - 1.0)]]);
        assert_eq!(state.adam().count(), state.learning_rate().count());
        assert_eq!(state.optimistic().initial_step(), &Array::scalar(false).unwrap());
    }

    #[test]
    fn test_optimistic_adam_update_rounds_once() {
        assert_rounds_once(&OptimisticAdam::new(ROUNDING_LEARNING_RATE));
    }

    #[test]
    fn test_optimistic_adam_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.optimistic_adam_v2(0.1)`.
        const OPTIMISTIC_ADAM: [[f32; 9]; 4] = [
            [
                -0.14736742,
                0.14736742,
                -0.14736743,
                -0.14736743,
                0.14736742,
                -0.14736742,
                0.14736743,
                -0.14736743,
                0.14736743,
            ],
            [
                0.1803398,
                -0.28414008,
                -0.009643125,
                -0.03685534,
                -0.35092884,
                0.32669616,
                -0.14394473,
                0.15904906,
                -0.19668806,
            ],
            [
                -0.23132384,
                0.11650371,
                0.114613116,
                0.064715736,
                0.014138293,
                -0.2163153,
                -0.10280879,
                -0.16654198,
                0.07790158,
            ],
            [
                -0.07114636,
                -0.09947887,
                0.10090275,
                -0.08679169,
                0.14034267,
                0.015949104,
                0.18992153,
                -0.048673045,
                -0.07882206,
            ],
        ];

        assert_parity(&parity_updates(&OptimisticAdam::new(0.1)), &OPTIMISTIC_ADAM);

        // With stronger extrapolation, subtracting nearly equal terms amplifies any error in Adam's bias correction.
        // These values evaluate the recurrence above in `f64` before rounding each update to `f32`.
        let optimizer = OptimisticAdam::new(0.1).with_alpha(0.5).unwrap().with_beta(2.0).unwrap();
        let updates = vector_updates(&optimizer, &[0.5], &[&[0.1], &[-0.05], &[0.3], &[0.2]]);
        assert_parity_with_tolerance(&updates, &[[-0.0736842], [0.3359527], [-0.30152074], [-0.008370231]], 0.0);
    }
}
