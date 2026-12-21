//! Choose a descent direction from gradient signs, then decide how far to move.
//!
//! [`SignSgd`] takes a step of the scheduled size wherever the gradient is non-zero. With momentum it takes the sign of
//! a moving average, so an isolated change of sign can leave the direction unchanged. [`Lion`] lets you control how
//! much history shapes the current direction separately from how much carries over to the next step.
//!
//! [`Rprop`] adapts a separate step size for each element. It stores the first step and waits for the next gradient
//! before applying it. A sign reversal cancels the pending step.

use ryft_core::{ArrayType, DataType, Parameter, ParameterPath, Parameterized, Typed};
use ryft_macros::Parameterized;

use crate::optimizers::take_optional_state;
use crate::{
    AddDecayedWeights, Ema, EmaState, LionMode, Optimizer, OptimizerError, OptimizerValue, Scale, ScaleByLion,
    ScaleByLionState, ScaleByRprop, ScaleByRpropState, ScaleBySchedule, ScaleByScheduleState, ScaleBySign, Schedule,
    UpdateContext, promote_gradients, restore_precision, validate_decay_rate, validate_parameters,
};

/// [`SignSgd`] tracks the learning rate schedule and, for Signum, a moving average of the gradients.
///
/// Keep the momentum setting consistent when restoring state. Signum expects the state to include the moving average,
/// while sign SGD omits it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct SignSgdState<P: Parameter, S: Parameterized<P>> {
    /// One [`Ema`] state for Signum or an empty vector for sign SGD.
    momentum: Vec<EmaState<P, S>>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> SignSgdState<P, S> {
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

    /// Returns the [`Ema`] state for Signum or [`None`] for sign SGD.
    #[inline]
    pub fn momentum(&self) -> Option<&EmaState<P, S>> {
        self.momentum.first()
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Sign SGD uses the sign of each gradient element to choose the direction of a step. The learning rate determines its
/// magnitude, so two positive gradients of different sizes produce the same update.
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁` and `ηₜ` the value of the learning rate [`Schedule`] at `t − 1`.
/// [`ScaleBySign`] maps each real element to `−1`, `0`, or `1` and preserves NaNs. [`ScaleBySchedule::learning_rate`]
/// multiplies the result by `−ηₜ` to give the update `uₜ` in `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// uₜ = −ηₜ · sign(gₜ)
/// ```
///
/// [`Self::with_momentum`] selects Signum. An [`Ema`] with decay `β` and no bias correction averages the gradients
/// before taking their signs. The average starts at `m₀ = 0`. A zero gradient can still produce a non-zero update while
/// the average retains a previous gradient.
///
/// ```text
/// mₜ = β · mₜ₋₁ + (1 − β) · gₜ
/// uₜ = −ηₜ · sign(mₜ)
/// ```
///
/// Signum takes the sign in the moving average's computation precision and rounds the scaled step to the gradient data
/// type. [`Self::with_accumulator_data_type`] controls the precision of the average carried into the next step.
///
/// # References
///
///   - Bernstein et al. (2018).
///     [signSGD: Compressed Optimisation for Non-Convex Problems](https://arxiv.org/abs/1802.04434).
#[derive(Clone, Debug)]
pub struct SignSgd<LearningRate: Schedule> {
    /// Uncorrected gradient average, including the storage type selected before enabling momentum.
    ema: Ema,

    /// Distinguishes disabled momentum from an explicit zero decay.
    momentum_enabled: bool,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> SignSgd<LearningRate> {
    /// Creates [`SignSgd`] without momentum. Pass a learning rate [`Schedule`] or an `f64` for a constant rate.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            ema: Ema::new(0.0).unwrap().with_debias(false),
            momentum_enabled: false,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Selects Signum. Each step retains a fraction `momentum` of the previous average and gives the current gradient
    /// weight `1 − momentum`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `momentum` is not in `[0, 1)`.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("momentum", momentum)?;
        self.ema = self.ema.with_decay(momentum)?;
        self.momentum_enabled = true;
        Ok(self)
    }

    /// Stores the gradient average in `data_type` between steps. By default, `f64` parameters use `f64` storage and all
    /// others use `f32`. This setting takes effect only when [`Self::with_momentum`] enables Signum. See
    /// [`Ema::with_accumulator_data_type`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.ema = self.ema.with_accumulator_data_type(data_type)?;
        Ok(self)
    }

    /// Returns the [`Ema`] configuration for Signum or [`None`] for sign SGD.
    #[inline]
    pub fn momentum(&self) -> Option<&Ema> {
        self.momentum_enabled.then_some(&self.ema)
    }

    /// Returns the configured learning rate [`Schedule`].
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for SignSgd<LearningRate> {
    type State<S: Parameterized<P>> = SignSgdState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let momentum = self.momentum().map(|ema| ema.initialize(parameters)).into_iter().collect::<Result<_, _>>()?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(SignSgdState { momentum, learning_rate })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let SignSgdState { mut momentum, learning_rate } = state;
        let transform = take_optional_state(
            self.momentum(),
            &mut momentum,
            "the momentum state of `SignSgd` does not match its momentum configuration",
        )?;

        let (updates, data_types) = if let Some((ema, state)) = transform {
            let (gradients, data_types) = promote_gradients(gradients)?;
            let (updates, state) = ema.transform(context, parameters, gradients, state)?;
            momentum.push(state);
            (updates, data_types)
        } else {
            validate_parameters(&gradients, parameters)?;
            (gradients, Vec::new())
        };

        let updates = ScaleBySign::new().apply_to_validated(updates)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, learning_rate)?;

        Ok((restore_precision(updates, &data_types)?, SignSgdState { momentum, learning_rate }))
    }
}

/// [`Lion`] tracks momentum for each parameter element and a step count for the learning rate schedule.
/// Weight decay needs no additional state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct LionState<P: Parameter, S: Parameterized<P>> {
    /// Momentum and step count for [`ScaleByLion`].
    lion: ScaleByLionState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> LionState<P, S> {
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

    /// Returns the momentum and step count tracked by [`ScaleByLion`].
    #[inline]
    pub fn lion(&self) -> &ScaleByLionState<P, S> {
        &self.lion
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Lion combines the current gradient and the previous momentum twice. The first combination determines the direction
/// of the current step. The second becomes the momentum for the next step. Both read the same previous value, so
/// changing `β₁` changes the direction without changing what the optimizer remembers.
///
/// At step `t ≥ 1`, `gₜ` is the gradient at `θₜ₋₁` and `ηₜ` is the value of the learning rate [`Schedule`] at `t − 1`.
/// [`ScaleByLion`] computes the direction `cₜ` and the new momentum `mₜ` element by element, starting with `m₀ = 0`.
/// [`AddDecayedWeights`] adds decoupled weight decay at rate `λ`. [`ScaleBySchedule::learning_rate`] then scales both
/// terms to give the update `uₜ` in `θₜ = θₜ₋₁ + uₜ`.
///
/// ```text
/// cₜ = sign(β₁ · mₜ₋₁ + (1 − β₁) · gₜ)
/// mₜ = β₂ · mₜ₋₁ + (1 − β₂) · gₜ
/// uₜ = −ηₜ · (cₜ + λ · θₜ₋₁)
/// ```
///
/// The defaults are `β₁ = 0.9`, `β₂ = 0.99`, `λ = 1e-3`, and [`LionMode::Hard`]. [`Self::with_weight_decay_mask`]
/// selects which parameters decay. [`Self::with_first_moment_data_type`] sets the storage precision of `mₜ`.
///
/// [`Self::with_mode`] changes how Lion maps the first combination `x` to `cₜ`. [`LionMode::Smooth`] uses `tanh(κ · x)`
/// with sharpness `κ`. [`LionMode::Refined`] keeps `x` when `|x| < 1` and uses `sign(x)` elsewhere. Lion rounds the
/// update to the gradient data type after weight decay and learning rate scaling.
///
/// # References
///
///   - Chen et al. (2023). [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675).
#[derive(Clone, Debug)]
pub struct Lion<LearningRate: Schedule> {
    /// Combines the current gradient with the previous momentum to choose a direction.
    lion: ScaleByLion,

    /// Adds weight decay after rescaling and before applying the learning rate.
    weight_decay: AddDecayedWeights,

    /// Multiplies the update by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Lion<LearningRate> {
    /// Creates [`Lion`] with the given learning rate [`Schedule`] and weight decay of `1e-3`. Pass an `f64` for a
    /// constant learning rate.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            lion: ScaleByLion::new(),
            weight_decay: AddDecayedWeights::new(1e-3).unwrap(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the weight of the previous momentum in the current direction. [`ScaleByLion::with_beta_1`] gives the
    /// gradient the remaining weight `1 − beta_1`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        self.lion = self.lion.with_beta_1(beta_1)?;
        Ok(self)
    }

    /// Sets how much momentum carries over to the next step. [`ScaleByLion::with_beta_2`] gives the current gradient
    /// weight `1 − beta_2`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        self.lion = self.lion.with_beta_2(beta_2)?;
        Ok(self)
    }

    /// Stores the momentum in `data_type` between steps. [`ScaleByLion::with_first_moment_data_type`] leaves the
    /// precision of the current calculation unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.lion = self.lion.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Selects how Lion converts the weighted combination of momentum and gradient into a direction. The default is
    /// [`LionMode::Hard`]. See [`ScaleByLion::with_mode`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the sharpness of [`LionMode::Smooth`] is not finite.
    #[inline]
    pub fn with_mode(mut self, mode: LionMode) -> Result<Self, OptimizerError> {
        self.lion = self.lion.with_mode(mode)?;
        Ok(self)
    }

    /// Sets the decoupled weight decay rate and keeps the current mask. The learning rate scales the decay term.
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

    /// Returns the [`ScaleByLion`] settings for momentum and direction.
    #[inline]
    pub fn lion(&self) -> &ScaleByLion {
        &self.lion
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

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Lion<LearningRate> {
    type State<S: Parameterized<P>> = LionState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let lion = self.lion.initialize(parameters)?;
        let learning_rate = self.learning_rate.initialize(parameters)?;
        Ok(LionState { lion, learning_rate })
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
        let (updates, lion) = self.lion.apply_to_validated(parameters, gradients, state.lion, &paths)?;
        let updates = self.weight_decay.apply_to_validated(parameters, updates, &paths)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, state.learning_rate)?;
        Ok((restore_precision(updates, &data_types)?, LionState { lion, learning_rate }))
    }
}

/// The step sizes and pending signed steps that [`Rprop`] keeps for each parameter element.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct RpropState<P: Parameter, S: Parameterized<P>> {
    /// Per-element state of [`ScaleByRprop`].
    rprop: ScaleByRpropState<P, S>,
}

impl<P: Parameter, S: Parameterized<P>> RpropState<P, S> {
    /// Returns the step sizes and pending signed steps tracked by [`ScaleByRprop`].
    #[inline]
    pub fn rprop(&self) -> &ScaleByRpropState<P, S> {
        &self.rprop
    }
}

/// Resilient backpropagation (Rprop) adapts the step size of each parameter element to changes in gradient sign. It
/// uses the learning rate only to initialize the step sizes, so it takes a constant `η` in place of a [`Schedule`].
///
/// Ryft follows the iRprop− variant of Igel and Hüsken with a one-step delay. [`ScaleByRprop`] holds the signed step
/// `dₜ` until the next gradient arrives. If that gradient points in the opposite direction, Rprop discards the pending
/// step and clears the stored direction. Otherwise [`Scale`] negates the pending step to produce the update. The first
/// update is zero because `d₀ = 0`.
///
/// At step `t ≥ 1`, `gₜ` is the gradient at `θₜ₋₁` and `uₜ` is the update in `θₜ = θₜ₋₁ + uₜ`. Each element starts with
/// `s₀ = clip(η, s_min, s_max)`.
///
/// ```text
/// pₜ = sign(gₜ) · sign(dₜ₋₁)
/// sₜ = clip(η₊ · sₜ₋₁, s_min, s_max)   if pₜ > 0
/// sₜ = clip(η₋ · sₜ₋₁, s_min, s_max)   if pₜ < 0
/// sₜ = sₜ₋₁                            if pₜ = 0
/// dₜ = 0                               if pₜ < 0
/// dₜ = sₜ · sign(gₜ)                   otherwise
/// uₜ = 0                               if pₜ < 0
/// uₜ = −dₜ₋₁                           otherwise
/// ```
///
/// By default, matching signs grow the step size by `η₊ = 1.2` and opposite signs shrink it by `η₋ = 0.5`. Both changes
/// respect the bounds `s_min = 1e-6` and `s_max = 50`. A zero product leaves the size unchanged. In particular, a zero
/// gradient still applies a pending step and stores zero for the next step.
///
/// # References
///
///   - Riedmiller and Braun (1993).
///     [A direct adaptive method for faster backpropagation learning: the RPROP algorithm](https://doi.org/10.1109/ICNN.1993.298623).
///   - Igel and Hüsken (2003).
///     [Empirical evaluation of the improved Rprop learning algorithms](https://doi.org/10.1016/S0925-2312(01)00700-7).
#[derive(Clone, Debug)]
pub struct Rprop {
    /// Adapts each step size and retains the signed step for the next gradient.
    rprop: ScaleByRprop,
}

impl Rprop {
    /// Creates [`Rprop`] with the defaults of [`ScaleByRprop`]. Initialization clips `learning_rate` to the step size
    /// bounds, so even zero gives a positive initial size with the default lower bound.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `learning_rate` is negative or not finite.
    #[inline]
    pub fn new(learning_rate: f64) -> Result<Self, OptimizerError> {
        Ok(Self { rprop: ScaleByRprop::new(learning_rate)? })
    }

    /// Sets the factor applied to a step size on a sign reversal. Use a value below one to shrink the step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `eta_minus` is not positive and finite.
    #[inline]
    pub fn with_eta_minus(mut self, eta_minus: f64) -> Result<Self, OptimizerError> {
        self.rprop = self.rprop.with_eta_minus(eta_minus)?;
        Ok(self)
    }

    /// Sets the factor applied to a step size when signs agree. Use a value above one to grow the step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `eta_plus` is not positive and finite.
    #[inline]
    pub fn with_eta_plus(mut self, eta_plus: f64) -> Result<Self, OptimizerError> {
        self.rprop = self.rprop.with_eta_plus(eta_plus)?;
        Ok(self)
    }

    /// Clips each step size, including the initial size, to the inclusive bounds set by
    /// [`ScaleByRprop::with_step_size_bounds`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if either bound is negative or non-finite, or if
    /// `minimum_step_size` exceeds `maximum_step_size`.
    #[inline]
    pub fn with_step_size_bounds(
        mut self,
        minimum_step_size: f64,
        maximum_step_size: f64,
    ) -> Result<Self, OptimizerError> {
        self.rprop = self.rprop.with_step_size_bounds(minimum_step_size, maximum_step_size)?;
        Ok(self)
    }

    /// Returns the initial step size, factors, and bounds configured on [`ScaleByRprop`].
    #[inline]
    pub fn rprop(&self) -> &ScaleByRprop {
        &self.rprop
    }
}

impl<P: OptimizerValue> Optimizer<P> for Rprop {
    type State<S: Parameterized<P>> = RpropState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(RpropState { rprop: self.rprop.initialize(parameters)? })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (updates, rprop) = self.rprop.transform(context, parameters, gradients, state.rprop)?;
        let updates = Scale::new(-1.0)?.apply_to_validated(parameters, updates)?;
        Ok((updates, RpropState { rprop }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, bf16, f16};

    use crate::optimizers::tests::{assert_learning_rate_replacement, assert_non_root_decay};
    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates, vector_updates_with_state};

    use super::*;

    #[test]
    fn test_sign_sgd_state_with_learning_rate() {
        assert_learning_rate_replacement(SignSgd::new, SignSgdState::with_learning_rate);
    }

    #[test]
    fn test_sign_sgd_new() {
        let optimizer = SignSgd::new(0.1f64);
        assert_eq!(optimizer.momentum(), None);
        assert_eq!(optimizer.learning_rate(), &0.1);
    }

    #[test]
    fn test_sign_sgd_with_momentum() {
        let optimizer = SignSgd::new(0.1f64).with_momentum(0.9).unwrap();
        assert_eq!(optimizer.momentum(), Some(&Ema::new(0.9).unwrap().with_debias(false)));
    }

    #[test]
    fn test_sign_sgd_with_momentum_invalid() {
        assert!(matches!(
            SignSgd::new(0.1f64).with_momentum(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`momentum` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_sign_sgd_with_accumulator_data_type() {
        let optimizer = SignSgd::new(0.1).with_accumulator_data_type(DataType::BF16).unwrap();
        assert_eq!(optimizer.momentum(), None);
        assert_eq!(
            optimizer.with_momentum(0.9).unwrap().momentum(),
            Some(&Ema::new(0.9).unwrap().with_debias(false).with_accumulator_data_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_sign_sgd_initialize() {
        assert_eq!(state_paths(&SignSgd::new(0.1f64)), vec!["$.learning_rate.count"]);
        assert_eq!(
            state_paths(&SignSgd::new(0.1f64).with_momentum(0.9).unwrap()),
            vec![
                "$.momentum[0].count",
                "$.momentum[0].ema[\"bias\"]",
                "$.momentum[0].ema[\"weights\"]",
                "$.learning_rate.count",
            ],
        );
    }

    #[test]
    fn test_sign_sgd_update() {
        // The second gradient has a zero component, so sign SGD leaves that component unchanged.
        let gradients: [&[f32]; 2] = [&[2.0, -1.0], &[-3.0, 0.0]];
        assert_eq!(
            vector_updates(&SignSgd::new(0.5f64), &[0.0, 0.0], &gradients),
            vec![vec![-0.5, 0.5], vec![0.5, -0.0]],
        );

        // With decay `0.5`, the averages are `[1, -0.5]` and `[-1, -0.25]`. Signum still moves the second component.
        let optimizer = SignSgd::new(0.5f64).with_momentum(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0, 0.0], &gradients);
        assert_eq!(updates, vec![vec![-0.5, 0.5], vec![0.5, 0.5]]);
        assert_eq!(state.momentum().unwrap().count(), state.learning_rate().count());
        assert_eq!(state.momentum().unwrap().ema()[0], Array::vector(vec![-1f32, -0.25]).unwrap());
    }

    #[test]
    fn test_sign_sgd_update_invalid_gradient_without_momentum() {
        let optimizer = SignSgd::new(0.5);
        let parameter = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(1i32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();

        assert!(matches!(
            optimizer.update(&parameter, gradient, state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the gradient at `$` to be a signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_sign_sgd_update_takes_sign_before_rounding() {
        let optimizer =
            SignSgd::new(0.5).with_momentum(0.9).unwrap().with_accumulator_data_type(DataType::BF16).unwrap();
        let parameters = (Array::scalar(1.0f64).unwrap(), Array::scalar(f16::from_f32(1.0)).unwrap());
        let gradients = (Array::scalar(f16::from_bits(1)).unwrap(), Array::scalar(-2.0f64).unwrap());
        let expected = (Array::scalar(f16::from_f32(-0.5)).unwrap(), Array::scalar(0.5f64).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let initial_signature = state
            .named_parameters()
            .map(|(path, value)| (path, value.r#type().into_owned()))
            .collect::<Vec<_>>();

        // The first average of the f16 gradient is positive but smaller than the least positive f16 value.
        let (updates, state) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, expected);
        let zero_gradients = (Array::scalar(f16::from_bits(0)).unwrap(), Array::scalar(0.0f64).unwrap());
        let (updates, state) = optimizer.update(&parameters, zero_gradients, state).unwrap();
        assert_eq!(updates, expected);
        assert_eq!(
            state
                .named_parameters()
                .map(|(path, value)| (path, value.r#type().into_owned()))
                .collect::<Vec<_>>(),
            initial_signature,
        );
    }

    #[test]
    fn test_sign_sgd_update_mismatched_momentum_state() {
        let parameters = Array::scalar(1f32).unwrap();
        let optimizer = SignSgd::new(0.5);
        let state = optimizer.initialize(&parameters).unwrap();
        assert!(state.momentum().is_none());

        let optimizer = optimizer.with_momentum(0.5).unwrap();
        assert!(matches!(
            optimizer.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the momentum state of `SignSgd` does not match its momentum configuration",
        ));
    }

    #[test]
    fn test_lion_state_with_learning_rate() {
        assert_learning_rate_replacement(Lion::new, LionState::with_learning_rate);
    }

    #[test]
    fn test_lion_new() {
        let optimizer = Lion::new(0.1f64);
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert_eq!(optimizer.lion(), &ScaleByLion::new());
        assert_eq!(optimizer.weight_decay().rate(), 1e-3);
    }

    #[test]
    fn test_lion_with_beta_1() {
        assert_eq!(Lion::new(0.1f64).with_beta_1(0.5).unwrap().lion().beta_1(), 0.5);
    }

    #[test]
    fn test_lion_with_beta_2() {
        assert_eq!(Lion::new(0.1f64).with_beta_2(0.6).unwrap().lion().beta_2(), 0.6);
    }

    #[test]
    fn test_lion_with_first_moment_data_type() {
        let optimizer = Lion::new(0.1).with_first_moment_data_type(DataType::BF16).unwrap();
        let parameters = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(state.lion().first_moments().r#type().data_type(), DataType::BF16);
    }

    #[test]
    fn test_lion_with_mode() {
        assert_eq!(Lion::new(0.1f64).with_mode(LionMode::Refined).unwrap().lion().mode(), LionMode::Refined);
    }

    #[test]
    fn test_lion_with_weight_decay() {
        assert_eq!(Lion::new(0.1f64).with_weight_decay(0.0).unwrap().weight_decay().rate(), 0.0);
    }

    #[test]
    fn test_lion_with_weight_decay_mask() {
        let optimizer =
            Lion::new(0.1f64).with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay());
    }

    #[test]
    fn test_lion_initialize() {
        assert_eq!(
            state_paths(&Lion::new(0.1)),
            vec![
                "$.lion.count",
                "$.lion.first_moments[\"bias\"]",
                "$.lion.first_moments[\"weights\"]",
                "$.learning_rate.count",
            ],
        );
    }

    #[test]
    fn test_lion_update() {
        // Lion scales the directions `[1, -1]` and `[1, 0]` by `-0.5`.
        let optimizer = Lion::new(0.5f64)
            .with_beta_1(0.5)
            .unwrap()
            .with_beta_2(0.5)
            .unwrap()
            .with_weight_decay(0.0)
            .unwrap();
        let gradients: [&[f32]; 2] = [&[2.0, -0.5], &[-0.5, 0.25]];
        let (updates, state) = vector_updates_with_state(&optimizer, &[2.0, 2.0], &gradients);
        assert_eq!(updates, vec![vec![-0.5, 0.5], vec![-0.5, -0.0]]);
        assert_eq!(state.lion().count(), state.learning_rate().count());

        // Decay adds `0.5 · [2, 2]` before scaling, canceling the second component of the first direction.
        let optimizer = optimizer.with_weight_decay(0.5).unwrap();
        assert_eq!(vector_updates(&optimizer, &[2.0, 2.0], &gradients[..1]), vec![vec![-1.0, -0.0]]);
    }

    #[test]
    fn test_lion_update_rounds_once_without_overflow() {
        let optimizer = Lion::new(0.5).with_weight_decay(2.0).unwrap();
        let parameters = Array::scalar(40_000.0f32).unwrap();
        let gradient = Array::scalar(f16::from_bits(0)).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (update, _) = optimizer.update(&parameters, gradient, state).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-40_000.0)).unwrap());
    }

    #[test]
    fn test_lion_update_rounds_once() {
        let optimizer = Lion::new(0.3).with_weight_decay(0.473).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(bf16::from_f32(1.0)).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();

        let (update, _) = optimizer.update(&parameter, gradient, state).unwrap();

        // Rounding the direction `1.473` to `bf16` before scaling would give `−0.443359375`.
        assert_eq!(update, Array::scalar(bf16::from_f32(-0.44140625)).unwrap());
    }

    #[test]
    fn test_lion_update_reference_trajectory() {
        const LION: [[f32; 9]; 4] = [
            [-0.100049995, 0.1001, -0.1002, -0.1001, 0.100049995, -0.100025, 0.1002, -0.100150004, 0.099925004],
            [
                0.09996001,
                -0.09991001,
                -0.100189984,
                -0.10008999,
                -0.09996001,
                0.099985,
                -0.09981003,
                0.09986001,
                -0.100085,
            ],
            [
                -0.100049995,
                0.10009998,
                0.09982004,
                0.09992002,
                -0.09995001,
                -0.100025,
                -0.09980004,
                -0.10014997,
                0.09992502,
            ],
            [
                -0.10003998,
                -0.09991003,
                0.09981006,
                -0.10008997,
                0.100059986,
                -0.100015,
                0.100209944,
                -0.10013995,
                -0.100084975,
            ],
        ];

        const LION_VARIANT: [[f32; 9]; 4] = [
            [-0.1, 0.1, -0.1, -0.11000001, 0.105, -0.1025, 0.120000005, -0.115, 0.0925],
            [0.1, -0.1, -0.1, -0.1089, -0.09605, 0.098525, -0.081199996, 0.086150005, -0.108425],
            [-0.1, 0.1, 0.1, 0.09218901, -0.0950895, -0.10246026, -0.080388, -0.1147115, 0.09265926],
            [-0.1, -0.1, 0.1, -0.108732894, 0.10586139, -0.101435654, 0.12041588, -0.11356439, -0.108267345],
        ];

        assert_parity(&parity_updates(&Lion::new(0.1)), &LION);
        assert_parity(
            &parity_updates(
                &Lion::new(0.1)
                    .with_beta_1(0.5)
                    .unwrap()
                    .with_beta_2(0.9)
                    .unwrap()
                    .with_weight_decay(0.1)
                    .unwrap()
                    .with_weight_decay_mask(|path| path.to_string() == "$[\"weights\"]"),
            ),
            &LION_VARIANT,
        );
    }

    #[test]
    fn test_rprop_new() {
        assert_eq!(Rprop::new(0.5).unwrap().rprop(), &ScaleByRprop::new(0.5).unwrap());
    }

    #[test]
    fn test_rprop_with_eta_minus() {
        assert_eq!(Rprop::new(0.5).unwrap().with_eta_minus(0.25).unwrap().rprop().eta_minus(), 0.25);
    }

    #[test]
    fn test_rprop_with_eta_plus() {
        assert_eq!(Rprop::new(0.5).unwrap().with_eta_plus(2.0).unwrap().rprop().eta_plus(), 2.0);
    }

    #[test]
    fn test_rprop_with_step_size_bounds() {
        let optimizer = Rprop::new(0.5).unwrap().with_step_size_bounds(0.1, 0.8).unwrap();
        assert_eq!((optimizer.rprop().minimum_step_size(), optimizer.rprop().maximum_step_size()), (0.1, 0.8));
    }

    #[test]
    fn test_rprop_initialize() {
        assert_eq!(
            state_paths(&Rprop::new(0.5).unwrap()),
            vec![
                "$.rprop.step_sizes[\"bias\"]",
                "$.rprop.step_sizes[\"weights\"]",
                "$.rprop.previous_updates[\"bias\"]",
                "$.rprop.previous_updates[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_rprop_update() {
        // The first update is zero. The second applies the stored step, which initialization clipped to `0.1`.
        let optimizer = Rprop::new(1.0).unwrap().with_step_size_bounds(0.05, 0.1).unwrap();
        let gradients: [&[f32]; 2] = [&[1.0, -1.0], &[1.0, -1.0]];
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0, 0.0], &gradients);
        assert_eq!(updates, vec![vec![-0.0, -0.0], vec![-0.1, 0.1]]);
        assert_eq!(state.rprop().step_sizes()[0], Array::vector(vec![0.1f32, 0.1]).unwrap());
    }
}
