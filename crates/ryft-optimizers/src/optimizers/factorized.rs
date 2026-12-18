//! Reduce the memory needed to track squared gradients for large arrays.
//!
//! For a matrix with `m` rows and `n` columns, both [`Adafactor`] and [`Sm3`] can store `m + n` second moment estimates
//! in place of `m · n`. They differ in how they use those estimates. Adafactor combines row and column means for large
//! matrices and keeps full estimates for smaller leaves. SM3 tracks maxima along every axis and uses the smallest
//! estimate covering each element.
//!
//! Choose Adafactor if you need a learning rate schedule or have scalar parameters. SM3 takes a constant learning rate
//! and requires every leaf to have at least one dimension. SM3 also keeps a full momentum array for each leaf.
//! Adafactor allocates that extra state only when you enable momentum.

use ryft_core::{DataType, Parameter, ParameterPath, Parameterized};

use crate::macros::parameterized_state;
use crate::optimizers::OptionalWeightDecay;
use crate::{
    AddDecayedWeights, ClipByBlockRms, Ema, EmaState, Optimizer, OptimizerError, OptimizerValue, Scale,
    ScaleByFactoredRms, ScaleByFactoredRmsState, ScaleByParameterBlockRms, ScaleBySchedule, ScaleByScheduleState,
    ScaleBySm3, ScaleBySm3State, Schedule, UpdateArguments, promote_gradients, restore_precision, validate_decay_rate,
    validate_finite, validate_floating_point,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// Second moments and step count for [`Adafactor`] on parameters of structure `S`. Enabling a learning rate
    /// schedule or momentum adds state for that choice. Keep those settings consistent when restoring a checkpoint.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct AdafactorState<P, S> with family AdafactorStateFamily {
        /// Step count and per-leaf second moments for [`ScaleByFactoredRms`].
        factored_rms: ScaleByFactoredRmsState<P, S>,

        /// One [`ScaleBySchedule`] state when a learning rate is set, otherwise empty.
        learning_rate: Vec<ScaleByScheduleState<P>>,

        /// One [`Ema`] state when momentum is enabled, otherwise empty.
        momentum: Vec<EmaState<P, S>>,
    }
}

impl<P: Parameter, S> AdafactorState<P, S> {
    /// Returns the step count and second moments used by [`ScaleByFactoredRms`].
    #[inline]
    pub fn factored_rms(&self) -> &ScaleByFactoredRmsState<P, S> {
        &self.factored_rms
    }

    /// Returns the [`ScaleBySchedule`] state, or [`None`] when no learning rate is set.
    #[inline]
    pub fn learning_rate(&self) -> Option<&ScaleByScheduleState<P>> {
        self.learning_rate.first()
    }

    /// Returns the [`Ema`] state, or [`None`] when momentum is disabled.
    #[inline]
    pub fn momentum(&self) -> Option<&EmaState<P, S>> {
        self.momentum.first()
    }
}

/// Adafactor estimates the second moment of each gradient from moving averages of row and column means, following
/// [Shazeer and Stern (2018)](https://arxiv.org/abs/1804.04235).
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. With factoring enabled, [`ScaleByFactoredRms`] needs a static
/// shape for leaves of rank 2 or higher. It factors a leaf when its second largest extent reaches the minimum, which
/// defaults to 128. Write the gradient of a factored leaf as a matrix `g` with `i` indexing the second largest axis and
/// `j` the largest. Each combination of the remaining indices has its own statistics.
///
/// The row estimates `r` and column estimates `c` start at zero. Adafactor adds `ε` to the squared gradients and uses
/// the updated estimates to rescale each element.
///
/// ```text
/// β̂ₜ  = 1 − max(t − o, 1)^(−d)
/// rᵢ  = β̂ₜ · rᵢ + (1 − β̂ₜ) · meanⱼ(gᵢⱼ² + ε)
/// cⱼ  = β̂ₜ · cⱼ + (1 − β̂ₜ) · meanᵢ(gᵢⱼ² + ε)
/// aᵢⱼ = gᵢⱼ / √(rᵢ · cⱼ / meanₖ(rₖ))
/// ```
///
/// Other leaves keep a full second moment, starting at zero. The same decay gives
/// `vₜ = β̂ₜ · vₜ₋₁ + (1 − β̂ₜ) · (gₜ² + ε)` and `aₜ = gₜ / √vₜ`. The offset `o` delays the increase in `β̂ₜ`. The
/// decay stays at zero through step `o + 1` and then approaches one at a rate determined by `d`. The defaults are
/// `d = 0.8`, `o = 0` and `ε = 1e-30`. To change these settings or the factoring threshold, use
/// [`Self::with_factored_rms`].
///
/// The remaining steps turn `aₜ` into the update `uₜ` that you add to the parameters, so `θₜ = θₜ₋₁ + uₜ`. Here `rms`
/// is the root mean square over one leaf.
///
/// ```text
/// âₜ = aₜ / max(1, rms(aₜ) / τ)
/// bₜ = ηₜ · max(rms(θₜ₋₁), 10⁻³) · âₜ
/// mₜ = β₁ · mₜ₋₁ + (1 − β₁) · bₜ
/// uₜ = −(mₜ + λ · θₜ₋₁)
/// ```
///
/// [`ClipByBlockRms`] limits the root mean square of each rescaled leaf to `τ = 1` by default. Pass [`None`] to
/// [`Self::with_clipping_threshold`] to skip clipping, giving `âₜ = aₜ`.
///
/// By default `ηₜ = 1`. Set a learning rate with [`Self::with_learning_rate`] to use your own [`Schedule`] in place of
/// the relative step size schedule in the paper. [`ScaleBySchedule::new`] evaluates it at `t − 1` and applies the rate
/// without negating it. [`ScaleByParameterBlockRms`] then applies the parameter scale from the paper, with a floor of
/// `10⁻³`. Pass `false` to [`Self::with_multiply_by_parameter_scale`] to omit this factor.
///
/// Without momentum, `mₜ = bₜ`. [`Self::with_momentum`] enables an [`Ema`] of the scaled updates with decay `β₁`,
/// starting at zero and without bias correction. [`Self::with_momentum_data_type`] controls its storage type, which
/// defaults to `f32`.
///
/// Weight decay is off by default, so `λ = 0`. [`Self::with_weight_decay`] sets `λ` and
/// [`Self::with_weight_decay_mask`] selects the leaves that decay. [`AddDecayedWeights`] runs after momentum, so the
/// learning rate does not multiply the decay term and the momentum does not accumulate it. Finally, [`Scale`]
/// multiplies the sum by `−1`.
///
/// # References
///
///   - Shazeer and Stern (2018). [Adafactor: Adaptive Learning Rates with Sublinear Memory
///     Cost](https://arxiv.org/abs/1804.04235).
#[derive(Clone, Debug)]
pub struct Adafactor<LearningRate: Schedule = f64> {
    /// Estimates second moments and rescales the gradients.
    factored_rms: ScaleByFactoredRms,

    /// Optional limit on the root mean square of each rescaled leaf.
    clipping: Option<ClipByBlockRms>,

    /// Optional schedule applied before parameter scaling and momentum.
    learning_rate: Option<ScaleBySchedule<LearningRate>>,

    /// Whether to multiply each update by the corresponding parameter scale.
    multiply_by_parameter_scale: bool,

    /// Momentum decay, or [`None`] to skip averaging.
    momentum: Option<f64>,

    /// Storage type of the momentum arrays.
    momentum_data_type: DataType,

    /// Optional weight decay and the mask that selects which parameters decay.
    weight_decay: OptionalWeightDecay,
}

impl Adafactor<f64> {
    /// Creates [`Adafactor`] with clipping and parameter scaling enabled. The learning rate factor is one, and momentum
    /// and weight decay are disabled.
    pub fn new() -> Self {
        Self {
            factored_rms: ScaleByFactoredRms::new(),
            clipping: Some(ClipByBlockRms::new(1.0).unwrap()),
            learning_rate: None,
            multiply_by_parameter_scale: true,
            momentum: None,
            momentum_data_type: DataType::F32,
            weight_decay: OptionalWeightDecay::new(),
        }
    }
}

impl Default for Adafactor<f64> {
    fn default() -> Self {
        Self::new()
    }
}

impl<LearningRate: Schedule> Adafactor<LearningRate> {
    /// Sets the learning rate applied after clipping and before parameter scaling. Pass an `f64` for a constant rate.
    pub fn with_learning_rate<NewRate: Schedule>(self, learning_rate: NewRate) -> Adafactor<NewRate> {
        Adafactor {
            factored_rms: self.factored_rms,
            clipping: self.clipping,
            learning_rate: Some(ScaleBySchedule::new(learning_rate)),
            multiply_by_parameter_scale: self.multiply_by_parameter_scale,
            momentum: self.momentum,
            momentum_data_type: self.momentum_data_type,
            weight_decay: self.weight_decay,
        }
    }

    /// Replaces the entire [`ScaleByFactoredRms`] configuration, including its factoring settings, decay, offset, and
    /// stabilizer. To adjust one setting, start from `optimizer.factored_rms().clone()`.
    #[inline]
    pub fn with_factored_rms(mut self, factored_rms: ScaleByFactoredRms) -> Self {
        self.factored_rms = factored_rms;
        self
    }

    /// Limits the root mean square of each rescaled leaf to `threshold`. Pass [`None`] to disable clipping.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if a supplied threshold is nonpositive or nonfinite.
    pub fn with_clipping_threshold(mut self, threshold: Option<f64>) -> Result<Self, OptimizerError> {
        self.clipping = threshold.map(ClipByBlockRms::new).transpose()?;
        Ok(self)
    }

    /// Controls whether each update is multiplied by the root mean square of its parameter, with a minimum scale of
    /// `10⁻³`. Pass `false` to remove this factor.
    #[inline]
    pub fn with_multiply_by_parameter_scale(mut self, multiply_by_parameter_scale: bool) -> Self {
        self.multiply_by_parameter_scale = multiply_by_parameter_scale;
        self
    }

    /// Enables momentum with decay `momentum`. The moving average includes the learning rate and parameter scale.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `momentum` is not in `[0, 1)`.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("momentum", momentum)?;
        self.momentum = Some(momentum);
        Ok(self)
    }

    /// Sets the storage type of the momentum arrays. This setting takes effect when you enable momentum.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    pub fn with_momentum_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("momentum_data_type", data_type)?;
        self.momentum_data_type = data_type;
        Ok(self)
    }

    /// Sets the weight decay rate without changing which leaves decay.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Selects the leaves that decay by [`ParameterPath`], as in [`AddDecayedWeights::with_mask`]. You can set the mask
    /// before or after [`Self::with_weight_decay`]. A mask alone does not enable decay.
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByFactoredRms`] settings for estimating second moments.
    #[inline]
    pub fn factored_rms(&self) -> &ScaleByFactoredRms {
        &self.factored_rms
    }

    /// Returns the [`ClipByBlockRms`] transformation, or [`None`] when clipping is disabled.
    #[inline]
    pub fn clipping(&self) -> Option<&ClipByBlockRms> {
        self.clipping.as_ref()
    }

    /// Returns the learning rate [`Schedule`], or [`None`] for an implicit factor of one.
    #[inline]
    pub fn learning_rate(&self) -> Option<&LearningRate> {
        self.learning_rate.as_ref().map(ScaleBySchedule::schedule)
    }

    /// Returns whether the optimizer multiplies each update by its parameter scale.
    #[inline]
    pub fn multiply_by_parameter_scale(&self) -> bool {
        self.multiply_by_parameter_scale
    }

    /// Returns the [`Ema`] configured for momentum, or [`None`] when momentum is disabled.
    pub fn momentum(&self) -> Option<Ema> {
        // The builders already checked both the decay and the storage type.
        self.momentum.map(|momentum| {
            Ema::new(momentum)
                .unwrap()
                .with_debias(false)
                .with_accumulator_data_type(self.momentum_data_type)
                .unwrap()
        })
    }

    /// Returns [`AddDecayedWeights`] if a decay rate has been set.
    #[inline]
    pub fn weight_decay(&self) -> Option<&AddDecayedWeights> {
        self.weight_decay.transformation()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Adafactor<LearningRate> {
    type State<S: Parameterized<P>> = AdafactorState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(AdafactorState {
            factored_rms: self.factored_rms.initialize(parameters)?,
            learning_rate: self
                .learning_rate
                .iter()
                .map(|scale| scale.initialize(parameters))
                .collect::<Result<_, _>>()?,
            momentum: self.momentum().map(|ema| ema.initialize(parameters)).into_iter().collect::<Result<_, _>>()?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let AdafactorState { factored_rms, learning_rate, momentum } = state;

        let (gradients, data_types) = promote_gradients(gradients)?;
        let (mut updates, factored_rms) = self.factored_rms.update(gradients, factored_rms, parameters, arguments)?;
        if let Some(clipping) = &self.clipping {
            updates = clipping.update(updates, (), parameters, arguments)?.0;
        }

        let learning_rate = match (&self.learning_rate, learning_rate.into_iter().next()) {
            (Some(scale), Some(learning_rate)) => {
                let (scaled, learning_rate) = scale.update(updates, learning_rate, parameters, arguments)?;
                updates = scaled;
                vec![learning_rate]
            }
            (None, None) => Vec::new(),
            _ => {
                return Err(OptimizerError::StructureMismatch {
                    message: "the state of `Adafactor` does not match its configuration".to_string(),
                });
            }
        };
        if self.multiply_by_parameter_scale {
            updates = ScaleByParameterBlockRms::new().update(updates, (), parameters, arguments)?.0;
        }

        let momentum = match (self.momentum(), momentum.into_iter().next()) {
            (Some(ema), Some(momentum)) => {
                let (averaged, momentum) = ema.update(updates, momentum, parameters, arguments)?;
                updates = averaged;
                vec![momentum]
            }
            (None, None) => Vec::new(),
            _ => {
                return Err(OptimizerError::StructureMismatch {
                    message: "the state of `Adafactor` does not match its configuration".to_string(),
                });
            }
        };

        // Adding decay here keeps it out of the moving average and independent of the learning rate.
        let updates = self.weight_decay.apply(updates, parameters, arguments)?;
        let (updates, ()) = Scale::new(-1.0)?.update(updates, (), parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, AdafactorState { factored_rms, learning_rate, momentum }))
    }
}

parameterized_state! {
    /// State of [`Sm3`] for parameters of type `S`. The constant learning rate needs no step count.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Sm3State<P, S> with family Sm3StateFamily {
        /// Per-axis accumulators and per-element momentum for [`ScaleBySm3`].
        sm3: ScaleBySm3State<P, S>,
    }
}

impl<P: Parameter, S> Sm3State<P, S> {
    /// Returns the accumulators and momentum tracked by [`ScaleBySm3`].
    #[inline]
    pub fn sm3(&self) -> &ScaleBySm3State<P, S> {
        &self.sm3
    }
}

/// SM3 estimates each squared gradient using one accumulator per index along each axis, following [Anil et al.
/// (2019)](https://arxiv.org/abs/1901.11150). Each parameter needs a static shape and rank 1 or higher. Initialization
/// returns [`OptimizerError::InvalidConfiguration`] for a scalar or dynamic shape.
///
/// At step `t ≥ 1`, let `g` be the gradient `gₜ` at `θₜ₋₁`. For a matrix, row `i` and column `j` each supply an
/// estimate. SM3 uses the smaller one, incorporates the new squared gradient, then stores the largest estimate in each
/// row and column for the next step.
///
/// ```text
/// νᵢⱼ = gᵢⱼ² + min(rᵢ, cⱼ)
/// aᵢⱼ = gᵢⱼ / √(νᵢⱼ + ε)   where νᵢⱼ + ε > 0
/// aᵢⱼ = 0                  where νᵢⱼ + ε = 0
/// rᵢ  = maxⱼ νᵢⱼ
/// cⱼ  = maxᵢ νᵢⱼ
/// mₜ  = β₁ · mₜ₋₁ + (1 − β₁) · aₜ
/// uₜ  = −η · mₜ
/// ```
///
/// The row and column accumulators `rᵢ` and `cⱼ` start at zero. For higher ranks, [`ScaleBySm3`] takes the minimum over
/// all axes and updates each axis with the maximum of `ν` over the others. A vector stores `ν` directly.
///
/// The stabilizer `ε` defaults to `1e-8`. Momentum `mₜ` starts at zero and uses decay `β₁ = 0.9` by default. [`Scale`]
/// multiplies the momentum by the negative of the constant learning rate `η`. Add the resulting `uₜ` to the parameters.
///
/// # References
///
///   - Anil et al. (2019). [Memory-Efficient Adaptive Optimization](https://arxiv.org/abs/1901.11150).
#[derive(Clone, Debug, PartialEq)]
pub struct Sm3 {
    /// Constant learning rate.
    learning_rate: f64,

    /// Per-axis second moment estimates and momentum settings.
    sm3: ScaleBySm3,
}

impl Sm3 {
    /// Creates [`Sm3`] with a constant learning rate, momentum decay `0.9` and `ε = 1e-8`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `learning_rate` is not finite.
    pub fn new(learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_finite("learning_rate", learning_rate)?;
        Ok(Self { learning_rate, sm3: ScaleBySm3::new() })
    }

    /// Sets the momentum decay `β₁` in [`ScaleBySm3`]. Use zero to take the current rescaled gradient directly.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `momentum` is not in `[0, 1)`.
    pub fn with_momentum(mut self, momentum: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("momentum", momentum)?;
        self.sm3 = self.sm3.with_beta1(momentum)?;
        Ok(self)
    }

    /// Sets `ε`, the stabilizer added to the second moment inside the square root.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.sm3 = self.sm3.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Returns the constant learning rate before negation.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the [`ScaleBySm3`] settings for second moments and momentum.
    #[inline]
    pub fn sm3(&self) -> &ScaleBySm3 {
        &self.sm3
    }
}

impl<P: OptimizerValue> Optimizer<P> for Sm3 {
    type State<S: Parameterized<P>> = Sm3State<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(Sm3State { sm3: self.sm3.initialize(parameters)? })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, sm3) = self.sm3.update(gradients, state.sm3, parameters, arguments)?;
        let (updates, ()) = Scale::new(-self.learning_rate)?.update(updates, (), parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, Sm3State { sm3 }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, f16};

    use crate::macros::check_optimizer_builders;
    use crate::optimizers::tests::assert_non_root_decay;
    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates_with_state};

    use super::*;

    #[test]
    fn test_adafactor_new() {
        for optimizer in [Adafactor::new(), Adafactor::default()] {
            assert_eq!(optimizer.factored_rms(), &ScaleByFactoredRms::new());
            assert_eq!(optimizer.clipping(), Some(&ClipByBlockRms::new(1.0).unwrap()));
            assert_eq!(optimizer.learning_rate(), None);
            assert!(optimizer.multiply_by_parameter_scale());
            assert_eq!(optimizer.momentum(), None);
            assert!(optimizer.weight_decay().is_none());
        }
    }

    #[test]
    fn test_adafactor_with_learning_rate() {
        assert_eq!(Adafactor::new().with_learning_rate(0.5).learning_rate(), Some(&0.5));
    }

    #[test]
    fn test_adafactor_with_factored_rms() {
        let rms = ScaleByFactoredRms::new().with_factored(false);
        assert_eq!(Adafactor::new().with_factored_rms(rms.clone()).factored_rms(), &rms);
    }

    check_optimizer_builders! {
        let optimizer = Adafactor::new();
        test_adafactor_with_clipping_threshold =>
            assert_eq!(optimizer.with_clipping_threshold(None).unwrap().clipping(), None);
        test_adafactor_with_clipping_threshold_invalid => assert!(matches!(
            optimizer.with_clipping_threshold(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`threshold` must be positive and finite but got `0`",
        ));
        test_adafactor_with_multiply_by_parameter_scale =>
            assert!(!optimizer.with_multiply_by_parameter_scale(false).multiply_by_parameter_scale());
        test_adafactor_with_momentum => assert_eq!(
            optimizer.with_momentum(0.9).unwrap().momentum(),
            Some(Ema::new(0.9).unwrap().with_debias(false).with_accumulator_data_type(DataType::F32).unwrap()),
        );
    }

    #[test]
    fn test_adafactor_with_momentum_data_type() {
        let optimizer =
            Adafactor::default().with_momentum(0.9).unwrap().with_momentum_data_type(DataType::BF16).unwrap();
        assert_eq!(
            optimizer.momentum(),
            Some(Ema::new(0.9).unwrap().with_debias(false).with_accumulator_data_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_adafactor_with_weight_decay() {
        assert_eq!(Adafactor::new().with_weight_decay(0.5).unwrap().weight_decay().unwrap().rate(), 0.5);
    }

    #[test]
    fn test_adafactor_with_weight_decay_mask() {
        let optimizer = Adafactor::new().with_weight_decay(0.5).unwrap().with_weight_decay_mask(|path| !path.is_root());
        assert_non_root_decay(optimizer.weight_decay().unwrap());
    }

    #[test]
    fn test_adafactor_initialize() {
        assert_eq!(state_paths(&Adafactor::new()).len(), 7);
        assert_eq!(
            state_paths(&Adafactor::new().with_learning_rate(0.5f64).with_momentum(0.9).unwrap())[7..],
            [
                "$.learning_rate[0].count",
                "$.momentum[0].count",
                "$.momentum[0].ema[\"bias\"]",
                "$.momentum[0].ema[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_adafactor_update() {
        // The first direction is one. Default parameter scaling and negation give the change −3.
        let (updates, state) = vector_updates_with_state(&Adafactor::default(), &[3.0], &[&[2.0]]);
        assert_eq!(updates, vec![vec![-3.0]]);
        assert_eq!(state.factored_rms().count(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_adafactor_update_mixed_precision() {
        // The scheduled direction overflows in half precision before the parameter scale brings it back into range.
        let optimizer = Adafactor::new().with_learning_rate(100_000.0);
        let parameter = Array::scalar(0.001f32).unwrap();
        let gradient = Array::scalar(f16::from_f32(1.0)).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, _) = optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(update, Array::scalar(f16::from_f32(-100.0)).unwrap());
    }

    #[test]
    fn test_adafactor_update_mismatched_state() {
        let parameters = Array::scalar(1f32).unwrap();
        let state = Adafactor::new().initialize(&parameters).unwrap();
        assert!(state.learning_rate().is_none() && state.momentum().is_none());

        let scheduled = Adafactor::new().with_learning_rate(0.5);
        let momentum = Adafactor::new().with_momentum(0.9).unwrap();
        let arguments = UpdateArguments::new();
        let expected = Err(OptimizerError::StructureMismatch {
            message: "the state of `Adafactor` does not match its configuration".to_string(),
        });
        assert_eq!(scheduled.update(parameters.clone(), state.clone(), &parameters, &arguments), expected);
        assert_eq!(momentum.update(parameters.clone(), state, &parameters, &arguments), expected);
    }

    #[test]
    fn test_adafactor_update_with_weight_decay_mask() {
        // The rate scales both updates to a quarter of the parameter value. Only the second leaf decays, so its final
        // update includes another `-0.5 · 4` regardless of the order in which we set the mask and decay rate.
        let parameters = (Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap());
        let gradients = (Array::scalar(1.0f32).unwrap(), Array::scalar(1.0f32).unwrap());
        let optimizer = Adafactor::new().with_learning_rate(0.25);
        let masked_first = optimizer
            .clone()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().tuple_index(1))
            .with_weight_decay(0.5)
            .unwrap();
        let masked_last = optimizer
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().tuple_index(1));

        for optimizer in [masked_first, masked_last] {
            let state = optimizer.initialize(&parameters).unwrap();
            let (updates, _) =
                optimizer.update(gradients.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
            assert_eq!(updates, (Array::scalar(-0.5f32).unwrap(), Array::scalar(-3.0f32).unwrap()));
        }
    }

    #[test]
    fn test_adafactor_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.adafactor()`.
        const ADAFACTOR: [[f32; 9]; 4] = [
            [-1.3228756, 1.3228756, -1.3228756, -1.1636868, 1.1636868, -1.1636868, 1.1636868, -1.1636868, 1.1636868],
            [0.4260401, -0.6986278, -0.30629817, -0.6502671, -1.244509, 1.1892445, -0.46750435, 0.5455744, -0.7262876],
            [
                -0.5294913,
                0.19005878,
                0.34597233,
                0.5452712,
                -0.24752602,
                -1.0646795,
                -0.99989873,
                -0.965114,
                0.24763311,
            ],
            [
                -0.6305648,
                -0.54084456,
                0.84630877,
                -0.5678469,
                1.5844336,
                -0.19112726,
                1.7065395,
                -0.7336956,
                -1.0457053,
            ],
        ];

        // Optax 9ecde04b: `optax.adafactor(0.1, min_dim_size_to_factor=2)`.
        const ADAFACTOR_FACTORED: [[f32; 9]; 4] = [
            [
                -0.13228756,
                0.13228756,
                -0.13228756,
                -0.18970524,
                0.046505325,
                -0.07498758,
                0.077929385,
                -0.12736009,
                0.12321717,
            ],
            [
                0.080043346,
                -0.13125643,
                -0.057546526,
                -0.095419526,
                -0.12221555,
                0.12165738,
                -0.03830637,
                0.06541825,
                -0.08546931,
            ],
            [
                -0.169601,
                0.060877595,
                0.11081816,
                0.07578816,
                -0.020368319,
                -0.14458574,
                -0.10885752,
                -0.14042795,
                0.027689897,
            ],
            [
                -0.114628784,
                -0.09831876,
                0.15384834,
                -0.048134316,
                0.1379595,
                -0.019655736,
                0.16754217,
                -0.07114055,
                -0.09122155,
            ],
        ];

        // Optax 9ecde04b: `optax.adafactor(0.1, min_dim_size_to_factor=2, multiply_by_parameter_scale=False,
        // clipping_threshold=None, momentum=0.9, weight_decay_rate=0.01)`.
        const ADAFACTOR_VARIANT: [[f32; 9]; 4] = [
            [
                -0.015000001,
                0.02,
                -0.030000001,
                -0.026653327,
                0.009082483,
                -0.009082805,
                0.026841052,
                -0.02618034,
                0.0033166544,
            ],
            [
                -0.007222909,
                0.007932782,
                -0.033464495,
                -0.033411615,
                -0.0025471435,
                0.0027460228,
                0.022399856,
                -0.018842656,
                -0.005582136,
            ],
            [
                -0.021783732,
                0.013377825,
                -0.02203704,
                -0.023913812,
                -0.0036024535,
                -0.010761866,
                0.0121478485,
                -0.030835867,
                -0.0032384829,
            ],
            [
                -0.029807126,
                0.0043510827,
                -0.008206138,
                -0.02649051,
                0.009517895,
                -0.011564276,
                0.02761557,
                -0.035205767,
                -0.011717108,
            ],
        ];

        assert_parity(&parity_updates(&Adafactor::new()), &ADAFACTOR);
        assert_parity(
            &parity_updates(
                &Adafactor::new()
                    .with_learning_rate(0.1)
                    .with_factored_rms(ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2)),
            ),
            &ADAFACTOR_FACTORED,
        );
        assert_parity(
            &parity_updates(
                &Adafactor::new()
                    .with_learning_rate(0.1)
                    .with_factored_rms(ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2))
                    .with_multiply_by_parameter_scale(false)
                    .with_clipping_threshold(None)
                    .unwrap()
                    .with_momentum(0.9)
                    .unwrap()
                    .with_weight_decay(0.01)
                    .unwrap(),
            ),
            &ADAFACTOR_VARIANT,
        );
    }

    #[test]
    fn test_sm3_new() {
        let optimizer = Sm3::new(0.1).unwrap();
        assert_eq!(optimizer.learning_rate(), 0.1);
        assert_eq!(optimizer.sm3(), &ScaleBySm3::new());

        assert!(matches!(
            Sm3::new(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`learning_rate` must be finite but got `inf`",
        ));
    }

    check_optimizer_builders! {
        let optimizer = Sm3::new(0.1).unwrap();
        test_sm3_with_momentum => assert_eq!(optimizer.with_momentum(0.5).unwrap().sm3().beta1(), 0.5);
        test_sm3_with_epsilon => assert_eq!(optimizer.with_epsilon(0.0).unwrap().sm3().epsilon(), 0.0);
    }

    #[test]
    fn test_sm3_initialize() {
        let state = Sm3::new(0.1).unwrap().initialize(&Array::vector(vec![1f32]).unwrap()).unwrap();
        assert_eq!(
            state.parameter_paths().map(|path| path.to_string()).collect::<Vec<_>>(),
            vec!["$.sm3.accumulators", "$.sm3.momenta"],
        );
    }

    #[test]
    fn test_sm3_update() {
        // The negative learning rate scales the outgoing update only.
        let optimizer = Sm3::new(0.5).unwrap().with_momentum(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0], &[&[2.0]]);
        assert_eq!(updates, vec![vec![-0.25]]);
        assert_eq!(state.sm3().momenta()[0], Array::vector(vec![0.5f32]).unwrap());
    }

    #[test]
    fn test_sm3_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.sm3(0.1)`.
        const SM3: [[f32; 9]; 4] = [
            [
                -0.009999995,
                0.009999999,
                -0.010000001,
                -0.01,
                0.009999995,
                -0.009999999,
                0.010000001,
                -0.010000001,
                0.010000001,
            ],
            [
                -0.004527861,
                0.0011913114,
                -0.0121622775,
                -0.013472134,
                0.002999995,
                -0.0019289308,
                0.0065746433,
                -0.005286093,
                0.0039612893,
            ],
            [
                -0.013445499,
                0.0040536043,
                -0.005600824,
                -0.008944926,
                0.001775495,
                -0.007961468,
                0.0010376789,
                -0.010720332,
                0.0049901013,
            ],
            [
                -0.017399078,
                -0.00043423884,
                0.0017905597,
                -0.009966086,
                0.005680429,
                -0.0078553865,
                0.007533032,
                -0.012505442,
                0.00056036003,
            ],
        ];

        assert_parity(&parity_updates(&Sm3::new(0.1).unwrap()), &SM3);
    }
}
