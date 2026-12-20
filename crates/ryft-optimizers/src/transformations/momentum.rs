//! Combine successive updates with [`Momentum`], which keeps a decaying sum, or [`Ema`], which keeps an exponential
//! moving average. In a [`Chain`](crate::Chain), placing either one before the learning rate lets the current rate
//! scale the whole history. Placing it afterward preserves the rate that scaled each past update. Both transformations
//! round their output to the input data type before the next stage of a chain.

use std::marker::PhantomData;

use ryft_core::{Add, DataType, Mul, Parameter, ParameterPath, Parameterized};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, bias_corrected, bias_correction,
    filled_statistics, initial_count, statistic_type, statistic_type_for, update_moment, validate_decay_rate,
    validate_finite, validate_floating_point, validate_parameters, validate_statistics,
};

/// Stores one decaying sum per parameter for [`Momentum`]. For example, the accumulator for `$.weights` appears at
/// `$.accumulator.weights`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct MomentumState<P: Parameter, S: Parameterized<P>> {
    /// Decaying sums with the same nesting and shapes as the parameters.
    accumulator: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> MomentumState<P, S> {
    /// Returns the running sums, initially zero. With Nesterov momentum these sums differ from the updates sent to the
    /// next stage.
    #[inline]
    pub fn accumulator(&self) -> &S {
        &self.accumulator
    }
}

/// Accumulates a decaying sum of updates. Given input `gₜ` and decay `μ`, the accumulator starts at `m₀ = 0` and
/// follows `mₜ = gₜ + μ · mₜ₋₁`.
///
/// The default update is `mₜ`. With [`Self::with_nesterov`] enabled, the update is `gₜ + μ · mₜ`, following
/// [Sutskever et al. (2013)](https://proceedings.mlr.press/v28/sutskever13.html). Both rules store `mₜ` for the next
/// step.
#[derive(Clone, Debug, PartialEq)]
pub struct Momentum {
    /// Weight `μ` on the previous accumulator.
    decay: f64,

    /// Whether to compute the output using Nesterov momentum.
    nesterov: bool,

    /// Storage type for all accumulators, or [`None`] to infer it from each parameter.
    accumulator_data_type: Option<DataType>,
}

impl Momentum {
    /// Creates a [`Momentum`] transformation with Nesterov momentum disabled. Any finite `decay` is allowed. With zero
    /// decay, the accumulator stores the current update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is not finite.
    #[inline]
    pub fn new(decay: f64) -> Result<Self, OptimizerError> {
        validate_finite("decay", decay)?;
        Ok(Self { decay, nesterov: false, accumulator_data_type: None })
    }

    /// Sets the weight of the previous accumulator, preserving the Nesterov and storage settings.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is not finite.
    #[inline]
    pub fn with_decay(mut self, decay: f64) -> Result<Self, OptimizerError> {
        validate_finite("decay", decay)?;
        self.decay = decay;
        Ok(self)
    }

    /// Enables Nesterov momentum when `nesterov` is `true`. The first update then multiplies the input by one plus the
    /// decay.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// Stores each accumulator in `data_type`. The computation uses `f64` for `f64` inputs and `f32` otherwise. A lower
    /// precision storage type saves space but rounds the accumulator carried into the next step. The output keeps the
    /// input data type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point type.
    #[inline]
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("accumulator_data_type", data_type)?;
        self.accumulator_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the weight on the previous accumulator.
    #[inline]
    pub fn decay(&self) -> f64 {
        self.decay
    }

    /// Returns whether the output uses Nesterov momentum.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Returns the explicit accumulator storage type, or [`None`] for the default of `f64` for `f64` parameters and
    /// `f32` otherwise.
    #[inline]
    pub fn accumulator_data_type(&self) -> Option<DataType> {
        self.accumulator_data_type
    }

    /// Checks the accumulator against the validated paths before adding momentum.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: MomentumState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, MomentumState<P, S>), OptimizerError> {
        validate_statistics("accumulator", paths, &state.accumulator, parameters)?;

        for (output, stored_accumulator) in gradients.parameters_mut().zip(state.accumulator.parameters_mut()) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let accumulator_type = stored_accumulator.r#type().data_type();
            let gradient = output.convert_to(statistic_type)?;

            // Nesterov momentum uses the updated accumulator before rounding it to the storage type.
            let decay = gradient.fill_like(self.decay)?;
            let accumulator = Add::add(&gradient, &Mul::mul(&decay, &stored_accumulator.convert_to(statistic_type)?)?)?;
            let update = if self.nesterov {
                Add::add(&gradient, &Mul::mul(&decay, &accumulator)?)?
            } else {
                accumulator.clone()
            };

            *output = update.convert_to(data_type)?;
            *stored_accumulator = accumulator.convert_to(accumulator_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = MomentumState {
            accumulator: S::from_parameters(structure, state.accumulator.into_parameters())?,
            parameter: PhantomData,
        };

        Ok((gradients, state))
    }
}

impl<P: OptimizerValue> Optimizer<P> for Momentum {
    type State<S: Parameterized<P>> = MomentumState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(MomentumState {
            accumulator: filled_statistics(parameters, 0.0, self.accumulator_data_type)?,
            parameter: PhantomData,
        })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Stores the uncorrected moving averages for [`Ema`] and the number of updates used to compute the bias correction.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct EmaState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates as a rank-0 `i32` array.
    count: P,

    /// Moving averages with the same nesting and shapes as the parameters.
    ema: S,
}

impl<P: Parameter, S: Parameterized<P>> EmaState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count starts at zero and saturates at
    /// `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the moving averages before bias correction. Each average starts at zero, even when the output uses bias
    /// correction.
    #[inline]
    pub fn ema(&self) -> &S {
        &self.ema
    }
}

/// Replaces each update with an exponential moving average. For an input `g`, decay `β` and previous average `m`,
/// the new average is `m′ = (1 − β) · g + β · m`.
///
/// The average starts at zero, which biases early updates toward zero. By default, step `t` returns `m′ / (1 − βᵗ)`,
/// counting the current step from `1`. This makes the first output equal to the first input. Disable correction with
/// [`Self::with_debias`] to return `m′` directly. Both modes store the uncorrected average. The correction factor uses
/// `f64` when any gradient uses `f64` and `f32` otherwise.
///
/// [`Optimizer::initialize`] returns [`OptimizerError::StructureMismatch`] if there is no parameter from which to
/// create the step counter.
#[derive(Clone, Debug, PartialEq)]
pub struct Ema {
    /// Weight `β` on the previous average.
    decay: f64,

    /// Whether to correct the output for the initial zero average.
    debias: bool,

    /// Storage type for all averages, or [`None`] to infer it from each parameter.
    accumulator_data_type: Option<DataType>,
}

impl Ema {
    /// Creates an [`Ema`] that gives weight `decay` to the previous average and corrects the output for initialization
    /// bias. Use [`Self::with_debias`] to disable this correction for momentum.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is outside `[0, 1)` or NaN.
    #[inline]
    pub fn new(decay: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("decay", decay)?;
        Ok(Self { decay, debias: true, accumulator_data_type: None })
    }

    /// Sets the weight of the previous average, preserving the bias correction and storage settings.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay` is outside `[0, 1)` or NaN.
    #[inline]
    pub fn with_decay(mut self, decay: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("decay", decay)?;
        self.decay = decay;
        Ok(self)
    }

    /// Controls bias correction of the output. Set `debias` to `false` to return the uncorrected moving average.
    #[inline]
    pub fn with_debias(mut self, debias: bool) -> Self {
        self.debias = debias;
        self
    }

    /// Stores each average in `data_type`. As with [`Momentum::with_accumulator_data_type`], the computation uses `f64`
    /// for `f64` inputs and `f32` otherwise. Lower precision storage rounds the average carried into the next step. The
    /// output keeps the input data type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point type.
    #[inline]
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("accumulator_data_type", data_type)?;
        self.accumulator_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the weight on the previous average.
    #[inline]
    pub fn decay(&self) -> f64 {
        self.decay
    }

    /// Returns whether the output includes the correction for initialization bias.
    #[inline]
    pub fn debias(&self) -> bool {
        self.debias
    }

    /// Returns the explicit storage type, or [`None`] for the default of `f64` for `f64` parameters and `f32`
    /// otherwise.
    #[inline]
    pub fn accumulator_data_type(&self) -> Option<DataType> {
        self.accumulator_data_type
    }

    /// Checks the moving average against the validated paths before updating it.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: EmaState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, EmaState<P, S>), OptimizerError> {
        validate_statistics("ema", paths, &state.ema, parameters)?;

        let count = state.count.increment_count()?;
        let correction = if self.debias {
            let step = count.convert_to(statistic_type_for(&gradients))?;
            Some(bias_correction(&step, self.decay)?)
        } else {
            None
        };

        for (output, stored_average) in gradients.parameters_mut().zip(state.ema.parameters_mut()) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let average_type = stored_average.r#type().data_type();
            let gradient = output.convert_to(statistic_type)?;
            let average = update_moment(&gradient, &stored_average.convert_to(statistic_type)?, self.decay)?;
            let update = match &correction {
                Some(correction) => bias_corrected(&average, correction)?,
                None => average.clone(),
            };
            *output = update.convert_to(data_type)?;
            *stored_average = average.convert_to(average_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = EmaState { count, ema: S::from_parameters(structure, state.ema.into_parameters())? };

        Ok((gradients, state))
    }
}

impl<P: OptimizerValue> Optimizer<P> for Ema {
    type State<S: Parameterized<P>> = EmaState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(EmaState {
            count: initial_count(self, parameters)?,
            ema: filled_statistics(parameters, 0.0, self.accumulator_data_type)?,
        })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, Typed};

    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates, vector_updates_with_state};

    use super::*;

    #[test]
    fn test_momentum_new() {
        let momentum = Momentum::new(0.9).unwrap();
        assert_eq!(momentum.decay(), 0.9);
        assert!(!momentum.nesterov());
        assert_eq!(momentum.accumulator_data_type(), None);

        assert!(matches!(
            Momentum::new(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`decay` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_momentum_with_decay() {
        let momentum = Momentum::new(0.0).unwrap().with_nesterov(true).with_decay(-0.5).unwrap();
        assert_eq!(momentum.decay(), -0.5);
        assert!(momentum.nesterov());

        assert!(matches!(
            momentum.with_decay(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`decay` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_momentum_with_nesterov() {
        assert!(Momentum::new(0.9).unwrap().with_nesterov(true).nesterov());
    }

    #[test]
    fn test_momentum_with_accumulator_data_type() {
        let momentum = Momentum::new(0.5).unwrap().with_accumulator_data_type(DataType::BF16).unwrap();
        assert_eq!(momentum.accumulator_data_type(), Some(DataType::BF16));
        let parameters = vec![Array::vector(vec![1.0f32]).unwrap()];
        assert_eq!(momentum.initialize(&parameters).unwrap().accumulator()[0].r#type().data_type(), DataType::BF16);

        assert!(matches!(
            Momentum::new(0.5).unwrap().with_accumulator_data_type(DataType::Boolean),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`accumulator_data_type` must be a signed floating-point data type but got `bool`",
        ));
    }

    #[test]
    fn test_momentum_initialize() {
        assert_eq!(
            state_paths(&Momentum::new(0.9).unwrap()),
            vec!["$.accumulator[\"bias\"]", "$.accumulator[\"weights\"]"],
        );
    }

    #[test]
    fn test_momentum_update() {
        // With `μ = 0.5`, the gradients `2` and `1` give accumulator values `2` and `1 + 0.5 · 2 = 2`. Nesterov
        // momentum uses the new value at each step, giving updates `2 + 0.5 · 2 = 3` and `1 + 0.5 · 2 = 2`.
        let momentum = Momentum::new(0.5).unwrap();
        assert_eq!(vector_updates(&momentum, &[0.0], &[&[2.0], &[1.0]]), vec![vec![2.0], vec![2.0]]);
        assert_eq!(
            vector_updates(&momentum.with_nesterov(true), &[0.0], &[&[2.0], &[1.0]]),
            vec![vec![3.0], vec![2.0]],
        );
    }

    #[test]
    fn test_momentum_update_rejects_a_broadcastable_state() {
        let optimizer = Momentum::new(0.5).unwrap();
        let state = optimizer.initialize(&Array::scalar(1.0f32).unwrap()).unwrap();
        let parameters = Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap();
        assert!(matches!(
            optimizer.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `accumulator` at `$` to have shape `[3]` but got `[]`",
        ));
    }

    #[test]
    fn test_momentum_update_reference_trajectory() {
        const MOMENTUM: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [0.030000005, 0.08999999, 0.34, 0.52000004, 0.22, -0.24, -0.14000002, 0.2, -0.13000003],
            [0.324, -0.028000012, 0.07200001, 0.26600003, 0.226, 0.258, 0.13799998, 0.56, -0.20400003],
            [0.45920002, 0.1276, -0.29239997, 0.31280002, -0.119200006, 0.2564, -0.3396, 0.648, 0.13679999],
        ];

        let optimizer = Momentum::new(0.8).unwrap();
        assert_parity(&parity_updates(&optimizer), &MOMENTUM);

        const MOMENTUM_NESTEROV: [[f32; 9]; 4] = [
            [0.18, -0.36, 0.54, 0.72, -0.18, 0.36, -0.54, 0.9, -1.08],
            [-0.025999997, 0.322, 0.372, 0.61600006, 0.476, -0.592, -0.012000009, -0.03999999, 0.24599996],
            [0.55920005, -0.122400016, -0.1424, 0.06280002, 0.2308, 0.65639997, 0.3604, 0.84800005, -0.2632],
            [0.56736004, 0.25208002, -0.58392, 0.35024002, -0.39536002, 0.25512, -0.72168, 0.7184, 0.40944],
        ];

        let optimizer = Momentum::new(0.8).unwrap().with_nesterov(true);
        assert_parity(&parity_updates(&optimizer), &MOMENTUM_NESTEROV);
    }

    #[test]
    fn test_ema_new() {
        let ema = Ema::new(0.9).unwrap();
        assert_eq!(ema.decay(), 0.9);
        assert!(ema.debias());
        assert_eq!(ema.accumulator_data_type(), None);

        assert!(matches!(
            Ema::new(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_ema_with_decay() {
        let ema = Ema::new(0.0).unwrap().with_debias(false).with_accumulator_data_type(DataType::BF16).unwrap();
        let ema = ema.with_decay(0.75).unwrap();
        assert_eq!(ema.decay(), 0.75);
        assert!(!ema.debias());
        assert_eq!(ema.accumulator_data_type(), Some(DataType::BF16));

        assert!(matches!(
            ema.with_decay(-0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay` must be in `[0, 1)` but got `-0.5`",
        ));
    }

    #[test]
    fn test_ema_with_debias() {
        assert!(!Ema::new(0.9).unwrap().with_debias(false).debias());
    }

    #[test]
    fn test_ema_with_accumulator_data_type() {
        let ema = Ema::new(0.9).unwrap().with_accumulator_data_type(DataType::F64).unwrap();
        assert_eq!(ema.accumulator_data_type(), Some(DataType::F64));

        assert!(matches!(
            ema.with_accumulator_data_type(DataType::Boolean),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`accumulator_data_type` must be a signed floating-point data type but got `bool`",
        ));
    }

    #[test]
    fn test_ema_initialize() {
        assert_eq!(state_paths(&Ema::new(0.9).unwrap()), vec!["$.count", "$.ema[\"bias\"]", "$.ema[\"weights\"]"]);
    }

    #[test]
    fn test_ema_update() {
        // With `β = 0.5`, gradients `2` and `1` give averages `1` and `0.5 + 0.5 = 1`. The bias correction changes the
        // outputs to `1 / 0.5 = 2` and `1 / 0.75`.
        let ema = Ema::new(0.5).unwrap();
        let (updates, state) = vector_updates_with_state(&ema, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![2.0], vec![1.0f32 / 0.75]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.ema()[0], Array::vector(vec![1.0f32]).unwrap());

        assert_eq!(vector_updates(&ema.with_debias(false), &[0.0], &[&[2.0], &[1.0]]), vec![vec![1.0], vec![1.0]]);
    }

    #[test]
    fn test_ema_update_corrects_bias_in_the_widest_gradient_precision() {
        let ema = Ema::new(0.9).unwrap();
        let parameters = (Array::scalar(0.0f64).unwrap(), Array::scalar(0.0f32).unwrap());
        let gradients = (Array::scalar(1.0f32).unwrap(), Array::scalar(1.0f64).unwrap());
        let state = ema.initialize(&parameters).unwrap();
        let (updates, _) = ema.update(&parameters, gradients.clone(), state).unwrap();
        assert_eq!(updates, gradients);
    }

    #[test]
    fn test_ema_update_reference_trajectory() {
        const EMA: [[f32; 9]; 4] = [
            [
                0.10000002,
                -0.20000003,
                0.30000004,
                0.40000007,
                -0.10000002,
                0.20000003,
                -0.30000004,
                0.50000006,
                -0.6000001,
            ],
            [
                0.01666667,
                0.050000004,
                0.18888892,
                0.28888893,
                0.12222224,
                -0.13333336,
                -0.077777795,
                0.111111134,
                -0.072222255,
            ],
            [
                0.1327869,
                -0.011475414,
                0.029508201,
                0.109016396,
                0.09262296,
                0.10573769,
                0.056557376,
                0.22950822,
                -0.08360658,
            ],
            [
                0.15555558,
                0.043224934,
                -0.09905149,
                0.10596206,
                -0.040379405,
                0.086856365,
                -0.11504065,
                0.21951221,
                0.046341456,
            ],
        ];

        let optimizer = Ema::new(0.8).unwrap().with_debias(true);
        assert_parity(&parity_updates(&optimizer), &EMA);

        const EMA_BIASED: [[f32; 9]; 4] = [
            [
                0.020000001,
                -0.040000003,
                0.060000002,
                0.080000006,
                -0.020000001,
                0.040000003,
                -0.060000002,
                0.1,
                -0.120000005,
            ],
            [0.006, 0.018, 0.068, 0.104, 0.044, -0.048000004, -0.028000003, 0.040000003, -0.026000008],
            [0.0648, -0.0056000017, 0.014400002, 0.0532, 0.0452, 0.05159999, 0.027599998, 0.112, -0.04080001],
            [0.09184001, 0.02552, -0.05848, 0.06256, -0.023839999, 0.051279996, -0.06792, 0.1296, 0.027359996],
        ];

        let optimizer = Ema::new(0.8).unwrap().with_debias(false);
        assert_parity(&parity_updates(&optimizer), &EMA_BIASED);
    }
}
