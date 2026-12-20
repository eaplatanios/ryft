//! Use [`AddDecayedWeights`] for a fixed decay rate or [`ScheduledWeightDecay`] to vary it by step. Position either
//! rule in a [`Chain`](crate::Chain) to control whether the decay term contributes to the optimizer's running
//! statistics.

use std::fmt::{Debug, Formatter, Result as FormattingResult};
use std::sync::Arc;

use ryft_core::{Add, DataType, Mul, ParameterPath, Parameterized};

use crate::transformations::scaling::ScaleByScheduleState;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, Schedule, UpdateContext, statistic_type,
    validate_finite, validate_parameters,
};

/// Adds `rate · θ` to the incoming update `u` for each selected parameter `θ`. The default rate is zero and all
/// parameters are selected. A zero rate still checks that the updates match the parameters and leaves every update
/// unchanged, even when a parameter is infinite or NaN. Use [`Self::with_mask`] to exclude biases or normalization
/// scales. To vary the rate with the step count, use [`ScheduledWeightDecay`].
///
/// For decoupled weight decay, place this transformation after adaptive rescaling and before multiplying by the
/// negative learning rate `−η`. The new parameter is `(1 − η · rate) · θ − η · u`, and the decay term stays out
/// of the moment estimates. [`AdamW`](crate::AdamW) uses this ordering from
/// [Loshchilov and Hutter (2019)](https://arxiv.org/abs/1711.05101).
#[derive(Clone, Default)]
pub struct AddDecayedWeights {
    /// Coefficient of the parameter in the decay term.
    rate: f64,

    /// Selects parameters by path. [`None`] selects all parameters.
    mask: Option<Arc<dyn Fn(&ParameterPath) -> bool + Send + Sync>>,
}

impl AddDecayedWeights {
    /// Replaces each update with `update + rate · parameter`. A negative `rate` reverses the decay.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `rate` is not finite.
    #[inline]
    pub fn new(rate: f64) -> Result<Self, OptimizerError> {
        validate_finite("rate", rate)?;
        Ok(Self { rate, mask: None })
    }

    /// Changes the decay rate without replacing this transformation's mask.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the rate is not finite. The error identifies
    /// `weight_decay`.
    #[inline]
    pub fn with_rate(mut self, rate: f64) -> Result<Self, OptimizerError> {
        validate_finite("weight_decay", rate)?;
        self.rate = rate;
        Ok(self)
    }

    /// Applies decay only to parameters for which `mask` returns `true`. Each [`ParameterPath`] comes from
    /// [`Parameterized::named_parameters`]. Updates for all other parameters pass through unchanged.
    #[inline]
    pub fn with_mask<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(mut self, mask: Mask) -> Self {
        self.mask = Some(Arc::new(mask));
        self
    }

    /// Returns the coefficient that multiplies each selected parameter.
    #[inline]
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Returns whether the mask selects `path`, regardless of the decay rate. Without a mask, every path is selected.
    #[inline]
    pub fn decays(&self, path: &ParameterPath) -> bool {
        self.mask.as_ref().is_none_or(|mask| mask(path))
    }

    /// Adds weight decay using the paths returned by [`validate_parameters`] for `updates` and `parameters`.
    /// A zero rate skips the parameter traversal and the mask.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut updates: S,
        paths: &[ParameterPath],
    ) -> Result<S, OptimizerError> {
        // Multiplying a non-finite parameter by zero would turn its update into a NaN.
        if self.rate == 0.0 {
            return Ok(updates);
        }

        for ((update, parameter), path) in updates.parameters_mut().zip(parameters.parameters()).zip(paths) {
            if !self.decays(path) {
                continue;
            }

            let data_type = update.r#type().data_type();
            let statistic_type = decay_data_type(data_type, parameter.r#type().data_type());
            let parameter = parameter.convert_to(statistic_type)?;
            let decay = Mul::mul(&parameter.fill_like(self.rate)?, &parameter)?;
            *update = Add::add(&update.convert_to(statistic_type)?, &decay)?.convert_to(data_type)?;
        }

        Ok(updates)
    }
}

impl Debug for AddDecayedWeights {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        // The predicate cannot be formatted, but its presence distinguishes a masked transformation.
        formatter
            .debug_struct("AddDecayedWeights")
            .field("rate", &self.rate)
            .field("masked", &self.mask.is_some())
            .finish()
    }
}

impl<P: OptimizerValue> Optimizer<P> for AddDecayedWeights {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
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
        Ok((self.apply_to_validated(parameters, gradients, &paths)?, state))
    }
}

/// Adds `schedule(t) · θ` to each update, starting at step zero. Use [`Masked`](crate::Masked) to restrict decay to
/// selected parameters. A zero rate skips decay even for non-finite parameters.
///
/// To vary the decay independently of the learning rate, place this transformation between
/// [`ScaleByAdam`](crate::ScaleByAdam) and [`ScaleBySchedule::learning_rate`](crate::ScaleBySchedule::learning_rate).
/// For a constant rate, [`AddDecayedWeights`] needs no state. To adjust the rate between steps, pass an
/// [`AdjustableSchedule`](crate::AdjustableSchedule) and call [`ScaleByScheduleState::with_value`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledWeightDecay<Decay: Schedule> {
    /// Weight decay coefficient at each update.
    schedule: Decay,
}

impl<Decay: Schedule> ScheduledWeightDecay<Decay> {
    /// Uses the value returned by `schedule` at the current step as the decay rate.
    #[inline]
    pub fn new(schedule: Decay) -> Self {
        Self { schedule }
    }

    /// Returns the schedule for the decay rate.
    #[inline]
    pub fn schedule(&self) -> &Decay {
        &self.schedule
    }
}

impl<P: OptimizerValue, Decay: Schedule> Optimizer<P> for ScheduledWeightDecay<Decay> {
    type State<S: Parameterized<P>> = ScaleByScheduleState<P>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        ScaleByScheduleState::new(self, parameters, &self.schedule, false)
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        validate_parameters(&gradients, parameters)?;

        let (rate, state) = state.advance(&self.schedule, false)?;
        let disabled = rate.equal(&rate.fill_like(0f64)?)?;

        for (gradient, parameter) in gradients.parameters_mut().zip(parameters.parameters()) {
            let data_type = gradient.r#type().data_type();
            let statistic_type = decay_data_type(data_type, parameter.r#type().data_type());
            let decay = Mul::mul(&rate.convert_to(statistic_type)?, &parameter.convert_to(statistic_type)?)?;
            let update = Add::add(&gradient.convert_to(statistic_type)?, &decay)?.convert_to(data_type)?;

            // Preserve the incoming update exactly at a zero rate, even for a non-finite parameter.
            *gradient = disabled.select(gradient, &update)?;
        }

        Ok((gradients, state))
    }
}

/// Keeps a wide parameter intact until multiplication by a possibly small decay rate.
fn decay_data_type(update: DataType, parameter: DataType) -> DataType {
    if parameter == DataType::F64 { DataType::F64 } else { statistic_type(update) }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, bf16};

    use crate::tests::{assert_parity, parity_updates};
    use crate::{AdjustableSchedule, PolynomialSchedule};

    use super::*;

    #[test]
    fn test_add_decayed_weights_new() {
        assert_eq!(AddDecayedWeights::new(0.5).unwrap().rate(), 0.5);

        assert!(matches!(
            AddDecayedWeights::new(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`rate` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_add_decayed_weights_with_mask() {
        let unmasked = AddDecayedWeights::default();
        let masked = unmasked.clone().with_mask(|path| path != &ParameterPath::root().tuple_index(1));
        let first = ParameterPath::root().tuple_index(0);
        let second = ParameterPath::root().tuple_index(1);
        assert!(unmasked.decays(&first));
        assert!(unmasked.decays(&second));
        assert!(masked.decays(&first));
        assert!(!masked.decays(&second));
        assert_eq!(format!("{unmasked:?}"), "AddDecayedWeights { rate: 0.0, masked: false }");
        assert_eq!(format!("{masked:?}"), "AddDecayedWeights { rate: 0.0, masked: true }");
    }

    #[test]
    fn test_add_decayed_weights_update() {
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let updates = (Array::vector(vec![0.5f32, 0.5]).unwrap(), Array::scalar(bf16::from_f32(0.25)).unwrap());
        let decay = AddDecayedWeights::new(0.5).unwrap();
        let expected = (Array::vector(vec![1.0f32, 1.5]).unwrap(), Array::scalar(bf16::from_f32(2.25)).unwrap());
        assert_eq!(decay.update(&parameters, updates.clone(), ()), Ok((expected, ())));

        // Zero decay must also preserve finite updates to non-finite parameters.
        let infinite = (Array::vector(vec![f32::INFINITY, 2.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let zero = AddDecayedWeights::default();
        assert_eq!(zero.update(&infinite, updates.clone(), ()), Ok((updates.clone(), ())));

        // A new rate must still respect the original mask.
        let decay = zero.with_mask(|path| path != &ParameterPath::root().tuple_index(1)).with_rate(0.5).unwrap();
        let expected = (Array::vector(vec![1.0f32, 1.5]).unwrap(), Array::scalar(bf16::from_f32(0.25)).unwrap());
        assert_eq!(decay.update(&parameters, updates, ()), Ok((expected, ())));
    }

    #[test]
    fn test_add_decayed_weights_update_zero_rate_structure_mismatch() {
        let parameters = Array::vector(vec![1f32, 2.0]).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        assert!(matches!(
            AddDecayedWeights::default().update(&parameters, gradient, ()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the gradient at `$` to have shape `[2]` but got `[]`",
        ));
    }

    #[test]
    fn test_add_decayed_weights_update_reference_values() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.15, -0.3, 0.5, 0.5, -0.15, 0.22500001, -0.5, 0.65, -0.52500004],
            [0.014999997, 0.120000005, 0.35, 0.35000002, 0.23500001, -0.3525, -0.15, 0.0150000155, 0.3725],
            [0.36650002, -0.218, 0.08499999, 0.034999996, 0.008500002, 0.46225, -0.0150000155, 0.6165, -0.040250003],
            [0.30315, 0.010200009, -0.056499988, 0.2885, -0.34065002, 0.10847501, -0.71650004, 0.47815007, 0.35572502],
        ];

        assert_parity(&parity_updates(&AddDecayedWeights::new(0.1).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_add_decayed_weights_update_wide_parameter() {
        let parameter = Array::scalar(1e40f64).unwrap();
        let gradient = Array::scalar(0f32).unwrap();
        let decay = AddDecayedWeights::new(1e-20).unwrap();
        let (update, ()) = decay.update(&parameter, gradient.clone(), ()).unwrap();
        assert_eq!(update, Array::scalar(1e20f32).unwrap());

        let scheduled = ScheduledWeightDecay::new(1e-20);
        let state = scheduled.initialize(&parameter).unwrap();
        let (update, _) = scheduled.update(&parameter, gradient, state).unwrap();
        assert_eq!(update, Array::scalar((1e40 * f64::from(1e-20f32)) as f32).unwrap());
    }

    #[test]
    fn test_scheduled_weight_decay_update() {
        let schedule = PolynomialSchedule::linear(0.0, 0.5, 1).unwrap();
        let decay = ScheduledWeightDecay::new(&schedule);
        let parameters = Array::scalar(4.0f32).unwrap();
        let state = decay.initialize(&parameters).unwrap();
        let gradient = Array::scalar(1.0f32).unwrap();

        let infinite = Array::scalar(f32::INFINITY).unwrap();
        let negative_zero = Array::scalar(-0.0f32).unwrap();
        let (update, state) = decay.update(&infinite, negative_zero, state).unwrap();
        assert_eq!(update.elements::<f32>().unwrap()[0].to_bits(), (-0.0f32).to_bits());
        let (update, state) = decay.update(&parameters, gradient, state).unwrap();
        assert_eq!(update, Array::scalar(3.0f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scheduled_weight_decay_update_adjustable() {
        let schedule = AdjustableSchedule::new(0.125).unwrap();
        let decay = ScheduledWeightDecay::new(&schedule);
        let parameter = Array::scalar(4f32).unwrap();
        let state = decay.initialize(&parameter).unwrap();
        let rate = Array::scalar(0.5f32).unwrap();
        let state = state.with_value(rate.clone()).unwrap();
        let (update, state) = decay.update(&parameter, Array::scalar(1f32).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(3f32).unwrap());
        assert_eq!(state.value(), Some(&rate));
    }
}
