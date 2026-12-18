//! Choose the sign and size of the step at the end of a [`Chain`](crate::Chain).
//! [`apply_updates`](crate::apply_updates) adds the step to the parameters, so gradient descent needs a negative
//! multiplier. Use [`Scale`] for a fixed multiplier or [`ScaleBySchedule::learning_rate`] to negate a learning rate
//! that changes with the step count. To suppress updates entirely, use [`SetToZero`].

use ryft_core::{Mul, Neg, Parameter, Parameterized};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, Schedule, UpdateArguments, convert_to, increment_count, initial_count,
    statistic_data_type, validate_finite, validate_parameters, validate_scalar,
};

// TODO(eaplatanios): Review this module.

/// Multiplies every update by the same constant without keeping state. For gradient descent with a fixed learning rate
/// `η`, use a factor of `−η`. Each output leaf keeps its input data type.
#[derive(Clone, Debug, PartialEq)]
pub struct Scale {
    /// Signed multiplier for every update element.
    factor: f64,
}

impl Scale {
    /// Creates a [`Scale`] that multiplies every leaf by `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `factor` is not finite.
    pub fn new(factor: f64) -> Result<Self, OptimizerError> {
        validate_finite("factor", factor)?;
        Ok(Self { factor })
    }

    /// Returns the signed multiplier applied to every update.
    #[inline]
    pub fn factor(&self) -> f64 {
        self.factor
    }
}

impl<P: OptimizerValue> Optimizer<P> for Scale {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        validate_parameters(&gradients, parameters)?;

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .map(|gradient| {
                let data_type = gradient.r#type().data_type();
                let gradient = convert_to(&gradient, statistic_data_type(data_type))?;
                Ok(convert_to(&Mul::mul(&gradient.fill_like(self.factor)?, &gradient)?, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Replaces every update with zeros of the same shape and data type, including where the input is NaN or infinite.
///
/// Use [`Masked`](crate::Masked) to zero selected leaves, or use [`Freeze`](crate::Freeze) directly. Place this
/// transformation after any stage that can add an update, such as weight decay, so the selected parameters stay fixed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SetToZero;

impl<P: OptimizerValue> Optimizer<P> for SetToZero {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        validate_parameters(&gradients, parameters)?;

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .map(|gradient| Ok(gradient.fill_like(0f64)?))
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Records the next step for [`ScaleBySchedule`] or [`ScheduledWeightDecay`](crate::ScheduledWeightDecay).
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ScaleByScheduleState<P: Parameter> {
    /// Index of the next step as a rank-0 `i32` array.
    count: P,
}

impl<P: Parameter> ScaleByScheduleState<P> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count starts at zero and saturates at
    /// `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }
}

impl<P: OptimizerValue> ScaleByScheduleState<P> {
    /// Starts a schedule on the device holding the first parameter.
    pub(super) fn new<S: Parameterized<P>>(name: &str, parameters: &S) -> Result<Self, OptimizerError> {
        Ok(Self { count: initial_count(name, parameters)? })
    }

    /// Evaluates the current step once for the whole model, then advances the count.
    pub(super) fn advance(self, schedule: &impl Schedule) -> Result<(P, Self), OptimizerError> {
        let count = increment_count(&self.count)?;
        let value = schedule.value(&self.count)?;
        validate_scalar("schedule_value", &value)?;
        Ok((value, Self { count }))
    }
}

/// Multiplies every update leaf by the same scheduled scalar. [`Self::new`] uses the value as supplied, while
/// [`Self::learning_rate`] negates it for descent. Both preserve the data type of each leaf.
///
/// [`Optimizer::update`] evaluates the [`Schedule`] before incrementing the count, so the first step uses `0`. The
/// schedule must return a rank-0 floating-point array or the update returns [`OptimizerError::InvalidConfiguration`]
/// identifying `schedule_value`.
/// [`Optimizer::initialize`] returns [`OptimizerError::StructureMismatch`] if there is no parameter leaf from which to
/// create the counter.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleBySchedule<Sc: Schedule> {
    /// Source of the multiplier for each step.
    schedule: Sc,

    /// Whether to negate the scheduled value before multiplying.
    negated: bool,
}

impl<Sc: Schedule> ScaleBySchedule<Sc> {
    /// Uses the value of `schedule` directly. A positive value preserves the direction of the incoming update.
    #[inline]
    pub fn new(schedule: Sc) -> Self {
        Self { schedule, negated: false }
    }

    /// Negates each value of `learning_rate` so adding the scaled gradient to the parameter takes a descent step.
    #[inline]
    pub fn learning_rate(learning_rate: Sc) -> Self {
        Self { schedule: learning_rate, negated: true }
    }

    /// Returns the original [`Schedule`] before any sign change.
    #[inline]
    pub fn schedule(&self) -> &Sc {
        &self.schedule
    }

    /// Returns whether each scheduled value is negated before scaling the updates.
    #[inline]
    pub fn negated(&self) -> bool {
        self.negated
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for ScaleBySchedule<Sc> {
    type State<S: Parameterized<P>> = ScaleByScheduleState<P>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        ScaleByScheduleState::new("ScaleBySchedule", parameters)
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        validate_parameters(&gradients, parameters)?;
        let (value, state) = state.advance(&self.schedule)?;
        let value = if self.negated { Neg::neg(&value)? } else { value };

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .map(|gradient| {
                let data_type = gradient.r#type().data_type();
                let statistic_type = statistic_data_type(data_type);
                let gradient = convert_to(&gradient, statistic_type)?;
                Ok(convert_to(&Mul::mul(&convert_to(&value, statistic_type)?, &gradient)?, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Complex, Typed, bf16};

    use crate::LinearSchedule;
    use crate::tests::{VectorSchedule, assert_parity, parity_updates};

    use super::*;

    #[test]
    fn test_scale_new() {
        assert_eq!(Scale::new(-0.5).unwrap().factor(), -0.5);

        assert!(matches!(
            Scale::new(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`factor` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_update() {
        let gradients = (Array::vector(vec![1.0f32, -2.0]).unwrap(), Array::scalar(bf16::from_f32(3.0)).unwrap());
        let scale = Scale::new(-0.5).unwrap();
        assert_eq!(
            scale.update(gradients.clone(), (), &gradients, &UpdateArguments::new()),
            Ok(((Array::vector(vec![-0.5f32, 1.0]).unwrap(), Array::scalar(bf16::from_f32(-1.5)).unwrap()), ())),
        );
    }

    #[test]
    fn test_scale_update_rejects_complex_gradients() {
        let gradient = Array::scalar(Complex::new(2.0f32, 3.0)).unwrap();
        let scale = Scale::new(1.0).unwrap();
        assert!(matches!(
            scale.update(gradient.clone(), (), &gradient, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("expected a signed floating-point array but got `{}`", gradient.r#type()),
        ));
    }

    #[test]
    fn test_scale_update_reference_values() {
        // Optax 9ecde04b: `optax.scale(-0.5)`.
        const EXPECTED: [[f32; 9]; 4] = [
            [-0.05, 0.1, -0.15, -0.2, 0.05, -0.1, 0.15, -0.25, 0.3],
            [0.025, -0.125, -0.05, -0.1, -0.15, 0.2, -0.05, 0.1, -0.175],
            [-0.15, 0.05, 0.1, 0.075, -0.025, -0.225, -0.125, -0.2, 0.05],
            [-0.1, -0.075, 0.175, -0.05, 0.15, -0.025, 0.225, -0.1, -0.15],
        ];

        assert_parity(&parity_updates(&Scale::new(-0.5).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_set_to_zero_update() {
        let gradients = (Array::vector(vec![1.0f32, f32::NAN]).unwrap(), Array::scalar(bf16::from_f32(3.0)).unwrap());
        assert_eq!(
            SetToZero.update(gradients.clone(), (), &gradients, &UpdateArguments::new()),
            Ok(((Array::vector(vec![0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap()), ())),
        );
    }

    #[test]
    fn test_scale_by_schedule_new() {
        let scale = ScaleBySchedule::new(0.5f64);
        assert_eq!(scale.schedule(), &0.5);
        assert!(!scale.negated());
    }

    #[test]
    fn test_scale_by_schedule_learning_rate() {
        let scale = ScaleBySchedule::learning_rate(0.5f64);
        assert_eq!(scale.schedule(), &0.5);
        assert!(scale.negated());
    }

    #[test]
    fn test_scale_by_schedule_initialize() {
        let parameters = vec![Array::vector(vec![1.0f64, 2.0]).unwrap()];
        let state = ScaleBySchedule::new(0.5f64).initialize(&parameters).unwrap();
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_scale_by_schedule_update() {
        // The first update uses step `0` because the count advances after evaluation.
        let schedule = LinearSchedule::new(1.0, 0.5, 2).unwrap();
        let gradients = vec![Array::vector(vec![2.0f32, -4.0]).unwrap()];
        let arguments = UpdateArguments::new();
        let scale = ScaleBySchedule::new(schedule.clone());
        let state = scale.initialize(&gradients).unwrap();
        let (updates, state) = scale.update(gradients.clone(), state, &gradients, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![2.0f32, -4.0]).unwrap()]);
        let (updates, state) = scale.update(gradients.clone(), state, &gradients, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![1.5f32, -3.0]).unwrap()]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());

        // A positive learning rate reverses the incoming direction.
        let scale = ScaleBySchedule::learning_rate(schedule);
        let state = scale.initialize(&gradients).unwrap();
        let (updates, _) = scale.update(gradients.clone(), state, &gradients, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-2.0f32, 4.0]).unwrap()]);
    }

    #[test]
    fn test_scale_by_schedule_update_rejects_non_scalar_values() {
        let gradients = vec![Array::vector(vec![1.0f32]).unwrap()];
        let scale = ScaleBySchedule::new(VectorSchedule);
        let state = scale.initialize(&gradients).unwrap();

        assert!(matches!(
            scale.update(gradients.clone(), state, &gradients, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `schedule_value` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_scale_by_schedule_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.scale_by_schedule(optax.linear_schedule(1.0, 0.25, 3))`.
        const SCALE_BY_SCHEDULE: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [-0.0375, 0.1875, 0.075, 0.15, 0.22500001, -0.3, 0.075, -0.15, 0.2625],
            [0.15, -0.05, -0.1, -0.075, 0.025, 0.225, 0.125, 0.2, -0.05],
            [0.05, 0.0375, -0.0875, 0.025, -0.075, 0.0125, -0.1125, 0.05, 0.075],
        ];

        // Optax 9ecde04b: `optax.scale_by_learning_rate(optax.linear_schedule(1.0, 0.25, 3))`.
        const SCALE_BY_LEARNING_RATE: [[f32; 9]; 4] = [
            [-0.1, 0.2, -0.3, -0.4, 0.1, -0.2, 0.3, -0.5, 0.6],
            [0.0375, -0.1875, -0.075, -0.15, -0.22500001, 0.3, -0.075, 0.15, -0.2625],
            [-0.15, 0.05, 0.1, 0.075, -0.025, -0.225, -0.125, -0.2, 0.05],
            [-0.05, -0.0375, 0.0875, -0.025, 0.075, -0.0125, 0.1125, -0.05, -0.075],
        ];

        let schedule = LinearSchedule::new(1.0, 0.25, 3).unwrap();
        assert_parity(&parity_updates(&ScaleBySchedule::new(schedule.clone())), &SCALE_BY_SCHEDULE);
        assert_parity(&parity_updates(&ScaleBySchedule::learning_rate(schedule)), &SCALE_BY_LEARNING_RATE);
    }
}
