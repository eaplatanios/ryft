//! Choose the sign and size of the step at the end of a [`Chain`](crate::Chain).
//! [`apply_update`](crate::Optimizable::apply_update) adds the step, so gradient descent needs a negative multiplier.
//! Use [`Scale`] for a fixed multiplier or [`ScaleBySchedule::learning_rate`] to negate a learning rate that changes
//! with the step count. Pass an [`AdjustableSchedule`](crate::AdjustableSchedule) to change the rate between steps
//! without restarting the optimizer. To suppress updates entirely, use [`SetToZero`].

use ryft_core::{ArrayType, FillLike, Mul, Neg, Parameter, Parameterized, Typed};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, Schedule, UpdateContext, ValidationSource,
    initial_count, map_validated_updates, statistic_type, validate_finite, validate_parameter_count,
    validate_parameters, validate_scalar,
};

/// Multiplies every update by the same constant without keeping state. For gradient descent with a fixed learning rate
/// `η`, use a factor of `−η`. Each update keeps its data type.
#[derive(Clone, Debug, PartialEq)]
pub struct Scale {
    /// Signed multiplier for every update element.
    factor: f64,
}

impl Scale {
    /// Creates a [`Scale`] that multiplies every update by `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `factor` is not finite.
    #[inline]
    pub fn new(factor: f64) -> Result<Self, OptimizerError> {
        validate_finite("factor", factor)?;
        Ok(Self { factor })
    }

    /// Returns the signed multiplier applied to every update.
    #[inline]
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Multiplies validated updates by the configured factor in statistic precision.
    #[inline]
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        gradients: S,
    ) -> Result<S, OptimizerError> {
        map_validated_updates(parameters, gradients, |update, _| Ok(Mul::mul(&update.fill_like(self.factor)?, update)?))
    }
}

impl<P: OptimizerValue> Optimizer<P> for Scale {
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
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(parameters, gradients)?, state))
    }
}

/// Replaces every update with zeros of the same shape and data type, including where the input is NaN or infinite.
///
/// Use [`Masked`](crate::Masked) to zero selected updates, or use [`Freeze`](crate::Freeze) directly. Place this
/// transformation after any stage that can add an update, such as weight decay, so the selected parameters stay fixed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SetToZero;

impl<P: Typed<Type = ArrayType> + Parameter + FillLike> Optimizer<P> for SetToZero {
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
        mut gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        for gradient in gradients.parameters_mut() {
            *gradient = gradient.fill_like(0f64)?;
        }
        Ok((gradients, state))
    }
}

/// Tracks the next step for [`ScaleBySchedule`] or [`ScheduledWeightDecay`](crate::ScheduledWeightDecay). Ordinary
/// schedules store only `$.count`. Adjustable and recorded schedules also store `$.value[0]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByScheduleState<P: Parameter> {
    /// Index of the next step as a rank-0 `i32` array.
    count: P,

    /// One scalar before negation if the transformation stores a value, otherwise empty.
    value: Vec<P>,
}

impl<P: Parameter> ScaleByScheduleState<P> {
    /// Replaces the stored scalar without changing the count. An [`AdjustableSchedule`](crate::AdjustableSchedule)
    /// keeps the new value until you replace it again. A [recorded schedule](ScaleBySchedule::with_recorded_value)
    /// overwrites it at the next step.
    ///
    /// Use the same data type and placement as the previous value to reuse a compiled step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if this state stores only the count or if `value` is not
    /// a rank-0 signed floating-point array.
    #[inline]
    pub fn with_value(mut self, value: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        self.set_value(value)?;
        Ok(self)
    }

    /// Returns the number of completed updates as a rank-0 `i32` array. The count starts at zero and saturates at
    /// `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the stored scalar before negation, or [`None`] if this state stores only the count. Initially the
    /// scalar is the value at count zero. A recorded schedule replaces it with the value used at each update.
    #[inline]
    pub fn value(&self) -> Option<&P> {
        self.value.first()
    }

    /// Replaces the scalar in a borrowed state, including an optional scaling stage in a named optimizer.
    pub(crate) fn set_value(&mut self, value: P) -> Result<(), OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let Some(stored) = self.value.first_mut() else {
            return Err(OptimizerError::InvalidConfiguration {
                message: "cannot replace the value of a schedule that stores only the count".to_string(),
            });
        };
        validate_scalar("value", &value, ValidationSource::Input)?;
        *stored = value;
        Ok(())
    }
}

impl<P: OptimizerValue> ScaleByScheduleState<P> {
    /// Starts a schedule on the device holding the first parameter.
    pub(super) fn new<O, S: Parameterized<P>>(
        optimizer: &O,
        parameters: &S,
        schedule: &impl Schedule,
        record: bool,
    ) -> Result<Self, OptimizerError> {
        let mut state = Self { count: initial_count(optimizer, parameters)?, value: Vec::new() };
        if record || schedule.is_adjustable() {
            state.value = vec![state.evaluate(schedule)?];
        }
        Ok(state)
    }

    /// Evaluates the schedule at the current count without advancing it.
    fn evaluate(&self, schedule: &impl Schedule) -> Result<P, OptimizerError> {
        let value = schedule.value(&self.count)?;
        validate_scalar("schedule_value", &value, ValidationSource::Input)?;
        Ok(value)
    }

    /// Returns the scalar shared by all parameters. Incrementing the counter first validates its type before a custom
    /// schedule can use it.
    pub(super) fn advance(mut self, schedule: &impl Schedule, record: bool) -> Result<(P, Self), OptimizerError> {
        let adjustable = schedule.is_adjustable();
        validate_parameter_count("value", usize::from(record || adjustable), self.value.len())?;
        let count = self.count.increment_count()?;
        let value = if adjustable {
            let value = &self.value[0];
            validate_scalar("value", value, ValidationSource::State)?;
            value.clone()
        } else {
            let value = self.evaluate(schedule)?;
            if let Some(stored) = self.value.first_mut() {
                *stored = value.clone();
            }
            value
        };
        self.count = count;
        Ok((value, self))
    }
}

/// Multiplies every update by the same scalar and preserves its data type. [`Self::new`] uses the value as supplied
/// and [`Self::learning_rate`] negates it for descent.
///
/// By default, each update evaluates the [`Schedule`] at the number of completed steps, starting at zero.
/// [`Self::with_recorded_value`] also evaluates the schedule at initialization and records the value used at each
/// update. An [`AdjustableSchedule`](crate::AdjustableSchedule) supplies the initial value once. Each update then
/// reads the scalar stored in the state.
///
/// [`Optimizer::initialize`] returns [`OptimizerError::StructureMismatch`] for empty parameters because the counter
/// needs a device. A schedule that returns anything other than a rank-0 signed floating-point array causes
/// [`OptimizerError::InvalidConfiguration`] when evaluated.
///
/// # Examples
///
/// To change the learning rate without resetting Adam's moments, follow [`ScaleByAdam`](crate::ScaleByAdam) with
/// adjustable scaling. [`Adam`](crate::Adam) already applies a negative learning rate, so adding another one would
/// reverse the direction.
///
/// ```rust
/// # use ryft_core::Array;
/// # use ryft_optimizers::{AdjustableSchedule, Chain, Optimizable, Optimizer, ScaleByAdam, ScaleBySchedule};
/// # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
/// let schedule = AdjustableSchedule::new(1e-3)?;
/// let optimizer = Chain::new(ScaleByAdam::new(), ScaleBySchedule::learning_rate(schedule));
/// let parameter = Array::scalar(1f32)?;
/// let state = optimizer.initialize(&parameter)?;
/// let (update, (adam, scaling)) = optimizer.update(&parameter, Array::scalar(1f32)?, state)?;
/// let parameter = parameter.apply_update(update)?;
///
/// let scaling = scaling.with_value(Array::scalar(5e-4f32)?)?;
/// let (_, (_, scaling)) = optimizer.update(&parameter, Array::scalar(1f32)?, (adam, scaling))?;
/// assert_eq!(scaling.count(), &Array::scalar(2i32)?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleBySchedule<Factor: Schedule> {
    /// Source of the multiplier for each step or the initial value for an adjustable schedule.
    schedule: Factor,

    /// Whether to negate the scheduled value before multiplying.
    negated: bool,

    /// Whether to save the value of a count-based schedule after each update.
    record_value: bool,
}

impl<Factor: Schedule> ScaleBySchedule<Factor> {
    /// Uses the value of `schedule` directly. A positive value preserves the direction of the incoming update.
    #[inline]
    pub fn new(schedule: Factor) -> Self {
        Self { schedule, negated: false, record_value: false }
    }

    /// Negates each value of `learning_rate` so adding the scaled gradient to the parameter takes a descent step.
    #[inline]
    pub fn learning_rate(learning_rate: Factor) -> Self {
        Self { schedule: learning_rate, negated: true, record_value: false }
    }

    /// Stores the schedule value at count zero and then the value used at each update when `record` is `true`.
    /// Read it with [`ScaleByScheduleState::value`]. Adjustable schedules always keep their value in the state.
    #[inline]
    pub fn with_recorded_value(mut self, record: bool) -> Self {
        if !self.is_adjustable() {
            self.record_value = record;
        }
        self
    }

    /// Returns the configured [`Schedule`] before any sign change.
    #[inline]
    pub fn schedule(&self) -> &Factor {
        &self.schedule
    }

    /// Returns whether each scheduled value is negated before scaling the updates.
    #[inline]
    pub fn negated(&self) -> bool {
        self.negated
    }

    /// Returns whether the state holds a scalar in addition to the count.
    #[inline]
    pub fn records_value(&self) -> bool {
        self.record_value || self.is_adjustable()
    }

    /// Returns whether each update uses the scalar stored in the state.
    #[inline]
    pub fn is_adjustable(&self) -> bool {
        self.schedule.is_adjustable()
    }

    /// Advances the schedule and scales updates that a preceding transformation has already validated against the
    /// parameters. The schedule state and its value are still checked on each step.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        updates: S,
        state: ScaleByScheduleState<P>,
    ) -> Result<(S, ScaleByScheduleState<P>), OptimizerError> {
        let (value, state) = state.advance(&self.schedule, self.record_value)?;
        let value = if self.negated { Neg::neg(&value)? } else { value };
        Ok((scale_updates(updates, &value)?, state))
    }
}

impl<P: OptimizerValue, Factor: Schedule> Optimizer<P> for ScaleBySchedule<Factor> {
    type State<S: Parameterized<P>> = ScaleByScheduleState<P>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        ScaleByScheduleState::new(self, parameters, &self.schedule, self.record_value)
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
        validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(gradients, state)
    }
}

/// Multiplies each update by the rank-0 `factor` in the update's statistic precision and rounds once to its data type.
pub(super) fn scale_updates<P: OptimizerValue, S: Parameterized<P>>(
    mut updates: S,
    factor: &P,
) -> Result<S, OptimizerError> {
    for update in updates.parameters_mut() {
        let data_type = update.r#type().data_type();
        let statistic_type = statistic_type(data_type);
        let scaled = Mul::mul(&factor.convert_to(statistic_type)?, &update.convert_to(statistic_type)?)?;
        *update = scaled.convert_to(data_type)?;
    }
    Ok(updates)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, BatchAxis, batch, bf16, differentiate_at};

    use crate::tests::{
        PARITY_GRADIENTS, PARITY_PARAMETERS, VectorSchedule, assert_parity, parity_elements, parity_parameters,
        parity_updates, state_paths,
    };
    use crate::transformations::adam::ScaleByAdam;
    use crate::transformations::momentum::Momentum;
    use crate::{AdjustableSchedule, Chain, PolynomialSchedule};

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
            scale.update(&gradients, gradients.clone(), ()),
            Ok(((Array::vector(vec![-0.5f32, 1.0]).unwrap(), Array::scalar(bf16::from_f32(-1.5)).unwrap()), ())),
        );
    }

    #[test]
    fn test_scale_update_reference_values() {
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
            SetToZero.update(&gradients, gradients.clone(), ()),
            Ok(((Array::vector(vec![0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap()), ())),
        );
    }

    #[test]
    fn test_scale_by_schedule_state_with_value() {
        // With decay `0.5`, gradients `2` and `1` keep the accumulator at `2`. Only the learning rate changes.
        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.5).unwrap());
        let optimizer = Chain::new(Momentum::new(0.5).unwrap(), scale);
        let parameter = Array::scalar(0f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, (momentum, scaling)) = optimizer.update(&parameter, Array::scalar(2f32).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(-1f32).unwrap());
        assert_eq!(scaling.value(), Some(&Array::scalar(0.5f32).unwrap()));

        let scaling = scaling.with_value(Array::scalar(0.25f32).unwrap()).unwrap();
        let (update, (momentum, scaling)) =
            optimizer.update(&parameter, Array::scalar(1f32).unwrap(), (momentum, scaling)).unwrap();
        assert_eq!(update, Array::scalar(-0.5f32).unwrap());
        assert_eq!(momentum.accumulator(), &Array::scalar(2f32).unwrap());
        assert_eq!(scaling.value(), Some(&Array::scalar(0.25f32).unwrap()));
        assert_eq!(scaling.count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_schedule_state_with_value_invalid_value() {
        let parameter = Array::scalar(1f32).unwrap();
        let state = ScaleBySchedule::learning_rate(0.5).initialize(&parameter).unwrap();
        assert!(matches!(
            state.with_value(parameter.clone()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "cannot replace the value of a schedule that stores only the count",
        ));

        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.5).unwrap());
        let state = scale.initialize(&parameter).unwrap();
        assert!(matches!(
            state.clone().with_value(Array::vector(vec![0.5f32, 1.0]).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `value` to be a rank-0 signed floating-point array but got `f32[2]`",
        ));
        assert!(matches!(
            state.with_value(Array::scalar(1i32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `value` to be a rank-0 signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_scale_by_schedule_new() {
        let scale = ScaleBySchedule::new(0.5f64);
        assert_eq!(scale.schedule(), &0.5);
        assert!(!scale.negated());
        assert!(!scale.records_value());
        assert!(!scale.is_adjustable());
    }

    #[test]
    fn test_scale_by_schedule_learning_rate() {
        let scale = ScaleBySchedule::learning_rate(0.5f64);
        assert_eq!(scale.schedule(), &0.5);
        assert!(scale.negated());
    }

    #[test]
    fn test_scale_by_schedule_learning_rate_adjustable() {
        let schedule = AdjustableSchedule::new(0.1).unwrap();
        let scale = ScaleBySchedule::learning_rate(schedule);
        assert_eq!(scale.schedule(), &schedule);
        assert!(scale.negated());
        assert!(scale.records_value());
        assert!(scale.is_adjustable());
        assert_eq!(scale.clone().with_recorded_value(false), scale);
    }

    #[test]
    fn test_scale_by_schedule_with_recorded_value() {
        let schedule = PolynomialSchedule::linear(1.0, 0.5, 2).unwrap();
        let scale = ScaleBySchedule::learning_rate(schedule).with_recorded_value(true);
        assert!(scale.records_value());
        assert!(!scale.is_adjustable());
        assert!(!scale.clone().with_recorded_value(false).records_value());

        // The schedule overrides the replacement and records the rate before negation.
        let parameter = Array::scalar(2f32).unwrap();
        let state = scale.initialize(&parameter).unwrap();
        assert_eq!(state.value(), Some(&Array::scalar(1f32).unwrap()));
        let state = state.with_value(Array::scalar(10f32).unwrap()).unwrap();
        let (update, state) = scale.update(&parameter, parameter.clone(), state).unwrap();
        assert_eq!(update, Array::scalar(-2f32).unwrap());
        assert_eq!(state.value(), Some(&Array::scalar(1f32).unwrap()));
    }

    #[test]
    fn test_scale_by_schedule_initialize() {
        let parameters = vec![Array::vector(vec![1.0f64, 2.0]).unwrap()];
        let scale = ScaleBySchedule::new(0.5f64);
        let state = scale.initialize(&parameters).unwrap();
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.value(), None);
        assert_eq!(state_paths(&scale), vec!["$.count"]);
        assert_eq!(state_paths(&scale.with_recorded_value(true)), vec!["$.count", "$.value[0]"]);

        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.1).unwrap());
        let optimizer = Chain::new(Momentum::new(0.9).unwrap(), scale);
        assert_eq!(
            state_paths(&optimizer),
            vec!["$.0.accumulator[\"bias\"]", "$.0.accumulator[\"weights\"]", "$.1.count", "$.1.value[0]"],
        );
    }

    #[test]
    fn test_scale_by_schedule_initialize_invalid_schedule() {
        let scale = ScaleBySchedule::new(VectorSchedule).with_recorded_value(true);
        assert!(matches!(
            scale.initialize(&Array::scalar(1f32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `schedule_value` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_scale_by_schedule_update() {
        // The first update uses step `0` because the count advances after evaluation.
        let schedule = PolynomialSchedule::linear(1.0, 0.5, 2).unwrap();
        let gradients = vec![Array::vector(vec![2.0f32, -4.0]).unwrap()];
        let scale = ScaleBySchedule::new(schedule.clone());
        let state = scale.initialize(&gradients).unwrap();
        let (updates, state) = scale.update(&gradients, gradients.clone(), state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![2.0f32, -4.0]).unwrap()]);
        let (updates, state) = scale.update(&gradients, gradients.clone(), state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![1.5f32, -3.0]).unwrap()]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());

        // A positive learning rate reverses the incoming direction.
        let scale = ScaleBySchedule::learning_rate(schedule);
        let state = scale.initialize(&gradients).unwrap();
        let (updates, _) = scale.update(&gradients, gradients.clone(), state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-2.0f32, 4.0]).unwrap()]);
    }

    #[test]
    fn test_scale_by_schedule_update_rejects_non_scalar_values() {
        let gradients = vec![Array::vector(vec![1.0f32]).unwrap()];
        let scale = ScaleBySchedule::new(VectorSchedule);
        let state = scale.initialize(&gradients).unwrap();

        assert!(matches!(
            scale.update(&gradients, gradients.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `schedule_value` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_scale_by_schedule_update_invalid_state() {
        let parameter = Array::scalar(1f32).unwrap();
        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.5).unwrap());
        let state = ScaleBySchedule::learning_rate(0.5).initialize(&parameter).unwrap();
        assert!(matches!(
            scale.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `value` to be 1 but got 0",
        ));

        // A restored state can bypass the builder.
        let mut state = scale.initialize(&parameter).unwrap();
        state.value[0] = Array::vector(vec![0.5f32]).unwrap();
        assert!(matches!(
            scale.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `value` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_scale_by_schedule_update_derivative() {
        // An adjustable rate multiplies a gradient of `3` by its negative, so the derivative is `−3`.
        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.5).unwrap());
        let result = differentiate_at(Array::scalar(0.25f32).unwrap()).value_and_gradient(|rate| {
            let gradient = rate.fill_like(3f32)?;
            let state = scale.initialize(&gradient)?.with_value(rate)?;
            let (update, _) = scale.update(&gradient, gradient.clone(), state)?;
            Ok(update)
        });
        assert_eq!(result, Ok((Array::scalar(-0.75f32).unwrap(), Array::scalar(-3f32).unwrap())));
    }

    #[test]
    fn test_scale_by_schedule_update_batched() {
        let scale = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.5).unwrap());
        let gradients = Array::vector(vec![2f32, 4.0]).unwrap();
        let rates = Array::vector(vec![0.25f32, 0.5]).unwrap();
        let (updates, state) = batch(
            |(gradient, rate)| {
                let state = scale.initialize(&gradient)?.with_value(rate)?;
                Ok(scale.update(&gradient, gradient.clone(), state)?)
            },
            (gradients, rates.clone()),
            BatchAxis::new(0),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(updates, Array::vector(vec![-0.5f32, -2.0]).unwrap());
        assert_eq!(state.value(), Some(&rates));
    }

    #[test]
    fn test_scale_by_schedule_update_reference_trajectory() {
        const SCALE_BY_SCHEDULE: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [-0.0375, 0.1875, 0.075, 0.15, 0.22500001, -0.3, 0.075, -0.15, 0.2625],
            [0.15, -0.05, -0.1, -0.075, 0.025, 0.225, 0.125, 0.2, -0.05],
            [0.05, 0.0375, -0.0875, 0.025, -0.075, 0.0125, -0.1125, 0.05, 0.075],
        ];

        const SCALE_BY_LEARNING_RATE: [[f32; 9]; 4] = [
            [-0.1, 0.2, -0.3, -0.4, 0.1, -0.2, 0.3, -0.5, 0.6],
            [0.0375, -0.1875, -0.075, -0.15, -0.22500001, 0.3, -0.075, 0.15, -0.2625],
            [-0.15, 0.05, 0.1, 0.075, -0.025, -0.225, -0.125, -0.2, 0.05],
            [-0.05, -0.0375, 0.0875, -0.025, 0.075, -0.0125, 0.1125, -0.05, -0.075],
        ];

        let schedule = PolynomialSchedule::linear(1.0, 0.25, 3).unwrap();
        assert_parity(&parity_updates(&ScaleBySchedule::new(schedule.clone())), &SCALE_BY_SCHEDULE);
        assert_parity(&parity_updates(&ScaleBySchedule::learning_rate(schedule)), &SCALE_BY_LEARNING_RATE);
    }

    #[test]
    fn test_scale_by_schedule_update_reference_trajectory_with_stored_value() {
        const ADJUSTABLE: [[f32; 9]; 4] = [
            [-0.099999994, 0.099999994, -0.1, -0.1, 0.099999994, -0.099999994, 0.1, -0.1, 0.1],
            [
                -0.026633611,
                -0.016273169,
                -0.08710609,
                -0.09321765,
                -0.049418814,
                0.036610227,
                0.040021718,
                -0.034560464,
                0.020361902,
            ],
            [
                -0.06705026,
                0.007051412,
                -0.022722585,
                -0.04798055,
                -0.047713857,
                -0.02538181,
                -0.015380639,
                -0.05955385,
                0.024689557,
            ],
            [
                -0.077375494,
                -0.018475022,
                0.026138041,
                -0.050512947,
                0.011251303,
                -0.02529612,
                0.03490451,
                -0.06336529,
                -0.004276451,
            ],
        ];

        let scaling = ScaleBySchedule::learning_rate(AdjustableSchedule::new(0.1).unwrap());
        let optimizer = Chain::new(ScaleByAdam::new(), scaling);
        assert_parity(&parity_updates(&optimizer), &ADJUSTABLE);

        // The state records learning rates of `0.1`, `0.07`, `0.04` and `0.01` after the four steps.
        const SCHEDULED: [[f32; 9]; 4] = [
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
            [0.0035, -0.0175, -0.007, -0.014, -0.021000002, 0.028, -0.007, 0.014, -0.0245],
            [-0.012, 0.004, 0.008, 0.006, -0.002, -0.018, -0.01, -0.016, 0.004],
            [-0.002, -0.0015, 0.0034999999, -0.001, 0.003, -0.0005, 0.0045, -0.002, -0.003],
        ];
        const LEARNING_RATES: [f32; 4] = [0.1, 0.07, 0.04, 0.01];

        let schedule = PolynomialSchedule::linear(0.1, 0.01, 3).unwrap();
        let optimizer = ScaleBySchedule::learning_rate(schedule).with_recorded_value(true);
        let parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        let mut learning_rates = Vec::new();
        for gradients in &PARITY_GRADIENTS {
            let (step_updates, next_state) =
                optimizer.update(&parameters, parity_parameters(gradients), state).unwrap();
            updates.push(parity_elements(&step_updates));
            learning_rates.push(next_state.value().unwrap().elements::<f32>().unwrap()[0]);
            state = next_state;
        }
        assert_parity(&updates, &SCHEDULED);
        assert_parity(&[learning_rates], &[LEARNING_RATES]);
    }
}
