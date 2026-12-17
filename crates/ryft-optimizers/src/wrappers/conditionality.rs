//! Wrappers that apply another optimizer only when a condition holds.
//!
//! [`ApplyIfFinite`] skips consecutive updates with non-finite gradients up to a configurable limit.
//! [`ConditionallyTransform`] and [`ConditionallyMask`] apply another optimizer only at the steps that a
//! [`StepCondition`] selects, passing the updates through unchanged or replacing them with zeros at all other steps.

use ryft_core::{ComparisonDirection, DataType, Parameter, Parameterized, ReductionKind};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, all_axes, convert_to, increment_count, initial_count,
    statistic_data_type, update_data_type, validate_leaf_count,
};

use super::select_structure;

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State of [`ApplyIfFinite`]. It records whether the last gradients were finite, counts consecutive and total
    /// updates with non-finite gradients, and holds the state `S` of the wrapped optimizer. The paths of the leaves of
    /// `S` start with `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ApplyIfFiniteState<P, S> with family ApplyIfFiniteStateFamily {
        /// Rank-0 `i32` array that counts consecutive updates with non-finite gradients up to and including the last
        /// update.
        not_finite_count: P,

        /// Rank-0 boolean array that holds whether the gradients of the last update were finite, which is `true` before
        /// the first update.
        last_finite: P,

        /// Rank-0 `i32` array that counts all updates with non-finite gradients.
        total_not_finite_count: P,

        /// State of the wrapped optimizer.
        inner_state: S,
    }
}

impl<P: Parameter, S> ApplyIfFiniteState<P, S> {
    /// Returns the rank-0 `i32` array that holds the number of consecutive updates whose gradients were not finite, up
    /// to and including the last one.
    #[inline]
    pub fn not_finite_count(&self) -> &P {
        &self.not_finite_count
    }

    /// Returns the rank-0 boolean array that holds whether the gradients of the last update were finite.
    #[inline]
    pub fn last_finite(&self) -> &P {
        &self.last_finite
    }

    /// Returns the rank-0 `i32` array that holds the total number of updates whose gradients were not finite.
    #[inline]
    pub fn total_not_finite_count(&self) -> &P {
        &self.total_not_finite_count
    }

    /// Returns the state of the wrapped optimizer.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }
}

/// Optimizer that skips up to [`Self::maximum_consecutive_errors()`] consecutive updates whose gradients contain a NaN
/// or an infinity. A skipped step returns zero updates and preserves the state of the wrapped optimizer. Once the limit
/// is exceeded, the wrapper applies the inner optimizer even to non-finite gradients. A step with finite gradients
/// always applies the inner optimizer and resets the consecutive count. [`ApplyIfFiniteState`] also tracks the total
/// number of steps with non-finite gradients.
///
/// The inner update is computed on every step. Array operations select which results to keep, so this decision can be
/// staged inside compiled training steps. In mixed precision training this lets the optimizer skip an occasional
/// overflowing gradient without corrupting its state.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyIfFinite<O> {
    /// Optimizer that is applied when all gradients are finite.
    inner: O,

    /// Number of consecutive updates whose gradients are not finite that are skipped before the inner optimizer is
    /// applied regardless, which is at most `i32::MAX`.
    maximum_consecutive_errors: usize,
}

impl<O> ApplyIfFinite<O> {
    /// Creates a new [`ApplyIfFinite`] that applies `inner` when all gradients are finite, or when more than
    /// `maximum_consecutive_errors` consecutive updates (including the current one) had gradients that were not finite.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_consecutive_errors` is greater than `i32::MAX`,
    /// which the counts of the state cannot exceed.
    pub fn new(inner: O, maximum_consecutive_errors: usize) -> Result<Self, OptimizerError> {
        if i32::try_from(maximum_consecutive_errors).is_err() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`maximum_consecutive_errors` must be at most `{}` but got `{maximum_consecutive_errors}`",
                    i32::MAX,
                ),
            });
        }
        Ok(Self { inner, maximum_consecutive_errors })
    }

    /// Returns the optimizer that this optimizer applies when all gradients are finite.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the number of consecutive updates whose gradients are not finite that this optimizer skips before it
    /// applies its inner optimizer regardless.
    #[inline]
    pub fn maximum_consecutive_errors(&self) -> usize {
        self.maximum_consecutive_errors
    }
}

impl<P: OptimizerValue, O: Optimizer<P>> Optimizer<P> for ApplyIfFinite<O> {
    type State<S: Parameterized<P>> = ApplyIfFiniteState<P, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        // The initial count is zero, so comparing it with itself creates the initial rank-0 boolean `true`.
        let not_finite_count = initial_count("ApplyIfFinite", parameters)?;
        let last_finite = not_finite_count.compare(&not_finite_count, ComparisonDirection::Equal)?;
        Ok(ApplyIfFiniteState {
            total_not_finite_count: not_finite_count.clone(),
            not_finite_count,
            last_finite,
            inner_state: self.inner.initialize(parameters)?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let ApplyIfFiniteState { not_finite_count, last_finite, total_not_finite_count, inner_state } = state;

        // A comparison with infinity also rejects NaNs.
        let mut finite = last_finite.fill_like(true)?;
        for gradient in gradients.parameters() {
            let gradient = convert_to(gradient, statistic_data_type(gradient.r#type().data_type()))?;
            let leaf_finite = gradient
                .abs()?
                .compare(&gradient.fill_like(f64::INFINITY)?, ComparisonDirection::LessThan)?
                .reduce(&all_axes(&gradient), ReductionKind::All)?;
            finite = finite.and(&leaf_finite)?;
        }

        let not_finite_count =
            finite.select(&not_finite_count.fill_like(0i32)?, &increment_count(&not_finite_count)?)?;
        let total_not_finite_count =
            finite.select(&total_not_finite_count, &increment_count(&total_not_finite_count)?)?;
        let maximum_consecutive_errors = not_finite_count.fill_like(self.maximum_consecutive_errors as i32)?;
        let apply =
            finite.or(&not_finite_count.compare(&maximum_consecutive_errors, ComparisonDirection::GreaterThan)?)?;

        let previous_inner_state = inner_state.parameters().cloned().collect::<Vec<_>>();
        let (mut updates, next_inner_state) = self.inner.update(gradients, inner_state, parameters, arguments)?;
        mask_updates(&apply, &mut updates)?;

        let state = ApplyIfFiniteState {
            not_finite_count,
            last_finite: finite,
            total_not_finite_count,
            inner_state: select_structure("inner_state", &apply, next_inner_state, previous_inner_state)?,
        };
        Ok((updates, state))
    }
}

/// Condition on the step count that determines when [`ConditionallyTransform`] and [`ConditionallyMask`] apply the
/// wrapped optimizer. A condition computes a boolean with array operations so it can run inside a compiled step without
/// reading the count back to the host. Implement this trait on a type (e.g., a unit struct) so the same condition can
/// accept any leaf type `P` in [`Self::evaluate`].
pub trait StepCondition {
    /// Returns whether the wrapped optimizer is applied at `step`, as a rank-0 boolean array.
    ///
    /// # Parameters
    ///
    ///   - `step`: Rank-0 `i32` array that holds the number of updates applied so far, which is `0` for the first
    ///     update.
    ///
    /// # Errors
    ///
    /// Returns an [`OptimizerError`] when one of the array operations that compute the condition fails.
    fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError>;
}

impl<C: StepCondition> StepCondition for &C {
    fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError> {
        (*self).evaluate(step)
    }
}

parameterized_state! {
    /// State of [`ConditionallyTransform`]. It holds the state `S` of the wrapped optimizer, whose leaf paths start
    /// with `$.inner_state`, and the step count.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ConditionallyTransformState<P, S> with family ConditionallyTransformStateFamily {
        /// State of the wrapped optimizer, which is updated only at the steps at which the condition holds.
        inner_state: S,

        /// Rank-0 `i32` array that holds the number of updates applied so far, whether or not the condition held.
        step: P,
    }
}

impl<P: Parameter, S> ConditionallyTransformState<P, S> {
    /// Returns the state of the wrapped optimizer.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }

    /// Returns the rank-0 `i32` array that holds the number of updates applied so far.
    #[inline]
    pub fn step(&self) -> &P {
        &self.step
    }
}

/// Optimizer that applies the wrapped optimizer when a [`StepCondition`] holds. On other steps it passes the incoming
/// updates through unchanged and keeps the previous state of the wrapped optimizer. The condition receives only the
/// step count, which advances on every step.
///
/// The inner update is computed on every step. Array operations select between the incoming and transformed updates in
/// their [common data type](DataType::promoted), so the condition can be staged inside compiled training steps.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionallyTransform<O, C> {
    /// Optimizer that is applied at the steps at which the condition holds.
    inner: O,

    /// Condition on the step count under which the wrapped optimizer is applied.
    condition: C,
}

impl<O, C: StepCondition> ConditionallyTransform<O, C> {
    /// Creates a new [`ConditionallyTransform`] that applies `inner` at the steps at which `condition` holds.
    #[inline]
    pub fn new(inner: O, condition: C) -> Self {
        Self { inner, condition }
    }

    /// Returns the optimizer that this optimizer applies at the steps at which its condition holds.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the condition on the step count under which this optimizer applies its wrapped optimizer.
    #[inline]
    pub fn condition(&self) -> &C {
        &self.condition
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, C: StepCondition> Optimizer<P> for ConditionallyTransform<O, C> {
    type State<S: Parameterized<P>> = ConditionallyTransformState<P, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let step = initial_count("ConditionallyTransform", parameters)?;
        Ok(ConditionallyTransformState { inner_state: self.inner.initialize(parameters)?, step })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let ConditionallyTransformState { inner_state, step } = state;
        let condition = evaluate_condition(&self.condition, &step)?;
        let previous_updates = gradients.parameters().cloned().collect::<Vec<_>>();
        let previous_inner_state = inner_state.parameters().cloned().collect::<Vec<_>>();

        let (mut updates, inner_state) = self.inner.update(gradients, inner_state, parameters, arguments)?;
        validate_leaf_count("updates", previous_updates.len(), updates.parameter_count())?;
        for (update, previous) in updates.parameters_mut().zip(previous_updates) {
            let data_type = update_data_type(&previous, update)?;
            *update = condition.select(&convert_to(update, data_type)?, &convert_to(&previous, data_type)?)?;
        }

        let inner_state = select_structure("inner_state", &condition, inner_state, previous_inner_state)?;
        Ok((updates, ConditionallyTransformState { inner_state, step: increment_count(&step)? }))
    }
}

parameterized_state! {
    /// State of [`ConditionallyMask`]. It holds the step count and the state `S` of the wrapped optimizer, whose leaf
    /// paths start with `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ConditionallyMaskState<P, S> with family ConditionallyMaskStateFamily {
        /// Rank-0 `i32` array that holds the number of updates applied so far, whether or not the condition held.
        step: P,

        /// State of the wrapped optimizer, which is updated only at the steps at which the condition holds.
        inner_state: S,
    }
}

impl<P: Parameter, S> ConditionallyMaskState<P, S> {
    /// Returns the rank-0 `i32` array that holds the number of updates applied so far.
    #[inline]
    pub fn step(&self) -> &P {
        &self.step
    }

    /// Returns the state of the wrapped optimizer.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }
}

/// Optimizer that applies the wrapped optimizer when a [`StepCondition`] holds. On other steps it returns zero updates
/// and keeps the previous state of the wrapped optimizer. [`ConditionallyTransform`] passes the incoming updates
/// through unchanged on those steps.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionallyMask<O, C> {
    /// Optimizer that is applied at the steps at which the condition holds.
    inner: O,

    /// Condition on the step count under which the wrapped optimizer is applied.
    condition: C,
}

impl<O, C: StepCondition> ConditionallyMask<O, C> {
    /// Creates a new [`ConditionallyMask`] that applies `inner` at the steps at which `condition` holds.
    #[inline]
    pub fn new(inner: O, condition: C) -> Self {
        Self { inner, condition }
    }

    /// Returns the optimizer that this optimizer applies at the steps at which its condition holds.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the condition on the step count under which this optimizer applies its wrapped optimizer.
    #[inline]
    pub fn condition(&self) -> &C {
        &self.condition
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, C: StepCondition> Optimizer<P> for ConditionallyMask<O, C> {
    type State<S: Parameterized<P>> = ConditionallyMaskState<P, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let step = initial_count("ConditionallyMask", parameters)?;
        Ok(ConditionallyMaskState { step, inner_state: self.inner.initialize(parameters)? })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let ConditionallyMaskState { step, inner_state } = state;
        let condition = evaluate_condition(&self.condition, &step)?;
        let count = gradients.parameter_count();
        let previous_inner_state = inner_state.parameters().cloned().collect::<Vec<_>>();

        let (mut updates, inner_state) = self.inner.update(gradients, inner_state, parameters, arguments)?;
        validate_leaf_count("updates", count, updates.parameter_count())?;
        mask_updates(&condition, &mut updates)?;
        let inner_state = select_structure("inner_state", &condition, inner_state, previous_inner_state)?;
        Ok((updates, ConditionallyMaskState { step: increment_count(&step)?, inner_state }))
    }
}

/// Replaces `updates` with zeros of the same data types when the rank-0 boolean `condition` is false.
fn mask_updates<P: OptimizerValue, S: Parameterized<P>>(condition: &P, updates: &mut S) -> Result<(), OptimizerError> {
    for update in updates.parameters_mut() {
        *update = condition.select(update, &update.fill_like(0f64)?)?;
    }
    Ok(())
}

/// Returns the value of `condition` at `step`, after validating that it is a rank-0 boolean array.
fn evaluate_condition<P: OptimizerValue, C: StepCondition>(condition: &C, step: &P) -> Result<P, OptimizerError> {
    let value = condition.evaluate(step)?;
    let r#type = value.r#type();
    if r#type.rank() != 0 || r#type.data_type() != DataType::Boolean {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("expected the step condition to return a rank-0 boolean array but got `{}`", r#type),
        });
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Rem, bf16};

    use crate::tests::{
        ArgumentProbe, PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters,
        parity_updates, state_data_types, state_paths, vector_updates,
    };
    use crate::wrappers::tests::argument_probe_update;
    use crate::{
        Adam, KeepParametersNonnegative, Scale, ScaleBySchedule, Sgd, Trace, apply_updates, filled_statistics,
    };

    use super::*;

    /// [`StepCondition`] that holds at even steps.
    #[derive(Clone, Debug, PartialEq)]
    struct EvenStep;

    impl StepCondition for EvenStep {
        fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError> {
            let remainder = Rem::rem(step, &step.fill_like(2i32)?)?;
            Ok(remainder.compare(&step.fill_like(0i32)?, ComparisonDirection::Equal)?)
        }
    }

    #[test]
    fn test_apply_if_finite_state_parameterized() {
        // The leaves of the inner state are nested under `$.inner_state`.
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = ApplyIfFinite::new(ScaleBySchedule::new(1.0f64), 0).unwrap().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.not_finite_count", "$.last_finite", "$.total_not_finite_count", "$.inner_state.count"],
        );
    }

    #[test]
    fn test_apply_if_finite_new() {
        let optimizer = ApplyIfFinite::new(Scale::new(2.0).unwrap(), 3).unwrap();
        assert_eq!(optimizer.inner(), &Scale::new(2.0).unwrap());
        assert_eq!(optimizer.maximum_consecutive_errors(), 3);
        assert!(matches!(
            ApplyIfFinite::new(Scale::new(2.0).unwrap(), i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_consecutive_errors` must be at most `2147483647` but got `2147483648`",
        ));
    }

    #[test]
    fn test_apply_if_finite_initialize() {
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = ApplyIfFinite::new(ScaleBySchedule::new(1.0f64), 0).unwrap().initialize(&parameters).unwrap();
        assert_eq!(state.not_finite_count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.last_finite(), &Array::scalar(true).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.inner_state().count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_apply_if_finite_update() {
        // Finite gradients are delegated to the inner optimizer, which advances its step count.
        let optimizer = ApplyIfFinite::new(ScaleBySchedule::learning_rate(0.5f64), 5).unwrap();
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(3.0)).unwrap());
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        let gradients = (Array::vector(vec![2.0f32, -4.0]).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap());
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::vector(vec![-1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(-0.5)).unwrap()));
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.last_finite(), &Array::scalar(true).unwrap());

        // A NaN or an infinity in any leaf produces zero updates, leaves the inner state unchanged, and is counted.
        let gradients = (Array::vector(vec![2.0f32, f32::NAN]).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap());
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::vector(vec![0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap()));
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.not_finite_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.last_finite(), &Array::scalar(false).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(1i32).unwrap());
        let gradients = (Array::vector(vec![2.0f32, 1.0]).unwrap(), Array::scalar(bf16::INFINITY).unwrap());
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::vector(vec![0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap()));
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.not_finite_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(2i32).unwrap());

        // Finite gradients reset the consecutive count but not the total count.
        let gradients = (Array::vector(vec![2.0f32, -4.0]).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap());
        let (_, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(state.inner_state().count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.not_finite_count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.last_finite(), &Array::scalar(true).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_apply_if_finite_update_mixed_precision() {
        /// Test optimizer whose state is the last gradients in their own data types, so that its state changes its data
        /// types when the gradients and the parameters have different data types. Its updates are the gradients.
        struct LastGradients;

        impl<P: OptimizerValue> Optimizer<P> for LastGradients {
            type State<S: Parameterized<P>> = S;

            fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
                filled_statistics(parameters, 0.0, None)
            }

            fn update<S: Parameterized<P>>(
                &self,
                gradients: S,
                state: Self::State<S>,
                parameters: &S,
                arguments: &UpdateArguments<'_, P, S>,
            ) -> Result<(S, Self::State<S>), OptimizerError> {
                let _ = (state, parameters, arguments);
                let updates = S::from_parameters(
                    gradients.parameter_structure(),
                    gradients.parameters().cloned().collect::<Vec<_>>(),
                )?;
                Ok((updates, gradients))
            }
        }

        // The wrapper keeps the inner state in the original parameter precision.
        let (initial_data_types, updated_data_types) = state_data_types(&ApplyIfFinite::new(LastGradients, 5).unwrap());
        assert_eq!(updated_data_types, initial_data_types);
    }

    #[test]
    fn test_apply_if_finite_update_maximum_consecutive_errors() {
        // With at most one consecutive error, the first update with a NaN is skipped and the second one is applied.
        let optimizer = ApplyIfFinite::new(ScaleBySchedule::new(1.0f64), 1).unwrap();
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let gradients = vec![Array::scalar(f32::NAN).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, state) = optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::scalar(0f32).unwrap()]);
        assert_eq!(state.inner_state().count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.not_finite_count(), &Array::scalar(1i32).unwrap());
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert!(updates[0].elements::<f32>().unwrap()[0].is_nan());
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.not_finite_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_apply_if_finite_update_arguments() {
        let optimizer = ApplyIfFinite::new(ArgumentProbe, 1).unwrap();
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(11.5f32).unwrap());
    }

    #[test]
    fn test_apply_if_finite_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.apply_if_finite(optax.adam(0.1), max_consecutive_errors=2)`, where the second
        // gradients contain a NaN. That step is skipped and the inner state is kept, so the third step is the second
        // step of Adam.
        const EXPECTED: [[f32; 9]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999934,
                0.09999933,
            ],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [
                -0.09177718,
                0.09321701,
                -0.014451908,
                -0.03659542,
                0.026633432,
                -0.09520702,
                0.0038121657,
                -0.09881159,
                0.078331955,
            ],
            [
                -0.09410892,
                0.024214376,
                0.036501687,
                -0.04211546,
                0.067049816,
                -0.07967558,
                0.050194085,
                -0.09196281,
                0.026016414,
            ],
        ];

        // The values of `notfinite_count`, `last_finite`, and `total_notfinite` of the Optax state after every step.
        const COUNTS: [(i32, bool, i32); 4] = [(0, true, 0), (1, false, 1), (0, true, 1), (0, true, 1)];

        let optimizer = ApplyIfFinite::new(Adam::new(0.1), 2).unwrap();
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        for (step, gradients) in PARITY_GRADIENTS.iter().enumerate() {
            let mut gradients = *gradients;
            if step == 1 {
                gradients[1] = f32::NAN;
            }
            let (step_updates, next_state) = optimizer
                .update(parity_parameters(&gradients), state, &parameters, &UpdateArguments::new())
                .unwrap();
            let (not_finite_count, last_finite, total_not_finite_count) = COUNTS[step];
            assert_eq!(next_state.not_finite_count(), &Array::scalar(not_finite_count).unwrap());
            assert_eq!(next_state.last_finite(), &Array::scalar(last_finite).unwrap());
            assert_eq!(next_state.total_not_finite_count(), &Array::scalar(total_not_finite_count).unwrap());
            updates.push(parity_elements(&step_updates));
            parameters = apply_updates(parameters, step_updates).unwrap();
            state = next_state;
        }
        assert_parity(&updates, &EXPECTED);
    }

    #[test]
    fn test_conditionally_transform_new() {
        let optimizer = ConditionallyTransform::new(Scale::new(2.0).unwrap(), EvenStep);
        assert_eq!(optimizer.inner(), &Scale::new(2.0).unwrap());
        assert_eq!(optimizer.condition(), &EvenStep);
    }

    #[test]
    fn test_conditionally_transform_initialize() {
        let optimizer = ConditionallyTransform::new(Trace::new(0.5).unwrap(), EvenStep);
        assert_eq!(
            state_paths(&optimizer),
            vec!["$.inner_state.trace[\"bias\"]", "$.inner_state.trace[\"weights\"]", "$.step"],
        );
    }

    #[test]
    fn test_conditionally_transform_update() {
        // With `μ = 0.5`, the gradients `2`, `1`, and `1` give the traces `2` (step `0`), `2` (step `1`, which passes
        // the gradient `1` through and keeps the trace), and `1 + 0.5 · 2 = 2` (step `2`).
        let optimizer = ConditionallyTransform::new(Trace::new(0.5).unwrap(), EvenStep);
        assert_eq!(
            vector_updates(&optimizer, &[0.0], &[&[2.0], &[1.0], &[1.0]]),
            vec![vec![2.0], vec![1.0], vec![2.0]],
        );

        let parameters = vec![Array::vector(vec![0.0f32]).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let gradients = vec![Array::vector(vec![2.0f32]).unwrap()];
        let (_, state) = optimizer.update(gradients.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        let (_, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(state.step(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.inner_state().trace(), &vec![Array::vector(vec![2.0f32]).unwrap()]);
    }

    #[test]
    fn test_conditionally_transform_update_invalid_condition() {
        /// Invalid [`StepCondition`] that returns the step count itself rather than a boolean.
        struct StepCount;

        impl StepCondition for StepCount {
            fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError> {
                Ok(step.clone())
            }
        }

        let optimizer = ConditionallyTransform::new(Scale::new(2.0).unwrap(), StepCount);
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the step condition to return a rank-0 boolean array but got `i32[]`",
        ));
    }

    #[test]
    fn test_conditionally_transform_update_mixed_precision() {
        // Rounding the correction back to `bf16` would make the parameter negative. The next step passes the incoming
        // update through in the same precision as the correction.
        let optimizer = ConditionallyTransform::new(KeepParametersNonnegative, EvenStep);
        let parameter = Array::scalar(1.005f32).unwrap();
        let gradient = Array::scalar(bf16::from_f32(-2.0)).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let arguments = UpdateArguments::new();

        let (update, state) = optimizer.update(gradient.clone(), state, &parameter, &arguments).unwrap();
        assert_eq!(apply_updates(parameter.clone(), update), Ok(Array::scalar(0f32).unwrap()));

        let (update, _) = optimizer.update(gradient, state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(-2f32).unwrap());
    }

    #[test]
    fn test_conditionally_transform_update_arguments() {
        let optimizer = ConditionallyTransform::new(ArgumentProbe, EvenStep);
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(11.5f32).unwrap());
    }

    #[test]
    fn test_conditionally_transform_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.transforms.conditionally_transform(optax.sgd(0.1, momentum=0.9), lambda step: step % 2
        // == 0)`. The gradients pass through unchanged at odd steps.
        const EXPECTED: [[f32; 9]; 4] = [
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
            [-0.05, 0.25, 0.1, 0.2, 0.3, -0.4, 0.1, -0.2, 0.35],
            [-0.039, 0.028, -0.007, -0.021, 0.004, -0.063, 0.0020000003, -0.085, 0.064],
            [0.2, 0.15, -0.35, 0.1, -0.3, 0.05, -0.45, 0.2, 0.3],
        ];

        let optimizer = ConditionallyTransform::new(Sgd::new(0.1).with_momentum(0.9).unwrap(), EvenStep);
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }

    #[test]
    fn test_conditionally_mask_new() {
        let optimizer = ConditionallyMask::new(Scale::new(2.0).unwrap(), EvenStep);
        assert_eq!(optimizer.inner(), &Scale::new(2.0).unwrap());
        assert_eq!(optimizer.condition(), &EvenStep);
    }

    #[test]
    fn test_conditionally_mask_initialize() {
        let optimizer = ConditionallyMask::new(Trace::new(0.5).unwrap(), EvenStep);
        assert_eq!(
            state_paths(&optimizer),
            vec!["$.step", "$.inner_state.trace[\"bias\"]", "$.inner_state.trace[\"weights\"]"],
        );
    }

    #[test]
    fn test_conditionally_mask_update() {
        let optimizer = ConditionallyMask::new(Trace::new(0.5).unwrap(), EvenStep);
        let parameter = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, state) = optimizer.update(Array::scalar(2f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(2f32).unwrap());

        // The masked step advances the condition but leaves the trace at 2. The next trace is 3 + 0.5 × 2.
        let (update, state) = optimizer.update(Array::scalar(7f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.step(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.inner_state().trace(), &Array::scalar(2f32).unwrap());

        let (update, _) = optimizer.update(Array::scalar(3f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(4f32).unwrap());
    }

    #[test]
    fn test_conditionally_mask_update_mixed_precision() {
        // The zero on a masked step has the data type of the wrapped optimizer's update.
        let optimizer = ConditionallyMask::new(KeepParametersNonnegative, EvenStep);
        let parameter = Array::scalar(1.005f32).unwrap();
        let gradient = Array::scalar(bf16::from_f32(-2.0)).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let arguments = UpdateArguments::new();

        let (update, state) = optimizer.update(gradient.clone(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(-1.005f32).unwrap());

        let (update, _) = optimizer.update(gradient, state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_conditionally_mask_update_arguments() {
        let optimizer = ConditionallyMask::new(ArgumentProbe, &EvenStep);
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(11.5f32).unwrap());
    }

    #[test]
    fn test_conditionally_mask_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.transforms.conditionally_mask(optax.sgd(0.1, momentum=0.9), lambda step: step % 2 ==
        // 0)`. The updates are zero at odd steps.
        const EXPECTED: [[f32; 9]; 4] = [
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
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.039, 0.028, -0.007, -0.021, 0.004, -0.063, 0.0020000003, -0.085, 0.064],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];

        let optimizer = ConditionallyMask::new(Sgd::new(0.1).with_momentum(0.9).unwrap(), EvenStep);
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }
}
