//! Choose when to keep an optimizer's updates and advance its state.
//!
//! For occasional gradient overflow, [`ApplyIfFinite`] returns zeros for a limited number of consecutive steps with
//! non-finite gradients. To choose steps by number, supply a [`StepCondition`]. When it is false, [`ConditionallyMask`]
//! returns zeros and [`ConditionallyTransform`] passes the incoming values through. The next transformation in a chain
//! sees those values, so place the mask last if you want the parameters to stay fixed.
//!
//! All three wrappers preserve the inner state on skipped steps. They still compute the inner update and use array
//! operations to select the result inside a compiled step. The inner optimizer therefore still needs its
//! [`UpdateArguments`] and can return an error.

use ryft_core::{ComparisonDirection, Parameter, Parameterized, ReductionKind};

use crate::macros::parameterized_state;
use crate::wrappers::conditional_update;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, all_axes, finite_elements, increment_count,
    initial_count, validate_flag,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// Tracks consecutive and total steps with non-finite gradients for [`ApplyIfFinite`]. Both counts include steps
    /// beyond the skip limit and saturate at `i32::MAX`. Paths in the inner optimizer state `S` start with
    /// `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ApplyIfFiniteState<P, S> with family ApplyIfFiniteStateFamily {
        /// Number of consecutive steps with non-finite gradients as a rank-0 `i32` array.
        not_finite_count: P,

        /// Rank-0 Boolean indicating whether all gradient elements were finite on the last step. Initially `true`.
        last_finite: P,

        /// Total number of steps with non-finite gradients as a rank-0 `i32` array.
        total_not_finite_count: P,

        /// State of the wrapped optimizer.
        inner_state: S,
    }
}

impl<P: Parameter, S> ApplyIfFiniteState<P, S> {
    /// Returns the number of consecutive steps with non-finite gradients as a rank-0 `i32` array. A step with finite
    /// gradients resets this count to zero.
    #[inline]
    pub fn not_finite_count(&self) -> &P {
        &self.not_finite_count
    }

    /// Returns a rank-0 Boolean indicating whether all gradient elements were finite on the last step. The initial
    /// value is `true`.
    #[inline]
    pub fn last_finite(&self) -> &P {
        &self.last_finite
    }

    /// Returns the total number of steps with non-finite gradients as a rank-0 `i32` array. Each step counts at most
    /// once, regardless of how many elements were non-finite.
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

/// Skips up to [`Self::maximum_consecutive_errors`] consecutive steps with a NaN or infinity anywhere in the gradients.
/// A skipped step returns zeros and preserves the inner optimizer state. This lets mixed precision training tolerate an
/// occasional overflow.
///
/// With a limit of two, a third consecutive non-finite step returns the inner updates and advances the inner state, as
/// do any further non-finite steps. A step with finite gradients always returns the inner updates and resets the
/// consecutive count. [`ApplyIfFiniteState`] also tracks the total number of steps with non-finite gradients.
///
/// The inner optimizer still computes an update on every step. On a rejected step it receives zero gradients to
/// keep the non-finite values out of its derivative. Array operations select which result to keep so the decision
/// can run inside a compiled training step.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyIfFinite<O> {
    /// Optimizer whose updates the wrapper keeps on finite steps and after the skip limit.
    inner: O,

    /// Maximum number of consecutive steps to skip, bounded by `i32::MAX`.
    maximum_consecutive_errors: usize,
}

impl<O> ApplyIfFinite<O> {
    /// Skips the first `maximum_consecutive_errors` steps in each run of non-finite gradients. A limit of zero keeps
    /// every inner update. A limit of `i32::MAX` skips every non-finite step because the count saturates at that value.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `maximum_consecutive_errors` exceeds `i32::MAX`.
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

    /// Returns the optimizer that computes the candidate updates.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the maximum number of consecutive steps to skip when gradients are non-finite.
    #[inline]
    pub fn maximum_consecutive_errors(&self) -> usize {
        self.maximum_consecutive_errors
    }
}

impl<P: OptimizerValue, O: Optimizer<P>> Optimizer<P> for ApplyIfFinite<O> {
    type State<S: Parameterized<P>> = ApplyIfFiniteState<P, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        // Comparing the initial count with itself creates a rank-0 Boolean `true` on the same device.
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
        mut gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let ApplyIfFiniteState { not_finite_count, last_finite, total_not_finite_count, inner_state } = state;

        validate_flag("`last_finite`", &last_finite)?;
        let mut finite = last_finite.fill_like(true)?;
        for gradient in gradients.parameters() {
            let leaf_finite = finite_elements(gradient)?.reduce(&all_axes(gradient), ReductionKind::All)?;
            finite = finite.and(&leaf_finite)?;
        }

        let not_finite_count =
            finite.select(&not_finite_count.fill_like(0i32)?, &increment_count(&not_finite_count)?)?;
        let total_not_finite_count =
            finite.select(&total_not_finite_count, &increment_count(&total_not_finite_count)?)?;
        let maximum_consecutive_errors = not_finite_count.fill_like(self.maximum_consecutive_errors as i32)?;
        let apply =
            finite.or(&not_finite_count.compare(&maximum_consecutive_errors, ComparisonDirection::GreaterThan)?)?;

        // Protect the inputs as well as the result. A discarded square of an infinite gradient can otherwise
        // multiply a zero cotangent by infinity.
        if self.maximum_consecutive_errors != 0 {
            for gradient in gradients.parameters_mut() {
                *gradient = apply.select(gradient, &gradient.fill_like(0f64)?)?;
            }
        }

        let (updates, inner_state) =
            conditional_update(&self.inner, &apply, gradients, inner_state, parameters, arguments, false)?;
        let state = ApplyIfFiniteState { not_finite_count, last_finite: finite, total_not_finite_count, inner_state };
        Ok((updates, state))
    }
}

/// Selects the steps on which [`ConditionallyTransform`] and [`ConditionallyMask`] keep the inner updates and advance
/// the inner state.
///
/// Implement [`Self::evaluate`] on a type such as a unit struct so the same condition works for any array type `P`. Use
/// array operations to test the count without reading it back to the host inside a compiled step.
///
/// For example, this condition keeps the first update and every second one thereafter.
///
/// ```rust
/// use ryft_core::{Array, ComparisonDirection, Rem};
/// use ryft_optimizers::{ConditionallyMask, OptimizerError, OptimizerValue, Sgd, StepCondition};
///
/// struct EvenStep;
///
/// impl StepCondition for EvenStep {
///     fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError> {
///         let remainder = Rem::rem(step, &step.fill_like(2i32)?)?;
///         Ok(remainder.compare(&step.fill_like(0i32)?, ComparisonDirection::Equal)?)
///     }
/// }
///
/// let optimizer = ConditionallyMask::new(Sgd::new(0.1), EvenStep);
/// let keep = optimizer.condition().evaluate(&Array::scalar(1i32)?)?;
/// assert_eq!(keep, Array::scalar(false)?);
/// # Ok::<(), OptimizerError>(())
/// ```
pub trait StepCondition {
    /// Returns a rank-0 Boolean indicating whether to keep the inner updates at `step`. The wrappers reject any other
    /// rank or data type with [`OptimizerError::InvalidConfiguration`].
    ///
    /// # Parameters
    ///
    ///   - `step`: Rank-0 `i32` count of previous calls, including skipped steps. The first call sees zero.
    ///
    /// # Errors
    ///
    /// Returns an [`OptimizerError`] if an array operation used to evaluate the condition fails.
    fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError>;
}

impl<C: StepCondition> StepCondition for &C {
    fn evaluate<P: OptimizerValue>(&self, step: &P) -> Result<P, OptimizerError> {
        (*self).evaluate(step)
    }
}

parameterized_state! {
    /// Tracks the step count for [`ConditionallyTransform`] alongside the inner optimizer state `S`. Paths in `S` start
    /// with `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ConditionallyTransformState<P, S> with family ConditionallyTransformStateFamily {
        /// Inner state after the last step selected by the condition.
        inner_state: S,

        /// Number of completed steps, including skipped steps, as a rank-0 `i32` array.
        step: P,
    }
}

impl<P: Parameter, S> ConditionallyTransformState<P, S> {
    /// Returns the state of the wrapped optimizer.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }

    /// Returns the number of completed steps as a rank-0 `i32` array. Skipped steps count toward the next condition
    /// check.
    #[inline]
    pub fn step(&self) -> &P {
        &self.step
    }
}

/// Keeps the inner updates and advances the inner state when the [`StepCondition`] is true. Otherwise, the wrapper
/// passes the incoming values through and preserves the previous inner state. Use [`ConditionallyMask`] to return zeros
/// instead. The step count starts at zero and advances on every call.
///
/// The inner optimizer computes an update even when the condition is false. Array operations select between the
/// incoming and transformed values in their [common data type](ryft_core::DataType::promoted), so both paths have
/// the same output type in a compiled step.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionallyTransform<O, C> {
    /// Optimizer that computes the candidate updates.
    inner: O,

    /// Condition that selects which updates to keep.
    condition: C,
}

impl<O, C: StepCondition> ConditionallyTransform<O, C> {
    /// Uses the updates from `inner` on steps selected by `condition` and passes the incoming values through on all
    /// other steps.
    #[inline]
    pub fn new(inner: O, condition: C) -> Self {
        Self { inner, condition }
    }

    /// Returns the optimizer that computes the candidate updates.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the condition evaluated at the start of each step.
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
        let next_step = increment_count(&step)?;
        let condition = evaluate_condition(&self.condition, &step)?;
        let (updates, inner_state) =
            conditional_update(&self.inner, &condition, gradients, inner_state, parameters, arguments, true)?;
        Ok((updates, ConditionallyTransformState { inner_state, step: next_step }))
    }
}

parameterized_state! {
    /// Tracks the step count for [`ConditionallyMask`] alongside the inner optimizer state `S`. Paths in `S` start with
    /// `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ConditionallyMaskState<P, S> with family ConditionallyMaskStateFamily {
        /// Number of completed steps, including skipped steps, as a rank-0 `i32` array.
        step: P,

        /// Inner state after the last step selected by the condition.
        inner_state: S,
    }
}

impl<P: Parameter, S> ConditionallyMaskState<P, S> {
    /// Returns the number of completed steps as a rank-0 `i32` array. Skipped steps count toward the next condition
    /// check.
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

/// Keeps the inner updates and advances the inner state when the [`StepCondition`] is true. Otherwise, the wrapper
/// returns zeros and preserves the previous inner state. Use [`ConditionallyTransform`] to pass the incoming values
/// through instead. The step count starts at zero and advances on every call.
///
/// The inner optimizer computes an update even when the condition is false. Each zero has the same shape and data type
/// as the corresponding inner update.
#[derive(Clone, Debug, PartialEq)]
pub struct ConditionallyMask<O, C> {
    /// Optimizer that computes the candidate updates.
    inner: O,

    /// Condition that selects which updates to keep.
    condition: C,
}

impl<O, C: StepCondition> ConditionallyMask<O, C> {
    /// Uses the updates from `inner` on steps selected by `condition` and returns zeros on all other steps.
    #[inline]
    pub fn new(inner: O, condition: C) -> Self {
        Self { inner, condition }
    }

    /// Returns the optimizer that computes the candidate updates.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the condition evaluated at the start of each step.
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
        let next_step = increment_count(&step)?;
        let condition = evaluate_condition(&self.condition, &step)?;
        let (updates, inner_state) =
            conditional_update(&self.inner, &condition, gradients, inner_state, parameters, arguments, false)?;
        Ok((updates, ConditionallyMaskState { step: next_step, inner_state }))
    }
}

/// Evaluates `condition` at `step` and checks that the result is a rank-0 Boolean array.
fn evaluate_condition<P: OptimizerValue, C: StepCondition>(condition: &C, step: &P) -> Result<P, OptimizerError> {
    let value = condition.evaluate(step)?;
    validate_flag("the step condition result", &value)?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, FillLike, Rem, bf16, differentiate_at};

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
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.not_finite_count", "$.last_finite", "$.total_not_finite_count", "$.inner_state.count"],
        );
        assert_eq!(state.not_finite_count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.last_finite(), &Array::scalar(true).unwrap());
        assert_eq!(state.total_not_finite_count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.inner_state().count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_apply_if_finite_update() {
        // A step with finite gradients advances the inner step count.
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
    fn test_apply_if_finite_update_rejected_derivative() {
        let optimizer = ApplyIfFinite::new(Adam::new(0.1), 1).unwrap();
        let result = differentiate_at(Array::scalar(f32::INFINITY).unwrap()).value_and_gradient(|gradient| {
            let parameter = gradient.fill_like(1f32)?;
            let state = optimizer.initialize(&parameter).unwrap();
            Ok(optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap().0)
        });
        let zero = Array::scalar(0f32).unwrap();
        assert_eq!(result, Ok((zero.clone(), zero)));
    }

    #[test]
    fn test_apply_if_finite_update_mixed_precision() {
        /// Stores and returns the latest gradients in their own data types. Using a different precision for the
        /// parameters makes a change in state precision visible.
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
        // A limit of one skips the first NaN and lets the second through.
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

        // A zero limit records the failure but immediately applies even the first non-finite update.
        let optimizer = ApplyIfFinite::new(ScaleBySchedule::new(1.0f64), 0).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let invalid = vec![Array::scalar(f32::INFINITY).unwrap()];
        let (updates, state) = optimizer.update(invalid.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, invalid);
        assert_eq!(state.not_finite_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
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

        // Compare `notfinite_count`, `last_finite` and `total_notfinite` against the Optax state after each step.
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
        // Step `0` sets the trace to `2`. Step `1` passes the gradient `1` through without changing the trace, so step
        // `2` gives `1 + 0.5 · 2 = 2`.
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
        /// Invalid [`StepCondition`] that returns the integer step count instead of a Boolean.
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
                if message == "expected the step condition result to be a rank-0 Boolean array but got `i32[]`",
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

        // The masked step advances the count but leaves the trace at `2`. The next trace is `3 + 0.5 · 2`.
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
