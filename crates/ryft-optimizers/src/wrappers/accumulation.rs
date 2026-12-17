//! Combine several batches into one parameter update.
//!
//! Use [`MultiSteps`] to give the inner optimizer the mean or sum of the gradients from `k` batches. Each batch is a
//! mini-step. The optimizer state advances once per group of `k` accepted mini-steps, called a gradient step. An
//! optional [`UpdateSkipCriterion`] can exclude a batch without losing the gradients already accumulated.
//!
//! Use [`ApplyEvery`] at the end of a [`Chain`](crate::Chain) to add up the updates instead. Earlier transformations
//! advance on every batch. For example, with momentum and `k = 2`, `ApplyEvery` sums two updates computed with
//! different momentum values. `MultiSteps` advances momentum once using both gradients together.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Not, Parameter, Parameterized, ReductionKind, Sub};

use crate::macros::parameterized_state;
use crate::transformations::normalization::global_squared_norm;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, Schedule, UpdateArguments, all_axes, convert_to, filled_statistics,
    increment_count, initial_count, statistic_data_type, update_data_type, validate_floating_point,
    validate_non_negative, validate_parameters, validate_scalar, validate_structure,
};

use super::select_structure;

// TODO(eaplatanios): Review this module.

/// Decides whether [`MultiSteps`] should exclude the current mini-step. Rejected gradients leave the accumulated
/// gradients and both step counts unchanged.
#[derive(Clone, Debug, PartialEq)]
pub enum UpdateSkipCriterion {
    /// Rejects a mini-step if any gradient element is NaN or infinite. [`MultiStepsState::not_finite_count`] records
    /// how many elements were non-finite.
    NotFinite,

    /// Rejects a mini-step if the squared global norm of its gradients is NaN or at least `maximum_squared_norm`.
    /// [`MultiStepsState::squared_norm`] records the squared norm.
    LargeUpdates {
        /// Exclusive upper bound on the squared global norm.
        maximum_squared_norm: f64,
    },
}

parameterized_state! {
    /// Tracks the current accumulation window and the number of gradient steps completed by [`MultiSteps`]. The
    /// accumulated gradients have the same structure `S` as the parameters. Paths in the inner optimizer state `I`
    /// start with `$.inner_state`.
    ///
    /// The fields for the [`UpdateSkipCriterion`] each contain one array if the criterion supplies that statistic and
    /// are empty otherwise. They describe the most recent mini-step, even if it was rejected. Before the first
    /// mini-step they describe zero gradients.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MultiStepsState<P, S, I> with family MultiStepsStateFamily {
        /// Number of accepted mini-steps in the current window as a rank-0 `i32` array.
        mini_step: P,

        /// Number of completed gradient steps as a rank-0 `i32` array.
        gradient_step: P,

        /// Inner optimizer state after the last completed gradient step.
        inner_state: I,

        /// Running mean or sum of the accepted gradients in the current window.
        accumulated_gradients: S,

        /// Rank-0 Boolean indicating whether the criterion rejected the last mini-step.
        should_skip: Vec<P>,

        /// Number of non-finite gradient elements on the last mini-step as a rank-0 `i32` array for
        /// [`UpdateSkipCriterion::NotFinite`].
        not_finite_count: Vec<P>,

        /// Squared global gradient norm on the last mini-step as a rank-0 array for
        /// [`UpdateSkipCriterion::LargeUpdates`].
        squared_norm: Vec<P>,
    }
}

impl<P: Parameter, S, I> MultiStepsState<P, S, I> {
    /// Returns the number of accepted mini-steps in the current window as a rank-0 `i32` array. Completing a gradient
    /// step resets this count to zero.
    #[inline]
    pub fn mini_step(&self) -> &P {
        &self.mini_step
    }

    /// Returns the number of completed gradient steps as a rank-0 `i32` array.
    #[inline]
    pub fn gradient_step(&self) -> &P {
        &self.gradient_step
    }

    /// Returns the inner optimizer state, which advances only when a gradient step completes.
    #[inline]
    pub fn inner_state(&self) -> &I {
        &self.inner_state
    }

    /// Returns the running mean or sum of accepted gradients in the current window. Each array resets to zero when the
    /// window closes.
    #[inline]
    pub fn accumulated_gradients(&self) -> &S {
        &self.accumulated_gradients
    }

    /// Returns a rank-0 Boolean indicating whether the last mini-step was rejected, or [`None`] if no skip criterion is
    /// configured.
    #[inline]
    pub fn should_skip(&self) -> Option<&P> {
        self.should_skip.first()
    }

    /// Returns the number of non-finite gradient elements on the last mini-step as a rank-0 `i32` array. Only
    /// [`UpdateSkipCriterion::NotFinite`] records this count. Otherwise the result is [`None`].
    #[inline]
    pub fn not_finite_count(&self) -> Option<&P> {
        self.not_finite_count.first()
    }

    /// Returns the squared global gradient norm on the last mini-step as a rank-0 array. Only
    /// [`UpdateSkipCriterion::LargeUpdates`] records this norm. Otherwise the result is [`None`].
    #[inline]
    pub fn squared_norm(&self) -> Option<&P> {
        self.squared_norm.first()
    }
}

impl<P: OptimizerValue, S, I> MultiStepsState<P, S, I> {
    /// Returns a rank-0 Boolean indicating whether the last mini-step completed a gradient step. The result is false
    /// before the first update, while the window is incomplete and after any rejection. This distinguishes a rejection
    /// just after a completed window from the step that closed it.
    ///
    /// # Errors
    ///
    /// Returns an [`OptimizerError`] if an array operation on the counts or skip decision fails.
    pub fn has_updated(&self) -> Result<P, OptimizerError> {
        let zero = self.mini_step.fill_like(0i32)?;
        let at_boundary = self.mini_step.compare(&zero, ComparisonDirection::Equal)?;
        let completed = at_boundary.and(&self.gradient_step.compare(&zero, ComparisonDirection::GreaterThan)?)?;
        match self.should_skip() {
            Some(skipped) => Ok(completed.and(&Not::not(skipped)?)?),
            None => Ok(completed),
        }
    }
}

/// Combines `k` accepted mini-steps into one gradient step. [`Self::new`] fixes the window length at `k`. Use
/// [`Self::with_every_k_schedule`] to change the effective batch size during training.
///
/// After `n` accepted mini-steps, a new gradient `g` changes the running mean `a` to `a + (g − a) / (n + 1)`. With
/// averaging disabled, the running sum becomes `a + g`. By default, each accumulator uses the [statistic data
/// type](crate#numerics) of its parameter. The inner optimizer receives the new mean or sum in the data type of `g`.
///
/// On the `k`th accepted mini-step, the wrapper returns the inner updates, advances the inner state and resets the
/// accumulators. All other mini-steps return zeros and keep the previous inner state. If an [`UpdateSkipCriterion`]
/// rejects a mini-step, both counts and the accumulated gradients also stay unchanged.
///
/// The inner optimizer computes a candidate update on every mini-step, including rejected ones. Array operations select
/// which results to keep inside a compiled training step. Supply any [`UpdateArguments`] the inner optimizer requires
/// on every call.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiSteps<O, Sc: Schedule = f64> {
    /// Optimizer whose state advances once per completed window.
    inner: O,

    /// Window length as a function of the number of completed gradient steps.
    every_k_schedule: Sc,

    /// Exact length of a fixed window. Evaluating its constant schedule would round integers above `2²⁴` to `f32`.
    fixed_every_k: Option<i32>,

    /// Whether to accumulate a running mean instead of a sum.
    gradient_mean: bool,

    /// Rule for rejecting a mini-step, or [`None`] to accept all gradients.
    skip_criterion: Option<UpdateSkipCriterion>,

    /// Accumulator storage type, or [`None`] to use each parameter's statistic data type.
    accumulator_data_type: Option<DataType>,
}

impl<O> MultiSteps<O> {
    /// Creates an optimizer that averages gradients over windows of `every_k` mini-steps. By default, it accepts every
    /// mini-step and advances the state of `inner` once per window.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `every_k` is zero or greater than `i32::MAX`.
    pub fn new(inner: O, every_k: usize) -> Result<Self, OptimizerError> {
        if every_k == 0 || i32::try_from(every_k).is_err() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`every_k` must be in `[1, {}]` but got `{every_k}`", i32::MAX),
            });
        }
        Ok(Self {
            inner,
            every_k_schedule: every_k as f64,
            fixed_every_k: Some(every_k as i32),
            gradient_mean: true,
            skip_criterion: None,
            accumulator_data_type: None,
        })
    }
}

impl<O, Sc: Schedule> MultiSteps<O, Sc> {
    /// Sets the window length from `schedule` at the number of completed gradient steps. The result is rounded toward
    /// zero. A length outside `[1, i32::MAX]` after rounding, including NaN, selects a single mini-step.
    #[inline]
    pub fn with_every_k_schedule<T: Schedule>(self, schedule: T) -> MultiSteps<O, T> {
        MultiSteps {
            inner: self.inner,
            every_k_schedule: schedule,
            fixed_every_k: None,
            gradient_mean: self.gradient_mean,
            skip_criterion: self.skip_criterion,
            accumulator_data_type: self.accumulator_data_type,
        }
    }

    /// Uses the mean of the accepted gradients when `gradient_mean` is `true` and their sum when it is `false`.
    #[inline]
    pub fn with_gradient_mean(mut self, gradient_mean: bool) -> Self {
        self.gradient_mean = gradient_mean;
        self
    }

    /// Rejects mini-steps according to `skip_criterion`. Pass [`None`] to accept every mini-step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the maximum squared norm of
    /// [`UpdateSkipCriterion::LargeUpdates`] is negative or not finite.
    pub fn with_skip_criterion(mut self, skip_criterion: Option<UpdateSkipCriterion>) -> Result<Self, OptimizerError> {
        if let Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm }) = &skip_criterion {
            validate_non_negative("maximum_squared_norm", *maximum_squared_norm)?;
        }
        self.skip_criterion = skip_criterion;
        Ok(self)
    }

    /// Stores the accumulated gradients in `data_type`. The skip criterion still tests each incoming gradient before
    /// accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    pub fn with_accumulator_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("accumulator_data_type", data_type)?;
        self.accumulator_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the optimizer that receives the accumulated gradients.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the [`Schedule`] for the number of accepted mini-steps per gradient step. A fixed window has a constant
    /// schedule.
    #[inline]
    pub fn every_k_schedule(&self) -> &Sc {
        &self.every_k_schedule
    }

    /// Returns `true` for a running mean and `false` for a running sum.
    #[inline]
    pub fn gradient_mean(&self) -> bool {
        self.gradient_mean
    }

    /// Returns the rule for rejecting a mini-step, or [`None`] if every mini-step counts.
    #[inline]
    pub fn skip_criterion(&self) -> Option<&UpdateSkipCriterion> {
        self.skip_criterion.as_ref()
    }

    /// Returns the accumulator storage type, or [`None`] if each parameter determines its own statistic data type.
    #[inline]
    pub fn accumulator_data_type(&self) -> Option<DataType> {
        self.accumulator_data_type
    }

    /// Returns the rejection decision as a rank-0 Boolean, the count of non-finite elements and the squared global
    /// norm. Each statistic the criterion omits has an empty vector in the state.
    #[allow(clippy::type_complexity)]
    fn evaluate_skip_criterion<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        gradients: &S,
    ) -> Result<(Vec<P>, Vec<P>, Vec<P>), OptimizerError> {
        match &self.skip_criterion {
            None => Ok(Default::default()),
            Some(UpdateSkipCriterion::NotFinite) => {
                let mut count: Option<P> = None;
                for gradient in gradients.parameters() {
                    let gradient = convert_to(gradient, statistic_data_type(gradient.r#type().data_type()))?;
                    let finite =
                        gradient.abs()?.compare(&gradient.fill_like(f64::INFINITY)?, ComparisonDirection::LessThan)?;
                    let leaf_count = convert_to(&Not::not(&finite)?, DataType::I32)?
                        .reduce(&all_axes(&gradient), ReductionKind::Sum)?;
                    count = Some(match count {
                        None => leaf_count,
                        Some(count) => Add::add(&count, &leaf_count)?,
                    });
                }

                let count = count.ok_or_else(|| OptimizerError::StructureMismatch {
                    message: "`MultiSteps` requires at least one gradient to evaluate its skip criterion".to_string(),
                })?;
                let should_skip = count.compare(&count.fill_like(0i32)?, ComparisonDirection::GreaterThan)?;
                Ok((vec![should_skip], vec![count], Vec::new()))
            }
            Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm }) => {
                let leaves = gradients.parameters().cloned().collect::<Vec<_>>();
                let squared_norm = global_squared_norm(&leaves)?.ok_or_else(|| OptimizerError::StructureMismatch {
                    message: "`MultiSteps` requires at least one gradient to evaluate its skip criterion".to_string(),
                })?;

                // Negating the comparison also rejects a NaN norm.
                let maximum = squared_norm.fill_like(*maximum_squared_norm)?;
                let should_skip = Not::not(&squared_norm.compare(&maximum, ComparisonDirection::LessThan)?)?;
                Ok((vec![should_skip], Vec::new(), vec![squared_norm]))
            }
        }
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, Sc: Schedule> Optimizer<P> for MultiSteps<O, Sc> {
    type State<S: Parameterized<P>> = MultiStepsState<P, S, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let mini_step = initial_count("MultiSteps", parameters)?;
        let accumulated_gradients = filled_statistics(parameters, 0.0, self.accumulator_data_type)?;

        // Initialize the skip statistics with zero gradients. The parameters determine the precision of the stored
        // squared norm even when the accumulator uses a different data type.
        let (should_skip, not_finite_count, squared_norm) = if self.accumulator_data_type.is_some()
            && matches!(self.skip_criterion, Some(UpdateSkipCriterion::LargeUpdates { .. }))
        {
            self.evaluate_skip_criterion(&filled_statistics(parameters, 0.0, None)?)?
        } else {
            self.evaluate_skip_criterion(&accumulated_gradients)?
        };
        Ok(MultiStepsState {
            gradient_step: mini_step.clone(),
            mini_step,
            inner_state: self.inner.initialize(parameters)?,
            accumulated_gradients,
            should_skip,
            not_finite_count,
            squared_norm,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let paths = validate_parameters(&gradients, parameters)?;
        validate_structure("accumulated_gradients", &paths, &state.accumulated_gradients)?;

        let MultiStepsState {
            mini_step,
            gradient_step,
            inner_state,
            accumulated_gradients,
            squared_norm: previous_squared_norm,
            ..
        } = state;

        let every_k = if let Some(length) = self.fixed_every_k {
            mini_step.fill_like(length)?
        } else {
            // Check the range before converting to avoid an out-of-range float-to-integer conversion when staged.
            let length = self.every_k_schedule.value(&gradient_step)?;
            validate_scalar("every_k_schedule", &length)?;
            let one = length.fill_like(1f64)?;
            let upper = length.fill_like(f64::from(i32::MAX) + 1.0)?;
            let valid = length
                .compare(&one, ComparisonDirection::GreaterThanOrEqual)?
                .and(&length.compare(&upper, ComparisonDirection::LessThan)?)?;
            convert_to(&valid.select(&length, &one)?, DataType::I32)?
        };

        // Only an accepted mini-step can complete the window. Rejections still update the recorded decision.
        let (should_skip, not_finite_count, mut squared_norm) = self.evaluate_skip_criterion(&gradients)?;
        if let (Some(norm), Some(previous)) = (squared_norm.first_mut(), previous_squared_norm.first()) {
            *norm = convert_to(norm, previous.r#type().data_type())?;
        }
        let count = increment_count(&mini_step)?;
        let at_boundary = count.compare(&every_k, ComparisonDirection::GreaterThanOrEqual)?;
        let emit = match should_skip.first() {
            Some(skipped) => at_boundary.and(&Not::not(skipped)?)?,
            None => at_boundary,
        };

        // The inner optimizer needs the candidate mean or sum even on a rejected mini-step. Select zeros explicitly
        // because multiplying by zero would let NaNs or infinities reach the next window or a skipped update.
        let structure = gradients.parameter_structure();
        let mut accumulated = Vec::with_capacity(paths.len());
        let mut inner_gradients = Vec::with_capacity(paths.len());
        for (gradient, previous) in gradients.into_parameters().zip(accumulated_gradients.into_parameters()) {
            let data_type = gradient.r#type().data_type();
            let statistic_type = statistic_data_type(update_data_type(&previous, &gradient)?);
            let gradient = convert_to(&gradient, statistic_type)?;
            let accumulator = convert_to(&previous, statistic_type)?;

            let candidate = if self.gradient_mean {
                let difference = Sub::sub(&gradient, &accumulator)?;
                Add::add(&accumulator, &Div::div(&difference, &convert_to(&count, statistic_type)?)?)?
            } else {
                Add::add(&gradient, &accumulator)?
            };
            inner_gradients.push(convert_to(&candidate, data_type)?);

            let stored = convert_to(&candidate, previous.r#type().data_type())?;
            let next = emit.select(&previous.fill_like(0f64)?, &stored)?;
            accumulated.push(match should_skip.first() {
                Some(skipped) => skipped.select(&previous, &next)?,
                None => next,
            });
        }

        let previous_inner_state = inner_state.parameters().cloned().collect::<Vec<_>>();
        let (inner_updates, next_inner_state) = self.inner.update(
            S::from_parameters(structure.clone(), inner_gradients)?,
            inner_state,
            parameters,
            arguments,
        )?;
        let updates = inner_updates
            .into_parameters()
            .map(|update| Ok(emit.select(&update, &update.fill_like(0f64)?)?))
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        let next_mini_step = emit.select(&mini_step.fill_like(0i32)?, &count)?;
        let state = MultiStepsState {
            mini_step: match should_skip.first() {
                Some(skipped) => skipped.select(&mini_step, &next_mini_step)?,
                None => next_mini_step,
            },
            gradient_step: emit.select(&increment_count(&gradient_step)?, &gradient_step)?,
            inner_state: select_structure("inner_state", &emit, next_inner_state, previous_inner_state)?,
            accumulated_gradients: S::from_parameters(structure.clone(), accumulated)?,
            should_skip,
            not_finite_count,
            squared_norm,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

parameterized_state! {
    /// Tracks the update count and running sum for [`ApplyEvery`]. When the count returns to zero, the sum still
    /// contains the update just emitted. The next call starts a fresh sum with the same structure `S` as the
    /// parameters.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ApplyEveryState<P, S> with family ApplyEveryStateFamily {
        /// Number of updates since the last emission as a rank-0 `i32` array.
        count: P,

        /// Sum of the updates in the current window, including the latest update.
        accumulated_updates: S,
    }
}

impl<P: Parameter, S> ApplyEveryState<P, S> {
    /// Returns the number of updates since the last emission as a rank-0 `i32` array.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the sum so far. When the count resets to zero, the sum stays available until the next update.
    #[inline]
    pub fn accumulated_updates(&self) -> &S {
        &self.accumulated_updates
    }
}

/// Returns the sum of each group of `k` updates and zeros on intervening steps. Earlier transformations in a
/// [`Chain`](crate::Chain) advance on every step. Use [`MultiSteps`] to advance the inner state only once per group.
///
/// The running sum uses each parameter's [statistic data type](crate#numerics) for storage. The output has the data
/// type of the incoming update.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyEvery {
    /// Number of updates to sum before returning the result.
    every_k: usize,
}

impl ApplyEvery {
    /// Groups updates into windows of `every_k` steps and returns their sum on the last step of each window.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `every_k` is zero or greater than `i32::MAX`.
    pub fn new(every_k: usize) -> Result<Self, OptimizerError> {
        if every_k == 0 || i32::try_from(every_k).is_err() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`every_k` must be in `[1, {}]` but got `{every_k}`", i32::MAX),
            });
        }
        Ok(Self { every_k })
    }

    /// Returns the number of updates in each window.
    #[inline]
    pub fn every_k(&self) -> usize {
        self.every_k
    }
}

impl<P: OptimizerValue> Optimizer<P> for ApplyEvery {
    type State<S: Parameterized<P>> = ApplyEveryState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ApplyEveryState {
            count: initial_count("ApplyEvery", parameters)?,
            accumulated_updates: filled_statistics(parameters, 0.0, None)?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        let paths = validate_parameters(&gradients, parameters)?;
        validate_structure("accumulated_updates", &paths, &state.accumulated_updates)?;

        let zero_count = state.count.fill_like(0i32)?;
        let reset = state.count.compare(&zero_count, ComparisonDirection::Equal)?;
        let count = increment_count(&state.count)?;
        let emit = count.compare(&count.fill_like(self.every_k as i32)?, ComparisonDirection::GreaterThanOrEqual)?;

        let structure = gradients.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut accumulated = Vec::with_capacity(paths.len());
        for (gradient, accumulator) in gradients.into_parameters().zip(state.accumulated_updates.into_parameters()) {
            let data_type = gradient.r#type().data_type();
            let accumulator_type = accumulator.r#type().data_type();
            let statistic_type = statistic_data_type(update_data_type(&accumulator, &gradient)?);
            let gradient = convert_to(&gradient, statistic_type)?;
            let zero = gradient.fill_like(0f64)?;
            let previous = reset.select(&zero, &convert_to(&accumulator, statistic_type)?)?;
            let sum = Add::add(&previous, &gradient)?;
            updates.push(convert_to(&emit.select(&sum, &zero)?, data_type)?);
            accumulated.push(convert_to(&sum, accumulator_type)?);
        }

        let state = ApplyEveryState {
            count: emit.select(&zero_count, &count)?,
            accumulated_updates: S::from_parameters(structure.clone(), accumulated)?,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::tests::{ArgumentProbe, assert_parity, parity_updates, state_paths, vector_updates};
    use crate::wrappers::tests::argument_probe_update;
    use crate::{Adam, Chain, LinearSchedule, Scale, ScaleBySchedule, Sgd};

    use super::*;

    #[test]
    fn test_multi_steps_state_has_updated() {
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 2).unwrap();
        let parameters = vec![Array::scalar(0.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(state.has_updated(), Ok(Array::scalar(false).unwrap()));
        let (_, state) = optimizer.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(state.has_updated(), Ok(Array::scalar(false).unwrap()));
        let (_, state) = optimizer.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(state.has_updated(), Ok(Array::scalar(true).unwrap()));

        // The counts still describe a completed window when the next mini-step is rejected.
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 1)
            .unwrap()
            .with_skip_criterion(Some(UpdateSkipCriterion::NotFinite))
            .unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (_, state) = optimizer.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        let invalid = vec![Array::scalar(f32::NAN).unwrap()];
        let (_, state) = optimizer.update(invalid, state, &parameters, &arguments).unwrap();
        assert_eq!(state.should_skip(), Some(&Array::scalar(true).unwrap()));
        assert_eq!(state.has_updated(), Ok(Array::scalar(false).unwrap()));
    }

    #[test]
    fn test_multi_steps_new() {
        let optimizer = MultiSteps::new(Scale::new(2.0).unwrap(), 3).unwrap();
        assert_eq!(optimizer.inner(), &Scale::new(2.0).unwrap());
        assert_eq!(optimizer.every_k_schedule(), &3.0);
        assert!(optimizer.gradient_mean());
        assert_eq!(optimizer.skip_criterion(), None);
        assert_eq!(optimizer.accumulator_data_type(), None);
        assert!(matches!(
            MultiSteps::new(Scale::new(2.0).unwrap(), 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`every_k` must be in `[1, 2147483647]` but got `0`",
        ));
    }

    #[test]
    fn test_multi_steps_new_exact_window() {
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 16_777_217).unwrap().with_gradient_mean(false);
        let parameters = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let arguments = UpdateArguments::new();

        // Start two steps from the boundary to distinguish the integer length from its rounded `f32` value.
        let mut state = optimizer.initialize(&parameters).unwrap();
        state.mini_step = Array::scalar(16_777_215i32).unwrap();
        let (updates, state) = optimizer.update(gradient.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, Array::scalar(0f32).unwrap());
        let (updates, state) = optimizer.update(gradient, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, Array::scalar(2f32).unwrap());
        assert_eq!(state.mini_step(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_multi_steps_with_every_k_schedule() {
        // The first window takes one mini-step and the second takes two. With a learning rate of `0.5`, the updates at
        // the window boundaries are `-0.5 · 2` and `-0.5 · (2 + 4) / 2`.
        let schedule = LinearSchedule::new(1.0, 2.0, 1).unwrap();
        let optimizer = MultiSteps::new(ScaleBySchedule::learning_rate(0.5f64), 1)
            .unwrap()
            .with_every_k_schedule(schedule.clone());
        assert_eq!(optimizer.every_k_schedule(), &schedule);
        assert_eq!(
            vector_updates(&optimizer, &[0.0], &[&[2.0], &[2.0], &[4.0]]),
            vec![vec![-1.0], vec![0.0], vec![-1.5]],
        );
    }

    #[test]
    fn test_multi_steps_with_every_k_schedule_invalid_length() {
        // Zero at the start of a schedule must still advance the gradient count.
        let schedule = LinearSchedule::new(0.0, 2.0, 1).unwrap();
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 2).unwrap().with_every_k_schedule(schedule);
        assert_eq!(
            vector_updates(&optimizer, &[0.0], &[&[1.0], &[2.0], &[4.0]]),
            vec![vec![1.0], vec![0.0], vec![3.0]],
        );
    }

    #[test]
    fn test_multi_steps_with_gradient_mean() {
        // Scaling the sum of the gradients gives an update of `-0.5 · (2 + 4)`.
        let optimizer = MultiSteps::new(ScaleBySchedule::learning_rate(0.5f64), 2).unwrap().with_gradient_mean(false);
        assert!(!optimizer.gradient_mean());
        assert_eq!(vector_updates(&optimizer, &[0.0], &[&[2.0], &[4.0]]), vec![vec![0.0], vec![-3.0]]);
    }

    #[test]
    fn test_multi_steps_with_skip_criterion() {
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 2)
            .unwrap()
            .with_skip_criterion(Some(UpdateSkipCriterion::NotFinite))
            .unwrap();
        assert_eq!(optimizer.skip_criterion(), Some(&UpdateSkipCriterion::NotFinite));
        assert!(matches!(
            optimizer.with_skip_criterion(Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm: -1.0 })),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_squared_norm` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_multi_steps_with_accumulator_data_type() {
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 2)
            .unwrap()
            .with_accumulator_data_type(DataType::F64)
            .unwrap();
        assert_eq!(optimizer.accumulator_data_type(), Some(DataType::F64));
        let state = optimizer.initialize(&vec![Array::scalar(0.0f32).unwrap()]).unwrap();
        assert_eq!(state.accumulated_gradients(), &vec![Array::scalar(0.0f64).unwrap()]);
    }

    #[test]
    fn test_multi_steps_initialize() {
        let optimizer = MultiSteps::new(ScaleBySchedule::new(1.0f64), 2).unwrap();
        assert_eq!(
            state_paths(&optimizer),
            vec![
                "$.mini_step",
                "$.gradient_step",
                "$.inner_state.count",
                "$.accumulated_gradients[\"bias\"]",
                "$.accumulated_gradients[\"weights\"]",
            ],
        );
        let optimizer = optimizer.with_skip_criterion(Some(UpdateSkipCriterion::NotFinite)).unwrap();
        assert_eq!(state_paths(&optimizer)[5..], ["$.should_skip[0]", "$.not_finite_count[0]"]);
        let optimizer = optimizer
            .with_skip_criterion(Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm: 1.0 }))
            .unwrap();
        assert_eq!(state_paths(&optimizer)[5..], ["$.should_skip[0]", "$.squared_norm[0]"]);
    }

    #[test]
    fn test_multi_steps_update() {
        // The first window averages `2` and `4`. The running mean goes from `2` to `2 + (4 − 2) / 2 = 3`, giving
        // updates of `0` and `-0.5 · 3`. The next window starts with a fresh mean of `1`.
        let optimizer = MultiSteps::new(ScaleBySchedule::learning_rate(0.5f64), 2).unwrap();
        assert_eq!(
            vector_updates(&optimizer, &[0.0], &[&[2.0], &[4.0], &[1.0], &[3.0]]),
            vec![vec![0.0], vec![-1.5], vec![0.0], vec![-1.0]],
        );
        let parameters = vec![Array::vector(vec![0.0f32]).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        let (_, state) = optimizer
            .update(vec![Array::vector(vec![2.0f32]).unwrap()], state, &parameters, &arguments)
            .unwrap();
        assert_eq!(state.mini_step(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.gradient_step(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.inner_state().count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.accumulated_gradients(), &vec![Array::vector(vec![2.0f32]).unwrap()]);
        let (_, state) = optimizer
            .update(vec![Array::vector(vec![4.0f32]).unwrap()], state, &parameters, &arguments)
            .unwrap();
        assert_eq!(state.mini_step(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.gradient_step(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.inner_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.accumulated_gradients(), &vec![Array::vector(vec![0.0f32]).unwrap()]);
    }

    #[test]
    fn test_multi_steps_update_non_finite_window() {
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 2).unwrap();
        let updates = vector_updates(&optimizer, &[0.0], &[&[f32::NAN], &[1.0], &[2.0], &[3.0]]);
        assert_eq!(updates[0], [0.0]);
        assert!(updates[1][0].is_nan());
        assert_eq!(updates[2..], [vec![0.0], vec![2.5]]);
    }

    #[test]
    fn test_multi_steps_update_skip_not_finite() {
        // The rejected NaN leaves `2` in the accumulator, so the next accepted gradient gives `(2 + 4) / 2 = 3`.
        let optimizer = MultiSteps::new(ScaleBySchedule::learning_rate(0.5f64), 2)
            .unwrap()
            .with_skip_criterion(Some(UpdateSkipCriterion::NotFinite))
            .unwrap();
        let parameters = vec![Array::vector(vec![0.0f32, 0.0]).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(state.should_skip(), Some(&Array::scalar(false).unwrap()));
        assert_eq!(state.not_finite_count(), Some(&Array::scalar(0i32).unwrap()));
        let gradients = vec![Array::vector(vec![2.0f32, 2.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        let gradients = vec![Array::vector(vec![f32::NAN, f32::INFINITY]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        assert_eq!(state.should_skip(), Some(&Array::scalar(true).unwrap()));
        assert_eq!(state.not_finite_count(), Some(&Array::scalar(2i32).unwrap()));
        assert_eq!(state.mini_step(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.accumulated_gradients(), &vec![Array::vector(vec![2.0f32, 2.0]).unwrap()]);
        let gradients = vec![Array::vector(vec![4.0f32, 4.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-1.5f32, -1.5]).unwrap()]);
        assert_eq!(state.should_skip(), Some(&Array::scalar(false).unwrap()));
    }

    #[test]
    fn test_multi_steps_update_skip_large_updates() {
        // The squared norm uses the statistic precision of the parameters even with a wider accumulator.
        let optimizer = MultiSteps::new(Scale::new(1.0).unwrap(), 1)
            .unwrap()
            .with_accumulator_data_type(DataType::F64)
            .unwrap()
            .with_skip_criterion(Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm: 25.0 }))
            .unwrap();
        let parameters = vec![Array::vector(vec![0.0f32, 0.0]).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(state.squared_norm(), Some(&Array::scalar(0.0f32).unwrap()));

        // The squared norm must fall strictly below the limit. Both equality and NaN reject the mini-step.
        let gradients = vec![Array::vector(vec![3.0f32, 4.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        assert_eq!(state.squared_norm(), Some(&Array::scalar(25.0f32).unwrap()));
        assert_eq!(state.gradient_step(), &Array::scalar(0i32).unwrap());

        let gradients = vec![Array::vector(vec![f32::NAN, 0.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, parameters);
        assert_eq!(state.should_skip(), Some(&Array::scalar(true).unwrap()));
        assert_eq!(state.gradient_step(), &Array::scalar(0i32).unwrap());

        let gradients = vec![Array::vector(vec![1.0f32, 0.0]).unwrap()];
        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![1.0f32, 0.0]).unwrap()]);
        assert_eq!(state.gradient_step(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_multi_steps_update_arguments() {
        let optimizer = MultiSteps::new(ArgumentProbe, 1).unwrap();
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(11.5f32).unwrap());
    }

    #[test]
    fn test_multi_steps_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.MultiSteps(optax.adam(0.1), every_k_schedule=2)`.
        const MEAN: [[f32; 9]; 4] = [
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
            [
                -0.09999929,
                -0.09999929,
                -0.09999933,
                -0.09999933,
                -0.09999933,
                0.09999932,
                0.09999932,
                -0.09999932,
                0.09999932,
            ],
            [-0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0],
            [
                -0.08070796,
                -0.09999895,
                0.020793196,
                -0.060590733,
                0.016273065,
                -0.044221073,
                0.09999897,
                -0.09651723,
                0.0058124424,
            ],
        ];

        assert_parity(&parity_updates(&MultiSteps::new(Adam::new(0.1), 2).unwrap()), &MEAN);

        // Optax 9ecde04b: `optax.MultiSteps(optax.sgd(0.1, momentum=0.9), every_k_schedule=3, use_grad_mean=False)`.
        const SUM: [[f32; 9]; 4] = [
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
            [-0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, -0.0, 0.0],
            [
                -0.035000004,
                0.0050000004,
                -0.020000001,
                -0.045,
                -0.025000004,
                -0.024999999,
                -0.0049999985,
                -0.07000001,
                0.035000004,
            ],
            [-0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
        ];

        let optimizer =
            MultiSteps::new(Sgd::new(0.1).with_momentum(0.9).unwrap(), 3).unwrap().with_gradient_mean(false);
        assert_parity(&parity_updates(&optimizer), &SUM);

        // Optax 9ecde04b: `optax.MultiSteps(optax.adam(0.1), every_k_schedule=2,
        // should_skip_update_fn=functools.partial(optax.skip_large_updates, max_squared_norm=1.0))`. The squared norm
        // of the first gradients is `1.05`, so the first update follows the third step.
        const SKIP: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
            [
                -0.09999932,
                -0.09999932,
                0.0999993,
                -0.09999929,
                -0.09999933,
                -0.09999929,
                -0.09999933,
                -0.09999932,
                -0.09999932,
            ],
            [-0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0],
        ];

        let optimizer = MultiSteps::new(Adam::new(0.1), 2)
            .unwrap()
            .with_skip_criterion(Some(UpdateSkipCriterion::LargeUpdates { maximum_squared_norm: 1.0 }))
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &SKIP);
    }

    #[test]
    fn test_apply_every_new() {
        assert_eq!(ApplyEvery::new(3).unwrap().every_k(), 3);
        assert!(matches!(
            ApplyEvery::new(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`every_k` must be in `[1, 2147483647]` but got `0`",
        ));
    }

    #[test]
    fn test_apply_every_initialize() {
        assert_eq!(
            state_paths(&ApplyEvery::new(2).unwrap()),
            vec!["$.count", "$.accumulated_updates[\"bias\"]", "$.accumulated_updates[\"weights\"]"],
        );
    }

    #[test]
    fn test_apply_every_update() {
        let optimizer = ApplyEvery::new(2).unwrap();
        let parameter = Array::scalar(0f64).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameter).unwrap();
        assert_eq!(state.accumulated_updates(), &parameter);

        // The sum stays in the statistic precision of the parameter. The emitted update uses gradient precision.
        let (update, state) = optimizer.update(Array::scalar(1f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(1f64).unwrap());

        // Emission resets the count. The sum stays available until the next window starts.
        let (update, state) = optimizer.update(Array::scalar(2f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(3f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(3f64).unwrap());

        let (update, state) = optimizer.update(Array::scalar(4f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(4f64).unwrap());
    }

    #[test]
    fn test_apply_every_update_non_finite_window() {
        let optimizer = ApplyEvery::new(2).unwrap();
        let updates = vector_updates(&optimizer, &[0.0], &[&[f32::NAN], &[1.0], &[2.0], &[3.0]]);
        assert_eq!(updates[0], [0.0]);
        assert!(updates[1][0].is_nan());
        assert_eq!(updates[2..], [vec![0.0], vec![5.0]]);
    }

    #[test]
    fn test_apply_every_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.chain(optax.sgd(0.1), optax.apply_every(3))`.
        const EXPECTED: [[f32; 9]; 4] = [
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
            [-0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, -0.0, 0.0],
            [-0.035, 0.0050000018, -0.020000001, -0.045, -0.025, -0.024999997, -0.005000001, -0.07, 0.035000004],
            [-0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0],
        ];

        assert_parity(&parity_updates(&Chain::new(Sgd::new(0.1), ApplyEvery::new(3).unwrap())), &EXPECTED);
    }
}
