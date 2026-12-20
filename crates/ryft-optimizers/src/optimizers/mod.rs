//! Choose an update rule for an optimization loop. Each algorithm implements [`Optimizer`](crate::Optimizer) and can
//! be used in a [`Chain`](crate::Chain). Initialize a fresh state when you change the rule.
//!
//! For example, [`Sgd`] scales the gradient by the negative learning rate. Add momentum with [`Sgd::with_momentum`] to
//! carry a decaying sum of gradients between steps. [`AdamW`] also tracks squared gradients to adjust the step for each
//! element. Its [`AdamWState`] keeps the moment estimates and their count separate from the step count of the learning
//! rate schedule.
//!
//! Most rules combine [transformations](crate::transformations). Where a constructor accepts a
//! [`Schedule`], pass an `f64` for a constant rate or a schedule for a rate that varies over time.
//! [`ScaleBySchedule::learning_rate`](crate::ScaleBySchedule::learning_rate) supplies the minus sign for descent.
//!
//! # Changing the Learning Rate Between Steps
//!
//! Pass an [`AdjustableSchedule`](crate::AdjustableSchedule) to store the current rate in the optimizer state. Each
//! replacement persists until you change it again. The moments and counters carry over. A schedule based on the step
//! count determines its own rate, so its state rejects manual changes.
//!
//! ```rust
//! # use ryft_core::Array;
//! # use ryft_optimizers::{AdamW, AdjustableSchedule, Optimizable, Optimizer};
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let optimizer = AdamW::new(AdjustableSchedule::new(1e-3)?);
//! let mut parameter = Array::scalar(2f32)?;
//! let mut state = optimizer.initialize(&parameter)?;
//! for step in 0..3 {
//!     if step == 1 {
//!         state = state.with_learning_rate(Array::scalar(5e-4f32)?)?;
//!     }
//!     let (update, next_state) = optimizer.update(&parameter, Array::scalar(1f32)?, state)?;
//!     parameter = parameter.apply_update(update)?;
//!     state = next_state;
//! }
//! assert_eq!(state.learning_rate().value(), Some(&Array::scalar(5e-4f32)?));
//! assert_eq!(state.adam().count(), &Array::scalar(3i32)?);
//! # Ok(())
//! # }
//! ```
//!
//! [`AdamW::learning_rate`] returns the configured schedule. Read the current rate from [`AdamWState::learning_rate`].
//! Keep the scalar's data type and placement unchanged to reuse a compiled step.
//!
//! [`MuonState::with_learning_rate`] changes both adjustable groups. [`ProdigyState::with_learning_rate`] changes the
//! multiplier of the distance estimate. [`ScheduleFreeSgd`] and [`ScheduleFreeAdamW`] use the rate for the base step
//! and the averaging weights. [`PolyakSgdState::with_scaling`] changes the gradient scale before [`PolyakSgd`] computes
//! the step size.
//!
//! # Choosing What to Track
//!
//! To change how [`Sgd`] uses a gradient, [`NoisySgd`] adds noise, [`OptimisticGradientDescent`] extrapolates from
//! successive gradients and [`PolyakSgd`] chooses a step size from the objective value. In the [`sign`] family,
//! [`SignSgd`] uses the sign of each gradient or its moving average (Signum). [`Lion`] uses separate decay rates for
//! choosing a direction and storing momentum. [`Rprop`] keeps a pending step. A sign reversal shrinks the step size and
//! clears the pending step.
//!
//! The [`rms`] family adapts updates using squared gradients. [`RmsProp`] supports centering and momentum. [`Adagrad`]
//! accumulates squares across all steps, [`Adadelta`] also tracks squared updates and [`NovoGrad`] averages the squared
//! norm of each gradient array.
//!
//! In the [`adam`] family, [`Adam`] and AdamW support Nesterov momentum. If an early gradient has a large magnitude,
//! [`Amsgrad`] remembers the peak second moment, [`Adamax`] lets the peak magnitude decay and [`Yogi`] limits how fast
//! the second moment changes. [`Radam`] waits for more observations before it starts scaling by the second moment.
//!
//! [`AdaBelief`] measures deviations from the moving average. [`Adan`] tracks differences between gradients, while
//! [`OptimisticAdam`] extrapolates from successive Adam directions. If storing a second moment for every element is too
//! expensive, the [factored rules](factorized) [`Adafactor`] and [`Sm3`] can store statistics by axis.
//!
//! # Choosing the Scale of a Step
//!
//! To adapt the scale separately for each parameter, see [`Lamb`], [`Lars`] and [`Fromage`] in [`layerwise`].
//! [`Prodigy`] in [`prodigy`] estimates a learning rate using the distance from the initial parameters. [`Lbfgs`] in
//! [`lbfgs`] uses recent parameter and gradient differences to choose a direction and runs a line search by default.
//!
//! By default, [`Muon`] in [`muon`] uses Newton–Schulz iterations to orthogonalize momentum for matrices and delegates
//! other parameters to AdamW. [`Dimuon`] targets low-rank adaptation (LoRA) factors. It supports global gradient
//! clipping, conditions each matrix by row and column around the orthogonalization step, then applies a learning rate.
//! This is an unofficial reconstruction of the unpublished Thinking Machines rule.
//!
//! # Parameters for Updates and Evaluation
//!
//! [`ScheduleFree`] in [`schedule_free`] averages the iterates of a base optimizer. Start with [`ScheduleFreeSgd`] or
//! [`ScheduleFreeAdamW`]. Use [`ScheduleFreeState::evaluation_parameters`] to recover the average from the state and
//! the current parameters.
//!
//! [`Lookahead`] in [`lookahead`] periodically synchronizes the fast and slow parameters. Apply the returned update to
//! the fast parameters and use [`LookaheadState::slow_parameters`] for evaluation.

pub mod adam;
pub mod factorized;
pub mod layerwise;
pub mod lbfgs;
pub mod lookahead;
pub mod muon;
pub mod prodigy;
pub mod rms;
pub mod schedule_free;
pub mod sgd;
pub mod sign;

pub use adam::{
    AdaBelief, AdaBeliefState, Adam, AdamState, AdamW, AdamWState, Adamax, AdamaxState, Adan, AdanState, Amsgrad,
    AmsgradState, OptimisticAdam, OptimisticAdamState, Radam, RadamState, Yogi, YogiState,
};
pub use factorized::{Adafactor, AdafactorState, Sm3, Sm3State};
pub use layerwise::{Fromage, Lamb, LambState, Lars, LarsState};
pub use lbfgs::{Lbfgs, LbfgsState};
pub use lookahead::{Lookahead, LookaheadState};
pub use muon::{Dimuon, DimuonState, Muon, MuonState};
pub use prodigy::{Prodigy, ProdigyState};
pub use rms::{Adadelta, AdadeltaState, Adagrad, AdagradState, NovoGrad, NovoGradState, RmsProp, RmsPropState};
pub use schedule_free::{ScheduleFree, ScheduleFreeAdamW, ScheduleFreeSgd, ScheduleFreeState};
pub use sgd::{
    NoisySgd, NoisySgdState, OptimisticGradientDescent, OptimisticGradientDescentState, PolyakSgd, PolyakSgdState, Sgd,
    SgdState,
};
pub use sign::{Lion, LionState, Rprop, RpropState, SignSgd, SignSgdState};

use std::borrow::Cow;

use crate::{OptimizerError, OptimizerValue, Schedule, ValidationSource, validate_parameter_count, validate_scalar};

/// Pairs an optional transformation with its only state, leaving the vector available for the next state.
/// A disabled transformation requires an empty vector. Extra entries indicate a mismatched checkpoint.
fn take_optional_state<O, S>(
    optimizer: Option<O>,
    states: &mut Vec<S>,
    mismatch: &str,
) -> Result<Option<(O, S)>, OptimizerError> {
    match (optimizer, states.pop()) {
        (Some(optimizer), Some(state)) if states.is_empty() => Ok(Some((optimizer, state))),
        (None, None) => Ok(None),
        _ => Err(OptimizerError::StructureMismatch { message: mismatch.to_string() }),
    }
}

/// Initializes the optional rate for optimizers that keep their own step count.
fn initial_learning_rate<P: OptimizerValue>(schedule: &impl Schedule, count: &P) -> Result<Vec<P>, OptimizerError> {
    if schedule.is_adjustable() {
        let rate = schedule.value(count)?;
        validate_scalar("learning_rate", &rate, ValidationSource::Input)?;
        Ok(vec![rate])
    } else {
        Ok(Vec::new())
    }
}

/// Returns the learning rate for [`Prodigy`] and [`ScheduleFree`], which keep their own step counts. An adjustable
/// schedule supplies only the initial rate, so subsequent updates borrow the current rate from the optimizer state.
/// Other schedules compute a new rate at `count`.
fn learning_rate_value<'o, P: OptimizerValue>(
    schedule: &impl Schedule,
    count: &P,
    stored: &'o [P],
) -> Result<Cow<'o, P>, OptimizerError> {
    validate_parameter_count("learning_rate", usize::from(schedule.is_adjustable()), stored.len())?;
    if let Some(rate) = stored.first() {
        validate_scalar("learning_rate", rate, ValidationSource::State)?;
        Ok(Cow::Borrowed(rate))
    } else {
        let rate = schedule.value(count)?;
        validate_scalar("learning_rate", &rate, ValidationSource::Input)?;
        Ok(Cow::Owned(rate))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ParameterPath};

    use crate::{AddDecayedWeights, AdjustableSchedule, Optimizable, Optimizer};

    use super::*;

    /// Checks that a replacement takes effect immediately and persists across updates. The reference starts at the
    /// new rate and never replaces it.
    pub(super) fn assert_learning_rate_replacement<O: Optimizer<Array>>(
        create: impl Fn(AdjustableSchedule) -> O,
        replace: impl FnOnce(O::State<Array>, Array) -> Result<O::State<Array>, OptimizerError>,
    ) {
        let mut parameters = Array::matrix(2, 2, vec![1f32, 2.0, -1.0, 0.5]).unwrap();
        let gradients = Array::matrix(2, 2, vec![0.5f32, -1.0, 2.0, 1.0]).unwrap();
        let optimizer = create(AdjustableSchedule::new(0.125).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let mut state = replace(state, Array::scalar(0.5f32).unwrap()).unwrap();
        let reference = create(AdjustableSchedule::new(0.5).unwrap());
        let mut expected = reference.initialize(&parameters).unwrap();

        for gradient in [parameters.clone(), gradients] {
            let (update, next_state) = optimizer.update(&parameters, gradient.clone(), state).unwrap();
            let (expected_update, next_expected) = reference.update(&parameters, gradient, expected).unwrap();
            assert_eq!(update, expected_update);
            parameters = parameters.apply_update(update).unwrap();
            state = next_state;
            expected = next_expected;
        }
    }

    /// Checks that an optimizer kept both the rate and the mask that excludes the root parameter.
    pub(super) fn assert_non_root_decay(decay: &AddDecayedWeights) {
        assert_eq!(decay.rate(), 0.5);
        assert!(!decay.decays(&ParameterPath::root()));
        assert!(decay.decays(&ParameterPath::root().field("weights")));
    }
}
