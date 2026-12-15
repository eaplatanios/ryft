//! Wrappers that change when or how another optimizer is applied.
//!
//!   - **Conditions:** [`ApplyIfFinite`] in [`conditionality`] skips a bounded number of consecutive updates with
//!     non-finite gradients. [`ConditionallyTransform`] and [`ConditionallyMask`] apply another optimizer only at the
//!     steps that a [`StepCondition`] selects.
//!   - **Accumulation:** [`MultiSteps`] in [`accumulation`] accumulates gradients over several mini-steps before it
//!     applies another optimizer to their average, and [`ApplyEvery`] accumulates the updates and emits their sum every
//!     few steps.
//!   - **Lookahead:** [`Lookahead`] in [`lookahead`] takes steps with a fast optimizer and periodically moves a set of
//!     slow parameters towards the fast ones, over the pair of parameters of [`LookaheadParameters`].
//!   - **Schedule-free optimization:** [`ScheduleFree`] in [`schedule_free`] wraps a base optimizer, and
//!     [`ScheduleFreeSgd`] and [`ScheduleFreeAdamW`] are its SGD and AdamW variants.
//!     [`ScheduleFreeState::evaluation_parameters`] returns the parameters at which to evaluate the model.
//!   - **Injected hyperparameters:** [`InjectLearningRate`] in [`injection`] applies a learning rate that is stored in
//!     the state, where it can be read and changed between steps.
//!
//! Every data dependent decision is made with array operations (i.e., both outcomes are computed and one is selected),
//! so wrappers are staged rather than evaluated on the host inside compiled training steps. Wrappers pass their
//! [`UpdateArguments`](crate::UpdateArguments) to the optimizer that they wrap.

pub mod accumulation;
pub mod conditionality;
pub mod injection;
pub mod lookahead;
pub mod schedule_free;

pub use accumulation::{ApplyEvery, ApplyEveryState, MultiSteps, MultiStepsState, UpdateSkipCriterion};
pub use conditionality::{
    ApplyIfFinite, ApplyIfFiniteState, ConditionallyMask, ConditionallyMaskState, ConditionallyTransform,
    ConditionallyTransformState, StepCondition,
};
pub use injection::{InjectLearningRate, InjectLearningRateState};
pub use lookahead::{Lookahead, LookaheadParameters, LookaheadState};
pub use schedule_free::{ScheduleFree, ScheduleFreeAdamW, ScheduleFreeSgd, ScheduleFreeState};

use ryft_core::Parameterized;

use crate::{OptimizerError, OptimizerValue, convert_to, validate_leaf_count};

// TODO(eaplatanios): Review this module.

/// Selects the new state `selected` if the rank-0 boolean `condition` holds and the previous state `otherwise` if it
/// does not. Both outcomes preserve the previous data types. A leaf count mismatch identifies the state by `name`.
fn select_structure<P: OptimizerValue, S: Parameterized<P>>(
    name: &str,
    condition: &P,
    mut selected: S,
    otherwise: Vec<P>,
) -> Result<S, OptimizerError> {
    validate_leaf_count(name, otherwise.len(), selected.parameter_count())?;
    for (next, previous) in selected.parameters_mut().zip(otherwise) {
        *next = condition.select(&convert_to(next, previous.r#type().data_type())?, &previous)?;
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use ryft_core::Array;

    use crate::{Optimizer, UpdateArguments};

    /// Returns the update from a wrapped [`crate::tests::ArgumentProbe`]. The supplied gradient `10`, objective value
    /// `0.5`, and objective evaluated at the parameter `1` sum to `11.5` before the wrapper transforms it.
    pub(super) fn argument_probe_update(optimizer: &impl Optimizer<Array>) -> Array {
        let parameter = Array::scalar(1f32).unwrap();
        let value = Array::scalar(0.5f32).unwrap();
        let gradient = Array::scalar(10f32).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&gradient)
            .with_objective(&|parameter: &Array| Ok(parameter.clone()));
        let state = optimizer.initialize(&parameter).unwrap();
        optimizer.update(parameter.clone(), state, &parameter, &arguments).unwrap().0
    }
}
