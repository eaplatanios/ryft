//! Wrap an [`Optimizer`](crate::Optimizer) to control which updates reach the parameters and when its state advances.
//!
//! To train on four batches per update, for example, wrap a momentum optimizer in [`MultiSteps`]. Momentum then
//! advances once for the four batches together. Placing [`ApplyEvery`] after the optimizer in a [`Chain`](crate::Chain)
//! advances momentum on every batch and adds up the four resulting updates. See [`accumulation`] for how to reject a
//! batch with an [`UpdateSkipCriterion`].
//!
//! The wrappers in [`conditionality`] let you skip steps without advancing the inner state. [`ApplyIfFinite`] can skip
//! steps with non-finite gradients. To choose steps by number, supply a [`StepCondition`]. When the condition is false,
//! [`ConditionallyMask`] returns zeros and [`ConditionallyTransform`] passes the input through.
//!
//! These decisions use array operations so they can run inside a compiled training step. Even when the wrapper discards
//! a result, the inner optimizer still computes an update and can return an error. Supply any
//! [`UpdateArguments`](crate::UpdateArguments) it needs on every call.
//!
//! You can also change what you carry between steps. For example, [`InjectLearningRate`] in [`injection`] stores the
//! learning rate in the state so you can adjust it during training.
//!
//! If you want separate parameters for training and evaluation, choose how to maintain them. [`Lookahead`] in
//! [`lookahead`] trains the fast parameters in [`LookaheadParameters`] and periodically synchronizes them with the slow
//! parameters used for evaluation. [`ScheduleFree`] and its variants [`ScheduleFreeSgd`] and [`ScheduleFreeAdamW`] in
//! [`schedule_free`] average the iterates of a base optimizer. Use [`ScheduleFreeState::evaluation_parameters`] to
//! recover that average from the state and the current training parameters.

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

/// Selects `selected` when the rank-0 Boolean `condition` is true and the previous values in `otherwise` when it is
/// false. Converts each candidate to the previous data type so the state keeps its precision across steps. If the leaf
/// counts differ, the error identifies the state by `name`.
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

    /// Returns the update from a wrapped [`crate::tests::ArgumentProbe`]. Before the wrapper transforms the result, the
    /// probe sums the supplied gradient `10`, the objective value `0.5` and the objective evaluated at the parameter
    /// `1` to get `11.5`.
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
