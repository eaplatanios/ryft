//! Wrap an [`Optimizer`] to control which updates reach the parameters and when its state advances.
//!
//! To train on four batches per update, for example, wrap a momentum optimizer in [`MultiSteps`]. Momentum then
//! advances once for the four batches together. Placing [`ApplyEvery`] after the optimizer in a [`Chain`](crate::Chain)
//! advances momentum on every batch and adds up the four resulting updates. See [`accumulation`] for how to reject a
//! batch with an [`UpdateSkipCriterion`].
//!
//! The wrappers in [`conditionality`] let you skip steps without advancing the inner state. [`ApplyIfFinite`] can skip
//! steps with non-finite gradients. To choose steps by number, supply a [`StepCondition`]. When the condition is false,
//! [`Conditional::mask`] returns zeros and [`Conditional::transform`] passes the input through.
//!
//! These decisions use array operations so they can run inside a compiled training step. Even when the wrapper discards
//! a result, the inner optimizer still computes an update and can return an error. Supply any
//! [`UpdateArguments`] it needs on every call. If you differentiate through a wrapper, guard
//! singular operations in the inner rule even on discarded steps. In reverse mode a zero cotangent can still produce
//! NaN at a singularity. See [`Select`](ryft_core::Select).
//!
//! When implementing an inner rule, keep its state paths, shapes and static metadata fixed. The wrappers can select
//! array values at runtime but must use the same structure for both outcomes.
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
pub use conditionality::{ApplyIfFinite, ApplyIfFiniteState, Conditional, ConditionalState, StepCondition};
pub use injection::{InjectLearningRate, InjectLearningRateState};
pub use lookahead::{Lookahead, LookaheadParameters, LookaheadState};
pub use schedule_free::{ScheduleFree, ScheduleFreeAdamW, ScheduleFreeSgd, ScheduleFreeState};

use ryft_core::{ParameterPath, Parameterized};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateArguments, promote_pair,
    validate_leaf_count, validate_parameters, validate_path, validate_shape,
};

// TODO(eaplatanios): Review this module.

/// Returns the inner updates and state when `apply` is true. Otherwise keeps the previous state and either passes the
/// gradients through in the common precision or emits zeros matching the inner updates.
fn conditional_update<P: OptimizerValue, S: Parameterized<P>, O: Optimizer<P>>(
    inner: &O,
    apply: &P,
    gradients: S,
    state: O::State<S>,
    parameters: &S,
    arguments: &UpdateArguments<'_, P, S>,
    pass_through: bool,
) -> Result<(S, O::State<S>), OptimizerError> {
    let incoming = pass_through
        .then(|| gradients.named_parameters().map(|(path, gradient)| (path, gradient.clone())).collect::<Vec<_>>());
    let previous = state.named_parameters().map(|(path, value)| (path, value.clone())).collect();
    let (mut updates, state) = inner.update(gradients, state, parameters, arguments)?;
    validate_parameters(&updates, parameters)?;

    if let Some(incoming) = incoming {
        validate_leaf_count("updates", incoming.len(), updates.parameter_count())?;
        for (index, ((path, update), (expected, gradient))) in updates.named_parameters_mut().zip(incoming).enumerate()
        {
            validate_path("updates", index, &expected, &path)?;
            let data_type = promote_pair(&path, ("gradient", &gradient), ("update", update))?;
            *update = apply.select(&update.convert_to(data_type)?, &gradient.convert_to(data_type)?)?;
        }
    } else {
        for update in updates.parameters_mut() {
            *update = apply.select(update, &update.fill_like(0f64)?)?;
        }
    }
    Ok((updates, select_structure("inner_state", apply, state, previous)?))
}

/// Selects the candidate state if `condition` holds and the previous values in `otherwise` if it does not. Reject
/// changed paths or shapes before selection can broadcast one statistic into another. Preserve each storage type.
fn select_structure<P: OptimizerValue, S: Parameterized<P>>(
    name: &str,
    condition: &P,
    mut selected: S,
    otherwise: Vec<(ParameterPath, P)>,
) -> Result<S, OptimizerError> {
    validate_leaf_count(name, otherwise.len(), selected.parameter_count())?;
    for (index, ((path, next), (expected, previous))) in selected.named_parameters_mut().zip(otherwise).enumerate() {
        validate_path(name, index, &expected, &path)?;
        validate_shape(format_args!("`{name}` at `{path}`"), &previous, next)?;
        *next = condition.select(&next.convert_to(previous.r#type().data_type())?, &previous)?;
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use ryft_core::Array;

    use super::*;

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

    #[test]
    fn test_select_structure() {
        let condition = Array::scalar(false).unwrap();
        let old = Array::scalar(1f32).unwrap();
        let previous = vec![(ParameterPath::root(), old.clone())];
        assert!(matches!(
            select_structure("state", &condition, vec![old], previous.clone()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected leaf 0 of `state` to have the path `$` but got `$[0]`",
        ));

        let next = Array::vector(vec![1f32, 2.0]).unwrap();
        assert!(matches!(
            select_structure("state", &condition, next, previous),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `state` at `$` to have shape `[]` but got `[2]`",
        ));
    }
}
