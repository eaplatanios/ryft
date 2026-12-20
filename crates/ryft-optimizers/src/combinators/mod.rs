//! Combine update rules, choose a rule for each parameter or control when an optimizer advances its state.
//!
//! Use [`Chain`] in [`chain`] when several rules should act on the same gradients. For example, you can clip the
//! gradients before applying an optimizer. Each rule receives the previous rule's updates. Apply only the final updates
//! to the parameters.
//!
//! # Selecting Parameters
//!
//! Suppose you want to update the weights of a layer and keep its bias fixed. [`Masked`] in [`masking`] applies an
//! optimizer to the parameters you select by [`ParameterPath`](ryft_core::ParameterPath). Other parameters keep their
//! incoming updates, so selecting just the weights would pass the bias gradient straight through.
//!
//! To keep the bias fixed, use [`Partition::selective`]. This builds a [`SelectiveTransform`] that sends the bias to
//! [`SetToZero`](crate::SetToZero) and the weights to your optimizer. If you already have a chain, you can append
//! [`Freeze`] as the last transformation to zero the bias update. The preceding transformations will still have seen
//! the bias gradient.
//!
//! In this pair, the bias has path `$.0`. Its gradient is 3, but the bias stays at 1. The weight takes a gradient
//! descent step of `−0.25 · 4 = −1`, moving from 5 to 4.
//!
//! ```rust
//! # use ryft_core::{Array, ParameterPath};
//! # use ryft_optimizers::{Optimizable, Optimizer, Partition, Sgd};
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let parameters = (Array::scalar(1.0f32)?, Array::scalar(5.0f32)?);
//! let gradients = (Array::scalar(3.0f32)?, Array::scalar(4.0f32)?);
//! let optimizer = Partition::selective(Sgd::new(0.25), |path| *path == ParameterPath::root().tuple_index(0));
//! let state = optimizer.initialize(&parameters)?;
//! let (update, _) = optimizer.update(&parameters, gradients, state)?;
//! let (bias, weight) = parameters.apply_update(update)?;
//! assert_eq!(bias, Array::scalar(1.0f32)?);
//! assert_eq!(weight, Array::scalar(4.0f32)?);
//! # Ok(())
//! # }
//! ```
//!
//! For more than two groups, [`Partition`] in [`partition`] maps paths to labels and lets you choose an
//! optimizer for each label. Each optimizer initializes its state from its own [`SelectedParameters`] map.
//! If [`UpdateArguments`](crate::UpdateArguments) supplies an objective, a trial step within one group evaluates
//! it with the other groups held fixed.
//!
//! # Selecting by Shape
//!
//! Masks and labels see the original parameter paths even inside another mask. To select by shape, collect the matching
//! paths once before initializing the optimizer. Keep that selection fixed for the lifetime of its state. For example,
//! the following transformation adds weight decay to the matrix gradient and skips the scalar bias.
//!
//! ```rust
//! # use std::collections::HashSet;
//! # use ryft_core::{Array, Parameterized, Typed};
//! # use ryft_optimizers::{AddDecayedWeights, Masked, Optimizer};
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let parameters = (Array::matrix(1, 1, vec![4f32])?, Array::scalar(2f32)?);
//! let matrices = parameters
//!     .named_parameters()
//!     .filter(|(_, parameter)| parameter.r#type().rank() == 2)
//!     .map(|(path, _)| path)
//!     .collect::<HashSet<_>>();
//! let optimizer = Masked::new(AddDecayedWeights::new(0.25)?, move |path| matrices.contains(path));
//! let gradients = (Array::matrix(1, 1, vec![0f32])?, Array::scalar(0f32)?);
//! let state = optimizer.initialize(&parameters)?;
//! let (update, _) = optimizer.update(&parameters, gradients, state)?;
//! assert_eq!(update, (Array::matrix(1, 1, vec![1f32])?, Array::scalar(0f32)?));
//! # Ok(())
//! # }
//! ```
//!
//! # Controlling Updates
//!
//! Use [`MultiSteps`] in [`accumulation`] to accumulate gradients from four batches and advance momentum once. Placing
//! [`ApplyEvery`](crate::ApplyEvery) after the optimizer in a chain advances momentum on every batch and adds up the
//! four resulting updates. Use [`UpdateSkipCriterion`] to reject a batch.
//!
//! The rules in [`conditionality`] let you skip steps without advancing the inner state. [`ApplyIfFinite`] can skip
//! steps with non-finite gradients. To choose steps by number, supply a [`StepCondition`]. When the condition is
//! `false`, [`Conditional::mask`] returns zeros and [`Conditional::transform`] passes the input through.
//!
//! These decisions use array operations so they can run inside a compiled step. Even on skipped steps the inner
//! optimizer computes a candidate update and can return an error. Supply any extra inputs it needs in
//! [`UpdateArguments`](crate::UpdateArguments) on every call. When differentiating through a conditional update,
//! guard singular operations even on discarded steps. In reverse mode a zero cotangent can still produce NaN at a
//! singularity. See [`Select`](ryft_core::Select).
//!
//! Keep the inner state paths, shapes and static metadata fixed. Selecting array values at runtime requires the same
//! structure for both outcomes.

pub mod accumulation;
pub mod chain;
pub mod conditionality;
pub mod masking;
pub mod partition;

pub use accumulation::{MultiSteps, MultiStepsState, UpdateSkipCriterion};
pub use chain::Chain;
pub use conditionality::{ApplyIfFinite, ApplyIfFiniteState, Conditional, ConditionalState, StepCondition};
pub use masking::{Freeze, Masked, MaskedState, SelectedParameters};
pub use partition::{Partition, PartitionState, SelectiveTransform};

use ryft_core::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, promote_pair, select_structure,
    validate_parameter_count, validate_parameters, validate_path,
};

/// Returns the inner updates and state when `apply` is true. Otherwise, keeps the previous state and either passes the
/// gradients through in the common precision or emits zeros matching the inner updates.
fn conditional_update<P: OptimizerValue, S: Parameterized<P>, O: Optimizer<P>>(
    context: &UpdateContext<'_, P, S>,
    inner: &O,
    apply: &P,
    parameters: &S,
    gradients: S,
    state: O::State<S>,
    pass_through: bool,
) -> Result<(S, O::State<S>), OptimizerError> {
    let incoming = pass_through
        .then(|| gradients.named_parameters().map(|(path, gradient)| (path, gradient.clone())).collect::<Vec<_>>());
    let previous = state.named_parameters().map(|(path, value)| (path, value.clone())).collect();
    let (mut updates, state) = inner.transform(context, parameters, gradients, state)?;

    let paths = validate_parameters(&updates, parameters)?;
    if let Some(incoming) = incoming {
        validate_parameter_count("updates", incoming.len(), paths.len())?;
        let pairs = paths.into_iter().zip(updates.parameters_mut()).zip(incoming);
        for (index, ((path, update), (expected, gradient))) in pairs.enumerate() {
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
