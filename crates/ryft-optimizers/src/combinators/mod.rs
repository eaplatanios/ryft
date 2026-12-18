//! Combine update rules in the order you want them to run, or choose a rule for each parameter.
//!
//! Use [`Chain`] in [`chain`] when several rules should act on the same gradients. For example, you can clip the
//! gradients before applying an optimizer. Each rule receives the previous rule's updates. Apply only the final updates
//! to the parameters.
//!
//! # Selecting Parameters
//!
//! Suppose you want to train the weights of a layer and keep its bias fixed. [`Masked`] in [`masking`] applies an
//! optimizer to the leaves you select by [`ParameterPath`](ryft_core::ParameterPath). The other leaves keep their
//! incoming updates, so selecting just the weights would pass the bias gradient straight through.
//!
//! To keep the bias fixed, use [`Partition::selective`]. This builds a [`SelectiveTransform`] that sends the bias to
//! [`SetToZero`](crate::SetToZero) and the weights to your optimizer. If you already have a chain, you can append
//! [`Freeze`] as the last transformation to zero the bias update. The preceding transformations will still have seen
//! the bias gradient.
//!
//! In this pair, the bias is the first leaf, at `$.0`. Its gradient is 3, but the bias stays at 1. The weight takes a
//! gradient descent step of `−0.25 · 4 = −1`, moving from 5 to 4.
//!
//! ```rust
//! use ryft_core::{Array, ParameterPath};
//! use ryft_optimizers::{Optimizer, Partition, Sgd, UpdateArguments, apply_updates};
//!
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let parameters = (Array::scalar(1.0f32)?, Array::scalar(5.0f32)?);
//! let gradients = (Array::scalar(3.0f32)?, Array::scalar(4.0f32)?);
//! let optimizer = Partition::selective(Sgd::new(0.25), |path| *path == ParameterPath::root().tuple_index(0));
//! let state = optimizer.initialize(&parameters)?;
//! let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
//! let (bias, weight) = apply_updates(parameters, updates)?;
//! assert_eq!(bias, Array::scalar(1.0f32)?);
//! assert_eq!(weight, Array::scalar(4.0f32)?);
//! # Ok(())
//! # }
//! ```
//!
//! For more than two groups, [`Partition`] in [`partition`] maps paths to labels and lets you choose an optimizer for
//! each label. Each optimizer initializes its state from its own [`SelectedLeaves`] map. If
//! [`UpdateArguments`](crate::UpdateArguments) supplies an objective, a trial step within one group evaluates it with
//! the other groups held fixed.
//!
//! # Selecting by Shape
//!
//! Masks and labels see the original model paths even inside another mask. To select by shape, collect the paths
//! once from the model before initializing the optimizer. Keep that selection fixed for the lifetime of its state.
//! For example, the following transformation adds weight decay to the matrix gradient and skips the scalar bias.
//!
//! ```rust
//! use std::collections::HashSet;
//!
//! use ryft_core::{Array, Parameterized, Typed};
//! use ryft_optimizers::{AddDecayedWeights, Masked, Optimizer, UpdateArguments};
//!
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let parameters = (Array::matrix(1, 1, vec![4f32])?, Array::scalar(2f32)?);
//! let matrices = parameters
//!     .named_parameters()
//!     .filter(|(_, parameter)| parameter.r#type().rank() == 2)
//!     .map(|(path, _)| path)
//!     .collect::<HashSet<_>>();
//! let optimizer = Masked::new(AddDecayedWeights::new(0.25)?, move |path| matrices.contains(path));
//!
//! let gradients = (Array::matrix(1, 1, vec![0f32])?, Array::scalar(0f32)?);
//! let state = optimizer.initialize(&parameters)?;
//! let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
//! assert_eq!(updates, (Array::matrix(1, 1, vec![1f32])?, Array::scalar(0f32)?));
//! # Ok(())
//! # }
//! ```

pub mod chain;
pub mod masking;
pub mod partition;

pub use chain::Chain;
pub use masking::{Freeze, LeafPath, Masked, MaskedState, SelectedLeaves};
pub use partition::{Partition, PartitionState, SelectiveTransform};

// TODO(eaplatanios): Review this module.
