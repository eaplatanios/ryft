//! Combinators that apply optimizers in sequence or to selected parameter leaves.
//!
//! [`Chain`] in [`chain`] feeds the updates of one optimizer into the next. [`Masked`] in [`masking`] selects leaves by
//! their [`ParameterPath`](ryft_core::ParameterPath) and passes the remaining updates through unchanged. [`Freeze`]
//! uses [`SetToZero`](crate::SetToZero) to zero the selected updates. [`Partition`] in [`partition`] assigns each path
//! a label and applies one optimizer per label. [`SelectiveTransform`] uses two labels to train some parameters and
//! freeze the rest.
//!
//! Each optimizer inside [`Masked`] or [`Partition`] receives a [`SelectedLeaves`] map keyed by the paths of the
//! parameters it tracks. These paths also identify the corresponding statistics in its state. Combinators forward the
//! caller's [`UpdateArguments`](crate::UpdateArguments), restricting gradients and objective functions to the selected
//! leaves when necessary.

pub mod chain;
pub mod masking;
pub mod partition;

pub use chain::Chain;
pub use masking::{Freeze, LeafPath, Masked, MaskedState, SelectedLeaves};
pub use partition::{Partition, PartitionState, SelectiveTransform};

// TODO(eaplatanios): Review this module.
