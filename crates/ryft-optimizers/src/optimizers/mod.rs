//! Choose an update rule for a training loop. Each optimizer implements [`Optimizer`], so you can change the rule
//! without changing how you apply updates. Initialize a fresh state for the new rule.
//!
//! For example, [`Sgd`] scales the gradient by the negative learning rate. Add momentum with [`Sgd::with_momentum`] to
//! carry a decaying sum of gradients between steps. [`AdamW`] also tracks squared gradients to adjust the step for each
//! element. Its [`AdamWState`] keeps the moment estimates and their count separate from the step count of the learning
//! rate schedule.
//!
//! Most rules combine [transformations](crate::transformations). Where a constructor accepts a
//! [`Schedule`](crate::Schedule), pass an `f64` for a constant rate or a schedule for a rate that varies over time.
//! [`ScaleBySchedule::learning_rate`](crate::ScaleBySchedule::learning_rate) supplies the minus sign for descent.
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
//! accumulates squares across all steps, [`Adadelta`] also tracks squared updates and [`NovoGrad`] shares a statistic
//! across each leaf.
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
//! To adapt the scale separately for each parameter leaf, see [`Lamb`], [`Lars`] and [`Fromage`] in [`layerwise`].
//! [`Prodigy`] in [`prodigy`] estimates a learning rate using the distance from the initial parameters. [`Lbfgs`] in
//! [`lbfgs`] uses recent parameter and gradient differences to choose a direction and runs a line search by default.
//!
//! By default, [`Muon`] in [`muon`] uses Newton–Schulz iterations to orthogonalize momentum for matrices and delegates
//! other leaves to AdamW. [`Dimuon`] targets low-rank adaptation (LoRA) factors. It supports global gradient clipping,
//! conditions each matrix by row and column around the orthogonalization step, then applies a learning rate. This is an
//! unofficial reconstruction of the unpublished Thinking Machines rule.

pub mod adam;
pub mod factorized;
pub mod layerwise;
pub mod lbfgs;
pub mod muon;
pub mod prodigy;
pub mod rms;
pub mod sgd;
pub mod sign;

pub use adam::{
    AdaBelief, AdaBeliefState, Adam, AdamState, AdamW, AdamWState, Adamax, AdamaxState, Adan, AdanState, Amsgrad,
    AmsgradState, OptimisticAdam, OptimisticAdamState, Radam, RadamState, Yogi, YogiState,
};
pub use factorized::{Adafactor, AdafactorState, Sm3, Sm3State};
pub use layerwise::{Fromage, Lamb, LambState, Lars, LarsState};
pub use lbfgs::{Lbfgs, LbfgsState};
pub use muon::{Dimuon, DimuonState, Muon, MuonState};
pub use prodigy::{Prodigy, ProdigyState};
pub use rms::{Adadelta, AdadeltaState, Adagrad, AdagradState, NovoGrad, NovoGradState, RmsProp, RmsPropState};
pub use sgd::{
    NoisySgd, NoisySgdState, OptimisticGradientDescent, OptimisticGradientDescentState, PolyakSgd, PolyakSgdState, Sgd,
    SgdState,
};
pub use sign::{Lion, LionState, Rprop, RpropState, SignSgd, SignSgdState};

use ryft_core::{ParameterPath, Parameterized};

use crate::{AddDecayedWeights, Optimizer, OptimizerError, OptimizerValue, UpdateArguments};

// TODO(eaplatanios): Review this module.

/// Preserves mask configuration before a caller sets the rate and distinguishes an explicit zero from an unset rate.
/// Both zero rates bypass the decay traversal.
#[derive(Clone, Debug)]
struct OptionalWeightDecay {
    /// Stores the current rate and mask, including a mask set before the first rate.
    decay: AddDecayedWeights,

    /// Whether the caller has supplied a rate, including an explicit zero.
    enabled: bool,
}

impl OptionalWeightDecay {
    /// Starts with weight decay disabled and no mask.
    fn new() -> Self {
        Self { decay: AddDecayedWeights::new(0.0).unwrap(), enabled: false }
    }

    /// Enables weight decay at `rate` and preserves any existing mask.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `rate` is not finite.
    fn with_rate(mut self, rate: f64) -> Result<Self, OptimizerError> {
        self.decay = self.decay.with_rate(rate)?;
        self.enabled = true;
        Ok(self)
    }

    /// Selects the leaves that decay by path. Setting a mask alone leaves weight decay disabled.
    fn with_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.decay = self.decay.with_mask(mask);
        self
    }

    /// Returns the configured [`AddDecayedWeights`] once the caller has set a rate, or `None` until then.
    fn transformation(&self) -> Option<&AddDecayedWeights> {
        self.enabled.then_some(&self.decay)
    }

    /// Adds weight decay to the selected `updates`. With no rate set, returns all updates unchanged.
    fn apply<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        updates: S,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<S, OptimizerError> {
        apply_weight_decay(&self.decay, updates, parameters, arguments)
    }
}

/// Adds weight decay after an earlier transformation has already validated the inputs.
fn apply_weight_decay<P: OptimizerValue, S: Parameterized<P>>(
    weight_decay: &AddDecayedWeights,
    updates: S,
    parameters: &S,
    arguments: &UpdateArguments<'_, P, S>,
) -> Result<S, OptimizerError> {
    if weight_decay.rate() == 0.0 {
        return Ok(updates);
    }
    Ok(weight_decay.update(updates, (), parameters, arguments)?.0)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    /// Checks that an optimizer kept both the rate and the mask that excludes the root parameter.
    pub(super) fn assert_non_root_decay(decay: &AddDecayedWeights) {
        assert_eq!(decay.rate(), 0.5);
        assert!(!decay.decays(&ParameterPath::root()));
        assert!(decay.decays(&ParameterPath::root().field("weights")));
    }

    #[test]
    fn test_optional_weight_decay_with_mask() {
        // Installing a mask must not enable weight decay until a rate is set.
        let masked = OptionalWeightDecay::new().with_mask(|path| !path.is_root());
        assert!(masked.transformation().is_none());
        let enabled = masked.with_rate(0.5).unwrap();
        assert_non_root_decay(enabled.transformation().unwrap());
    }
}
