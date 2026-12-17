//! Choosing when to save a training step.
//!
//! Call [`Checkpointer::save`](crate::training::Checkpointer::save) or
//! [`Checkpointer::save_async`](crate::training::Checkpointer::save_async) at each candidate step. A
//! [`SaveDecisionPolicy`] chooses among the steps you offer. For example, a [`FixedIntervalPolicy`] with interval 10
//! accepts steps 10 and 20 but skips step 11 even if you missed step 10. Combine it with [`InitialSavePolicy`] in
//! [`AnySavePolicy`] to save the first available step of a new run as well. Use [`SpecificStepsPolicy`] for an
//! irregular schedule.
//!
//! The policy sees the [`CheckpointMetadata`] of the proposed step, the history of previous checkpoints and a
//! [`DecisionContext`]. The default [`ContinuousCheckpointingPolicy`] lets a single process skip a step while the
//! previous save runs in the background. A policy that accepts the step makes the caller wait for the previous save to
//! finish.
//!
//! To save before a scheduled preemption, give the [`training::Checkpointer`](crate::training::Checkpointer) a
//! [`PreemptionSignal`] and include [`PreemptionCheckpointingPolicy`] in the decision. Set the flag when the scheduler
//! warns you, then offer the next step as usual. If several processes save together, they must agree on the decision.
//! See [`multiprocessing`](crate::multiprocessing) before relying on a local signal or clock.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::CheckpointError;
use crate::training::CheckpointMetadata;

// TODO(eaplatanios): Review this module.

/// What a [`SaveDecisionPolicy`] knows about an ongoing save and an upcoming preemption.
///
/// When several processes synchronize at barriers, [`Checkpointer`](crate::training::Checkpointer) reports no save in
/// progress. Each process waits for the previous save before deciding on the next one, so local completion times cannot
/// affect the decision.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DecisionContext {
    /// Step of the asynchronous save in progress, if any.
    in_progress_step: Option<u64>,

    /// Whether the process has been notified that it is about to be preempted.
    reached_preemption: bool,
}

impl DecisionContext {
    /// Creates a context with no save in progress and no preemption notice.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records `step` as the asynchronous save in progress. Pass [`None`] to report that no save is running.
    #[inline]
    pub fn with_in_progress_step(mut self, step: Option<u64>) -> Self {
        self.in_progress_step = step;
        self
    }

    /// Sets whether the process has received a preemption notice.
    #[inline]
    pub fn with_reached_preemption(mut self, reached_preemption: bool) -> Self {
        self.reached_preemption = reached_preemption;
        self
    }

    /// Returns whether an asynchronous save is in progress.
    #[inline]
    pub fn is_saving_in_progress(&self) -> bool {
        self.in_progress_step.is_some()
    }

    /// Returns the step of the asynchronous save in progress, if any.
    #[inline]
    pub fn in_progress_step(&self) -> Option<u64> {
        self.in_progress_step
    }

    /// Returns whether the process has been notified that it is about to be preempted.
    #[inline]
    pub fn reached_preemption(&self) -> bool {
        self.reached_preemption
    }
}

/// A flag that tells the [`Checkpointer`](crate::training::Checkpointer) about an upcoming preemption.
///
/// Pass a clone to
/// [`CheckpointerOptions::with_preemption_signal`](crate::training::CheckpointerOptions::with_preemption_signal) and
/// keep another in the code that receives the notice. Ryft installs no signal handler. Calling [`Self::notify`] on any
/// clone sets [`DecisionContext::reached_preemption`] for subsequent save decisions until you call [`Self::reset`]. The
/// flag alone never starts a save.
#[derive(Clone, Debug, Default)]
pub struct PreemptionSignal {
    /// All clones observe the same notification and reset.
    notified: Arc<AtomicBool>,
}

impl PreemptionSignal {
    /// Creates a signal with its flag clear.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the flag on all clones. This function only performs an atomic store, so you can call it from a signal
    /// handler (e.g., for `SIGTERM`).
    #[inline]
    pub fn notify(&self) {
        self.notified.store(true, Ordering::SeqCst);
    }

    /// Clears the flag on all clones (e.g., after the scheduler cancels a preemption).
    #[inline]
    pub fn reset(&self) {
        self.notified.store(false, Ordering::SeqCst);
    }

    /// Returns `true` if any clone received a notification since creation or the last reset.
    #[inline]
    pub fn is_notified(&self) -> bool {
        self.notified.load(Ordering::SeqCst)
    }
}

/// Decides whether to save a proposed training step.
///
/// A [`Checkpointer`](crate::training::Checkpointer) considers only steps greater than the largest step in its history.
/// [`SaveOptions::with_force`](crate::SaveOptions::with_force) can bypass this policy for those steps.
pub trait SaveDecisionPolicy: Send + Sync {
    /// Returns `true` to save the proposed step. A caller can also query the policy without starting a save, so
    /// acceptance does not imply that the step will appear in the history.
    ///
    /// # Parameters
    ///
    ///   - `step`: Proposed step number, destination and time of the decision. The checkpointer supplies [`None`] for
    ///     the metrics even if the caller provided metrics to save.
    ///   - `previous`: Checkpoints in increasing step order, including any provisional entry for a background save.
    ///   - `context`: Whether a save is in progress and whether the process has received a preemption notice.
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool;
}

/// [`SaveDecisionPolicy`] that accepts multiples of a fixed interval, including step zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FixedIntervalPolicy {
    /// Interval in training steps.
    interval: u64,
}

impl FixedIntervalPolicy {
    /// Accepts each step divisible by `interval`. For example, an interval of five accepts step 10 regardless of when
    /// the last save finished.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `interval` is zero.
    pub fn new(interval: u64) -> Result<Self, CheckpointError> {
        if interval == 0 {
            return Err(CheckpointError::InvalidArgument { message: "save intervals must be positive".to_string() });
        }
        Ok(Self { interval })
    }
}

impl SaveDecisionPolicy for FixedIntervalPolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        let _ = (previous, context);
        step.step().is_multiple_of(self.interval)
    }
}

/// [`SaveDecisionPolicy`] that accepts only the specified step numbers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpecificStepsPolicy {
    /// Steps to save.
    steps: BTreeSet<u64>,
}

impl SpecificStepsPolicy {
    /// Accepts exactly the steps in `steps`. Order and duplicates have no effect.
    #[inline]
    pub fn new<S: IntoIterator<Item = u64>>(steps: S) -> Self {
        Self { steps: steps.into_iter().collect() }
    }
}

impl SaveDecisionPolicy for SpecificStepsPolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        let _ = (previous, context);
        self.steps.contains(&step.step())
    }
}

/// [`SaveDecisionPolicy`] that accepts the first available step when the history is empty. This gives a new run a
/// checkpoint to restart from even if training stops before the first scheduled save.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InitialSavePolicy;

impl SaveDecisionPolicy for InitialSavePolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        let _ = (step, context);
        previous.is_empty()
    }
}

/// [`SaveDecisionPolicy`] that saves as often as possible between optional target steps.
///
/// By default the policy accepts a new step whenever no save is running. Use [`Self::with_target_interval_steps`] to
/// give regularly spaced steps priority. For example, with a target every 10 steps and a deferral window of 2, the
/// policy skips steps 8 and 9 if a checkpoint already exists. It accepts step 10 even if a save is still running. The
/// checkpointer waits for that save to finish and never cancels it.
///
/// The first matching rule decides the outcome.
///
///   1. Accept a target step, even if the minimum time between saves has not elapsed.
///   2. Skip the step if a save is running.
///   3. Accept the step if there are no previous checkpoints.
///   4. Skip the step if the next target is at most the deferral window away.
///   5. Accept the step if there is no minimum time between saves.
///   6. Otherwise, accept only when at least the minimum time has elapsed since the latest checkpoint, using
///      [`CheckpointMetadata::time`]. A clock reading earlier than that checkpoint fails this check.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ContinuousCheckpointingPolicy {
    /// Minimum time since the latest checkpoint for a step other than a target.
    minimum_interval: Option<Duration>,

    /// Every multiple of this interval is a target step.
    target_interval_steps: Option<u64>,

    /// Number of steps to skip before each target once the first checkpoint exists.
    deferral_window_steps: Option<u64>,
}

impl ContinuousCheckpointingPolicy {
    /// Sets the minimum time between checkpoints. Pass [`None`] to take the next step as soon as the previous save
    /// finishes. The policy starts without target steps or a deferral window.
    #[inline]
    pub fn new(minimum_interval: Option<Duration>) -> Self {
        Self { minimum_interval, target_interval_steps: None, deferral_window_steps: None }
    }

    /// Makes every multiple of `target_interval_steps` a target that takes priority over any time limit or ongoing
    /// save. Passing `Some(0)` or [`None`] disables targets.
    #[inline]
    pub fn with_target_interval_steps(mut self, target_interval_steps: Option<u64>) -> Self {
        self.target_interval_steps = target_interval_steps.filter(|interval| *interval > 0);
        self
    }

    /// Skips up to `deferral_window_steps` steps before each target to avoid starting a save just before a scheduled
    /// one. The window has no effect without targets or before the first checkpoint. Pass [`None`] to disable it.
    #[inline]
    pub fn with_deferral_window_steps(mut self, deferral_window_steps: Option<u64>) -> Self {
        self.deferral_window_steps = deferral_window_steps;
        self
    }
}

impl SaveDecisionPolicy for ContinuousCheckpointingPolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        if self.target_interval_steps.is_some_and(|interval| step.step().is_multiple_of(interval)) {
            return true;
        }
        if context.is_saving_in_progress() {
            return false;
        }

        let Some(latest) = previous.last() else {
            return true;
        };

        if let (Some(interval), Some(window)) = (self.target_interval_steps, self.deferral_window_steps) {
            let steps_to_target = interval - step.step() % interval;
            if steps_to_target <= window {
                return false;
            }
        }

        match self.minimum_interval {
            None => true,
            Some(minimum_interval) => {
                step.time().duration_since(latest.time()).is_ok_and(|elapsed| elapsed >= minimum_interval)
            }
        }
    }
}

/// [`SaveDecisionPolicy`] that accepts each step while [`DecisionContext::reached_preemption`] is true. Saving leaves
/// the flag set until someone calls [`PreemptionSignal::reset`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PreemptionCheckpointingPolicy;

impl SaveDecisionPolicy for PreemptionCheckpointingPolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        let _ = (step, previous);
        context.reached_preemption()
    }
}

/// [`SaveDecisionPolicy`] that accepts a step as soon as any of its policies accepts it. An empty list rejects every
/// step.
pub struct AnySavePolicy {
    /// Policies to consult in order.
    policies: Vec<Box<dyn SaveDecisionPolicy>>,
}

impl AnySavePolicy {
    /// Combines `policies` in the given order. The first acceptance ends the search.
    #[inline]
    pub fn new(policies: Vec<Box<dyn SaveDecisionPolicy>>) -> Self {
        Self { policies }
    }
}

impl SaveDecisionPolicy for AnySavePolicy {
    fn should_save(
        &self,
        step: &CheckpointMetadata,
        previous: &[CheckpointMetadata],
        context: &DecisionContext,
    ) -> bool {
        self.policies.iter().any(|policy| policy.should_save(step, previous, context))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::training::tests::checkpoint;

    use super::*;

    #[test]
    fn test_decision_context_new() {
        let context = DecisionContext::new();
        assert!(!context.is_saving_in_progress());
        assert_eq!(context.in_progress_step(), None);
        assert!(!context.reached_preemption());

        let context = context.with_in_progress_step(Some(4)).with_reached_preemption(true);
        assert!(context.is_saving_in_progress());
        assert_eq!(context.in_progress_step(), Some(4));
        assert!(context.reached_preemption());
        assert!(!context.with_in_progress_step(None).is_saving_in_progress());
    }

    #[test]
    fn test_preemption_signal_notify() {
        let signal = PreemptionSignal::new();
        let clone = signal.clone();
        assert!(!signal.is_notified());

        clone.notify();
        assert!(signal.is_notified());

        signal.reset();
        assert!(!clone.is_notified());
    }

    #[test]
    fn test_fixed_interval_policy_new() {
        assert_eq!(
            FixedIntervalPolicy::new(0),
            Err(CheckpointError::InvalidArgument { message: "save intervals must be positive".to_string() }),
        );
    }

    #[test]
    fn test_fixed_interval_policy_should_save() {
        let policy = FixedIntervalPolicy::new(5).unwrap();
        assert_eq!(
            [0, 3, 5, 12, 15].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &DecisionContext::new())),
            [true, false, true, false, true],
        );
    }

    #[test]
    fn test_specific_steps_policy_should_save() {
        let policy = SpecificStepsPolicy::new([7, 2, 7]);
        assert_eq!(
            [1, 2, 7, 8].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &DecisionContext::new())),
            [false, true, true, false],
        );
    }

    #[test]
    fn test_initial_save_policy_should_save() {
        assert!(InitialSavePolicy.should_save(&checkpoint(5, 0, None), &[], &DecisionContext::new()));
        assert!(!InitialSavePolicy.should_save(
            &checkpoint(5, 0, None),
            &[checkpoint(1, 0, None)],
            &DecisionContext::new(),
        ));
    }

    #[test]
    fn test_continuous_checkpointing_policy_should_save() {
        let previous = [checkpoint(1, 100, None), checkpoint(2, 200, None)];
        let unlimited = ContinuousCheckpointingPolicy::new(None);
        assert!(unlimited.should_save(&checkpoint(3, 200, None), &previous, &DecisionContext::new()));

        // The latest checkpoint is at 200 seconds. The next save qualifies at 260 seconds, and a clock that runs
        // backward must never satisfy the minimum interval.
        let limited = ContinuousCheckpointingPolicy::new(Some(Duration::from_secs(60)));
        assert!(limited.should_save(&checkpoint(3, 0, None), &[], &DecisionContext::new()));
        assert!(!limited.should_save(&checkpoint(3, 259, None), &previous, &DecisionContext::new()));
        assert!(limited.should_save(&checkpoint(3, 260, None), &previous, &DecisionContext::new()));
        assert!(!limited.should_save(&checkpoint(3, 150, None), &previous, &DecisionContext::new()));
    }

    #[test]
    fn test_continuous_checkpointing_policy_should_save_target_interval() {
        let previous = [checkpoint(1, 100, None)];
        let idle = DecisionContext::new();
        let busy = DecisionContext::new().with_in_progress_step(Some(1));
        let policy = ContinuousCheckpointingPolicy::new(Some(Duration::from_secs(60)))
            .with_target_interval_steps(Some(10))
            .with_deferral_window_steps(Some(2));

        // Target steps always save, even while a save is in progress and before the minimum interval has passed.
        assert!(policy.should_save(&checkpoint(10, 101, None), &previous, &busy));
        assert!(policy.should_save(&checkpoint(20, 101, None), &previous, &idle));

        // Steps 8 and 9 fall inside the deferral window for step 10, except for the first save.
        assert!(!policy.should_save(&checkpoint(5, 500, None), &previous, &busy));
        assert!(policy.should_save(&checkpoint(8, 500, None), &[], &idle));
        assert!(!policy.should_save(&checkpoint(8, 500, None), &previous, &idle));
        assert!(!policy.should_save(&checkpoint(9, 500, None), &previous, &idle));
        assert!(policy.should_save(&checkpoint(7, 500, None), &previous, &idle));
        assert!(!policy.should_save(&checkpoint(7, 120, None), &previous, &idle));

        // A zero target interval disables targets. A running save still blocks acceptance.
        let unlimited = ContinuousCheckpointingPolicy::new(None).with_target_interval_steps(Some(0));
        assert_eq!(unlimited, ContinuousCheckpointingPolicy::new(None));
        assert!(unlimited.should_save(&checkpoint(7, 100, None), &previous, &idle));
        assert!(!unlimited.should_save(&checkpoint(7, 100, None), &previous, &busy));
    }

    #[test]
    fn test_preemption_checkpointing_policy_should_save() {
        let context = DecisionContext::new();
        assert!(!PreemptionCheckpointingPolicy.should_save(&checkpoint(3, 0, None), &[], &context));
        assert!(PreemptionCheckpointingPolicy.should_save(
            &checkpoint(3, 0, None),
            &[],
            &context.with_reached_preemption(true),
        ));
    }

    #[test]
    fn test_any_save_policy_should_save() {
        let policy = AnySavePolicy::new(vec![
            Box::new(FixedIntervalPolicy::new(10).unwrap()),
            Box::new(SpecificStepsPolicy::new([3])),
        ]);
        assert_eq!(
            [3, 4, 10].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &DecisionContext::new())),
            [true, false, true],
        );
        assert!(!AnySavePolicy::new(Vec::new()).should_save(&checkpoint(0, 0, None), &[], &DecisionContext::new()));
    }
}
