//! Choosing which checkpoints to keep after a save.
//!
//! Suppose you save every five steps and want to keep a checkpoint at every multiple of ten. With [`EveryNSteps`] set
//! to ten, a [`training::Checkpointer`](crate::training::Checkpointer) keeps steps 10 and 15 after saving step 15. It
//! always keeps the newest step, even when the policy would discard it. After saving step 20, it deletes step 15.
//!
//! The checkpointer passes the [`CheckpointMetadata`] of all current checkpoints to the [`PreservationPolicy`] in
//! increasing step order. To keep both the latest two checkpoints and every multiple of ten, combine [`LatestN`] and
//! [`EveryNSteps`] with [`AnyPreservationPolicy`]. You can also select checkpoints by elapsed time with
//! [`EveryNSeconds`] or by a metric such as validation loss with [`BestN`].
//!
//! To change when the checkpointer saves in the first place, choose a
//! [`SaveDecisionPolicy`](crate::training::SaveDecisionPolicy).

use std::cmp::Ordering;
use std::time::{Duration, SystemTime};

use crate::CheckpointError;
use crate::training::CheckpointMetadata;

// TODO(eaplatanios): Review this module.

/// Selects checkpoints to keep after the [`Checkpointer`](crate::training::Checkpointer) publishes a new step.
///
/// When processes save together, they must agree on which steps to keep. Each process updates its own history and only
/// the primary deletes checkpoints from storage.
pub trait PreservationPolicy: Send + Sync {
    /// Returns one decision per checkpoint in increasing step order. A `true` at index `i` keeps `checkpoints[i]`.
    ///
    /// The input includes the new checkpoint so it can participate in comparisons. The checkpointer ignores the
    /// decision for that step and always keeps it. Missing decisions count as `true` and extra decisions have no
    /// effect.
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool>;
}

/// The default [`PreservationPolicy`] keeps every checkpoint.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PreserveAll;

impl PreservationPolicy for PreserveAll {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        vec![true; checkpoints.len()]
    }
}

/// [`PreservationPolicy`] that keeps the checkpoints with the largest step numbers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LatestN {
    /// Number of checkpoints to keep.
    count: usize,
}

impl LatestN {
    /// Keeps up to `count` of the newest checkpoints. With a count of zero, the policy selects none and the
    /// checkpointer keeps only the step it just saved.
    #[inline]
    pub fn new(count: usize) -> Self {
        Self { count }
    }
}

impl PreservationPolicy for LatestN {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        let first_kept = checkpoints.len().saturating_sub(self.count);
        (0..checkpoints.len()).map(|index| index >= first_kept).collect()
    }
}

/// [`PreservationPolicy`] that selects checkpoints by step number, regardless of how often the training loop saves.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EveryNSteps {
    /// A checkpoint qualifies when its step is a multiple of this interval.
    interval: u64,
}

impl EveryNSteps {
    /// Keeps each checkpoint whose step is a multiple of `interval`, including step zero.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `interval` is zero.
    pub fn new(interval: u64) -> Result<Self, CheckpointError> {
        if interval == 0 {
            return Err(CheckpointError::InvalidArgument {
                message: "preservation intervals must be positive".to_string(),
            });
        }
        Ok(Self { interval })
    }
}

impl PreservationPolicy for EveryNSteps {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        checkpoints.iter().map(|checkpoint| checkpoint.step().is_multiple_of(self.interval)).collect()
    }
}

/// [`PreservationPolicy`] that keeps checkpoints at least a given time apart.
///
/// The policy starts with the lowest step. For each subsequent step, it compares the [checkpoint
/// time](crate::CheckpointMetadata::time) with the time of the last checkpoint it selected. A checkpoint with an
/// earlier timestamp never qualifies, even if the interval is zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EveryNSeconds {
    /// Minimum time between kept checkpoints.
    interval: Duration,
}

impl EveryNSeconds {
    /// Keeps the first checkpoint and selects the next one once at least `interval` has elapsed since the last
    /// selection.
    #[inline]
    pub fn new(interval: Duration) -> Self {
        Self { interval }
    }
}

impl PreservationPolicy for EveryNSeconds {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        let mut last_kept: Option<SystemTime> = None;
        checkpoints
            .iter()
            .map(|checkpoint| {
                let keep = last_kept.is_none_or(|last_kept| {
                    checkpoint.time().duration_since(last_kept).is_ok_and(|elapsed| elapsed >= self.interval)
                });
                if keep {
                    last_kept = Some(checkpoint.time());
                }
                keep
            })
            .collect()
    }
}

/// Direction in which a metric improves.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetricMode {
    /// Larger values are better (e.g., accuracy).
    Maximize,

    /// Smaller values are better (e.g., loss).
    Minimize,
}

impl MetricMode {
    /// Orders better values first. All nonfinite values tie for last place in either mode.
    fn compare(self, left: f64, right: f64) -> Ordering {
        match (left.is_finite(), right.is_finite(), self) {
            (true, true, Self::Maximize) => right.partial_cmp(&left).unwrap(),
            (true, true, Self::Minimize) => left.partial_cmp(&right).unwrap(),
            (true, false, _) => Ordering::Less,
            (false, true, _) => Ordering::Greater,
            (false, false, _) => Ordering::Equal,
        }
    }
}

/// [`PreservationPolicy`] that ranks checkpoints by one metric, such as validation loss.
///
/// [`MetricMode`] determines whether higher or lower values win. Finite values always outrank `NaN` and both
/// infinities, which tie for last place. The larger step number wins any tie, including a tie between `-0.0` and `0.0`.
///
/// Checkpoints without the [named metric](crate::CheckpointMetadata::metric) stay out of the ranking. By default the
/// policy keeps them all. Use [`Self::with_keep_checkpoints_without_metrics`] to change that behavior.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BestN {
    /// Name of the metric.
    metric: String,

    /// Direction in which the metric improves.
    mode: MetricMode,

    /// Number of checkpoints with the metric to keep.
    count: usize,

    /// Whether to keep checkpoints that do not have the metric.
    keep_checkpoints_without_metrics: bool,
}

impl BestN {
    /// Selects up to `count` checkpoints with the best values of `metric` according to `mode`. Checkpoints missing that
    /// metric are kept in addition to those `count` checkpoints.
    #[inline]
    pub fn new<M: Into<String>>(metric: M, mode: MetricMode, count: usize) -> Self {
        Self { metric: metric.into(), mode, count, keep_checkpoints_without_metrics: true }
    }

    /// Sets whether to keep checkpoints missing the named metric. Passing `false` makes them eligible for deletion even
    /// when they record other metrics.
    #[inline]
    pub fn with_keep_checkpoints_without_metrics(mut self, keep_checkpoints_without_metrics: bool) -> Self {
        self.keep_checkpoints_without_metrics = keep_checkpoints_without_metrics;
        self
    }
}

impl PreservationPolicy for BestN {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        let mut ranked = checkpoints
            .iter()
            .enumerate()
            .filter_map(|(index, checkpoint)| checkpoint.metric(&self.metric).map(|value| (index, value)))
            .collect::<Vec<_>>();
        ranked.sort_by(|(left_index, left), (right_index, right)| {
            self.mode.compare(*left, *right).then(right_index.cmp(left_index))
        });

        let mut preserve = checkpoints
            .iter()
            .map(|checkpoint| checkpoint.metric(&self.metric).is_none() && self.keep_checkpoints_without_metrics)
            .collect::<Vec<_>>();
        for (index, _) in ranked.into_iter().take(self.count) {
            preserve[index] = true;
        }
        preserve
    }
}

/// [`PreservationPolicy`] that keeps a checkpoint if any of its policies selects it. An empty list selects none, so the
/// checkpointer keeps only the newest checkpoint.
pub struct AnyPreservationPolicy {
    /// Policies that each see the full checkpoint history.
    policies: Vec<Box<dyn PreservationPolicy>>,
}

impl AnyPreservationPolicy {
    /// Combines `policies` so that each checkpoint stays if any policy selects it or omits its decision.
    #[inline]
    pub fn new(policies: Vec<Box<dyn PreservationPolicy>>) -> Self {
        Self { policies }
    }
}

impl PreservationPolicy for AnyPreservationPolicy {
    fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
        let mut preserve = vec![false; checkpoints.len()];
        for policy in &self.policies {
            let mut decisions = policy.should_preserve(checkpoints).into_iter();
            for keep in &mut preserve {
                *keep |= decisions.next().unwrap_or(true);
            }
        }
        preserve
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::training::tests::checkpoint;

    use super::*;

    #[test]
    fn test_preserve_all_should_preserve() {
        assert_eq!(PreserveAll.should_preserve(&[checkpoint(1, 0, None), checkpoint(2, 0, None)]), vec![true, true]);
    }

    #[test]
    fn test_latest_n_should_preserve() {
        let checkpoints = [checkpoint(1, 0, None), checkpoint(2, 0, None), checkpoint(3, 0, None)];
        assert_eq!(LatestN::new(2).should_preserve(&checkpoints), vec![false, true, true]);
        assert_eq!(LatestN::new(5).should_preserve(&checkpoints), vec![true, true, true]);
        assert_eq!(LatestN::new(0).should_preserve(&checkpoints), vec![false, false, false]);
    }

    #[test]
    fn test_every_n_steps_new() {
        assert_eq!(
            EveryNSteps::new(0),
            Err(CheckpointError::InvalidArgument { message: "preservation intervals must be positive".to_string() }),
        );
    }

    #[test]
    fn test_every_n_steps_should_preserve() {
        let checkpoints = [checkpoint(0, 0, None), checkpoint(5, 0, None), checkpoint(10, 0, None)];
        assert_eq!(EveryNSteps::new(10).unwrap().should_preserve(&checkpoints), vec![true, false, true]);
    }

    #[test]
    fn test_every_n_seconds_should_preserve() {
        let checkpoints = [
            checkpoint(1, 100, None),
            checkpoint(2, 130, None),
            checkpoint(3, 160, None),
            checkpoint(4, 170, None),
            checkpoint(5, 300, None),
        ];
        assert_eq!(
            EveryNSeconds::new(Duration::from_secs(60)).should_preserve(&checkpoints),
            vec![true, false, true, false, true],
        );

        // A zero interval permits equal times but never a clock reading earlier than the last selection.
        let checkpoints = [checkpoint(1, 100, None), checkpoint(2, 90, None), checkpoint(3, 100, None)];
        assert_eq!(EveryNSeconds::new(Duration::ZERO).should_preserve(&checkpoints), vec![true, false, true]);
    }

    #[test]
    fn test_best_n_should_preserve() {
        let checkpoints = [
            checkpoint(1, 0, Some(0.5)),
            checkpoint(2, 0, None),
            checkpoint(3, 0, Some(-0.0)),
            checkpoint(4, 0, Some(0.75)),
            checkpoint(5, 0, Some(0.0)),
        ];

        assert_eq!(
            BestN::new("loss", MetricMode::Minimize, 2).should_preserve(&checkpoints),
            vec![false, true, true, false, true],
        );
        assert_eq!(
            BestN::new("loss", MetricMode::Maximize, 2).should_preserve(&checkpoints),
            vec![true, true, false, true, false],
        );

        // All nonfinite values tie behind finite values. Only the newest tied step gets the remaining slot.
        let diverged = [
            checkpoint(1, 0, Some(f64::NAN)),
            checkpoint(2, 0, Some(0.5)),
            checkpoint(3, 0, Some(f64::NEG_INFINITY)),
            checkpoint(4, 0, Some(f64::INFINITY)),
        ];
        assert_eq!(
            BestN::new("loss", MetricMode::Minimize, 2).should_preserve(&diverged),
            vec![false, true, false, true],
        );
        assert_eq!(
            BestN::new("loss", MetricMode::Maximize, 1).should_preserve(&diverged),
            vec![false, true, false, false],
        );

        // Ties, including opposite signs of zero, prefer the newer checkpoint.
        assert_eq!(
            BestN::new("loss", MetricMode::Minimize, 1)
                .with_keep_checkpoints_without_metrics(false)
                .should_preserve(&checkpoints),
            vec![false, false, false, false, true],
        );
        assert_eq!(
            BestN::new("accuracy", MetricMode::Maximize, 1)
                .with_keep_checkpoints_without_metrics(false)
                .should_preserve(&checkpoints),
            vec![false; 5],
        );
    }

    #[test]
    fn test_any_preservation_policy_should_preserve() {
        /// A custom policy that supplies only the first decision.
        struct Incomplete;

        impl PreservationPolicy for Incomplete {
            fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
                let _ = checkpoints;
                vec![false]
            }
        }

        let checkpoints = [checkpoint(10, 0, None), checkpoint(15, 0, None), checkpoint(17, 0, None)];
        let policy =
            AnyPreservationPolicy::new(vec![Box::new(LatestN::new(1)), Box::new(EveryNSteps::new(10).unwrap())]);
        assert_eq!(policy.should_preserve(&checkpoints), vec![true, false, true]);
        assert_eq!(AnyPreservationPolicy::new(Vec::new()).should_preserve(&checkpoints), vec![false; 3]);

        let incomplete = AnyPreservationPolicy::new(vec![Box::new(Incomplete)]);
        assert_eq!(incomplete.should_preserve(&checkpoints), vec![false, true, true]);
    }
}
