//! Manage a sequence of checkpoints by step number.
//!
//! A [`Checkpointer`] uses a [`Context`] to save and load each checkpoint under one root directory. The step number can
//! count optimizer updates during training, iterations of a numerical solver or batches processed by a data pipeline.
//! Step numbers can have gaps. Each new checkpoint must have a higher step number than the latest one.
//!
//! Use [`CheckpointerOptions`] to choose how to name the step directories and which checkpoints to save and keep.
//! [`Checkpointer::new`] finds finalized checkpoints whose directory names match the [`StepNameFormat`]. To resume,
//! pass [`None`] to [`Checkpointer::load`] for the latest checkpoint or `Some(step)` for a particular step.
//!
//! Each saved step has its own directory. [`Checkpointer::save`] stores the current state. To save several named values
//! together, such as a model and its training configuration, use [`Checkpointer::save_checkpointables`]. Both use the
//! publication rules of [`Context::save_checkpointables`]. If every entry supplies its own handler, use
//! [`Context::without_handler`] and restore each value with [`Checkpointer::load_checkpointable`].
//! [`Checkpointer::inspect_checkpointables`] describes several entries from the same step. With a
//! [`ParameterizedHandler`], [`Checkpointer::load_parameters`] restores the saved paths and arrays
//! without a model definition.
//!
//! The root [`FileSystemPath`] can use any [`FileSystem`](ryft_core::FileSystem), including an object store. The
//! context selects the [publication mode](crate::PublicationMode) or uses the file system's default. On storage without
//! real directories, the root exists only while it contains data. Creating an empty root has no effect.
//!
//! The checkpointer caches [`StepMetadata`] for each step so policies, [`Checkpointer::latest`] and
//! [`Checkpointer::checkpoints`] can inspect the history without reading storage. Call [`Checkpointer::reload`] to pick
//! up changes from another process. Optional [`RootMetadata`] describes the run as a whole and survives deletion of
//! individual steps.
//!
//! A [statistics reporter](Context::with_statistics_reporter) receives one [`CheckpointOperation::Load`] report per
//! inspection, even when several entries share the same request. Step inspections include the requested step number.
//! Reading the root metadata has no associated step.
//!
//! To edit a step in place, use `checkpointer.context().begin_edit(&path, &path, attempt_id)` with the step's
//! [path](CheckpointMetadata::path). After [publishing the edit](crate::CheckpointSession::finalize), call
//! [`Checkpointer::reload`] to refresh the history. Existing readers can finish using the old files. Once
//! independent readers and editors have finished, [`Checkpointer::cleanup_generations`] can reclaim the space.
//!
//! # Choosing When to Save
//!
//! Call [`Checkpointer::save`] or [`Checkpointer::save_async`] with the current step number and state. The
//! [`SaveDecisionPolicy`] sees the proposed [`StepMetadata`], the checkpoint history and a [`SaveDecisionContext`].
//! Synchronous saves wait for the previous save before consulting the policy. A call to [`Checkpointer::save_async`]
//! can decide while the previous save runs. The default [`ContinuousCheckpointingPolicy`] skips that step. If the
//! policy accepts it, the checkpointer waits for the previous save to finish.
//!
//! For a regular schedule, use [`FixedIntervalPolicy`]. An interval of 10 accepts steps 10 and 20 but skips step 11
//! even if you missed step 10. To save the first available step as well, combine this policy with [`InitialSavePolicy`]
//! in [`AnySavePolicy`]. Use [`SpecificStepsPolicy`] for an irregular schedule.
//!
//! To save before a scheduled preemption, give the checkpointer a [`PreemptionSignal`] and include
//! [`PreemptionCheckpointingPolicy`] in the decision. Set the flag when the scheduler warns you, then offer the next
//! step as usual. When [several processes save together](crate::multiprocessing), each must propose the same step.
//! The primary evaluates the policy once with its own clock and preemption notices from every process.
//! [`Checkpointer::should_save`] only sees local information. Using its result to skip the call on one process can
//! leave the others waiting.
//!
//! # Choosing Which Checkpoints to Keep
//!
//! After publishing a checkpoint, the checkpointer passes the [`StepMetadata`] for all current checkpoints to
//! the [`PreservationPolicy`] in increasing step order. By default, [`PreserveAll`] keeps every checkpoint. With
//! [`FixedIntervalPolicy`] set to 10 and [`LatestN`] set to 2, offering steps 1 through 30 leaves steps 20 and 30
//! available to restore.
//!
//! The checkpointer always keeps the newest step. For example, suppose you save steps 5, 10 and 15 and use
//! [`EveryNSteps`] to keep multiples of ten. You can restore steps 10 and 15. Saving step 20 removes step 15.
//!
//! For irregular saves, [`EveryNStepsClosest`] keeps the checkpoint nearest each target. Use [`CustomSteps`] for a
//! list of milestones. [`LatestDuration`] keeps recent checkpoints and [`EveryNSeconds`] spaces them apart in time.
//! [`BestN`] can rank them by validation loss or a score you compute from several metrics.
//!
//! Combine policies with [`AnyPreservationPolicy`].
//! Its [continuous checkpointing preset](AnyPreservationPolicy::for_continuous_checkpointing) keeps exact target steps
//! and the two newest checkpoints for recovery.
//!
//! # Saving and Loading in the Background
//!
//! [`Checkpointer::save_async`] moves the state to a background thread. Only one save runs at a time. The new step
//! appears in the history immediately, before you know whether the save succeeded. Loading, inspecting a checkpoint,
//! deleting, reloading and saving synchronously all wait for the result. Call [`Checkpointer::wait`] to collect it
//! yourself or [`Checkpointer::check_for_errors`] to poll. The first function to join the thread reports any error
//! once. An error after publication can leave a finalized checkpoint in storage.
//!
//! [`Checkpointer::save_checkpointables_async`] uses the same worker for [owned entries](OwnedCheckpointables). Use
//! [`Checkpointer::save_async_with`] or [`Checkpointer::save_checkpointables_async_with`] to copy the live values only
//! for steps that the policy accepts. Call [`Checkpointer::cancel`] with the step number to request cancellation before
//! publication. A [background deletion](Checkpointer::delete_async) or
//! [retention cleanup](CheckpointerOptions::with_background_deletion)
//! also occupies the worker until [`Checkpointer::wait`] collects its result.
//!
//! [`Checkpointer::load_async`] and [`Checkpointer::load_checkpointables_async`] wait for pending changes before
//! selecting a step. Once the worker starts, you can inspect the cached history or start another load. Call
//! [`AsyncResponse::result`] on each response to retrieve its state. Saves, deletions and generation cleanup
//! wait for readers so a checkpoint stays available throughout each load.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Debug, Formatter};
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{FileSystemPath, ParameterPath, TransferContext};

#[cfg(feature = "xla")]
use ryft_core::{ArrayType, Parameterized, ParameterizedFamily};
#[cfg(feature = "xla")]
use ryft_xla::Array as XlaArray;

use crate::contexts::CheckpointTransferContext;
use crate::metadata::{read_json, write_json};
use crate::saving::timestamp_nanoseconds;
use crate::statistics::StatisticsRecorder;
use crate::synchronization::Worker;
use crate::{
    AsyncResponse, Cancellation, CheckpointDirectory, CheckpointError, CheckpointMetadata, CheckpointOperation,
    CheckpointableInspections, CheckpointableInspector, CheckpointableLoader, CheckpointableLoads, CheckpointableSaver,
    Checkpointables, Context, MultiprocessingOptions, OwnedCheckpointables, ParameterHandler, ParameterizedHandler,
    PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions, StepNameFormat, checkpointable_metadata,
    checkpointables_metadata, load_checkpointable,
};

#[cfg(feature = "xla")]
use crate::XlaArrayHandler;

/// Subdirectory for [`RootMetadata`]. Its name cannot match a step, so scanning the root always skips it.
pub const ROOT_METADATA_DIRECTORY_NAME: &str = "metadata";

/// File that stores [`RootMetadata`] inside [`ROOT_METADATA_DIRECTORY_NAME`].
pub const ROOT_METADATA_FILE_NAME: &str = "_ROOT_METADATA";

/// Custom JSON shared by all checkpoints in a run. The [`Checkpointer`] stores it in [`ROOT_METADATA_FILE_NAME`]
/// under [`ROOT_METADATA_DIRECTORY_NAME`], separately from the metadata of any one step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootMetadata {
    /// Run metadata. A missing field in an existing file defaults to JSON `null`.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl RootMetadata {
    /// Wraps `custom_metadata` for the entire run without writing it to storage.
    #[inline]
    pub fn new(custom_metadata: serde_json::Value) -> Self {
        Self { custom_metadata }
    }

    /// Returns the custom JSON for the run.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Reads the run metadata from `root`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file is missing or unreadable and
    /// [`CheckpointError::InvalidFile`] if the contents do not decode as root metadata.
    pub fn read(root: &FileSystemPath) -> Result<Self, CheckpointError> {
        read_json(&Self::path(root))
    }

    /// Writes the run metadata under `root`, creating [`ROOT_METADATA_DIRECTORY_NAME`] if needed. This replaces an
    /// existing file. [`Checkpointer::new`] writes only when the file is absent.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if creating the directory or writing the file fails, or
    /// [`CheckpointError::InvalidFile`] if JSON serialization fails.
    pub fn write(&self, root: &FileSystemPath) -> Result<(), CheckpointError> {
        root.join(ROOT_METADATA_DIRECTORY_NAME).create_directory()?;
        write_json(&Self::path(root), self)
    }

    /// Returns the path to the run metadata file under `root`, whether or not it exists.
    #[inline]
    pub fn path(root: &FileSystemPath) -> FileSystemPath {
        root.join(ROOT_METADATA_DIRECTORY_NAME).join(ROOT_METADATA_FILE_NAME)
    }
}

/// A step number paired with its [`CheckpointMetadata`].
///
/// Call [`step()`](Self::step) to get the step number. [`Deref`] lets you call the checkpoint's accessors directly
/// (e.g., `entry.path()` and `entry.metrics()`) or pass `&entry` to a function that takes
/// `&ryft_checkpoints::CheckpointMetadata<M>`.
///
/// The history in [`Checkpointer::checkpoints`] and the policies use `M = ()`. A pending save can appear in the history
/// before the writer creates [`PersistedCheckpointMetadata`].
///
/// For [`Checkpointer::state_metadata`] and [`Checkpointer::checkpointable_metadata`], the [`CheckpointableInspector`]
/// determines `M`. [`Checkpointer::inspect_checkpointables`] returns a tuple of inspector outputs, while
/// [`Checkpointer::checkpointables_metadata`] supplies a map from saved names to handler names.
/// Each query waits for pending changes.
#[derive(Clone, Debug, PartialEq)]
pub struct StepMetadata<M = ()> {
    /// Step number supplied by the caller or parsed from the directory name.
    step: u64,

    /// Path, timestamps, custom metadata, metrics and query result for this checkpoint.
    checkpoint: CheckpointMetadata<M>,
}

impl StepMetadata {
    /// Describes a save of `step` at `path` that started at `initialization_timestamp_nanoseconds` nanoseconds since
    /// the Unix epoch. The new entry has no commit time or metrics and uses [`serde_json::Value::Null`] for custom
    /// metadata.
    #[inline]
    pub fn new(step: u64, path: FileSystemPath, initialization_timestamp_nanoseconds: u64) -> Self {
        Self { step, checkpoint: CheckpointMetadata::pending(path, initialization_timestamp_nanoseconds) }
    }

    /// Combines `step` and `path` with the timestamps, custom metadata and metrics from `persisted`.
    pub(crate) fn from_persisted_metadata(
        step: u64,
        path: FileSystemPath,
        persisted: &PersistedCheckpointMetadata,
    ) -> Self {
        Self { step, checkpoint: CheckpointMetadata::new(path, (), persisted) }
    }
}

impl<M> StepMetadata<M> {
    /// Attaches the query result `metadata`, replacing any previous result and preserving all other details
    /// of the step.
    pub fn with_metadata<N>(self, metadata: N) -> StepMetadata<N> {
        StepMetadata { step: self.step, checkpoint: self.checkpoint.with_metadata(metadata) }
    }

    /// Sets the metrics for this step. Pass [`None`] to clear them.
    pub fn with_metrics(self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        Self { checkpoint: self.checkpoint.with_metrics(metrics), ..self }
    }

    /// Records the commit time in nanoseconds since the Unix epoch.
    pub fn with_commit_timestamp_nanoseconds(self, commit_timestamp_nanoseconds: u64) -> Self {
        Self { checkpoint: self.checkpoint.with_commit_timestamp_nanoseconds(commit_timestamp_nanoseconds), ..self }
    }

    /// Replaces the custom JSON for this step.
    pub fn with_custom_metadata(self, custom_metadata: serde_json::Value) -> Self {
        Self { checkpoint: self.checkpoint.with_custom_metadata(custom_metadata), ..self }
    }

    /// Returns the step number.
    #[inline]
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Returns the query result, discarding the step number and other checkpoint details.
    #[inline]
    pub fn into_metadata(self) -> M {
        self.checkpoint.into_metadata()
    }
}

impl<M> Deref for StepMetadata<M> {
    type Target = CheckpointMetadata<M>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.checkpoint
    }
}

/// What a [`SaveDecisionPolicy`] knows about an ongoing save and an upcoming preemption.
///
/// For a shared asynchronous save the primary uses its own observation of the previous worker and decides for all
/// writers. A synchronous save waits for the worker before consulting the policy.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SaveDecisionContext {
    /// Step of the asynchronous save in progress, if any.
    in_progress_step: Option<u64>,

    /// Whether the process has been notified that it is about to be preempted.
    reached_preemption: bool,
}

impl SaveDecisionContext {
    /// Creates a context with no save in progress and no preemption notice.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the step being saved asynchronously. Pass [`None`] to report that no save is running.
    pub fn with_in_progress_step(mut self, in_progress_step: Option<u64>) -> Self {
        self.in_progress_step = in_progress_step;
        self
    }

    /// Sets whether the process has received a preemption notice.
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

/// A flag that tells the [`Checkpointer`] about an upcoming preemption.
///
/// Pass a clone to [`CheckpointerOptions::with_preemption_signal`] and keep another in the code that receives the
/// notice. Ryft installs no signal handler. Calling [`Self::notify`] on any clone sets the flag for subsequent save
/// decisions until you call [`Self::reset`]. The flag alone never starts a save.
///
/// In this single-process example, the scheduler sends a notice before step 17. The training loop saves the next
/// batch number and waits for publication before exiting.
///
/// ```rust
/// # use ryft_checkpoints::{
/// #     Checkpointer, CheckpointerOptions, Context, JsonHandler, PreemptionCheckpointingPolicy, PreemptionSignal,
/// #     SaveOptions,
/// # };
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let signal = PreemptionSignal::new();
/// let options = CheckpointerOptions::new()
///     .with_preemption_signal(signal.clone())
///     .with_save_decision_policy(PreemptionCheckpointingPolicy);
/// let mut checkpointer = Checkpointer::new(root.path(), Context::new(JsonHandler::default()), options)?;
///
/// for step in 1..=100 {
///     if step == 17 {
///         signal.notify();
///     }
///
///     let state = serde_json::json!({"next_batch": step + 1});
///     if checkpointer.save_async(step, state, SaveOptions::new())? {
///         checkpointer.wait()?;
///         break;
///     }
/// }
///
/// assert_eq!(checkpointer.latest().unwrap().step(), 17);
/// # Ok(())
/// # }
/// ```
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
        self.notified.store(true, AtomicOrdering::SeqCst);
    }

    /// Clears the flag on all clones (e.g., after the scheduler cancels a preemption).
    #[inline]
    pub fn reset(&self) {
        self.notified.store(false, AtomicOrdering::SeqCst);
    }

    /// Returns `true` if any clone received a notification since creation or the last reset.
    #[inline]
    pub fn is_notified(&self) -> bool {
        self.notified.load(AtomicOrdering::SeqCst)
    }
}

/// Decides whether to save a proposed step.
///
/// A [`Checkpointer`] considers only steps greater than the largest step in its history. [`SaveOptions::with_force`]
/// can bypass this policy for those steps.
pub trait SaveDecisionPolicy: Send + Sync {
    /// Returns `true` to save the proposed step. A caller can also query the policy without starting a save, so
    /// acceptance does not imply that the step will appear in the history.
    ///
    /// # Parameters
    ///
    ///   - `step`: Proposed step number, destination and time of the decision. The checkpointer supplies [`None`]
    ///     for the metrics even if the caller provided metrics to save.
    ///   - `previous`: Checkpoints in increasing step order, including any provisional entry for a background save.
    ///   - `context`: Whether a save is in progress and whether the process has received a preemption notice.
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool;
}

/// [`SaveDecisionPolicy`] that accepts multiples of a fixed interval, including step zero.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FixedIntervalPolicy {
    /// Interval in steps.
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
    #[inline]
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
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
    #[inline]
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
        let _ = (previous, context);
        self.steps.contains(&step.step())
    }
}

/// A [`SaveDecisionPolicy`] that accepts the first available step when the history is empty. If the run stops before
/// the first scheduled save, you can restart from this checkpoint.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InitialSavePolicy;

impl SaveDecisionPolicy for InitialSavePolicy {
    #[inline]
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
        let _ = (step, context);
        previous.is_empty()
    }
}

/// [`SaveDecisionPolicy`] that saves as often as possible between optional target steps.
///
/// By default, the policy accepts a new step whenever no save is running. Use [`Self::with_target_interval_steps`] to
/// give regularly spaced steps priority. For example, with a target every 10 steps and a deferral window of 2, the
/// policy skips steps 8 and 9 if a checkpoint already exists. It accepts step 10 even if a save is still running.
/// The checkpointer waits for that save to finish and never cancels it.
///
/// The first matching rule decides the outcome:
///
///   1. Accept a target step, even if the minimum time between saves has not elapsed.
///   2. Skip the step if a save is running.
///   3. Accept the step if there are no previous checkpoints.
///   4. Skip the step if the next target is at most the deferral window away.
///   5. Accept the step if there is no minimum time between saves.
///   6. Otherwise, accept only if the minimum interval has elapsed since the
///      [latest checkpoint's time](CheckpointMetadata::time). An earlier clock reading fails this check.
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
    pub fn with_target_interval_steps(mut self, target_interval_steps: Option<u64>) -> Self {
        self.target_interval_steps = target_interval_steps.filter(|interval| *interval > 0);
        self
    }

    /// Skips up to `deferral_window_steps` steps before each target to avoid starting a save just before a scheduled
    /// one. The window has no effect before the first checkpoint or when there is no next target. Pass [`None`] to
    /// disable it.
    pub fn with_deferral_window_steps(mut self, deferral_window_steps: Option<u64>) -> Self {
        self.deferral_window_steps = deferral_window_steps;
        self
    }
}

impl SaveDecisionPolicy for ContinuousCheckpointingPolicy {
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
        let target = self.target_interval_steps.and_then(|interval| step.step().checked_next_multiple_of(interval));
        if target == Some(step.step()) {
            return true;
        }

        if context.is_saving_in_progress() {
            return false;
        }

        let Some(latest) = previous.last() else {
            return true;
        };

        if let (Some(target), Some(window)) = (target, self.deferral_window_steps)
            && target - step.step() <= window
        {
            return false;
        }

        self.minimum_interval
            .is_none_or(|minimum| step.time().duration_since(latest.time()).is_ok_and(|elapsed| elapsed >= minimum))
    }
}

/// [`SaveDecisionPolicy`] that accepts each step while [`SaveDecisionContext::reached_preemption`] is true.
/// Saving leaves the flag set until someone calls [`PreemptionSignal::reset`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PreemptionCheckpointingPolicy;

impl SaveDecisionPolicy for PreemptionCheckpointingPolicy {
    #[inline]
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
        let _ = (step, previous);
        context.reached_preemption()
    }
}

/// [`SaveDecisionPolicy`] that accepts a step as soon as any of its policies accepts it. An empty list rejects every
/// step. Start with [`Self::default`] and append policies with [`Self::with`].
#[derive(Default)]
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

    /// Appends `policy` after the existing policies.
    #[inline]
    pub fn with<P: 'static + SaveDecisionPolicy>(mut self, policy: P) -> Self {
        self.policies.push(Box::new(policy));
        self
    }
}

impl Debug for AnySavePolicy {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("AnySavePolicy").field("policy_count", &self.policies.len()).finish()
    }
}

impl SaveDecisionPolicy for AnySavePolicy {
    #[inline]
    fn should_save(&self, step: &StepMetadata, previous: &[StepMetadata], context: &SaveDecisionContext) -> bool {
        self.policies.iter().any(|policy| policy.should_save(step, previous, context))
    }
}

/// Selects checkpoints to keep after the [`Checkpointer`] publishes a new step.
///
/// When processes save together, the primary evaluates this policy once, deletes rejected checkpoints and shares the
/// result with every participant.
pub trait PreservationPolicy: Send + Sync {
    /// Returns one decision per checkpoint in increasing step order. A `true` at index `i` keeps `checkpoints[i]`.
    ///
    /// The input includes the new checkpoint so it can participate in comparisons. The checkpointer ignores the
    /// decision for that step and always keeps it. Missing decisions count as `true` and extra decisions have no
    /// effect.
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool>;
}

/// The default [`PreservationPolicy`] keeps every checkpoint.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PreserveAll;

impl PreservationPolicy for PreserveAll {
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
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
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        let first_kept = checkpoints.len().saturating_sub(self.count);
        (0..checkpoints.len()).map(|index| index >= first_kept).collect()
    }
}

/// [`PreservationPolicy`] that keeps recent checkpoints. The window ends at the wall clock time when the policy runs
/// and includes its lower bound. Each [checkpoint time](CheckpointMetadata::time) is the commit time when available and
/// otherwise the time the save began.
///
/// Once a checkpoint falls inside the window, all higher steps stay available even if the clock moved backward.
/// A timestamp in the future also qualifies.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LatestDuration {
    /// Maximum age of the first checkpoint to keep.
    duration: Duration,
}

impl LatestDuration {
    /// Keeps the first checkpoint no older than `duration` and every subsequent checkpoint.
    #[inline]
    pub fn new(duration: Duration) -> Self {
        Self { duration }
    }

    /// Compares every timestamp against the same clock reading.
    fn should_preserve_at(&self, checkpoints: &[StepMetadata], now: SystemTime) -> Vec<bool> {
        let first_kept = checkpoints
            .iter()
            .position(|checkpoint| now.duration_since(checkpoint.time()).unwrap_or_default() <= self.duration)
            .unwrap_or(checkpoints.len());
        (0..checkpoints.len()).map(|index| index >= first_kept).collect()
    }
}

impl PreservationPolicy for LatestDuration {
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        self.should_preserve_at(checkpoints, SystemTime::now())
    }
}

/// [`PreservationPolicy`] that keeps checkpoints at the specified steps. Pair it with [`SpecificStepsPolicy`] to save
/// and keep the same milestones.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CustomSteps {
    /// Steps to keep.
    steps: BTreeSet<u64>,
}

impl CustomSteps {
    /// Selects checkpoints whose step occurs in `steps`. Order and duplicates have no effect.
    #[inline]
    pub fn new<S: IntoIterator<Item = u64>>(steps: S) -> Self {
        Self { steps: steps.into_iter().collect() }
    }
}

impl PreservationPolicy for CustomSteps {
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        checkpoints.iter().map(|checkpoint| self.steps.contains(&checkpoint.step())).collect()
    }
}

/// [`PreservationPolicy`] that keeps checkpoints at multiples of a fixed interval or at least that many steps apart.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EveryNSteps {
    /// Number of steps between targets.
    interval: u64,

    /// Whether the selected steps must be multiples of the interval.
    exact_interval: bool,

    /// Maximum number of matching checkpoints to keep.
    maximum_count: usize,
}

impl EveryNSteps {
    /// Keeps each checkpoint whose step is a multiple of `interval`, including step zero.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `interval` is zero.
    #[inline]
    pub fn new(interval: u64) -> Result<Self, CheckpointError> {
        validate_preservation_interval(interval)?;
        Ok(Self { interval, exact_interval: true, maximum_count: usize::MAX })
    }

    /// Sets whether steps must be exact multiples of the interval. Passing `false` selects the first checkpoint and
    /// then the first step at least one interval after each selection. For example, given steps 2, 10, 12 and 23 and an
    /// interval of 10, this selects 2, 12 and 23.
    pub fn with_exact_interval(mut self, exact_interval: bool) -> Self {
        self.exact_interval = exact_interval;
        self
    }

    /// Keeps only the newest `maximum_count` matches. Zero selects none. The checkpointer always keeps the newest step
    /// even if it does not match.
    pub fn with_maximum_count(mut self, maximum_count: usize) -> Self {
        self.maximum_count = maximum_count;
        self
    }
}

impl PreservationPolicy for EveryNSteps {
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        let mut last_kept = None;
        let mut preserve = Vec::with_capacity(checkpoints.len());
        for checkpoint in checkpoints {
            let step = checkpoint.step();
            let keep = if self.exact_interval {
                step.is_multiple_of(self.interval)
            } else {
                last_kept.is_none_or(|last| step.saturating_sub(last) >= self.interval)
            };
            if keep {
                last_kept = Some(step);
            }
            preserve.push(keep);
        }
        limit_preserved_checkpoints(&mut preserve, self.maximum_count);
        preserve
    }
}

/// [`PreservationPolicy`] that keeps the closest checkpoint to each periodic target and the newest checkpoint.
///
/// Each step competes for its nearest multiple of the interval. A step exactly halfway between two targets goes to the
/// target whose multiplier is even. For example, with an interval of 10, steps 15 and 25 both compete for step 20. When
/// two checkpoints are equally close to the same target, the higher step wins. A target with no candidates selects
/// nothing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EveryNStepsClosest {
    /// Number of steps between targets.
    interval: u64,

    /// Maximum number of checkpoints to keep, including the newest one.
    maximum_count: usize,
}

impl EveryNStepsClosest {
    /// Selects the closest checkpoint for each multiple of `interval` and the newest checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `interval` is zero.
    #[inline]
    pub fn new(interval: u64) -> Result<Self, CheckpointError> {
        validate_preservation_interval(interval)?;
        Ok(Self { interval, maximum_count: usize::MAX })
    }

    /// Limits the selection to the newest `maximum_count` matches, including the latest checkpoint. Zero selects none,
    /// but the checkpointer still keeps the newest step.
    pub fn with_maximum_count(mut self, maximum_count: usize) -> Self {
        self.maximum_count = maximum_count;
        self
    }
}

impl PreservationPolicy for EveryNStepsClosest {
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        let mut preserve = vec![false; checkpoints.len()];
        let mut closest = None;
        for (index, checkpoint) in checkpoints.iter().enumerate() {
            // Work with target indices because the next multiple can exceed `u64::MAX`.
            let lower = checkpoint.step() / self.interval;
            let distance_to_lower = checkpoint.step() % self.interval;
            let distance_to_upper = self.interval - distance_to_lower;
            let round_up = distance_to_upper < distance_to_lower
                || (distance_to_upper == distance_to_lower && !lower.is_multiple_of(2));
            let target = lower + u64::from(round_up);
            let distance = distance_to_lower.min(distance_to_upper);

            // Steps are sorted, so only the current target can still have a better candidate.
            if let Some((previous, best_distance, best_index)) = closest
                && previous == target
            {
                if distance > best_distance {
                    continue;
                }
                preserve[best_index] = false;
            }

            closest = Some((target, distance, index));
            preserve[index] = true;
        }

        if let Some(latest) = preserve.last_mut() {
            *latest = true;
        }

        limit_preserved_checkpoints(&mut preserve, self.maximum_count);

        preserve
    }
}

/// [`PreservationPolicy`] that keeps checkpoints at least a given time apart.
///
/// The policy starts with the lowest step. For each subsequent step, it compares the
/// [checkpoint time](CheckpointMetadata::time) with the time of the last checkpoint it selected.
/// A checkpoint with an earlier timestamp never qualifies, even if the interval is zero.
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
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        let mut last_kept: Option<SystemTime> = None;
        checkpoints
            .iter()
            .map(|checkpoint| {
                let time = checkpoint.time();
                let keep = last_kept
                    .is_none_or(|last| time.duration_since(last).is_ok_and(|elapsed| elapsed >= self.interval));
                if keep {
                    last_kept = Some(time);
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
    /// Orders better values first. All non-finite values tie for last place in either mode.
    #[inline]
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

/// [`PreservationPolicy`] that ranks checkpoints by a named metric or a score computed from [`StepMetadata`].
///
/// [`MetricMode`] determines whether higher or lower values win. Finite values always outrank `NaN` and both
/// infinities, which tie for last place. The larger step number wins any tie, including a tie between `-0.0` and `0.0`.
///
/// A missing [named metric](CheckpointMetadata::metric) or a score of [`None`] leaves the checkpoint out of the
/// ranking. By default, the policy keeps all such checkpoints. Use [`Self::with_keep_checkpoints_without_metrics`]
/// to change that behavior.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BestN<M = String> {
    /// Name of the metric or a function that computes it.
    metric: M,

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

    /// Selects up to `count` checkpoints by a computed score. Returning [`None`] leaves a checkpoint outside the
    /// ranking, just like a missing named metric.
    ///
    /// For example, rank by penalized loss and keep the three lowest scores. A missing loss or penalty keeps that
    /// checkpoint in addition to the three ranked checkpoints.
    ///
    /// ```rust
    /// use ryft_checkpoints::{BestN, MetricMode};
    ///
    /// let policy = BestN::from_metric(
    ///     |step| Some(step.metric("loss")? + step.metric("penalty")?),
    ///     MetricMode::Minimize,
    ///     3,
    /// );
    /// ```
    #[inline]
    pub fn from_metric<F>(metric: F, mode: MetricMode, count: usize) -> BestN<Arc<F>>
    where
        F: Send + Sync + Fn(&StepMetadata) -> Option<f64>,
    {
        BestN { metric: Arc::new(metric), mode, count, keep_checkpoints_without_metrics: true }
    }
}

impl<M> BestN<M> {
    /// Sets whether to keep checkpoints missing the metric. Passing `false` makes them eligible for deletion even when
    /// they record other metrics.
    pub fn with_keep_checkpoints_without_metrics(mut self, keep_checkpoints_without_metrics: bool) -> Self {
        self.keep_checkpoints_without_metrics = keep_checkpoints_without_metrics;
        self
    }

    /// Evaluates each score once and selects the highest ranked checkpoints.
    fn select(&self, checkpoints: &[StepMetadata], metric: impl Fn(&StepMetadata) -> Option<f64>) -> Vec<bool> {
        let mut preserve = vec![false; checkpoints.len()];
        let mut ranked = Vec::new();
        for (index, checkpoint) in checkpoints.iter().enumerate() {
            if let Some(value) = metric(checkpoint) {
                ranked.push((index, value));
            } else {
                preserve[index] = self.keep_checkpoints_without_metrics;
            }
        }

        ranked.sort_unstable_by(|(left_index, left), (right_index, right)| {
            self.mode.compare(*left, *right).then(right_index.cmp(left_index))
        });

        for (index, _) in ranked.into_iter().take(self.count) {
            preserve[index] = true;
        }

        preserve
    }
}

impl PreservationPolicy for BestN {
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        self.select(checkpoints, |checkpoint| checkpoint.metric(&self.metric))
    }
}

impl<F: Send + Sync + Fn(&StepMetadata) -> Option<f64>> PreservationPolicy for BestN<Arc<F>> {
    #[inline]
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
        self.select(checkpoints, self.metric.as_ref())
    }
}

/// [`PreservationPolicy`] that keeps a checkpoint if any of its policies selects it. An empty list selects none,
/// so the checkpointer keeps only the newest checkpoint. Start with [`Self::default`] and append policies with
/// [`Self::with`].
#[derive(Default)]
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

    /// Keeps every multiple of `target_interval_steps` plus the two newest checkpoints for recovery. Use the same
    /// target interval as [`ContinuousCheckpointingPolicy::with_target_interval_steps`] to prioritize those saves.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `target_interval_steps` is zero.
    #[inline]
    pub fn for_continuous_checkpointing(target_interval_steps: u64) -> Result<Self, CheckpointError> {
        Ok(Self::default().with(EveryNSteps::new(target_interval_steps)?).with(LatestN::new(2)))
    }

    /// Appends `policy` after the existing policies.
    #[inline]
    pub fn with<P: 'static + PreservationPolicy>(mut self, policy: P) -> Self {
        self.policies.push(Box::new(policy));
        self
    }
}

impl Debug for AnyPreservationPolicy {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("AnyPreservationPolicy").field("policy_count", &self.policies.len()).finish()
    }
}

impl PreservationPolicy for AnyPreservationPolicy {
    fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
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

/// How a [`Checkpointer`] names steps, chooses when to save and decides what to keep. Configure storage, finalization
/// and coordination between processes in the [`Context`].
pub struct CheckpointerOptions {
    /// Format for both writing and recognizing step directory names.
    step_name_format: StepNameFormat,

    /// Policy that decides which steps to save.
    save_decision_policy: Box<dyn SaveDecisionPolicy>,

    /// Policy that decides which checkpoints to keep.
    preservation_policy: Box<dyn PreservationPolicy>,

    /// Whether a synchronous save can return while the worker removes older checkpoints.
    background_deletion: bool,

    /// Initial [`RootMetadata`] to write if the run has none.
    custom_metadata: Option<serde_json::Value>,

    /// Whether to remove the remnants of interrupted saves at startup.
    cleanup_temporary_directories: bool,

    /// Shared flag that can alert the save policy to an upcoming preemption.
    preemption_signal: Option<PreemptionSignal>,
}

impl CheckpointerOptions {
    /// Uses plain step numbers as directory names. The default [`ContinuousCheckpointingPolicy`] accepts each new step
    /// when no save is running, and [`PreserveAll`] keeps every checkpoint. Startup leaves interrupted saves alone and
    /// writes no root metadata. No preemption signal is attached.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how the checkpointer names and discovers steps. When resuming a run, use the same [`StepNameFormat`] so it
    /// recognizes the existing directories.
    pub fn with_step_name_format(mut self, step_name_format: StepNameFormat) -> Self {
        self.step_name_format = step_name_format;
        self
    }

    /// Chooses which new steps to save. Use [`AnySavePolicy`] to accept a step when any of several policies accepts it.
    pub fn with_save_decision_policy<P: 'static + SaveDecisionPolicy>(mut self, save_decision_policy: P) -> Self {
        self.save_decision_policy = Box::new(save_decision_policy);
        self
    }

    /// Chooses which older checkpoints to keep after each save. The newest step always survives this decision.
    pub fn with_preservation_policy<P: 'static + PreservationPolicy>(mut self, preservation_policy: P) -> Self {
        self.preservation_policy = Box::new(preservation_policy);
        self
    }

    /// Lets a synchronous save return after publication while a worker applies the preservation policy. The next
    /// mutation or load waits for cleanup. Call [`Checkpointer::wait`] or [`Checkpointer::close`] to observe failures.
    /// Background saves always apply the policy on their worker.
    pub fn with_background_deletion(mut self, background_deletion: bool) -> Self {
        self.background_deletion = background_deletion;
        self
    }

    /// Supplies [`RootMetadata`] for the run. The checkpointer writes it at startup only if the file is missing.
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = Some(custom_metadata);
        self
    }

    /// Enables or disables cleanup of interrupted saves at startup. Cleanup removes temporary directories and
    /// unfinalized step directories recognized by [`CheckpointDirectory::temporary_paths`]. Enable it only when no
    /// writer is using those directories.
    pub fn with_cleanup_temporary_directories(mut self, cleanup_temporary_directories: bool) -> Self {
        self.cleanup_temporary_directories = cleanup_temporary_directories;
        self
    }

    /// Reports `preemption_signal` to the save policy through [`SaveDecisionContext::reached_preemption`]. The policy
    /// still decides whether to save. To accept steps during preemption, combine [`PreemptionCheckpointingPolicy`] with
    /// your usual policy in [`AnySavePolicy`].
    pub fn with_preemption_signal(mut self, preemption_signal: PreemptionSignal) -> Self {
        self.preemption_signal = Some(preemption_signal);
        self
    }

    /// Returns the format used to name and discover step directories.
    #[inline]
    pub fn step_name_format(&self) -> &StepNameFormat {
        &self.step_name_format
    }

    /// Returns the policy that decides which steps to save.
    #[inline]
    pub fn save_decision_policy(&self) -> &dyn SaveDecisionPolicy {
        self.save_decision_policy.as_ref()
    }

    /// Returns the policy that decides which checkpoints to keep.
    #[inline]
    pub fn preservation_policy(&self) -> &dyn PreservationPolicy {
        self.preservation_policy.as_ref()
    }

    /// Returns whether synchronous saves can leave retention cleanup to a worker.
    #[inline]
    pub fn background_deletion(&self) -> bool {
        self.background_deletion
    }

    /// Returns the initial metadata to write if the run has none. Use [`Checkpointer::root_metadata`] to read what is
    /// actually stored.
    #[inline]
    pub fn custom_metadata(&self) -> Option<&serde_json::Value> {
        self.custom_metadata.as_ref()
    }

    /// Returns whether startup removes temporary and unfinalized step directories.
    #[inline]
    pub fn cleanup_temporary_directories(&self) -> bool {
        self.cleanup_temporary_directories
    }

    /// Returns the flag that reports an upcoming preemption, if any.
    #[inline]
    pub fn preemption_signal(&self) -> Option<&PreemptionSignal> {
        self.preemption_signal.as_ref()
    }

    /// Completes startup before any participant scans the step directories.
    fn prepare_directory(&self, directory: &FileSystemPath, primary: bool) -> Result<(), CheckpointError> {
        if !directory.is_directory()? {
            directory.create_directory()?;
        }

        if primary {
            if self.cleanup_temporary_directories() {
                directory.cleanup_temporary_paths(self.step_name_format())?;
            }

            if let Some(metadata) = self.custom_metadata()
                && !RootMetadata::path(directory).exists()?
            {
                RootMetadata::new(metadata.clone()).write(directory)?;
            }
        }

        Ok(())
    }
}

impl Debug for CheckpointerOptions {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CheckpointerOptions")
            .field("step_name_format", &self.step_name_format)
            .field("background_deletion", &self.background_deletion)
            .field("cleanup_temporary_directories", &self.cleanup_temporary_directories)
            .field("preemption_signal", &self.preemption_signal)
            .finish_non_exhaustive()
    }
}

impl Default for CheckpointerOptions {
    #[inline]
    fn default() -> Self {
        Self {
            step_name_format: StepNameFormat::new(),
            save_decision_policy: Box::new(ContinuousCheckpointingPolicy::new(None)),
            preservation_policy: Box::new(PreserveAll),
            background_deletion: false,
            custom_metadata: None,
            cleanup_temporary_directories: false,
            preemption_signal: None,
        }
    }
}

/// Manages a sequence of numbered checkpoints in one root directory. The [default handler](Context::handler) determines
/// how to save, load and inspect `state`. With [`Context::without_handler`], you can still save, restore and inspect
/// named entries and manage the step history. See the [module overview](crate::management) for the lifecycle of a save.
///
/// Dropping the checkpointer waits for a pending save or deletion and discards the result. Call [`Self::wait`] or
/// [`Self::close`] first to observe errors. Each background load belongs to its [`AsyncResponse`] and can outlive the
/// checkpointer.
pub struct Checkpointer<H = ParameterizedHandler> {
    /// The worker returns the updated history. Drop it first so it joins before we release the context and policies.
    pending: Option<PendingChange>,

    /// Root of the run, shared by all step directories.
    directory: FileSystemPath,

    /// The checkpointer and its background thread share the same storage and coordination settings.
    context: Arc<Context<H>>,

    /// The worker needs the preservation policy after it publishes a step.
    options: Arc<CheckpointerOptions>,

    /// Checkpoints in increasing step order. Only the last entry can be provisional.
    checkpoints: Vec<StepMetadata>,

    /// A save can prune older steps, so it must let readers finish before any process can remove their files.
    loads: Arc<ActiveLoads>,
}

impl<H> Checkpointer<H> {
    /// Opens the run at `directory`, creating the root if needed. The checkpointer takes ownership of `context` and
    /// `options` and loads the metadata of the finalized steps that match the configured [`StepNameFormat`]. To inspect
    /// just the latest finalized step without creating a directory, use [`StepNameFormat::find_latest`].
    ///
    /// At startup the primary process can remove interrupted saves and write [`RootMetadata`] if the run has none.
    /// Processes sharing a primary must agree on whether to request cleanup or metadata. When either is requested, the
    /// checkpointer checks for a barrier before changing the root. All processes then wait for the primary to finish
    /// before scanning the root. Opening an existing run for reading requires no barrier.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid step name format or a missing barrier when startup
    /// requires synchronization. Returns [`CheckpointError::FileSystem`] for file system failures and propagates errors
    /// from the barrier, [`RootMetadata::write`] and [`PersistedCheckpointMetadata::read`].
    #[inline]
    pub fn new<P: Into<FileSystemPath>>(
        directory: P,
        context: Context<H>,
        options: CheckpointerOptions,
    ) -> Result<Self, CheckpointError> {
        let mut checkpointer = Self::open(directory.into(), context, options)?;
        checkpointer.reload()?;
        Ok(checkpointer)
    }

    /// Prepares the root before the caller loads either the strict history or the readable recovery candidates.
    pub(crate) fn open(
        directory: FileSystemPath,
        context: Context<H>,
        options: CheckpointerOptions,
    ) -> Result<Self, CheckpointError> {
        options.step_name_format().validate()?;

        let multiprocessing = context.multiprocessing_options();
        let synchronize_root = multiprocessing.is_shared()
            && (options.cleanup_temporary_directories() || options.custom_metadata().is_some());
        if synchronize_root {
            multiprocessing.validate_barrier()?;
        }

        let ready = options.prepare_directory(&directory, multiprocessing.is_primary());
        if synchronize_root {
            multiprocessing.agree(&format!("root_ready:{directory}"), ready, directory.context().recorder())?;
        } else {
            ready?;
        }

        Ok(Self {
            pending: None,
            directory,
            context: Arc::new(context),
            options: Arc::new(options),
            checkpoints: Vec::new(),
            loads: Arc::default(),
        })
    }

    /// Returns the root directory of the run.
    #[inline]
    pub fn directory(&self) -> &FileSystemPath {
        &self.directory
    }

    /// Returns the context this checkpointer uses to save and load values.
    #[inline]
    pub fn context(&self) -> &Context<H> {
        &self.context
    }

    /// Returns a shared handle to this checkpointer's context so a worker can keep using it after the call returns.
    #[inline]
    pub(crate) fn shared_context(&self) -> Arc<Context<H>> {
        self.context.clone()
    }

    /// Returns the options of this checkpointer.
    #[inline]
    pub fn options(&self) -> &CheckpointerOptions {
        &self.options
    }

    /// Returns the cached history in increasing step order without waiting for a pending save or deletion. The last
    /// entry can be provisional, and older entries may still appear until [`Self::wait`] collects the worker's result.
    #[inline]
    pub fn checkpoints(&self) -> &[StepMetadata] {
        &self.checkpoints
    }

    /// Returns the cached entry with the largest step number, or [`None`] if the history is empty. A step accepted by
    /// [`Self::save_async`] appears here even before the save finishes.
    #[inline]
    pub fn latest(&self) -> Option<&StepMetadata> {
        self.checkpoints.last()
    }

    /// Returns `true` while the configured [`PreemptionSignal`] is set. When writers propose a shared save, a notice on
    /// any process sets the signal on every process that has one. Without a signal this always returns `false`.
    #[inline]
    pub fn reached_preemption(&self) -> bool {
        self.options.preemption_signal().is_some_and(PreemptionSignal::is_notified)
    }

    /// Returns `true` while a background save is running. A deletion returns `false`. A finished worker may still have
    /// an error to report through [`Self::check_for_errors`] or [`Self::wait`].
    #[inline]
    pub fn is_saving_in_progress(&self) -> bool {
        self.in_progress_step().is_some()
    }

    /// Returns whether `step` exceeds the latest step and the policy accepts it given the cached history. This query
    /// does not wait for pending changes or reserve the step. Even a finished worker can have a provisional entry until
    /// [`Self::wait`] collects its result, so [`Self::save_async`] can reach a different decision.
    ///
    /// This query sees only local time and preemption notices. Every participant must still offer each step to
    /// [`Self::save`] or [`Self::save_async`] so that the primary can make one decision for all participants.
    #[inline]
    pub fn should_save(&self, step: u64) -> bool {
        self.accepted_path(step, false, self.in_progress_step(), self.reached_preemption()).is_some()
    }

    /// Saves `state` at `step` under [`STATE_CHECKPOINTABLE_NAME`] with the [default handler](Context::handler). Like
    /// [`Self::save_checkpointables`], this waits for any pending save or deletion before deciding whether to write.
    ///
    /// Returns `Ok(true)` after publication. With [background deletion](CheckpointerOptions::with_background_deletion)
    /// enabled, call [`Self::wait`] to check whether cleanup succeeded. Returns `Ok(false)` if `step` does not exceed
    /// the latest step or if the policy declines it and [`SaveOptions::force()`] is false.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::save_checkpointables`], including any error from a previous save or deletion.
    pub fn save<S: ?Sized>(&mut self, step: u64, state: &S, options: &SaveOptions) -> Result<bool, CheckpointError>
    where
        H: CheckpointableSaver<S>,
    {
        let context = self.context.clone();
        self.save_checkpointables(
            step,
            &Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), state),
            options,
        )
    }

    /// Saves all named values in `checkpointables` together at `step`. This waits for pending changes before deciding
    /// whether to write. If the step is accepted, the checkpointer waits for background loads before writing.
    ///
    /// Returns `Ok(false)` if `step` is at or below the latest checkpoint. For a larger step, a policy rejection also
    /// returns `Ok(false)` unless [`SaveOptions::with_force`] bypasses the policy. Forcing a save never grants
    /// permission to overwrite a directory. If an interrupted save left the destination behind,
    /// [`SaveOptions::with_overwrite`] allows the writer to remove it before writing the replacement.
    ///
    /// After [`Context::save_checkpointables`] publishes the step, the primary deletes the older checkpoints rejected
    /// by the preservation policy. With [background deletion](CheckpointerOptions::with_background_deletion) enabled,
    /// `Ok(true)` confirms publication. Call [`Self::wait`] for the result of cleanup. Otherwise `Ok(true)` confirms
    /// both.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], [`Context::save_checkpointables`] and
    /// [`PersistedCheckpointMetadata::read`]. Returns [`CheckpointError::ExistingCheckpoint`] if the destination exists
    /// and overwrite is disabled, and [`CheckpointError::FileSystem`] if checking the destination or deleting an older
    /// checkpoint fails.
    ///
    /// A failure after publication can leave the new step in storage. If saving or applying the policy fails, the
    /// checkpointer reloads the history. If that also fails, [`CheckpointError::Recovery`] reports both errors and the
    /// previous history stays in memory.
    #[inline]
    pub fn save_checkpointables(
        &mut self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<bool, CheckpointError> {
        self.save_step(step, options, None, None, |context, path| context.save_entries(path, checkpointables, options))
    }

    /// Lets the policy skip a step while a promotion runs. For an accepted step, the primary calls `before_commit`
    /// after all writers finish. Failed verification prevents publication and pruning.
    pub(crate) fn save_checkpointables_with(
        &mut self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        selected: Option<FileSystemPath>,
        before_commit: impl FnOnce(&FileSystemPath, &mut PersistedCheckpointMetadata) -> Result<(), CheckpointError>,
    ) -> Result<bool, CheckpointError> {
        self.save_step(step, options, self.in_progress_step(), selected, |context, path| {
            context.save_entries_with(path, checkpointables, options, before_commit)
        })
    }

    /// Takes ownership of `state` and `options` and starts saving `step` on a background thread. Returns `Ok(true)`
    /// once the thread starts. The worker owns the state until it finishes. If the step is skipped or startup fails,
    /// the call drops the state without starting a worker.
    ///
    /// If you pass `state.clone()` for arrays on XLA devices, Ryft skips buffer donation for arrays the worker still
    /// shares. Call [`Self::wait`] before the next step if you need to limit peak device memory usage.
    ///
    /// Returns `Ok(false)` if `step` does not exceed the latest step or if the policy declines it and
    /// [`SaveOptions::force()`] is false. The primary can decline a step while the previous save runs. If it accepts,
    /// all writers wait for that save to finish. Shared writers need a barrier that supports concurrent exchanges
    /// on different keys.
    ///
    /// [`Self::checkpoints`] and [`Self::latest`] include a provisional entry immediately. The worker waits for any
    /// background loads, saves the state and applies the preservation policy. Call [`Self::wait`] to collect the
    /// resulting history and any error. Even after a failure, the new checkpoint may already be visible in storage.
    ///
    /// # Errors
    ///
    /// Propagates errors from the previous worker when collecting its result. Returns
    /// [`CheckpointError::ExistingCheckpoint`] if the destination exists and [`SaveOptions::overwrite()`] is false, or
    /// [`CheckpointError::FileSystem`] if checking the destination or starting the thread fails. Errors from the new
    /// worker surface when the checkpointer joins it.
    #[inline]
    pub fn save_async<S>(&mut self, step: u64, state: S, options: SaveOptions) -> Result<bool, CheckpointError>
    where
        H: 'static + Send + Sync + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        self.save_async_with(step, options, || Ok(state))
    }

    /// Prepares owned state on the calling thread only after the policy accepts the step, the previous worker succeeds
    /// and the destination check passes. Use this to clone training state or stage device arrays only when needed.
    /// The closure can borrow the live state. Only its result moves to the worker.
    ///
    /// All shared writers must call this function or [`Self::save_async`] for the same step. A preparation error
    /// prevents every writer from starting. As with [`Self::save_async`], call [`Self::wait`] to collect the result.
    ///
    /// # Errors
    ///
    /// Propagates errors from `prepare`, coordination and worker startup as well as the errors of [`Self::save_async`].
    pub fn save_async_with<S>(
        &mut self,
        step: u64,
        options: SaveOptions,
        prepare: impl FnOnce() -> Result<S, CheckpointError>,
    ) -> Result<bool, CheckpointError>
    where
        H: 'static + Send + Sync + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        let context = self.shared_context();
        self.start_save(
            step,
            options,
            None,
            |_| prepare(),
            move |state, path, options| {
                let entries = Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), &state);
                context.save_entries(path, &entries, options)
            },
        )
    }

    /// Moves the named values and their handlers to one worker. The same decisions, provisional history and reader
    /// protection apply as for [`Self::save_async`]. Use [`Self::save_checkpointables`] to borrow entries instead.
    ///
    /// # Errors
    ///
    /// Propagates errors from the previous worker, the shared save decision or starting the new worker. Call
    /// [`Self::wait`] to collect errors from validation, publication and retention.
    #[inline]
    pub fn save_checkpointables_async(
        &mut self,
        step: u64,
        checkpointables: OwnedCheckpointables,
        options: SaveOptions,
    ) -> Result<bool, CheckpointError> {
        self.save_checkpointables_async_with(step, options, || Ok(checkpointables))
    }

    /// Prepares named values on the calling thread only after the policy accepts the step, the previous worker succeeds
    /// and the destination check passes. Use this to copy device arrays to host memory for a model and to record the
    /// position of its data loader in the same checkpoint. The closure can borrow the live values. Only the
    /// [`OwnedCheckpointables`] that it returns move to the worker.
    ///
    /// All shared writers must call this function or [`Self::save_checkpointables_async`] for the same step. A
    /// preparation error prevents every writer from starting. As with [`Self::save_checkpointables_async`], call
    /// [`Self::wait`] to collect the result.
    ///
    /// # Errors
    ///
    /// Propagates errors from `prepare`, coordination and worker startup as well as the errors of
    /// [`Self::save_checkpointables_async`].
    #[inline]
    pub fn save_checkpointables_async_with(
        &mut self,
        step: u64,
        options: SaveOptions,
        prepare: impl FnOnce() -> Result<OwnedCheckpointables, CheckpointError>,
    ) -> Result<bool, CheckpointError> {
        let context = self.context.without_default_handler();
        self.start_save(
            step,
            options,
            None,
            |_| prepare(),
            move |checkpointables, path, options| context.save_entries(path, &checkpointables.borrow(), options),
        )
    }

    /// Requests cancellation of the pending save of `step`. A different step, deletion or save that has crossed its
    /// commit point returns [`Cancellation::TooLate`]. Call [`Self::wait`] for the final result, including any error
    /// while removing the unpublished checkpoint.
    #[inline]
    pub fn cancel(&self, step: u64) -> Cancellation {
        match &self.pending {
            Some(pending) if pending.save_step == Some(step) => pending.worker.cancel(),
            _ => Cancellation::TooLate,
        }
    }

    /// Waits for a pending save or deletion and replaces the cached history with the worker's results. With no
    /// pending change this returns `Ok(())` immediately.
    ///
    /// If the worker failed, the checkpointer reloads the history from storage. For example, a failure while deleting
    /// an older step can leave the new checkpoint finalized. If reloading also fails, the checkpointer discards any
    /// provisional step and keeps the rest of the cached history.
    ///
    /// # Errors
    ///
    /// Reports the worker's error once, or [`CheckpointError::WorkerPanicked`] if the worker panicked. If reloading
    /// also fails, [`CheckpointError::Recovery`] reports both errors.
    pub fn wait(&mut self) -> Result<(), CheckpointError> {
        let Some(mut pending) = self.pending.take() else {
            return Ok(());
        };

        match pending.worker.join() {
            Ok(checkpoints) => {
                self.checkpoints = checkpoints;
                Ok(())
            }
            Err(error) => {
                if pending.save_step.is_some() {
                    self.checkpoints.pop();
                }
                Err(error.with_recovery(self.reload()))
            }
        }
    }

    /// Collects a finished save or deletion as [`Self::wait`] would. Returns `Ok(())` immediately if no change is
    /// pending or the worker is still running. A running worker can still fail after this check.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], including [`CheckpointError::WorkerPanicked`] if the worker panicked and
    /// [`CheckpointError::Recovery`] if reloading also failed.
    #[inline]
    pub fn check_for_errors(&mut self) -> Result<(), CheckpointError> {
        if self.pending.as_ref().is_some_and(|pending| pending.worker.is_finished()) {
            self.wait()?;
        }
        Ok(())
    }

    /// Waits for pending changes, then restores `state` at `step` with [`Context::load`]. Pass [`None`] for the latest
    /// checkpoint. The handler determines `input` and the result. For example, pass `()` to
    /// [`JsonHandler`](crate::JsonHandler) or a structure of array types to [`ParameterizedHandler`].
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if the requested step is absent, the history is empty or the
    /// checkpoint lacks the state. Propagates errors from [`Self::wait`] and [`Context::load`].
    pub fn load<Input>(&mut self, step: Option<u64>, input: Input) -> Result<H::Output, CheckpointError>
    where
        H: CheckpointableLoader<Input>,
    {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Load, step, |operation_context| {
            load_checkpointable(
                self.load_path(step, operation_context)?,
                STATE_CHECKPOINTABLE_NAME,
                context.handler(),
                input,
            )
        })
    }

    /// Waits for pending changes and selects `step` before starting a background [`Context::load`]. Pass [`None`] to
    /// select the latest checkpoint at that point. The worker takes ownership of `input`. Use [`Self::load`] to restore
    /// into a borrowed object.
    ///
    /// Call [`AsyncResponse::result`] to collect the state or a read error. [`Self::wait`] collects only saves and
    /// deletions. Loads can run together. Saves, deletions and [generation cleanup](Self::cleanup_generations) wait
    /// for the workers to finish reading. You can collect their results later.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`]. Returns [`CheckpointError::MissingCheckpoint`] if the requested step is
    /// absent or the history is empty, or [`CheckpointError::FileSystem`] if the thread cannot start. The response
    /// reports errors from [`Context::load`].
    #[inline]
    pub fn load_async<Input>(
        &mut self,
        step: Option<u64>,
        input: Input,
    ) -> Result<AsyncResponse<H::Output>, CheckpointError>
    where
        H: 'static + Send + Sync + CheckpointableLoader<Input>,
        Input: 'static + Send,
        H::Output: 'static + Send,
    {
        let context = self.context.clone();
        self.start_load(step, move |path| {
            load_checkpointable(path, STATE_CHECKPOINTABLE_NAME, context.handler(), input)
        })
    }

    /// Waits for pending changes, then uses [`load_checkpointable`] to restore only `name` at `step`. Pass [`None`] for
    /// the latest checkpoint. The `handler` interprets `input` and determines the result type.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step, an empty history or a missing `name`.
    /// Propagates errors from [`Self::wait`] and [`load_checkpointable`].
    #[inline]
    pub fn load_checkpointable<Input, L: CheckpointableLoader<Input>>(
        &mut self,
        step: Option<u64>,
        name: &str,
        handler: &L,
        input: Input,
    ) -> Result<L::Output, CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Load, step, |operation_context| {
            load_checkpointable(self.load_path(step, operation_context)?, name, handler, input)
        })
    }

    /// Loads a [group of requests](CheckpointableLoads) from one step. With `None`, the whole group uses the same
    /// latest checkpoint. Pass `()` to check the selected checkpoint's metadata without loading any entries.
    /// [`Context::load_checkpointables`] checks every name before a handler can modify a borrowed object.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], step selection and [`Context::load_checkpointables`].
    #[inline]
    pub fn load_checkpointables<R: CheckpointableLoads>(
        &mut self,
        step: Option<u64>,
        requests: R,
    ) -> Result<R::Output, CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Load, step, |operation_context| {
            requests.load_entries(&self.load_path(step, operation_context)?)
        })
    }

    /// Selects a step and moves all requests to one background reader. The checkpointer keeps the selected step
    /// available until the worker finishes. Use [`Self::load_checkpointables`] to restore into borrowed objects.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], step selection and thread creation. [`AsyncResponse::result`] reports
    /// errors from [`Context::load_checkpointables`].
    #[inline]
    pub fn load_checkpointables_async<R: 'static + Send + CheckpointableLoads>(
        &mut self,
        step: Option<u64>,
        requests: R,
    ) -> Result<AsyncResponse<R::Output>, CheckpointError>
    where
        R::Output: 'static + Send,
    {
        self.start_load(step, move |path| requests.load_entries(&path))
    }

    /// Waits for pending changes, then inspects `state` at `step` with the [default handler](Context::handler). For
    /// example, [`ParameterizedHandler`] reports the storage format and each parameter's path, shape and data type. Use
    /// [`Self::checkpointable_metadata`] to supply an inspector for any named entry.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` or its `state` entry is missing. Propagates errors from
    /// [`Self::wait`] and [`Context::state_metadata`], including [`CheckpointError::UnfinalizedCheckpoint`] if the
    /// cached step is no longer finalized.
    #[inline]
    pub fn state_metadata(&mut self, step: u64) -> Result<StepMetadata<H::Metadata>, CheckpointError>
    where
        H: CheckpointableInspector,
    {
        self.inspect_step(step, |context, path| {
            checkpointable_metadata(path, STATE_CHECKPOINTABLE_NAME, context.handler())
        })
    }

    /// Waits for pending changes, then inspects `name` at `step` with the supplied `handler`. You can inspect any entry
    /// this way, even if the context has no default handler. To list the available names, use
    /// [`Self::checkpointables_metadata`].
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` or `name` is missing. Propagates errors from
    /// [`Self::wait`] and [`checkpointable_metadata`], including an invalid name or an unfinished checkpoint.
    #[inline]
    pub fn checkpointable_metadata<I: CheckpointableInspector>(
        &mut self,
        step: u64,
        name: &str,
        handler: &I,
    ) -> Result<StepMetadata<I::Metadata>, CheckpointError> {
        self.inspect_step(step, |_, path| checkpointable_metadata(path, name, handler))
    }

    /// Waits for pending changes, then calls [`checkpointables_metadata`] on the directory for `step`. The result
    /// includes the step number and maps each saved name to its handler without loading the saved values.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent and
    /// [`CheckpointError::UnfinalizedCheckpoint`] if the cached step is no longer finalized. Propagates errors from
    /// [`Self::wait`] and [`PersistedCheckpointMetadata::read`].
    #[inline]
    pub fn checkpointables_metadata(
        &mut self,
        step: u64,
    ) -> Result<StepMetadata<BTreeMap<String, String>>, CheckpointError> {
        self.inspect_step(step, |_, path| checkpointables_metadata(path))
    }

    /// Waits for pending changes and inspects a [tuple of named entries](CheckpointableInspections) from the same
    /// version of `step`. The result contains the step metadata and each inspector's output in request order.
    /// Pass `()` to read just the step metadata.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent. Propagates errors from [`Self::wait`]
    /// and [`Context::inspect_checkpointables`].
    #[inline]
    pub fn inspect_checkpointables<R: CheckpointableInspections>(
        &mut self,
        step: u64,
        requests: R,
    ) -> Result<StepMetadata<R::Output>, CheckpointError> {
        self.inspect_step(step, |_, path| requests.inspect_entries(path))
    }

    /// Reads the run's [`RootMetadata`] without waiting for a pending step. Returns [`None`] if the file is absent.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if checking for the file fails and propagates errors from
    /// [`RootMetadata::read`].
    #[inline]
    pub fn root_metadata(&self) -> Result<Option<RootMetadata>, CheckpointError> {
        self.context.measure(CheckpointOperation::Load, None, |operation| {
            let directory = self.directory.clone().with_context(operation);
            if RootMetadata::path(&directory).exists()? { RootMetadata::read(&directory).map(Some) } else { Ok(None) }
        })
    }

    /// Waits for pending changes and background loads, then removes `step` with [`Context::delete`]. Processes that
    /// save together wait for one another before deletion and before reusing the step.
    ///
    /// If removal or the final barrier fails, the checkpointer reloads the history to see whether the checkpoint is
    /// still published. An interrupted deletion can leave an unfinalized directory behind. See
    /// [`Self::save_checkpointables`] for the overwrite rules.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent or [`CheckpointError::InvalidArgument`] if
    /// processes share a primary without a barrier. Propagates errors from [`Self::wait`], [`Context::delete`] and the
    /// barriers. If reloading also fails, [`CheckpointError::Recovery`] reports both errors.
    pub fn delete(&mut self, step: u64) -> Result<(), CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Delete, Some(step), |operation_context| {
            let path = self.checkpoint_path(Some(step))?.with_context(operation_context);
            self.loads.wait();
            if let Err(error) = delete_step(&context, &path) {
                return Err(error.with_recovery(self.reload()));
            }

            self.checkpoints.retain(|checkpoint| checkpoint.step() != step);
            Ok(())
        })
    }

    /// Starts deleting `step` once pending changes finish. The worker waits for existing readers. New
    /// loads and mutations wait for the worker. The cached history reflects the deletion after [`Self::wait`].
    /// Coordinate readers using another checkpointer separately.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step or [`CheckpointError::FileSystem`] if the
    /// worker cannot start. Propagates errors from [`Self::wait`]. The next wait reports any error from
    /// [`Self::delete`].
    pub fn delete_async(&mut self, step: u64) -> Result<(), CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Delete, Some(step), |operation_context| {
            let path = self.checkpoint_path(Some(step))?;
            let context = context.without_default_handler();
            self.start_deletion(operation_context, move |checkpoints, operation_context| {
                delete_step(&context, &path.with_context(operation_context))?;
                checkpoints.retain(|checkpoint| checkpoint.step() != step);
                Ok(())
            })
        })
    }

    /// Reclaims old versions of `step` after an [in-place edit](Context::begin_edit). This checkpointer waits for
    /// pending changes and all its background loads. Before calling this function, ensure that independent readers and
    /// editors have finished. All processes sharing the checkpoint must participate.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent. Propagates errors from [`Self::wait`] and
    /// [`Context::cleanup_generations`].
    pub fn cleanup_generations(&mut self, step: u64) -> Result<(), CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        self.loads.wait();
        self.context.cleanup_generations(path)
    }

    /// Waits for pending changes and scans the root directory for finalized checkpoints. Use this to see steps
    /// another process added or removed. The scan skips unfinalized directories and names outside the configured
    /// [`StepNameFormat`]. It replaces the cached history only after reading all matching steps successfully.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`]. Returns [`CheckpointError::FileSystem`] if listing the root or inspecting
    /// a step fails. If a finalized checkpoint has unreadable or invalid metadata,
    /// [`PersistedCheckpointMetadata::read`] reports the error.
    #[inline]
    pub fn reload(&mut self) -> Result<(), CheckpointError> {
        self.wait()?;
        self.checkpoints = self.options.step_name_format().history(&self.directory)?;
        Ok(())
    }

    /// Leaves a corrupt record out of the policy history. Report it if recovery cannot find any usable copy.
    /// A listing or storage failure still prevents a reliable scan.
    pub(crate) fn reload_for_recovery(&mut self) -> Result<Option<CheckpointError>, CheckpointError> {
        self.wait()?;
        let mut invalid = None;
        let mut checkpoints = Vec::new();
        for entry in self.options.step_name_format().history_entries(&self.directory)? {
            match entry {
                Ok(step) => checkpoints.push(step),
                Err(error @ CheckpointError::InvalidFile { .. }) => invalid = Some(error),
                Err(error) => return Err(error),
            }
        }
        self.checkpoints = checkpoints;
        Ok(invalid)
    }

    /// Consumes the checkpointer and waits for pending changes. Call this at the end of a run to observe a final error
    /// that dropping the checkpointer would discard.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`].
    #[inline]
    pub fn close(mut self) -> Result<(), CheckpointError> {
        self.wait()
    }

    /// Publishes a step synchronously and updates the cached history only after all writers agree.
    fn save_step(
        &mut self,
        step: u64,
        options: &SaveOptions,
        in_progress_step: Option<u64>,
        selected: Option<FileSystemPath>,
        save: impl FnOnce(&Context<H>, FileSystemPath) -> Result<(), CheckpointError>,
    ) -> Result<bool, CheckpointError> {
        let context = self.shared_context();
        context.measure(CheckpointOperation::Save, Some(step), |operation_context| {
            let Some(path) =
                self.prepare_save(step, options, in_progress_step, selected, operation_context.recorder())?
            else {
                return Ok(false);
            };

            self.loads.wait();
            let processes = context.multiprocessing_options();
            let previous_count = self.checkpoints.len();
            let result = save(&context, path.clone().with_context(operation_context)).and_then(|()| {
                self.checkpoints.push(saved_step(step, path, processes, operation_context)?);
                if self.options.background_deletion() && previous_count > 0 {
                    let options = self.options.clone();
                    let processes = processes.clone();
                    self.start_deletion(operation_context, move |checkpoints, operation_context| {
                        prune(checkpoints, options.preservation_policy(), &processes, operation_context)
                    })
                } else {
                    prune(&mut self.checkpoints, self.options.preservation_policy(), processes, operation_context)
                }
            });

            // Publication may have succeeded even when a later barrier or deletion failed.
            if let Err(error) = result {
                self.checkpoints.truncate(previous_count);
                return Err(error.with_recovery(self.reload()));
            }

            Ok(true)
        })
    }

    /// Shares the decision, reader tracking and publication lifecycle between background saves.
    pub(crate) fn start_save<T: Send + 'static>(
        &mut self,
        step: u64,
        options: SaveOptions,
        selected: Option<FileSystemPath>,
        prepare: impl FnOnce(&FileSystemPath) -> Result<T, CheckpointError>,
        save: impl 'static + Send + FnOnce(T, FileSystemPath, &SaveOptions) -> Result<(), CheckpointError>,
    ) -> Result<bool, CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Save, Some(step), |operation_context| {
            let in_progress = self.in_progress_step();
            let Some(path) = self.prepare_save(step, &options, in_progress, selected, operation_context.recorder())?
            else {
                return Ok(false);
            };

            let state = prepare(&path.clone().with_context(operation_context));
            let provisional = StepMetadata::new(step, path.clone(), timestamp_nanoseconds())
                .with_custom_metadata(options.custom_metadata().clone())
                .with_metrics(options.metrics().cloned());

            let mut checkpoints = Vec::with_capacity(self.checkpoints.len() + 1);
            checkpoints.extend_from_slice(&self.checkpoints);

            let processes = context.multiprocessing_options().clone();
            let policies = self.options.clone();
            let loads = self.loads.clone();
            let worker = Worker::spawn_coordinated(
                "ryft-checkpointer-save",
                &self.directory,
                operation_context,
                context.multiprocessing_options(),
                state.map(|state| {
                    move |operation_context: &TransferContext| {
                        loads.wait();
                        save(state, path.clone().with_context(operation_context), &options)?;
                        checkpoints.push(saved_step(step, path, &processes, operation_context)?);
                        prune(&mut checkpoints, policies.preservation_policy(), &processes, operation_context)?;
                        Ok(checkpoints)
                    }
                }),
            )?;

            self.checkpoints.push(provisional);
            self.pending = Some(PendingChange { save_step: Some(step), worker });

            Ok(true)
        })
    }

    /// Registers the reader after joining earlier mutations and before handing its path to the worker.
    fn start_load<T: 'static + Send>(
        &mut self,
        step: Option<u64>,
        load: impl 'static + Send + FnOnce(FileSystemPath) -> Result<T, CheckpointError>,
    ) -> Result<AsyncResponse<T>, CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Load, step, |operation_context| {
            let path = self.load_path(step, operation_context)?;
            self.loads.spawn(path, operation_context, load)
        })
    }

    /// Runs explicit deletion or retention on a snapshot that cannot change until this worker is joined.
    fn start_deletion<F>(&mut self, context: &TransferContext, remove: F) -> Result<(), CheckpointError>
    where
        F: 'static + Send + FnOnce(&mut Vec<StepMetadata>, &TransferContext) -> Result<(), CheckpointError>,
    {
        let mut checkpoints = self.checkpoints.clone();
        let loads = self.loads.clone();
        let worker = Worker::spawn("ryft-checkpointer-delete", &self.directory, context, move |context| {
            loads.wait();
            remove(&mut checkpoints, context)?;
            Ok(checkpoints)
        })?;
        self.pending = Some(PendingChange { save_step: None, worker });
        Ok(())
    }

    /// Returns the provisional step while its worker is running.
    pub(crate) fn in_progress_step(&self) -> Option<u64> {
        self.pending.as_ref().filter(|pending| !pending.worker.is_finished())?.save_step
    }

    /// Returns the destination if the step is new and the policy accepts it. Forcing bypasses only the policy.
    fn accepted_path(
        &self,
        step: u64,
        force: bool,
        in_progress_step: Option<u64>,
        preempted: bool,
    ) -> Option<FileSystemPath> {
        if self.latest().is_some_and(|latest| step <= latest.step()) {
            return None;
        }

        let path = self.directory.join(self.options.step_name_format().render_name(step));
        if !force {
            let proposed = StepMetadata::new(step, path.clone(), timestamp_nanoseconds());
            let context = SaveDecisionContext::new()
                .with_in_progress_step(in_progress_step)
                .with_reached_preemption(preempted);
            if !self.options.save_decision_policy().should_save(&proposed, &self.checkpoints, &context) {
                return None;
            }
        }

        Some(path)
    }

    /// Collects the previous worker and checks the destination. Callers that observed a running worker can ask the
    /// policy to skip this step without waiting.
    fn prepare_save(
        &mut self,
        step: u64,
        options: &SaveOptions,
        in_progress_step: Option<u64>,
        selected: Option<FileSystemPath>,
        recorder: &StatisticsRecorder,
    ) -> Result<Option<FileSystemPath>, CheckpointError> {
        // Reuse the path chosen before local replication. A clock, preemption signal or stateful policy may have
        // changed since then. The normal destination check still applies.
        let path = match selected {
            Some(path) => Some(path),
            None => self.decide_save(step, options, in_progress_step, recorder)?,
        };
        let Some(path) = path else {
            recorder.skip();
            return Ok(None);
        };

        // A peer may have collected its worker earlier. Include any remaining failure in the destination vote so that
        // no writer starts the accepted save alone.
        let context = self.shared_context();
        let processes = context.multiprocessing_options();
        let available = self.wait().and_then(|()| {
            if !options.overwrite() && processes.is_primary() && path.exists()? {
                return Err(CheckpointError::ExistingCheckpoint { path: path.to_string() });
            }
            Ok(())
        });

        if processes.is_shared() {
            processes.agree(&format!("destination:{path}"), available, recorder)?;
        } else {
            available?;
        }

        Ok(Some(path))
    }

    /// Makes one policy decision for the whole group. A multi-tier writer can decide before replication so it knows
    /// whether it must keep borrowing the state for a possible direct durable save. Collect completed history
    /// whenever the policy sees no save in progress.
    pub(crate) fn decide_save(
        &mut self,
        step: u64,
        options: &SaveOptions,
        in_progress_step: Option<u64>,
        recorder: &StatisticsRecorder,
    ) -> Result<Option<FileSystemPath>, CheckpointError> {
        if self.context.multiprocessing_options().is_shared() {
            self.shared_decision(step, options, in_progress_step, recorder)
        } else {
            if in_progress_step.is_none() {
                self.wait()?;
            }
            Ok(self.accepted_path(step, options.force(), in_progress_step, self.reached_preemption()))
        }
    }

    /// Combines notices before the primary consults its clock and policy. The key excludes the step so writers
    /// proposing different steps can report the disagreement without waiting for a timeout.
    fn shared_decision(
        &mut self,
        step: u64,
        options: &SaveOptions,
        in_progress_step: Option<u64>,
        recorder: &StatisticsRecorder,
    ) -> Result<Option<FileSystemPath>, CheckpointError> {
        let context = self.shared_context();
        let processes = context.multiprocessing_options();
        let name = self.options.step_name_format().render_name(step);
        let mut proposal = serde_json::to_vec(&(step, &name, options.force(), options.overwrite())).unwrap();
        let settings = proposal.len();
        let running = processes.is_primary() && in_progress_step.is_some();
        proposal.extend([self.reached_preemption(), self.pending.is_some(), running].map(u8::from));
        let proposals = processes.exchange(&format!("propose:{}", self.directory), &proposal, recorder)?;
        let mut preempted = false;
        let mut pending = false;
        let mut busy = false;
        for other in proposals {
            let Some([notice, outstanding, saving]) = other.strip_prefix(&proposal[..settings]) else {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("writers disagree on the proposed step or save options for `{}`", self.directory),
                });
            };
            preempted |= *notice != 0;
            pending |= *outstanding != 0;
            busy |= *saving != 0;
        }

        // Only the primary reports a running save. If it needs committed history, collect every outstanding result
        // together, including errors from a peer whose worker finished later.
        if pending && !busy {
            processes.agree(&format!("previous:{}", self.directory), self.wait(), recorder)?;
        }

        if preempted && let Some(signal) = self.options.preemption_signal() {
            signal.notify();
        }

        let accepted =
            processes.is_primary() && self.accepted_path(step, options.force(), in_progress_step, preempted).is_some();
        let key = format!("decision:{}", self.directory);
        let decisions = processes.exchange(&key, &[u8::from(accepted)], recorder)?;
        match decisions[processes.primary_participant_index()].as_slice() {
            [0] => Ok(None),
            [1] => Ok(Some(self.directory.join(name))),
            _ => Err(CheckpointError::Barrier { key, message: "invalid save decision from the primary".to_string() }),
        }
    }

    /// Measures one inspection, including every requested entry and the step lookup, as a single load.
    fn inspect_step<M>(
        &mut self,
        step: u64,
        inspect: impl FnOnce(&Context<H>, FileSystemPath) -> Result<CheckpointMetadata<M>, CheckpointError>,
    ) -> Result<StepMetadata<M>, CheckpointError> {
        let context = self.shared_context();
        context.measure(CheckpointOperation::Load, Some(step), |operation| {
            let path = self.load_path(Some(step), operation)?;
            Ok(StepMetadata { step, checkpoint: inspect(&context, path)? })
        })
    }

    /// Pins the whole load to one step and records the selected step even when the caller requested the latest.
    fn load_path(&mut self, step: Option<u64>, context: &TransferContext) -> Result<FileSystemPath, CheckpointError> {
        let path = self.checkpoint_path(step)?;
        if step.is_none() {
            context.recorder().set_step(self.latest().unwrap().step());
        }
        Ok(path.with_context(context))
    }

    /// Waits for pending changes, then looks up `step` in the cached history. [`None`] selects the largest step.
    /// Returns [`CheckpointError::MissingCheckpoint`] when there is no matching entry.
    fn checkpoint_path(&mut self, step: Option<u64>) -> Result<FileSystemPath, CheckpointError> {
        self.wait()?;
        let checkpoint = match step {
            Some(step) => self
                .checkpoints
                .binary_search_by_key(&step, StepMetadata::step)
                .map(|index| &self.checkpoints[index])
                .map_err(|_| CheckpointError::MissingCheckpoint {
                    message: format!("step {} has no checkpoint in `{}`", step, self.directory),
                })?,
            None => self.latest().ok_or_else(|| CheckpointError::MissingCheckpoint {
                message: format!("`{}` holds no checkpoint", self.directory),
            })?,
        };
        Ok(checkpoint.path().clone())
    }
}

impl<H: ParameterHandler> Checkpointer<ParameterizedHandler<H>> {
    /// Restores the parameters of `name` at `step` by their original [paths](ParameterPath), shapes and data types.
    /// Pass [`None`] for the latest checkpoint and [`STATE_CHECKPOINTABLE_NAME`] for the entry saved by [`Self::save`].
    /// The [parameter handler](ParameterizedHandler::parameter_handler) determines where the arrays are placed.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step or an empty history. Propagates errors from
    /// [`Self::wait`] and [`Context::load_parameters`].
    #[inline]
    pub fn load_parameters(
        &mut self,
        step: Option<u64>,
        name: &str,
    ) -> Result<BTreeMap<ParameterPath, H::Parameter>, CheckpointError> {
        let context = self.context.clone();
        context.measure(CheckpointOperation::Load, step, |operation_context| {
            context.load_parameters_at(self.load_path(step, operation_context)?, name)
        })
    }
}

#[cfg(feature = "xla")]
impl Checkpointer<ParameterizedHandler<XlaArrayHandler>> {
    /// Waits for pending changes, then restores `state` at `step` with [`Context::load_and_broadcast`]. Pass [`None`]
    /// for the latest checkpoint. All participants must select the same checkpoint and request the same `structure`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step or an empty history
    /// and [`CheckpointError::InvalidArgument`] if participants select different checkpoints.
    /// Propagates errors from [`Self::wait`], coordination and [`Context::load_and_broadcast`].
    #[inline]
    pub fn load_and_broadcast<S: Parameterized<ArrayType>>(
        &mut self,
        step: Option<u64>,
        structure: S,
    ) -> Result<S::To<XlaArray>, CheckpointError>
    where
        S::Family: ParameterizedFamily<XlaArray>,
    {
        self.load_checkpointables_and_broadcast(step, self.context().state_loads(structure))
    }

    /// Waits for pending changes and agrees on `step` before running [`Self::load_and_broadcast`] on a worker.
    /// Pass [`None`] for the latest checkpoint. As with [`Self::load_async`], saves and deletions wait for the reader.
    /// Call [`AsyncResponse::result`] on every participant before reusing the attempt.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Self::wait`], step selection or worker startup. The response reports errors from
    /// [`Context::load_and_broadcast`].
    pub fn load_and_broadcast_async<S: 'static + Send + Parameterized<ArrayType>>(
        &mut self,
        step: Option<u64>,
        structure: S,
    ) -> Result<AsyncResponse<S::To<XlaArray>>, CheckpointError>
    where
        S::Family: ParameterizedFamily<XlaArray>,
        S::To<XlaArray>: 'static + Send,
    {
        self.load_checkpointables_and_broadcast_async(step, self.context().state_loads(structure))
    }
}

#[cfg(feature = "xla")]
impl<H> Checkpointer<H> {
    /// Restores [named entries](CheckpointableLoads) at a step with [`Context::load_checkpointables_and_broadcast`].
    /// Pass [`None`] for the latest step. Participants wait for pending changes and agree on the selected checkpoint
    /// before loading any entries. Supply the same requests in the same order on every participant.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step or an empty history and
    /// [`CheckpointError::InvalidArgument`] if participants select different checkpoints. Propagates errors from
    /// [`Self::wait`], coordination and [`Context::load_checkpointables_and_broadcast`].
    #[inline]
    pub fn load_checkpointables_and_broadcast<R: CheckpointableLoads>(
        &mut self,
        step: Option<u64>,
        requests: R,
    ) -> Result<R::Output, CheckpointError> {
        let context = self.shared_context();
        context.measure(CheckpointOperation::Load, step, |operation| {
            let path = self.broadcast_path(step, operation)?;
            context.multiprocessing_options().broadcast(path, requests)
        })
    }

    /// Selects a step as in [`Self::load_checkpointables_and_broadcast`] and moves the requests to a worker. Saves
    /// and deletions wait for it. Call [`AsyncResponse::result`] on every participant before reusing the attempt.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Self::wait`], step selection or worker startup. The response reports errors from
    /// [`Context::load_checkpointables_and_broadcast`].
    pub fn load_checkpointables_and_broadcast_async<R: 'static + Send + CheckpointableLoads>(
        &mut self,
        step: Option<u64>,
        requests: R,
    ) -> Result<AsyncResponse<R::Output>, CheckpointError>
    where
        R::Output: 'static + Send,
    {
        let context = self.shared_context();
        context.measure(CheckpointOperation::Load, step, |operation| {
            let path = self.broadcast_path(step, operation)?;
            let processes = context.multiprocessing_options();
            let participants = processes.clone();
            let response = self.loads.spawn(path, operation, move |path| participants.broadcast(path, requests));

            // If startup failed, join the first agreement in place of the missing worker.
            if response.is_err() && processes.is_shared() {
                processes.agree("restore", response, operation.recorder())
            } else {
                response
            }
        })
    }

    /// Resolves the step on every participant before any of them starts reading. Keep the keys independent of the
    /// selected path so that participants with different histories can report the disagreement without timing out.
    fn broadcast_path(
        &mut self,
        step: Option<u64>,
        operation: &TransferContext,
    ) -> Result<FileSystemPath, CheckpointError> {
        let path = self.load_path(step, operation);
        let processes = self.context.multiprocessing_options();
        if !processes.is_shared() {
            return path;
        }

        let path = processes.agree("restore-history", path, operation.recorder())?;
        let selected = path.to_string();
        let paths = processes.exchange("restore-step", selected.as_bytes(), operation.recorder())?;
        if paths.iter().any(|other| other != selected.as_bytes()) {
            return Err(CheckpointError::InvalidArgument {
                message: "participants selected different checkpoints".to_string(),
            });
        }

        Ok(path)
    }
}

impl<H> Debug for Checkpointer<H> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Checkpointer")
            .field("directory", &self.directory)
            .field("checkpoint_count", &self.checkpoints.len())
            .field("latest_step", &self.latest().map(StepMetadata::step))
            .field("pending", &self.pending.is_some())
            .finish_non_exhaustive()
    }
}

/// A single worker serializes changes to the directory. Only a save adds a provisional step to the caller's history.
struct PendingChange {
    /// The step eligible for cancellation, or `None` for a deletion.
    save_step: Option<u64>,

    /// Updated history after publication and cleanup.
    worker: Worker<Vec<StepMetadata>>,
}

/// Counts readers on this process. Each process waits before entering the save or deletion barriers so the primary
/// cannot remove files that another process is still reading.
#[derive(Default)]
struct ActiveLoads {
    /// Number of loads that may still access storage, including workers that have yet to start.
    count: Mutex<usize>,

    /// Wakes the writer when the last load finishes.
    finished: Condvar,
}

impl ActiveLoads {
    /// Starts a load that protects its checkpoint from deletion until the worker returns or unwinds.
    fn spawn<T: 'static + Send>(
        self: &Arc<Self>,
        path: FileSystemPath,
        context: &TransferContext,
        load: impl 'static + Send + FnOnce(FileSystemPath) -> Result<T, CheckpointError>,
    ) -> Result<AsyncResponse<T>, CheckpointError> {
        let reader = self.start();
        AsyncResponse::spawn("ryft-checkpointer-load", &path.to_string(), context, move |_| {
            // Keep the reader registered for the entire load, even if the caller drops the response.
            let _reader = reader;
            load(path)
        })
    }

    /// Registers a reader before spawning the worker so a subsequent save cannot overtake it.
    fn start(self: &Arc<Self>) -> ActiveLoad {
        *self.count.lock().expect("the active load count lock was poisoned") += 1;
        ActiveLoad(self.clone())
    }

    /// Waits for all readers. Starting another load requires the checkpointer to join pending changes first.
    fn wait(&self) {
        let count = self.count.lock().expect("the active load count lock was poisoned");

        // The wait reacquires the lock once the last reader leaves. Release it when this function returns.
        let _guard = self
            .finished
            .wait_while(count, |count| *count != 0)
            .expect("the active load count lock was poisoned");
    }
}

/// Unregisters a reader even if spawning the worker fails or the worker panics.
struct ActiveLoad(Arc<ActiveLoads>);

impl Drop for ActiveLoad {
    fn drop(&mut self) {
        let mut count = self.0.count.lock().expect("the active load count lock was poisoned");
        *count -= 1;
        if *count == 0 {
            self.0.finished.notify_all();
        }
    }
}

/// Requires a positive step interval before selecting periodic checkpoints.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] if `interval` is zero.
fn validate_preservation_interval(interval: u64) -> Result<(), CheckpointError> {
    if interval == 0 {
        return Err(CheckpointError::InvalidArgument {
            message: "preservation intervals must be positive".to_string(),
        });
    }
    Ok(())
}

/// Keeps only the newest `maximum_count` positive decisions.
fn limit_preserved_checkpoints(preserve: &mut [bool], maximum_count: usize) {
    if maximum_count < preserve.len() {
        for keep in preserve.iter_mut().rev().filter(|keep| **keep).skip(maximum_count) {
            *keep = false;
        }
    }
}

/// Reads the committed metadata on every participant before retention can remove earlier steps. Keep the original path
/// in the step history so later operations do not inherit the save's context.
fn saved_step(
    step: u64,
    path: FileSystemPath,
    processes: &MultiprocessingOptions,
    context: &TransferContext,
) -> Result<StepMetadata, CheckpointError> {
    let metadata = PersistedCheckpointMetadata::read(&path.clone().with_context(context));
    let metadata = if processes.is_shared() {
        processes.agree(&format!("saved_step:{path}"), metadata, context.recorder())?
    } else {
        metadata?
    };
    Ok(StepMetadata::from_persisted_metadata(step, path, &metadata))
}

/// Applies the primary's policy once. Keep the old history intact until deletion succeeds on shared storage.
fn prune(
    checkpoints: &mut Vec<StepMetadata>,
    policy: &dyn PreservationPolicy,
    processes: &MultiprocessingOptions,
    context: &TransferContext,
) -> Result<(), CheckpointError> {
    let recorder = context.recorder();
    recorder.retention(|| {
        // Include the newest step in rankings but never remove it. Missing decisions preserve their entries.
        let mut keep = Vec::new();
        if processes.is_primary() {
            keep = policy.should_preserve(checkpoints);
            keep.resize(checkpoints.len() - 1, true);
        }

        if processes.is_shared() {
            let path = checkpoints.last().unwrap().path();

            // A position in the policy result must name the same step on every writer, even after a manual reload.
            let mut history = Sha256::new();
            for checkpoint in checkpoints.iter() {
                history.update(checkpoint.step().to_le_bytes());
            }

            let digest = history.finalize();
            let mut proposal = digest.to_vec();
            proposal.extend(keep.iter().copied().map(u8::from));
            let key = format!("preserve:{path}");
            let decisions = processes.exchange(&key, &proposal, recorder)?;
            let primary = &decisions[processes.primary_participant_index()];
            if decisions.iter().any(|decision| !decision.starts_with(&digest))
                || primary.len() != digest.len() + checkpoints.len() - 1
            {
                return Err(CheckpointError::Barrier {
                    key,
                    message: "writers disagree on checkpoint history".to_string(),
                });
            }

            keep = primary[digest.len()..].iter().map(|&byte| byte != 0).collect();
        }

        let result = if processes.is_primary() {
            checkpoints
                .iter()
                .zip(&keep)
                .filter(|(_, preserve)| !**preserve)
                .try_for_each(|(checkpoint, _)| checkpoint.path().clone().with_context(context).remove_checkpoint())
        } else {
            Ok(())
        };

        if processes.is_shared() {
            let path = checkpoints.last().unwrap().path();
            processes.agree(&format!("pruned:{path}"), result, recorder)?;
        } else {
            result?;
        }

        let mut decisions = keep.into_iter();
        checkpoints.retain(|_| decisions.next().unwrap_or(true));

        Ok(())
    })
}

/// Waits for readers on every participant before removing publication markers. No process may reuse the path until
/// the primary reports the outcome.
fn delete_step<H>(context: &Context<H>, path: &FileSystemPath) -> Result<(), CheckpointError> {
    let processes = context.multiprocessing_options();
    if processes.participant_count() == 1 {
        return context.delete_path(path);
    }

    let recorder = path.context().recorder();
    processes.synchronize(&format!("delete_start:{path}"), recorder)?;
    processes.agree(&format!("delete_complete:{path}"), context.delete_path(path), recorder)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::mpsc::{RecvTimeoutError, channel, sync_channel};
    use std::time::Instant;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, ArrayType, DataType, FileSystemError};

    #[cfg(feature = "xla")]
    use ryft_core::{MeshAxis, MeshAxisType};
    #[cfg(feature = "xla")]
    use ryft_pjrt::{ClientOptions, CpuClientOptions};
    #[cfg(feature = "xla")]
    use ryft_xla::{Platform, Session};

    use crate::contexts::tests::test_context;
    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::paths::COMMIT_SUCCESS_FILE_NAME;
    use crate::tests::RecordingFileSystem;
    use crate::{
        CheckpointOutcome, CheckpointableHandler, JsonHandler, LocalProcessBarrier, ParameterMetadata,
        ParameterizedMetadata, ParameterizedOptions, ProcessBarrier, PublicationMode, parameterized_metadata,
    };

    #[cfg(feature = "xla")]
    use crate::formats::tests::TestFormat;
    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;
    #[cfg(feature = "xla")]
    use crate::xla::tests::with_two_processes;

    use super::*;

    /// Holds one participant after it passes the barrier with `key` until the test releases it.
    #[derive(Debug)]
    struct DelayedBarrier {
        barrier: Arc<LocalProcessBarrier>,
        key: String,
        release: LocalProcessBarrier,
    }

    impl ProcessBarrier for DelayedBarrier {
        fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
            self.barrier.wait(key, timeout)?;
            if key == self.key {
                self.release.wait("release", timeout)?;
            }
            Ok(())
        }

        fn exchange(
            &self,
            key: &str,
            processes: &MultiprocessingOptions,
            value: &[u8],
            timeout: Option<Duration>,
        ) -> Result<Vec<Vec<u8>>, CheckpointError> {
            let values = self.barrier.exchange(key, processes, value, timeout)?;
            if key == self.key {
                self.release.wait("release", timeout)?;
            }
            Ok(values)
        }
    }

    /// Builds a policy input for `step` at `seconds` since the Unix epoch, optionally recording a `loss` metric.
    fn checkpoint(step: u64, seconds: u64, loss: Option<f64>) -> StepMetadata {
        StepMetadata::new(step, FileSystemPath::local(step.to_string()), seconds * 1_000_000_000)
            .with_metrics(loss.map(|loss| BTreeMap::from([("loss".to_string(), loss)])))
    }

    /// Returns save options that record a `loss` metric.
    fn with_loss(loss: f64) -> SaveOptions {
        SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), loss)]))
    }

    /// Wraps `number` in the scalar `i64` array used as the checkpoint state.
    fn number(number: i64) -> Array {
        Array::scalar(number).unwrap()
    }

    /// Returns the array type of the scalar created by [`number`].
    fn number_type() -> ArrayType {
        ArrayType::scalar(DataType::I64)
    }

    /// Pauses a scalar load after opening its checkpoint and before reading its array file.
    fn paused_load_context(barrier: &Arc<LocalProcessBarrier>, timeout: Option<Duration>) -> Context {
        let reader = barrier.clone();
        let loading = ParameterizedOptions::new().with_names(move |path| {
            reader.wait("reading", timeout).unwrap();
            reader.wait("release", timeout).unwrap();
            path.to_string()
        });
        Context::new(test_context().handler().clone().with_options(loading))
    }

    /// Builds the expected error for a barrier failure at `phase` of `step`.
    fn barrier_failure(root: &Path, phase: &str, step: &str) -> CheckpointError {
        CheckpointError::Barrier {
            key: format!("{phase}:{}", root.join(step).display()),
            message: "failed".to_string(),
        }
    }

    /// Creates a barrier that fails only at the specified pairs of phase and step.
    fn failing_barrier(root: &Path, failures: &[(&str, &str)]) -> Arc<dyn ProcessBarrier> {
        /// Fails only at the selected barriers so tests can distinguish errors before and after publication.
        #[derive(Debug)]
        struct FailingBarrier {
            keys: Vec<String>,
        }

        impl ProcessBarrier for FailingBarrier {
            fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
                let _ = timeout;
                if self.keys.iter().any(|failure| failure == key) {
                    return Err(CheckpointError::Barrier { key: key.to_string(), message: "failed".to_string() });
                }

                Ok(())
            }

            fn exchange(
                &self,
                key: &str,
                processes: &MultiprocessingOptions,
                value: &[u8],
                timeout: Option<Duration>,
            ) -> Result<Vec<Vec<u8>>, CheckpointError> {
                self.wait(key, timeout)?;
                Ok(vec![value.to_vec(); processes.participant_count()])
            }
        }

        let keys = failures.iter().map(|(phase, step)| format!("{phase}:{}", root.join(step).display())).collect();
        Arc::new(FailingBarrier { keys })
    }

    /// Installs the selected barrier failures on a single writer.
    fn failing_context(root: &Path, failures: &[(&str, &str)]) -> Context {
        let options = MultiprocessingOptions::default().with_barrier(failing_barrier(root, failures));
        test_context().with_multiprocessing_options(options)
    }

    /// Waits for the thread to finish without joining it or collecting its result.
    fn wait_for_background_save(checkpointer: &Checkpointer) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while checkpointer.is_saving_in_progress() {
            assert!(Instant::now() < deadline, "timed out waiting for the background save");
            thread::yield_now();
        }
    }

    /// Returns the step numbers in the cached history, including any provisional entry.
    fn steps<H>(checkpointer: &Checkpointer<H>) -> Vec<u64> {
        checkpointer.checkpoints().iter().map(StepMetadata::step).collect()
    }

    #[test]
    fn test_root_metadata_read() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let path = RootMetadata::path(&root);
        root.join(ROOT_METADATA_DIRECTORY_NAME).create_directory().unwrap();

        // Omitting the optional field is valid. Truncated JSON still fails to parse.
        path.write(b"{}").unwrap();
        assert_eq!(RootMetadata::read(&root), Ok(RootMetadata::new(json!(null))));
        path.write(b"{").unwrap();
        assert!(matches!(
            RootMetadata::read(&root),
            Err(CheckpointError::InvalidFile { path: file, .. }) if file == path.to_string(),
        ));
    }

    #[test]
    fn test_root_metadata_write() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let metadata = RootMetadata::new(json!({"model": "tiny"}));
        assert_eq!(metadata.custom_metadata(), &json!({"model": "tiny"}));
        assert_eq!(metadata.write(&root), Ok(()));
        assert_eq!(RootMetadata::path(&root), root.join("metadata").join("_ROOT_METADATA"));
        assert!(directory.path().join("metadata").join("_ROOT_METADATA").is_file());
        assert_eq!(RootMetadata::read(&root), Ok(metadata));
    }

    #[test]
    fn test_step_metadata_new() {
        let metadata = StepMetadata::new(3, FileSystemPath::local("root/3"), 10);
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.path(), &FileSystemPath::local("root/3"));
        assert_eq!(metadata.metadata(), &());
        assert_eq!(metadata.metrics(), None);
        assert_eq!(metadata.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(metadata.commit_timestamp_nanoseconds(), None);
        assert_eq!(metadata.custom_metadata(), &json!(null));
    }

    #[test]
    fn test_step_metadata_with_metadata() {
        let metadata = checkpoint(3, 10, Some(0.5)).with_metadata("state");
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.metadata(), &"state");
        assert_eq!(metadata.metric("loss"), Some(0.5));
    }

    #[test]
    fn test_step_metadata_with_metrics() {
        let metrics = BTreeMap::from([("loss".to_string(), 0.5)]);
        let metadata = StepMetadata::new(3, FileSystemPath::local("root/3"), 10).with_metrics(Some(metrics.clone()));
        assert_eq!(metadata.metrics(), Some(&metrics));
        assert_eq!(metadata.with_metrics(None).metrics(), None);
    }

    #[test]
    fn test_step_metadata_with_commit_timestamp_nanoseconds() {
        let metadata = StepMetadata::new(3, FileSystemPath::local("root/3"), 10);
        let committed = metadata.with_commit_timestamp_nanoseconds(20);
        assert_eq!(committed.step(), 3);
        assert_eq!(committed.initialization_timestamp_nanoseconds(), 10);
        assert_eq!(committed.commit_timestamp_nanoseconds(), Some(20));
    }

    #[test]
    fn test_step_metadata_with_custom_metadata() {
        let metadata = checkpoint(3, 10, None).with_custom_metadata(json!("note"));
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.custom_metadata(), &json!("note"));
    }

    #[test]
    fn test_step_metadata_into_metadata() {
        let metadata = checkpoint(3, 10, None).with_metadata(String::from("state"));
        assert_eq!(metadata.into_metadata(), "state");
    }

    #[test]
    fn test_save_decision_context_new() {
        let context = SaveDecisionContext::new();
        assert!(!context.is_saving_in_progress());
        assert_eq!(context.in_progress_step(), None);
        assert!(!context.reached_preemption());
    }

    #[test]
    fn test_save_decision_context_with_in_progress_step() {
        let context = SaveDecisionContext::new().with_in_progress_step(Some(4));
        assert!(context.is_saving_in_progress());
        assert_eq!(context.in_progress_step(), Some(4));
        assert!(!context.with_in_progress_step(None).is_saving_in_progress());
    }

    #[test]
    fn test_save_decision_context_with_reached_preemption() {
        let context = SaveDecisionContext::new().with_reached_preemption(true);
        assert!(context.reached_preemption());
        assert!(!context.with_reached_preemption(false).reached_preemption());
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
        let context = SaveDecisionContext::new();
        assert_eq!(
            [0, 3, 5, 12, 15].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &context)),
            [true, false, true, false, true],
        );
    }

    #[test]
    fn test_specific_steps_policy_should_save() {
        let policy = SpecificStepsPolicy::new([7, 2, 7]);
        let context = SaveDecisionContext::new();
        assert_eq!(
            [1, 2, 7, 8].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &context)),
            [false, true, true, false],
        );
    }

    #[test]
    fn test_initial_save_policy_should_save() {
        let context = SaveDecisionContext::new();
        assert!(InitialSavePolicy.should_save(&checkpoint(5, 0, None), &[], &context));
        assert!(!InitialSavePolicy.should_save(&checkpoint(5, 0, None), &[checkpoint(1, 0, None)], &context,));
    }

    #[test]
    fn test_continuous_checkpointing_policy_should_save() {
        let previous = [checkpoint(1, 100, None), checkpoint(2, 200, None)];
        let unlimited = ContinuousCheckpointingPolicy::new(None);
        let context = SaveDecisionContext::new();
        assert!(unlimited.should_save(&checkpoint(3, 200, None), &previous, &context));

        // The latest checkpoint is at 200 seconds. The next save qualifies at 260 seconds, and a clock that runs
        // backward must never satisfy the minimum interval.
        let limited = ContinuousCheckpointingPolicy::new(Some(Duration::from_secs(60)));
        assert!(limited.should_save(&checkpoint(3, 0, None), &[], &context));
        assert!(!limited.should_save(&checkpoint(3, 259, None), &previous, &context));
        assert!(limited.should_save(&checkpoint(3, 260, None), &previous, &context));
        assert!(!limited.should_save(&checkpoint(3, 150, None), &previous, &context));
    }

    #[test]
    fn test_continuous_checkpointing_policy_should_save_target_interval() {
        let previous = [checkpoint(1, 100, None)];
        let idle = SaveDecisionContext::new();
        let busy = SaveDecisionContext::new().with_in_progress_step(Some(1));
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

        // Do not defer the last possible step for a target beyond the range of step numbers.
        let even = policy.with_target_interval_steps(Some(2));
        assert!(even.should_save(&checkpoint(u64::MAX, 500, None), &previous, &idle));

        // A zero target interval disables targets. A running save still blocks acceptance.
        let unlimited = ContinuousCheckpointingPolicy::new(None).with_target_interval_steps(Some(0));
        assert_eq!(unlimited, ContinuousCheckpointingPolicy::new(None));
        assert!(unlimited.should_save(&checkpoint(7, 100, None), &previous, &idle));
        assert!(!unlimited.should_save(&checkpoint(7, 100, None), &previous, &busy));
    }

    #[test]
    fn test_preemption_checkpointing_policy_should_save() {
        let context = SaveDecisionContext::new();
        assert!(!PreemptionCheckpointingPolicy.should_save(&checkpoint(3, 0, None), &[], &context));
        assert!(PreemptionCheckpointingPolicy.should_save(
            &checkpoint(3, 0, None),
            &[],
            &context.with_reached_preemption(true),
        ));
    }

    #[test]
    fn test_any_save_policy_with() {
        let policy = AnySavePolicy::default()
            .with(SpecificStepsPolicy::new([3]))
            .with(FixedIntervalPolicy::new(5).unwrap());
        let context = SaveDecisionContext::new();
        assert_eq!(
            [3, 4, 5].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &context)),
            [true, false, true],
        );
        assert_eq!(format!("{policy:?}"), "AnySavePolicy { policy_count: 2 }");
    }

    #[test]
    fn test_any_save_policy_should_save() {
        let policy = AnySavePolicy::new(vec![
            Box::new(FixedIntervalPolicy::new(10).unwrap()),
            Box::new(SpecificStepsPolicy::new([3])),
        ]);
        let context = SaveDecisionContext::new();
        assert_eq!(
            [3, 4, 10].map(|step| policy.should_save(&checkpoint(step, 0, None), &[], &context)),
            [true, false, true],
        );
        assert!(!AnySavePolicy::new(Vec::new()).should_save(&checkpoint(0, 0, None), &[], &context));
    }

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
    fn test_latest_duration_new() {
        let policy = LatestDuration::new(Duration::from_nanos(1));
        let checkpoints = [checkpoint(1, 0, None)];
        let cutoff = SystemTime::UNIX_EPOCH + Duration::from_nanos(1);
        assert_eq!(policy.should_preserve_at(&checkpoints, cutoff), [true]);
        assert_eq!(policy.should_preserve_at(&checkpoints, cutoff + Duration::from_nanos(1)), [false]);
    }

    #[test]
    fn test_latest_duration_should_preserve_at() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let checkpoints = [
            checkpoint(1, 39, None),
            checkpoint(2, 39, None).with_commit_timestamp_nanoseconds(40_000_000_000),
            checkpoint(3, 30, None),
            checkpoint(4, 101, None),
        ];

        // The second save committed exactly at the cutoff. The clock then moved backward, but step 3 is newer.
        let policy = LatestDuration::new(Duration::from_secs(60));
        assert_eq!(policy.should_preserve_at(&checkpoints, now), vec![false, true, true, true]);

        let policy = LatestDuration::new(Duration::ZERO);
        assert_eq!(policy.should_preserve_at(&checkpoints, now), vec![false, false, false, true]);
        assert_eq!(policy.should_preserve_at(&checkpoints[..3], now), vec![false; 3]);
    }

    #[test]
    fn test_latest_duration_should_preserve() {
        let policy = LatestDuration::new(Duration::MAX);
        assert_eq!(policy.should_preserve(&[checkpoint(1, 0, None)]), vec![true]);
        assert_eq!(policy.should_preserve(&[]), Vec::<bool>::new());
    }

    #[test]
    fn test_custom_steps_new() {
        assert_eq!(CustomSteps::new([30, 5, 5]), CustomSteps::new([5, 30]));
    }

    #[test]
    fn test_custom_steps_should_preserve() {
        let checkpoints = [5, 10, 30, 31].map(|step| checkpoint(step, 0, None));
        assert_eq!(CustomSteps::new([5, 30, 40]).should_preserve(&checkpoints), vec![true, false, true, false]);
        assert_eq!(CustomSteps::new([]).should_preserve(&checkpoints), vec![false; 4]);
    }

    #[test]
    fn test_every_n_steps_new() {
        assert_eq!(
            EveryNSteps::new(0),
            Err(CheckpointError::InvalidArgument { message: "preservation intervals must be positive".to_string() }),
        );
    }

    #[test]
    fn test_every_n_steps_with_exact_interval() {
        let checkpoints = [2, 10, 12, 21, 23].map(|step| checkpoint(step, 0, None));
        let policy = EveryNSteps::new(10).unwrap().with_exact_interval(false);
        assert_eq!(policy.should_preserve(&checkpoints), vec![true, false, true, false, true]);
        let exact = policy.with_exact_interval(true);
        assert_eq!(exact.should_preserve(&checkpoints), vec![false, true, false, false, false]);
    }

    #[test]
    fn test_every_n_steps_with_maximum_count() {
        let checkpoints = [0, 4, 10, 19, 24, 30, 31].map(|step| checkpoint(step, 0, None));
        let policy = EveryNSteps::new(10).unwrap().with_maximum_count(2);
        assert_eq!(policy.should_preserve(&checkpoints), vec![false, false, true, false, false, true, false]);
        assert_eq!(policy.with_maximum_count(0).should_preserve(&checkpoints), vec![false; 7]);

        // The limit applies after selection. The gap from step 10 to 24 qualifies, but the gap from 24 to 30 does not.
        let policy = policy.with_exact_interval(false);
        assert_eq!(policy.should_preserve(&checkpoints), vec![false, false, true, false, true, false, false]);
    }

    #[test]
    fn test_every_n_steps_should_preserve() {
        let checkpoints = [checkpoint(0, 0, None), checkpoint(5, 0, None), checkpoint(10, 0, None)];
        assert_eq!(EveryNSteps::new(10).unwrap().should_preserve(&checkpoints), vec![true, false, true]);
    }

    #[test]
    fn test_every_n_steps_closest_new() {
        assert_eq!(
            EveryNStepsClosest::new(0),
            Err(CheckpointError::InvalidArgument { message: "preservation intervals must be positive".to_string() }),
        );
    }

    #[test]
    fn test_every_n_steps_closest_with_maximum_count() {
        let checkpoints = [2, 9, 20, 21].map(|step| checkpoint(step, 0, None));
        let policy = EveryNStepsClosest::new(10).unwrap();
        assert_eq!(policy.with_maximum_count(2).should_preserve(&checkpoints), vec![false, false, true, true]);
        assert_eq!(policy.with_maximum_count(0).should_preserve(&checkpoints), vec![false; 4]);
    }

    #[test]
    fn test_every_n_steps_closest_should_preserve() {
        let policy = EveryNStepsClosest::new(10).unwrap();
        assert_eq!(policy.should_preserve(&[]), Vec::<bool>::new());

        // Steps 8 and 12 tie for target 10, so 12 wins. Steps 15 and 25 both round to 20, so 25 wins. Step 41 stays as
        // the newest checkpoint, even though 40 matches its target exactly.
        let checkpoints = [0, 5, 8, 12, 15, 25, 40, 41].map(|step| checkpoint(step, 0, None));
        assert_eq!(policy.should_preserve(&checkpoints), vec![true, false, false, true, false, true, true, true]);

        // The nearest multiple of two can exceed the largest representable step.
        let checkpoints = [3, 2, 1, 0].map(|offset| checkpoint(u64::MAX - offset, 0, None));
        assert_eq!(EveryNStepsClosest::new(2).unwrap().should_preserve(&checkpoints), vec![true, false, true, true]);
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
    fn test_best_n_from_metric() {
        let checkpoints = [
            checkpoint(1, 0, None).with_metrics(Some(BTreeMap::from([("loss".into(), 0.1), ("penalty".into(), 1.0)]))),
            checkpoint(2, 0, None).with_metrics(Some(BTreeMap::from([("loss".into(), 0.5), ("penalty".into(), 0.1)]))),
            checkpoint(3, 0, Some(0.2)),
            checkpoint(4, 0, None)
                .with_metrics(Some(BTreeMap::from([("loss".into(), f64::NAN), ("penalty".into(), 0.0)]))),
        ];
        let policy =
            BestN::from_metric(|step| Some(step.metric("loss")? + step.metric("penalty")?), MetricMode::Minimize, 1);
        assert_eq!(policy.should_preserve(&checkpoints), vec![false, true, true, false]);

        let policy = policy.with_keep_checkpoints_without_metrics(false);
        assert_eq!(policy.should_preserve(&checkpoints), vec![false, true, false, false]);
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

        // All non-finite values tie behind finite values. Only the newest tied step gets the remaining slot.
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
    fn test_any_preservation_policy_for_continuous_checkpointing() {
        let checkpoints = [1, 10, 14, 20, 23, 25].map(|step| checkpoint(step, 0, None));
        let policy = AnyPreservationPolicy::for_continuous_checkpointing(10).unwrap();
        assert_eq!(policy.should_preserve(&checkpoints), vec![false, true, false, true, true, true]);
        assert!(matches!(
            AnyPreservationPolicy::for_continuous_checkpointing(0),
            Err(CheckpointError::InvalidArgument { message }) if message == "preservation intervals must be positive",
        ));
    }

    #[test]
    fn test_any_preservation_policy_with() {
        let policy = AnyPreservationPolicy::default().with(EveryNSteps::new(5).unwrap()).with(LatestN::new(1));
        let checkpoints = [5, 6, 7].map(|step| checkpoint(step, 0, None));
        assert_eq!(policy.should_preserve(&checkpoints), vec![true, false, true]);
        assert_eq!(format!("{policy:?}"), "AnyPreservationPolicy { policy_count: 2 }");
    }

    #[test]
    fn test_any_preservation_policy_should_preserve() {
        /// A custom policy that supplies only the first decision.
        struct Incomplete;

        impl PreservationPolicy for Incomplete {
            fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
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

    #[test]
    fn test_checkpointer_options_new() {
        let options = CheckpointerOptions::new();
        assert_eq!(options.step_name_format(), &StepNameFormat::new());
        assert!(!options.cleanup_temporary_directories());
        assert_eq!(options.custom_metadata(), None);
        assert!(options.preemption_signal().is_none());

        let (step, context) = (checkpoint(3, 0, None), SaveDecisionContext::new());
        assert!(options.save_decision_policy().should_save(&step, &[], &context));
        assert_eq!(options.preservation_policy().should_preserve(&[checkpoint(1, 0, None)]), vec![true]);
    }

    #[test]
    fn test_checkpointer_options_with_step_name_format() {
        let options = CheckpointerOptions::new().with_step_name_format(StepNameFormat::new().with_prefix("step"));
        assert_eq!(options.step_name_format(), &StepNameFormat::new().with_prefix("step"));
    }

    #[test]
    fn test_checkpointer_options_with_save_decision_policy() {
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let policy = options.save_decision_policy();
        assert!(!policy.should_save(&checkpoint(3, 0, None), &[], &SaveDecisionContext::new()));
    }

    #[test]
    fn test_checkpointer_options_with_preservation_policy() {
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(0));
        assert_eq!(options.preservation_policy().should_preserve(&[checkpoint(1, 0, None)]), vec![false]);
    }

    #[test]
    fn test_checkpointer_options_with_background_deletion() {
        assert!(!CheckpointerOptions::new().background_deletion());
        let options =
            CheckpointerOptions::new().with_background_deletion(true).with_preservation_policy(LatestN::new(1));
        assert!(options.background_deletion());

        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
        let directory = FileSystemPath::new(filesystem, root.path());
        let mut checkpointer = Checkpointer::new(directory, test_context(), options).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save(2, &number(2), &SaveOptions::new()), Ok(true));

        // Step 2 is committed. A failure deleting its predecessor belongs to the cleanup worker.
        assert!(!checkpointer.is_saving_in_progress());
        assert_eq!(checkpointer.cancel(2), Cancellation::TooLate);
        assert_eq!(
            checkpointer.wait(),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            })),
        );
        assert_eq!(steps(&checkpointer), [2]);
        assert_eq!(checkpointer.wait(), Ok(()));
    }

    #[test]
    fn test_checkpointer_options_with_custom_metadata() {
        let options = CheckpointerOptions::new().with_custom_metadata(json!(1));
        assert_eq!(options.custom_metadata(), Some(&json!(1)));
    }

    #[test]
    fn test_checkpointer_options_with_cleanup_temporary_directories() {
        let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
        assert!(options.cleanup_temporary_directories());
    }

    #[test]
    fn test_checkpointer_options_with_preemption_signal() {
        let signal = PreemptionSignal::new();
        let options = CheckpointerOptions::new().with_preemption_signal(signal.clone());
        signal.notify();
        assert!(options.preemption_signal().unwrap().is_notified());
    }

    #[test]
    fn test_checkpointer_options_debug() {
        let options = CheckpointerOptions::new().with_background_deletion(true).with_custom_metadata(json!("private"));
        let format = StepNameFormat::new();
        assert_eq!(
            format!("{options:?}"),
            format!(
                "CheckpointerOptions {{ step_name_format: {format:?}, background_deletion: true, \
                 cleanup_temporary_directories: false, preemption_signal: None, .. }}",
            ),
        );
    }

    #[test]
    fn test_checkpointer_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<Checkpointer>();
    }

    #[test]
    fn test_checkpointer_new() {
        // Steps 2 and 4 were saved out of order. Discovery must sort them, retain their metrics and skip the incomplete
        // directories without removing them.
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        context.save(root.path().join("4"), &number(4), &with_loss(0.5)).unwrap();
        context.save(root.path().join("2"), &number(2), &SaveOptions::new()).unwrap();
        fs::create_dir(root.path().join("6")).unwrap();
        fs::create_dir(root.path().join("8.ryft-publication")).unwrap();

        let checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.directory(), &FileSystemPath::from(root.path()));
        assert_eq!(checkpointer.context().handler().format().name(), "test");
        assert!(!checkpointer.options().cleanup_temporary_directories());
        assert_eq!(steps(&checkpointer), vec![2, 4]);
        assert_eq!(checkpointer.latest().map(StepMetadata::step), Some(4));
        assert_eq!(checkpointer.latest().unwrap().path(), &FileSystemPath::from(root.path().join("4")));
        assert_eq!(checkpointer.checkpoints()[1].metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(checkpointer.checkpoints()[0].metrics(), None);
        assert!(root.path().join("8.ryft-publication").exists());

        // Cleanup must handle both an unfinished step directory and a temporary directory left by a rename.
        let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
        Checkpointer::new(root.path(), Context::without_handler(), options).unwrap();
        assert!(!root.path().join("8.ryft-publication").exists());
        assert!(!root.path().join("6").exists());
    }

    #[test]
    fn test_checkpointer_new_waits_for_root_metadata() {
        let root = tempfile::tempdir().unwrap();
        let multiprocessing = MultiprocessingOptions::new(1, 2)
            .unwrap()
            .with_barrier(Arc::new(LocalProcessBarrier::new(2)))
            .with_barrier_timeout(Some(Duration::ZERO));
        let context = Context::without_handler().with_multiprocessing_options(multiprocessing);
        let options = CheckpointerOptions::new().with_custom_metadata(json!("run"));
        assert_eq!(
            Checkpointer::new(root.path(), context, options).map(|_| ()),
            Err(CheckpointError::Barrier {
                key: format!("root_ready:{}", root.path().display()),
                message: "timed out after 1 of 2 participants arrived".to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpointer_new_missing_barrier() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("1")).unwrap();
        let context =
            Context::without_handler().with_multiprocessing_options(MultiprocessingOptions::new(0, 2).unwrap());
        let options =
            CheckpointerOptions::new().with_cleanup_temporary_directories(true).with_custom_metadata(json!(1));

        // Reject the configuration before the primary removes unfinished steps or writes run metadata.
        let error = Checkpointer::new(root.path(), context, options).unwrap_err();
        assert!(root.path().join("1").is_dir());
        assert!(!root.path().join(ROOT_METADATA_DIRECTORY_NAME).exists());
        assert_eq!(
            error,
            CheckpointError::InvalidArgument {
                message: "2 processes that share a primary process need a barrier".to_string(),
            },
        );
    }

    #[test]
    fn test_checkpointer_new_missing_directory() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("nested").join("checkpoints");
        let checkpointer = Checkpointer::new(&missing, Context::without_handler(), CheckpointerOptions::new()).unwrap();
        assert!(missing.is_dir());
        assert_eq!(checkpointer.checkpoints(), &[]);
        assert_eq!(checkpointer.latest(), None);
    }

    #[test]
    fn test_checkpointer_new_invalid_step_prefix() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("run");
        let options = CheckpointerOptions::new().with_step_name_format(StepNameFormat::new().with_prefix("a/b"));

        assert_eq!(
            Checkpointer::new(&directory, Context::without_handler(), options).unwrap_err(),
            CheckpointError::InvalidArgument {
                message: "step prefix `a/b` must not contain a path separator".to_string(),
            },
        );
        assert!(!directory.exists());
    }

    #[test]
    fn test_checkpointer_reached_preemption() {
        let root = tempfile::tempdir().unwrap();
        let signal = PreemptionSignal::new();
        let options = CheckpointerOptions::new()
            .with_save_decision_policy(AnySavePolicy::new(vec![
                Box::new(FixedIntervalPolicy::new(100).unwrap()),
                Box::new(PreemptionCheckpointingPolicy),
            ]))
            .with_preemption_signal(signal.clone());

        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert!(!checkpointer.reached_preemption());
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(false));

        signal.notify();
        assert!(checkpointer.reached_preemption());
        assert!(checkpointer.should_save(2));
        assert_eq!(checkpointer.save(2, &number(2), &SaveOptions::new()), Ok(true));
        assert_eq!(steps(&checkpointer), vec![2]);
        assert!(checkpointer.should_save(3));
        signal.reset();
        assert!(!checkpointer.should_save(3));
    }

    #[test]
    fn test_checkpointer_should_save() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(5).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert!(checkpointer.should_save(5));
        assert!(!checkpointer.should_save(6));

        checkpointer.save(10, &number(10), &SaveOptions::new()).unwrap();
        assert!(!checkpointer.should_save(5));
        assert!(!checkpointer.should_save(10));
        assert!(checkpointer.should_save(15));
    }

    #[test]
    fn test_checkpointer_save() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new()
            .with_step_name_format(StepNameFormat::new().with_fixed_length(3))
            .with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(checkpointer.save(2, &number(2), &SaveOptions::new()), Ok(true));
        assert_eq!(FileSystemPath::from(root.path().join("002")).is_checkpoint_finalized(), Ok(true));

        // Forcing a save can override the interval, but step numbers still have to increase.
        let force = SaveOptions::new().with_force(true);
        assert_eq!(checkpointer.save(2, &number(2), &force), Ok(false));
        assert_eq!(checkpointer.save(1, &number(1), &force), Ok(false));
        assert_eq!(checkpointer.save(3, &number(3), &SaveOptions::new()), Ok(false));
        assert!(!root.path().join("003").exists());
        assert_eq!(checkpointer.save(3, &number(3), &force), Ok(true));
        assert_eq!(steps(&checkpointer), vec![2, 3]);

        // Only the overwrite option permits replacing an existing directory, even for a forced save.
        fs::create_dir(root.path().join("004")).unwrap();
        assert_eq!(
            checkpointer.save(4, &number(4), &force),
            Err(CheckpointError::ExistingCheckpoint { path: root.path().join("004").display().to_string() }),
        );
        assert_eq!(steps(&checkpointer), vec![2, 3]);
        assert_eq!(checkpointer.save(4, &number(4), &force.with_overwrite(true)), Ok(true));
        assert_eq!(steps(&checkpointer), vec![2, 3, 4]);
    }

    #[test]
    fn test_checkpointer_save_failure() {
        // Step 2 reaches storage before the final barrier fails. Reloading must prevent a duplicate save and include
        // the step when the next save prunes the history.
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("commit_complete", "2"), ("write_complete", "4")]);
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(root.path(), context, options).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        assert_eq!(
            checkpointer.save(2, &number(2), &SaveOptions::new()),
            Err(barrier_failure(root.path(), "commit_complete", "2")),
        );
        assert_eq!(steps(&checkpointer), vec![1, 2]);
        assert!(!checkpointer.should_save(2));
        assert_eq!(checkpointer.save(3, &number(3), &SaveOptions::new()), Ok(true));
        assert_eq!(steps(&checkpointer), vec![3]);

        // Step 4 fails before publication, so it must stay out of the history.
        assert_eq!(
            checkpointer.save(4, &number(4), &SaveOptions::new()),
            Err(barrier_failure(root.path(), "write_complete", "4")),
        );
        assert_eq!(steps(&checkpointer), vec![3]);
        assert!(!root.path().join("4").exists());
    }

    #[test]
    fn test_checkpointer_save_preservation() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_preservation_policy(BestN::new("loss", MetricMode::Minimize, 1));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();

        // If the adjacent losses round to the same value in storage, the tie would favor step 2 and wrongly delete step
        // 1. With distinct values we keep the best step and the latest one.
        assert_eq!(checkpointer.save(1, &number(1), &with_loss(1.0000000000000007)), Ok(true));
        assert_eq!(checkpointer.save(2, &number(2), &with_loss(1.0000000000000009)), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1, 2]);

        // A new best step replaces both older steps. A later non-finite loss cannot displace it.
        assert_eq!(checkpointer.save(3, &number(3), &with_loss(0.25)), Ok(true));
        assert_eq!(steps(&checkpointer), vec![3]);
        assert!(!root.path().join("1").exists());
        assert!(!root.path().join("2").exists());
        assert_eq!(checkpointer.save(4, &number(4), &with_loss(f64::NAN)), Ok(true));
        assert_eq!(steps(&checkpointer), vec![3, 4]);
        assert!(root.path().join("3").exists());
    }

    #[test]
    fn test_checkpointer_save_interrupted_preservation() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
        let directory = FileSystemPath::new(filesystem, root.path());
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(directory, test_context(), options).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));

        // Pruning fails after publishing step 2 and removing the publication marker for step 1.
        assert_eq!(
            checkpointer.save(2, &number(2), &SaveOptions::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            })),
        );
        assert_eq!(steps(&checkpointer), vec![2]);
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(2)));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpointer_save_object_store() {
        // An object store uses commit files. Pruning must remove all objects of the old step.
        let root = test_object_store_root();
        root.join("1/partial").write(b"").unwrap();
        let options = CheckpointerOptions::new()
            .with_cleanup_temporary_directories(true)
            .with_preservation_policy(LatestN::new(2))
            .with_custom_metadata(json!("remote"));
        let mut checkpointer = Checkpointer::new(root.clone(), test_context(), options).unwrap();

        for step in 1..=3 {
            assert_eq!(checkpointer.save(step, &number(step as i64), &with_loss(step as f64)), Ok(true));
        }
        assert_eq!(steps(&checkpointer), vec![2, 3]);
        assert_eq!(root.list().unwrap(), ["2", "3", "metadata"]);
        assert_eq!(root.join("3").join(COMMIT_SUCCESS_FILE_NAME).exists(), Ok(true));
        let metadata = checkpointer.state_metadata(3).unwrap();
        assert_eq!(metadata.commit_timestamp_nanoseconds(), None);
        assert_eq!(metadata.commit_time(), None);
        assert_eq!(metadata.time(), metadata.initialization_time());
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(3.0));
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(3)));
        assert_eq!(checkpointer.root_metadata(), Ok(Some(RootMetadata::new(json!("remote")))));

        // Listing the keys reconstructs the same history, and deleting a step removes all its objects.
        checkpointer.reload().unwrap();
        assert_eq!(steps(&checkpointer), vec![2, 3]);
        assert_eq!(checkpointer.delete(2), Ok(()));
        assert_eq!(root.list().unwrap(), ["3", "metadata"]);
    }

    #[test]
    fn test_checkpointer_save_multiprocessing() {
        // Every participant must be able to reuse a step after cleanup and again after explicit deletion.
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("1")).unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        thread::scope(|scope| {
            for index in 0..2 {
                let multiprocessing = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let (sender, reports) = channel();
                let context = test_context()
                    .with_multiprocessing_options(multiprocessing)
                    .with_statistics_reporter(move |report| sender.send(report).unwrap());
                let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
                let directory = root.path();
                scope.spawn(move || {
                    let mut checkpointer = Checkpointer::new(directory, context, options).unwrap();
                    assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
                    assert_eq!(checkpointer.delete(1), Ok(()));
                    assert_eq!(checkpointer.save(1, &number(2), &SaveOptions::new()), Ok(true));

                    let reports = reports.try_iter().collect::<Vec<_>>();
                    assert_eq!(reports.len(), 3);
                    assert_eq!(reports[1].operation(), CheckpointOperation::Delete);
                    assert!(reports.iter().all(|report| report.barrier_time() > Duration::ZERO));
                });
            }
        });

        assert_eq!(test_context().load(root.path().join("1"), number_type()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_save_shared_decision() {
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            // Process 3 makes both decisions from slot 1 of the collective.
            for index in [0, 3] {
                let processes = MultiprocessingOptions::new(index, 4)
                    .unwrap()
                    .with_primary_process(Some(3))
                    .unwrap()
                    .with_participants([0, 3])
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = test_context().with_multiprocessing_options(processes);
                let signal = PreemptionSignal::new();
                let mut options = CheckpointerOptions::new().with_preemption_signal(signal.clone());
                if index == 3 {
                    options = options
                        .with_save_decision_policy(PreemptionCheckpointingPolicy)
                        .with_preservation_policy(LatestN::new(1));
                }
                let directory = root.path();
                scope.spawn(move || {
                    let mut checkpointer = Checkpointer::new(directory, context, options).unwrap();

                    // Only the primary's policy runs. The peer's local policy would accept every step.
                    assert_eq!(checkpointer.should_save(1), index == 0);
                    assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(false));
                    assert_eq!(checkpointer.save(2, &number(2), &SaveOptions::new()), Ok(false));
                    if index == 0 {
                        signal.notify();
                    }
                    assert_eq!(checkpointer.save(3, &number(3), &SaveOptions::new()), Ok(true));
                    assert!(checkpointer.reached_preemption());
                    signal.reset();
                    let force = SaveOptions::new().with_force(true);
                    assert_eq!(checkpointer.save(3, &number(3), &force), Ok(false));
                    assert_eq!(checkpointer.save(4, &number(4), &force), Ok(true));
                    assert_eq!(steps(&checkpointer), [4]);

                    assert_eq!(
                        checkpointer.save(5 + index as u64, &number(5), &force),
                        Err(CheckpointError::InvalidArgument {
                            message: format!(
                                "writers disagree on the proposed step or save options for `{}`",
                                directory.display(),
                            ),
                        }),
                    );

                    // A stale peer must reload the published step before either writer can prune the wrong history.
                    if index == 0 {
                        checkpointer.checkpoints.clear();
                    }
                    assert_eq!(
                        checkpointer.save(7, &number(7), &force),
                        Err(CheckpointError::Barrier {
                            key: format!("preserve:{}", directory.join("7").display()),
                            message: "writers disagree on checkpoint history".to_string(),
                        }),
                    );
                    assert_eq!(steps(&checkpointer), [4, 7]);
                });
            }
        });
        assert_eq!(FileSystemPath::local(root.path()).list().unwrap(), ["4", "7"]);
    }

    #[test]
    fn test_checkpointer_save_independent_writers() {
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let [first, second] = [0, 1].map(|index| {
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_primary_process(None)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::ZERO));
            Context::new(JsonHandler::default()).with_multiprocessing_options(processes)
        });

        // The first writer runs out of space on its local disk. The second must never enter the inherited barrier.
        let filesystem = Arc::new(RecordingFileSystem::default().with_failing_write("state/metadata"));
        let path = FileSystemPath::new(filesystem, root.path().join("first"));
        let failed = path.join("1").temporary_path().join("state/metadata");
        let mut first = Checkpointer::new(path, first, CheckpointerOptions::new()).unwrap();
        assert_eq!(
            first.save(1, &json!(1), &SaveOptions::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: failed.to_string(),
                message: "full".to_string(),
            })),
        );
        assert_eq!(first.latest(), None);

        let mut second = Checkpointer::new(root.path().join("second"), second, CheckpointerOptions::new()).unwrap();
        assert_eq!(second.save(1, &json!(42), &SaveOptions::new()), Ok(true));
        assert_eq!(second.load(None, ()), Ok(json!(42)));
        assert_eq!(
            second.checkpointables_metadata(1).unwrap().metadata(),
            &BTreeMap::from([("state".to_string(), "JsonHandler".to_string())]),
        );
    }

    #[test]
    fn test_checkpointer_save_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        let context = test_context();
        let json_handler = JsonHandler::default();
        let (config, state) = (json!({"layers": 2}), number(1));
        let checkpointables = Checkpointables::new().with("config", &json_handler, &config);
        let checkpointables = checkpointables.with(STATE_CHECKPOINTABLE_NAME, context.handler(), &state);

        assert_eq!(checkpointer.save_checkpointables(1, &checkpointables, &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.load(Some(1), number_type()).as_ref(), Ok(&state));
        assert_eq!(checkpointer.load_checkpointable(None, "config", &json_handler, ()).as_ref(), Ok(&config));
    }

    #[test]
    fn test_checkpointer_save_checkpointables_without_handler() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(root.path(), Context::without_handler(), options).unwrap();
        let handler = JsonHandler::default();
        for step in [1, 2] {
            let position = json!({"next_batch": step * 10});
            let entries = Checkpointables::new().with("loader", &handler, &position);
            assert_eq!(checkpointer.save_checkpointables(step, &entries, &SaveOptions::new()), Ok(true));
        }
        assert_eq!(checkpointer.close(), Ok(()));

        // Reopening the run checks which steps survived on disk, independently of the cached history.
        let mut resumed =
            Checkpointer::new(root.path(), Context::without_handler(), CheckpointerOptions::new()).unwrap();
        assert_eq!(steps(&resumed), [2]);
        assert_eq!(
            resumed.checkpointable_metadata(2, "state", test_context().handler()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!(
                    "checkpoint `{}` has no checkpointable named `state`",
                    root.path().join("2").display(),
                ),
            }),
        );
        assert_eq!(resumed.load_checkpointable(None, "loader", &handler, ()), Ok(json!({"next_batch": 20})));
        assert_eq!(resumed.delete(2), Ok(()));
        assert_eq!(resumed.latest(), None);
    }

    #[test]
    fn test_checkpointer_save_checkpointables_with() {
        for mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let context = Context::new(JsonHandler::default()).with_publication_mode(mode);
            let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
            let mut checkpointer = Checkpointer::new(root.path(), context, options).unwrap();
            assert_eq!(checkpointer.save(1, &json!(1), &SaveOptions::new()), Ok(true));

            let path = checkpointer.directory().join("2");
            let working = if mode == PublicationMode::Atomic { path.temporary_path() } else { path.clone() };
            let handler = JsonHandler::default();
            let value = json!(2);
            let entries = Checkpointables::new().with("state", &handler, &value);
            let options = with_loss(0.5).with_custom_metadata(json!("run"));
            let error = CheckpointError::InvalidArgument { message: "verification failed".to_string() };
            let result = checkpointer.save_checkpointables_with(2, &entries, &options, None, |directory, metadata| {
                assert_eq!(directory, &working);
                assert_eq!(handler.load(&directory.join("state"), ()), Ok(value.clone()));
                assert_eq!(directory.join(CHECKPOINT_METADATA_FILE_NAME).exists(), Ok(false));
                assert_eq!(directory.join(COMMIT_SUCCESS_FILE_NAME).exists(), Ok(false));
                assert_eq!(metadata.checkpointable_handlers()["state"], "JsonHandler");
                assert_eq!(metadata.metric("loss"), Some(0.5));
                assert_eq!(metadata.custom_metadata(), &json!("run"));
                assert!(metadata.initialization_timestamp_nanoseconds() > 0);
                assert_eq!(metadata.commit_time(), None);
                Err(error.clone())
            });

            // A failed verification must leave the previous step available even when retention keeps only one.
            assert_eq!(result, Err(error));
            assert_eq!(path.exists(), Ok(false));
            assert_eq!(working.exists(), Ok(false));
            assert_eq!(steps(&checkpointer), [1]);
            assert_eq!(checkpointer.load(None, ()), Ok(json!(1)));
        }
    }

    #[test]
    fn test_checkpointer_save_async() {
        let root = tempfile::tempdir().unwrap();

        // A fixed interval of one makes each save wait for the previous one.
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(1).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), with_loss(0.5)), Ok(true));
        assert_eq!(checkpointer.wait(), Ok(()));
        assert!(!checkpointer.is_saving_in_progress());

        // After the worker finishes, the cached entry matches the published checkpoint.
        let path = FileSystemPath::from(root.path().join("1"));
        let persisted = PersistedCheckpointMetadata::read(&path).unwrap();
        assert_eq!(checkpointer.checkpoints(), &[StepMetadata::from_persisted_metadata(1, path, &persisted)]);
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(1)));

        // A second asynchronous save and a synchronous save both wait for the save in flight.
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(FileSystemPath::from(root.path().join("2")).is_checkpoint_finalized(), Ok(true));
        assert_eq!(checkpointer.save(4, &number(4), &SaveOptions::new()), Ok(true));
        assert_eq!(FileSystemPath::from(root.path().join("3")).is_checkpoint_finalized(), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1, 2, 3, 4]);
        assert_eq!(checkpointer.close(), Ok(()));
    }

    #[test]
    fn test_checkpointer_save_async_failure() {
        let root = tempfile::tempdir().unwrap();

        // Force the next step to wait for a pending save. The barrier fails after step 5 has been published.
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(1).unwrap());
        let context =
            failing_context(root.path(), &[("write_complete", "2"), ("write_complete", "3"), ("commit_complete", "5")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, options).unwrap();

        // Step 2 fails before publication. Waiting removes the provisional entry and reports the error exactly once.
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1, 2]);
        assert_eq!(checkpointer.wait(), Err(barrier_failure(root.path(), "write_complete", "2")));
        assert_eq!(steps(&checkpointer), vec![1]);
        assert_eq!(checkpointer.wait(), Ok(()));
        assert!(!root.path().join("2").exists());

        // Starting step 4 collects the failure of step 3, so the new worker must never start.
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(
            checkpointer.save_async(4, number(4), SaveOptions::new()),
            Err(barrier_failure(root.path(), "write_complete", "3")),
        );
        assert_eq!(steps(&checkpointer), vec![1]);

        // The failed barrier leaves step 5 published. Reloading must put it back in the history.
        assert_eq!(checkpointer.save_async(5, number(5), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.wait(), Err(barrier_failure(root.path(), "commit_complete", "5")));
        assert_eq!(steps(&checkpointer), vec![1, 5]);
        assert_eq!(FileSystemPath::from(root.path().join("5")).is_checkpoint_finalized(), Ok(true));
    }

    #[test]
    fn test_checkpointer_save_async_recovery_failure() {
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("write_complete", "3")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // If another step prevents reloading, report both errors and discard only the provisional entry.
        let invalid = FileSystemPath::from(root.path().join("2"));
        invalid.create_directory().unwrap();
        invalid.join(CHECKPOINT_METADATA_FILE_NAME).write(b"{}").unwrap();
        invalid.join(COMMIT_SUCCESS_FILE_NAME).write(b"").unwrap();
        let recovery = PersistedCheckpointMetadata::read(&invalid).unwrap_err();

        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(
            checkpointer.wait(),
            Err(CheckpointError::Recovery {
                source: Box::new(barrier_failure(root.path(), "write_complete", "3")),
                recovery: Box::new(recovery),
            }),
        );
        assert_eq!(steps(&checkpointer), vec![1]);
    }

    #[test]
    fn test_checkpointer_save_async_skips_while_busy() {
        // Keep step 1 busy so the default policy skips step 2. Once the worker finishes, step 3 can start without an
        // explicit wait.
        let root = tempfile::tempdir().unwrap();
        let timeout = Some(Duration::from_secs(10));
        let delayed = Arc::new(DelayedBarrier {
            barrier: Arc::new(LocalProcessBarrier::new(1)),
            key: format!("write_complete:{}", root.path().join("1").display()),
            release: LocalProcessBarrier::new(2),
        });
        let options = MultiprocessingOptions::default().with_barrier(delayed.clone()).with_barrier_timeout(timeout);
        let (sender, reports) = channel();
        let context = test_context()
            .with_multiprocessing_options(options)
            .with_statistics_reporter(move |report| sender.send(report).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        // The provisional entry and metrics are visible even before publication.
        let options = with_loss(0.5).with_custom_metadata(json!("note"));
        assert_eq!(checkpointer.save_async(1, number(1), options), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1]);
        let provisional = checkpointer.latest().unwrap();
        assert_eq!(provisional.metric("loss"), Some(0.5));
        assert_eq!(provisional.custom_metadata(), &json!("note"));
        assert_eq!(provisional.commit_time(), None);
        assert_eq!(provisional.time(), provisional.initialization_time());
        assert!(checkpointer.is_saving_in_progress());
        assert_eq!(checkpointer.check_for_errors(), Ok(()));
        let in_progress = checkpointer.in_progress_step();
        assert_eq!(in_progress, Some(1));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(false));

        // A direct fallback can also skip a step while a promotion runs, without invoking its verifier.
        let skipped =
            checkpointer.save_checkpointables_with(2, &Checkpointables::new(), &SaveOptions::new(), None, |_, _| {
                panic!("the skipped step must never reach verification")
            });
        assert_eq!(skipped, Ok(false));

        delayed.release.wait("release", timeout).unwrap();
        wait_for_background_save(&checkpointer);
        assert_eq!(checkpointer.in_progress_step(), None);

        // Both skipped calls finish first and spend no time at the previous save's barrier.
        for _ in 0..2 {
            let skipped = reports.try_recv().unwrap();
            assert_eq!(skipped.step(), Some(2));
            assert_eq!(skipped.barrier_time(), Duration::ZERO);
        }
        let saved = reports.try_recv().unwrap();
        assert_eq!(saved.step(), Some(1));
        assert!(saved.barrier_time() > Duration::ZERO);

        // A worker finishing between the poll and the decision must not make a provisional entry look committed.
        assert_eq!(
            checkpointer.prepare_save(2, &SaveOptions::new(), in_progress, None, &StatisticsRecorder::disabled()),
            Ok(None),
        );
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.wait(), Ok(()));
        assert_eq!(steps(&checkpointer), vec![1, 3]);
    }

    #[test]
    fn test_checkpointer_save_async_multiprocessing() {
        let root = tempfile::tempdir().unwrap();
        let timeout = Some(Duration::from_secs(10));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let delayed = Arc::new(DelayedBarrier {
            barrier: barrier.clone(),
            key: format!("pruned:{}", root.path().join("1").display()),
            release: LocalProcessBarrier::new(2),
        });

        let [mut first, mut second] = [0, 1].map(|index| {
            let multiprocessing = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(if index == 0 { barrier.clone() } else { delayed.clone() })
                .with_barrier_timeout(timeout);
            let context = test_context().with_multiprocessing_options(multiprocessing);
            let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
            Checkpointer::new(root.path(), context, options).unwrap()
        });

        // Delay the second process after retention so only the first has finished its local save.
        thread::scope(|scope| {
            scope.spawn(|| assert_eq!(first.save_async(1, number(1), SaveOptions::new()), Ok(true)));
            assert_eq!(second.save_async(1, number(1), SaveOptions::new()), Ok(true));
        });
        first.wait().unwrap();
        assert!(second.is_saving_in_progress());

        // Both processes must choose step 2 despite seeing different local completion times.
        assert!(first.should_save(2));
        assert!(!second.should_save(2));
        thread::scope(|scope| {
            scope.spawn(|| assert_eq!(first.save_async(2, number(2), SaveOptions::new()), Ok(true)));
            delayed.release.wait("release", timeout).unwrap();
            assert_eq!(second.save_async(2, number(2), SaveOptions::new()), Ok(true));
        });

        // Both processes update their history, but only the primary deletes the previous step.
        assert_eq!(steps(&first), vec![1, 2]);
        assert_eq!(first.wait(), Ok(()));
        assert_eq!(second.wait(), Ok(()));
        assert_eq!(steps(&first), vec![2]);
        assert_eq!(steps(&second), vec![2]);
        assert_eq!(first.directory().list().unwrap(), ["2"]);
    }

    #[test]
    fn test_checkpointer_save_async_shared_busy_primary() {
        let root = tempfile::tempdir().unwrap();
        let timeout = Some(Duration::from_secs(10));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let delayed = Arc::new(DelayedBarrier {
            barrier: barrier.clone(),
            key: format!("pruned:{}", root.path().join("1").display()),
            release: LocalProcessBarrier::new(2),
        });
        let directory = root.path();
        thread::scope(|scope| {
            for index in 0..2 {
                let delayed = delayed.clone();
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(if index == 0 { delayed.clone() } else { barrier.clone() })
                    .with_barrier_timeout(timeout);
                let context = test_context().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let mut writer = Checkpointer::new(directory, context, CheckpointerOptions::new()).unwrap();
                    assert_eq!(writer.save_async(1, number(1), SaveOptions::new()), Ok(true));

                    // The peer has collected its result. Only the primary still sees a running save.
                    if index == 1 {
                        writer.wait().unwrap();
                    }
                    assert_eq!(writer.should_save(2), index == 1);
                    assert_eq!(writer.save_async(2, number(2), SaveOptions::new()), Ok(false));
                    assert_eq!(
                        writer.save_async_with(3, SaveOptions::new(), || -> Result<Array, _> {
                            panic!("a busy step must not prepare any arrays")
                        }),
                        Ok(false)
                    );
                    assert_eq!(steps(&writer), [1]);

                    if index == 0 {
                        delayed.release.wait("release", timeout).unwrap();
                    }
                    writer.wait().unwrap();
                    assert_eq!(writer.save_async(4, number(4), SaveOptions::new()), Ok(true));
                    writer.wait().unwrap();
                    assert_eq!(steps(&writer), [1, 4]);
                });
            }
        });
    }

    #[test]
    fn test_checkpointer_save_async_shared_previous_failure() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = test_context().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let mut writer = Checkpointer::new(directory, context, CheckpointerOptions::new()).unwrap();
                    let failed = writer.start_save(
                        1,
                        SaveOptions::new(),
                        None,
                        |_| Ok(()),
                        |(), _, _| Err(CheckpointError::Canceled),
                    );
                    assert_eq!(failed, Ok(true));

                    // Only the primary already collected the error. The next offer must surface the peer's uncollected
                    // cancellation on both writers before starting another worker.
                    if index == 0 {
                        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
                    }
                    assert_eq!(writer.save_async(2, number(2), SaveOptions::new()), Err(CheckpointError::Canceled));
                    assert_eq!(steps(&writer), Vec::<u64>::new());
                    assert_eq!(writer.wait(), Ok(()));
                    assert_eq!(writer.save_async(2, number(2), SaveOptions::new()), Ok(true));
                    writer.wait().unwrap();
                    assert_eq!(steps(&writer), [2]);
                });
            }
        });
    }

    #[test]
    fn test_checkpointer_save_async_with() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let mut writer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        let caller = thread::current().id();
        let mut prepared = Vec::new();
        let mut prepare = |step| {
            assert_eq!(thread::current().id(), caller);
            prepared.push(step);
            Ok(number(step))
        };

        assert_eq!(writer.save_async_with(1, SaveOptions::new(), || prepare(1)), Ok(false));
        assert_eq!(writer.save_async_with(2, SaveOptions::new(), || prepare(2)), Ok(true));
        assert_eq!(writer.load(None, number_type()), Ok(number(2)));
        assert_eq!(writer.save_async_with(2, SaveOptions::new(), || prepare(2)), Ok(false));

        let existing = root.path().join("4");
        fs::create_dir(&existing).unwrap();
        assert_eq!(
            writer.save_async_with(4, SaveOptions::new(), || prepare(4)),
            Err(CheckpointError::ExistingCheckpoint { path: existing.display().to_string() }),
        );
        assert_eq!(prepared, [2]);
        assert_eq!(steps(&writer), [2]);
    }

    #[test]
    fn test_checkpointer_save_async_with_shared_failure() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = test_context().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let mut writer = Checkpointer::new(directory, context, CheckpointerOptions::new()).unwrap();
                    let error = CheckpointError::InvalidArgument { message: "cannot stage".to_string() };
                    let result = writer.save_async_with(1, SaveOptions::new(), || {
                        if index == 1 { Err(error.clone()) } else { Ok(number(1)) }
                    });
                    let expected = if index == 1 {
                        error
                    } else {
                        CheckpointError::Barrier {
                            key: "ryft-checkpointer-save".to_string(),
                            message: format!("process 1 failed: {error}"),
                        }
                    };
                    assert_eq!(result, Err(expected));
                    assert!(writer.pending.is_none());
                    assert_eq!(steps(&writer), Vec::<u64>::new());
                    assert!(!directory.join("1").exists());

                    // No worker was allowed to publish. The same step is still eligible.
                    assert_eq!(writer.save_async_with(1, SaveOptions::new(), || Ok(number(2))), Ok(true));
                    writer.wait().unwrap();
                    assert_eq!(steps(&writer), [1]);
                });
            }
        });
        assert_eq!(test_context().load(directory.join("1"), number_type()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_save_checkpointables_async() {
        let root = tempfile::tempdir().unwrap();
        let (sender, reports) = channel();
        let context = Context::without_handler().with_statistics_reporter(move |report| sender.send(report).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        let entries = OwnedCheckpointables::new().with("model", test_context().handler().clone(), number(7)).with(
            "epoch",
            JsonHandler::default(),
            json!(2),
        );
        assert_eq!(checkpointer.save_checkpointables_async(7, entries, with_loss(0.25)), Ok(true));
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(0.25));
        assert_eq!(checkpointer.wait(), Ok(()));
        assert_eq!(
            checkpointer.save_checkpointables_async(7, OwnedCheckpointables::new(), SaveOptions::new()),
            Ok(false),
        );
        assert_eq!(checkpointer.load_checkpointable(None, "epoch", &JsonHandler::default(), ()), Ok(json!(2)));

        let reports = reports.try_iter().collect::<Vec<_>>();
        assert_eq!(reports.len(), 3);
        assert_eq!(reports[0].outcome(), CheckpointOutcome::Completed);
        assert_eq!(reports[1].outcome(), CheckpointOutcome::Skipped);
        assert_eq!(reports[2].operation(), CheckpointOperation::Load);
        assert_eq!(reports[2].step(), Some(7));
    }

    #[test]
    fn test_checkpointer_save_checkpointables_async_with() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap());
        let mut writer = Checkpointer::new(root.path(), Context::without_handler(), options).unwrap();
        let caller = thread::current().id();
        let mut prepared = Vec::new();
        let mut prepare = |step| {
            assert_eq!(thread::current().id(), caller);
            prepared.push(step);
            Ok(OwnedCheckpointables::new().with("model", test_context().handler().clone(), number(step)).with(
                "epoch",
                JsonHandler::default(),
                json!(step),
            ))
        };

        assert_eq!(writer.save_checkpointables_async_with(1, SaveOptions::new(), || prepare(1)), Ok(false));
        assert_eq!(writer.save_checkpointables_async_with(2, with_loss(0.25), || prepare(2)), Ok(true));
        assert_eq!(writer.latest().unwrap().metric("loss"), Some(0.25));
        let handler = test_context().handler().clone();
        assert_eq!(writer.load_checkpointable(None, "model", &handler, number_type()), Ok(number(2)));
        assert_eq!(writer.load_checkpointable(None, "epoch", &JsonHandler::default(), ()), Ok(json!(2)));
        assert_eq!(writer.save_checkpointables_async_with(2, SaveOptions::new(), || prepare(2)), Ok(false));

        let existing = root.path().join("4");
        fs::create_dir(&existing).unwrap();
        assert_eq!(
            writer.save_checkpointables_async_with(4, SaveOptions::new(), || prepare(4)),
            Err(CheckpointError::ExistingCheckpoint { path: existing.display().to_string() }),
        );
        assert_eq!(prepared, [2]);
        assert_eq!(steps(&writer), [2]);
    }

    #[test]
    fn test_checkpointer_save_checkpointables_async_with_preemption() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = Context::without_handler().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let signal = PreemptionSignal::new();
                    let options = CheckpointerOptions::new()
                        .with_save_decision_policy(PreemptionCheckpointingPolicy)
                        .with_preemption_signal(signal.clone());
                    let mut writer = Checkpointer::new(directory, context, options).unwrap();
                    let mut prepared = Vec::new();
                    for step in 1..=2u64 {
                        // Only one process receives the notice. Both have to prepare their values for the same step.
                        if index == 1 && step == 2 {
                            signal.notify();
                        }

                        let accepted = writer.save_checkpointables_async_with(step, SaveOptions::new(), || {
                            prepared.push(step);
                            Ok(OwnedCheckpointables::new().with("epoch", JsonHandler::default(), json!(step)))
                        });
                        assert_eq!(accepted, Ok(step == 2));
                    }

                    assert_eq!(writer.wait(), Ok(()));
                    assert_eq!(prepared, [2]);
                    assert!(writer.reached_preemption());
                });
            }
        });
        let path = directory.join("2");
        assert_eq!(load_checkpointable(path, "epoch", &JsonHandler::default(), ()), Ok(json!(2)));
    }

    #[test]
    fn test_checkpointer_save_checkpointables_async_with_shared_failure() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = Context::without_handler().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let mut writer = Checkpointer::new(directory, context, CheckpointerOptions::new()).unwrap();
                    let error = CheckpointError::InvalidArgument { message: "cannot stage".to_string() };
                    let result = writer.save_checkpointables_async_with(1, SaveOptions::new(), || {
                        if index == 1 { Err(error.clone()) } else { Ok(OwnedCheckpointables::new()) }
                    });
                    let expected = if index == 1 {
                        error
                    } else {
                        CheckpointError::Barrier {
                            key: "ryft-checkpointer-save".to_string(),
                            message: format!("process 1 failed: {error}"),
                        }
                    };
                    assert_eq!(result, Err(expected));
                    assert!(writer.pending.is_none());
                    assert_eq!(steps(&writer), Vec::<u64>::new());
                });
            }
        });
        assert!(!directory.join("1").exists());
    }

    #[test]
    fn test_checkpointer_cancel() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        let reader = checkpointer.loads.start();
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.cancel(2), Cancellation::TooLate);
        assert_eq!(checkpointer.cancel(1), Cancellation::Requested);

        // The save waits for readers to finish. Let it observe the cancellation before joining the worker.
        drop(reader);
        assert_eq!(checkpointer.wait(), Err(CheckpointError::Canceled));
        assert_eq!(checkpointer.cancel(1), Cancellation::TooLate);
        assert_eq!(checkpointer.latest(), None);
        assert_eq!(checkpointer.directory().list(), Ok(Vec::new()));

        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));
        wait_for_background_save(&checkpointer);
        assert_eq!(checkpointer.cancel(1), Cancellation::TooLate);
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(1)));
    }

    #[test]
    fn test_checkpointer_wait() {
        /// Fails on the worker after the new checkpoint becomes visible.
        struct PanickingPolicy;

        impl PreservationPolicy for PanickingPolicy {
            fn should_preserve(&self, checkpoints: &[StepMetadata]) -> Vec<bool> {
                panic!("cannot rank step {}", checkpoints.last().unwrap().step());
            }
        }

        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_preservation_policy(PanickingPolicy);
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));

        // The policy runs after publication. Joining reports its panic once and recovers the committed entry.
        assert_eq!(
            checkpointer.wait(),
            Err(CheckpointError::WorkerPanicked { message: "cannot rank step 1".to_string() }),
        );
        assert_eq!(checkpointer.wait(), Ok(()));
        assert!(checkpointer.latest().unwrap().commit_timestamp_nanoseconds().is_some());
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(1)));
    }

    #[test]
    fn test_checkpointer_check_for_errors() {
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("write_complete", "1")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        checkpointer.save_async(1, number(1), SaveOptions::new()).unwrap();
        wait_for_background_save(&checkpointer);

        assert_eq!(checkpointer.check_for_errors(), Err(barrier_failure(root.path(), "write_complete", "1")));
        assert_eq!(checkpointer.latest(), None);
        assert_eq!(checkpointer.check_for_errors(), Ok(()));
    }

    #[test]
    fn test_checkpointer_load() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(
            checkpointer.load(None, number_type()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("`{}` holds no checkpoint", root.path().display()),
            }),
        );

        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();
        checkpointer.save(2, &number(2), &SaveOptions::new()).unwrap();
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(2)));
        assert_eq!(checkpointer.load(Some(1), number_type()), Ok(number(1)));
        assert_eq!(
            checkpointer.load(Some(3), number_type()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 3 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_load_async() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(
            checkpointer.load_async(None, number_type()).unwrap_err(),
            CheckpointError::MissingCheckpoint { message: format!("`{}` holds no checkpoint", root.path().display()) },
        );

        // Selecting the latest step joins the pending save before the read starts.
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        let mut latest = checkpointer.load_async(None, number_type()).unwrap();
        let mut first = checkpointer.load_async(Some(1), number_type()).unwrap();
        assert_eq!(
            checkpointer.load_async(Some(3), number_type()).unwrap_err(),
            CheckpointError::MissingCheckpoint {
                message: format!("step 3 has no checkpoint in `{}`", root.path().display()),
            },
        );

        // The responses retain their results independently of the checkpointer and the files on disk.
        assert_eq!(checkpointer.delete(1), Ok(()));
        assert_eq!(checkpointer.close(), Ok(()));
        assert_eq!(first.result(Some(Duration::from_secs(10))), Ok(number(1)));
        assert_eq!(latest.result(Some(Duration::from_secs(10))), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_load_async_errors() {
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("write_complete", "2")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(
            checkpointer.load_async(None, number_type()).unwrap_err(),
            barrier_failure(root.path(), "write_complete", "2"),
        );
        assert_eq!(steps(&checkpointer), vec![1]);

        // A read error belongs to the response. Waiting for saves leaves it available to the caller.
        let mut response = checkpointer.load_async(None, ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(checkpointer.wait(), Ok(()));
        assert_eq!(
            response.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::InvalidArray {
                name: "$".to_string(),
                message: "parameter `$` must have type `f32[]` but the stored array has type `i64[]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpointer_load_async_panic() {
        let root = tempfile::tempdir().unwrap();
        let loading = ParameterizedOptions::new().with_names(|_| panic!("invalid mapping"));
        let context = Context::new(test_context().handler().clone().with_options(loading));
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));

        let mut response = checkpointer.load_async(None, number_type()).unwrap();
        assert_eq!(
            response.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::WorkerPanicked { message: "invalid mapping".to_string() }),
        );

        // Unwinding must release the reader so deletion can proceed.
        let (finished, completion) = sync_channel(1);
        let writer = thread::spawn(move || finished.send(checkpointer.delete(1)).unwrap());
        assert_eq!(completion.recv_timeout(Duration::from_secs(10)), Ok(Ok(())));
        writer.join().unwrap();
        assert!(!root.path().join("1").exists());
    }

    #[test]
    fn test_checkpointer_load_async_preservation() {
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let timeout = Some(Duration::from_secs(10));
        let context = paused_load_context(&barrier, timeout);
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(root.path(), context, options).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));

        // Hold the reader between opening the checkpoint and restoring the array. Step 2 would remove step 1.
        let mut response = checkpointer.load_async(None, number_type()).unwrap();
        barrier.wait("reading", timeout).unwrap();
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        let (finished, completion) = sync_channel(1);
        let writer = thread::spawn(move || {
            let result = checkpointer.wait();
            finished.send(result).unwrap();
            checkpointer
        });
        let early = completion.recv_timeout(Duration::from_millis(50));
        barrier.wait("release", timeout).unwrap();
        assert_eq!(early, Err(RecvTimeoutError::Timeout));
        assert_eq!(completion.recv_timeout(Duration::from_secs(10)), Ok(Ok(())));
        let checkpointer = writer.join().unwrap();
        assert_eq!(steps(&checkpointer), vec![2]);
        assert!(!root.path().join("1").exists());
        assert_eq!(response.result(timeout), Ok(number(1)));
    }

    #[test]
    fn test_checkpointer_load_checkpointable() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer =
            Checkpointer::new(root.path(), Context::without_handler(), CheckpointerOptions::new()).unwrap();
        let json_handler = JsonHandler::default();
        let config = json!({"layers": 2});
        let checkpointables = Checkpointables::new().with("config", &json_handler, &config);
        checkpointer.save_checkpointables(1, &checkpointables, &SaveOptions::new()).unwrap();

        assert_eq!(checkpointer.load_checkpointable(Some(1), "config", &json_handler, ()).as_ref(), Ok(&config));
        assert_eq!(
            checkpointer.load_checkpointable(Some(1), "missing", &json_handler, ()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!(
                    "checkpoint `{}` has no checkpointable named `missing`",
                    root.path().join("1").display(),
                ),
            }),
        );
    }

    #[test]
    fn test_checkpointer_load_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        let context = test_context();
        let model = number(7);
        let epoch = json!(2);
        let json = JsonHandler::default();
        let entries = Checkpointables::new().with("model", context.handler(), &model).with("epoch", &json, &epoch);
        assert_eq!(checkpointer.save_checkpointables(7, &entries, &SaveOptions::new()), Ok(true));

        let requests = (("epoch", &json, ()), ("model", context.handler(), number_type()));
        assert_eq!(checkpointer.load_checkpointables(Some(7), requests), Ok((json!(2), number(7))));

        // Even an empty group must resolve the requested step.
        assert_eq!(
            checkpointer.load_checkpointables(Some(8), ()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 8 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_load_checkpointables_async() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        let entries = OwnedCheckpointables::new().with("state", test_context().handler().clone(), number(1)).with(
            "epoch",
            JsonHandler::default(),
            json!(2),
        );
        assert_eq!(checkpointer.save_checkpointables_async(1, entries, SaveOptions::new()), Ok(true));

        let requests =
            (("state", test_context().handler().clone(), number_type()), ("epoch", JsonHandler::default(), ()));
        let mut response = checkpointer.load_checkpointables_async(None, requests).unwrap();
        assert_eq!(checkpointer.save(2, &number(2), &SaveOptions::new()), Ok(true));
        assert_eq!(steps(&checkpointer), [2]);
        assert_eq!(response.result(None), Ok((number(1), json!(2))));
        assert_eq!(checkpointer.load_checkpointables_async(None, ()).unwrap().result(None), Ok(()));
    }

    #[test]
    fn test_checkpointer_state_metadata() {
        let root = tempfile::tempdir().unwrap();
        let options = with_loss(0.5).with_custom_metadata(json!("note"));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), options), Ok(true));

        let metadata = checkpointer.state_metadata(1).unwrap();
        assert!(checkpointer.pending.is_none());
        assert_eq!(metadata.step(), 1);
        let checkpoint: &CheckpointMetadata<ParameterizedMetadata> = &metadata;
        assert_eq!(checkpoint, &parameterized_metadata(root.path().join("1"), "state").unwrap());
        assert_eq!(
            metadata.metadata(),
            &ParameterizedMetadata::new("test", vec![ParameterMetadata::new(ParameterPath::root(), DataType::I64, [])]),
        );
        assert_eq!(metadata.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(metadata.custom_metadata(), &json!("note"));
    }

    #[test]
    fn test_checkpointer_state_metadata_unfinalized() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context().with_publication_mode(PublicationMode::CommitFile);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // Each query checks that the step is still finalized even though it remains in the cached history.
        let path = root.path().join("1");
        fs::remove_file(path.join(COMMIT_SUCCESS_FILE_NAME)).unwrap();
        let error = CheckpointError::UnfinalizedCheckpoint { path: path.display().to_string() };
        assert_eq!(checkpointer.state_metadata(1), Err(error.clone()));
        assert_eq!(checkpointer.checkpointable_metadata(1, "state", test_context().handler()), Err(error.clone()));
        assert_eq!(checkpointer.checkpointables_metadata(1), Err(error));
    }

    #[test]
    fn test_checkpointer_checkpointable_metadata() {
        struct FileSize<'o>(&'o str);

        impl CheckpointableHandler for FileSize<'_> {
            fn name(&self) -> String {
                "FileSize".to_string()
            }
        }

        impl CheckpointableInspector for FileSize<'_> {
            type Metadata = u64;

            fn metadata(&self, directory: &FileSystemPath) -> Result<u64, CheckpointError> {
                Ok(directory.join(self.0).size()?)
            }
        }

        let root = tempfile::tempdir().unwrap();
        let mut checkpointer =
            Checkpointer::new(root.path(), Context::without_handler(), CheckpointerOptions::new()).unwrap();
        let handler = JsonHandler::new("position.json").unwrap();
        let position = json!(42);
        let entries = Checkpointables::new().with("loader", &handler, &position);
        assert_eq!(checkpointer.save_checkpointables(3, &entries, &with_loss(0.5)), Ok(true));

        // A different handler can inspect the file without decoding the saved JSON.
        let inspector = FileSize(handler.filename());
        let metadata = checkpointer.checkpointable_metadata(3, "loader", &inspector).unwrap();
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.metric("loss"), Some(0.5));
        assert_eq!(*metadata.metadata(), 2);
        assert_eq!(
            checkpointer.checkpointable_metadata(2, "loader", &inspector),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 2 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_checkpointables_metadata() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));

        // The query joins the worker before reading the published checkpoint.
        let metadata = checkpointer.checkpointables_metadata(1).unwrap();
        assert!(checkpointer.pending.is_none());
        assert_eq!(metadata.step(), 1);
        assert_eq!(*metadata, checkpointables_metadata(root.path().join("1")).unwrap());
        assert_eq!(metadata.metadata(), &BTreeMap::from([("state".to_string(), "ParameterizedHandler".to_string())]));
    }

    #[test]
    fn test_checkpointer_inspect_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer =
            Checkpointer::new(root.path(), Context::without_handler(), CheckpointerOptions::new()).unwrap();
        let inspector = test_context().handler().clone();
        let entries = OwnedCheckpointables::new().with("model", inspector.clone(), vec![number(1)]).with(
            "count",
            inspector.clone(),
            number(2),
        );
        assert_eq!(checkpointer.save_checkpointables_async(3, entries, with_loss(0.5)), Ok(true));

        // Inspection waits for publication and returns the entries in request order.
        let requests = (("count", &inspector), ("model", &inspector));
        let metadata = checkpointer.inspect_checkpointables(3, requests).unwrap();
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.metric("loss"), Some(0.5));
        assert_eq!(metadata.metadata().0.parameters()[0].path(), &ParameterPath::root());
        assert_eq!(metadata.metadata().1.parameters()[0].path(), &ParameterPath::root().index(0));
        assert_eq!(
            checkpointer.inspect_checkpointables(4, ()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 4 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_inspect_checkpointables_statistics() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        context.save(root.path().join("3"), &number(7), &SaveOptions::new()).unwrap();
        let (sender, reports) = channel();
        let measured = test_context().with_statistics_reporter(move |report| sender.send(report).unwrap());
        let options = CheckpointerOptions::new().with_custom_metadata(json!("run"));
        let mut checkpointer = Checkpointer::new(root.path(), measured, options).unwrap();

        checkpointer.state_metadata(3).unwrap();
        checkpointer.checkpointable_metadata(3, "state", context.handler()).unwrap();
        checkpointer.checkpointables_metadata(3).unwrap();
        checkpointer.inspect_checkpointables(3, (("state", context.handler()),)).unwrap();
        checkpointer.root_metadata().unwrap();

        // Each call reports one load. Inspecting a parameter also reads its entry's metadata.
        let reads = reports
            .try_iter()
            .map(|report| {
                assert_eq!(report.operation(), CheckpointOperation::Load);
                assert_eq!(report.outcome(), CheckpointOutcome::Completed);
                (report.step(), report.read_requests())
            })
            .collect::<Vec<_>>();
        assert_eq!(reads, [(Some(3), 2), (Some(3), 2), (Some(3), 1), (Some(3), 2), (None, 1)]);
    }

    #[test]
    fn test_checkpointer_root_metadata() {
        let root = tempfile::tempdir().unwrap();
        let checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.root_metadata(), Ok(None));

        // Opening an existing run with different options must preserve its original metadata.
        let options = CheckpointerOptions::new().with_custom_metadata(json!({"model": "a"}));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(checkpointer.root_metadata(), Ok(Some(RootMetadata::new(json!({"model": "a"})))));
        let options = CheckpointerOptions::new().with_custom_metadata(json!({"model": "b"}));
        let other = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(other.root_metadata(), Ok(Some(RootMetadata::new(json!({"model": "a"})))));

        // The root metadata directory is never mistaken for a step.
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();
        checkpointer.reload().unwrap();
        assert_eq!(steps(&checkpointer), vec![1]);
    }

    #[test]
    fn test_checkpointer_delete() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();
        checkpointer.save(2, &number(2), &SaveOptions::new()).unwrap();

        assert_eq!(checkpointer.delete(1), Ok(()));
        assert_eq!(steps(&checkpointer), vec![2]);
        assert!(!root.path().join("1").exists());

        assert_eq!(
            checkpointer.delete(1),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 1 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_delete_interrupted() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
        let directory = FileSystemPath::new(filesystem, root.path());
        let mut checkpointer = Checkpointer::new(directory, test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // An interrupted deletion can leave the directory without its publication marker. Reusing this step requires
        // overwrite permission.
        assert_eq!(
            checkpointer.delete(1),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            })),
        );
        assert_eq!(checkpointer.latest(), None);
        assert_eq!(
            checkpointer.save_async(1, number(2), SaveOptions::new().with_force(true)),
            Err(CheckpointError::ExistingCheckpoint { path: root.path().join("1").display().to_string() }),
        );
        assert_eq!(checkpointer.save_async(1, number(2), SaveOptions::new().with_overwrite(true)), Ok(true));
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_delete_missing_barrier() {
        let root = tempfile::tempdir().unwrap();
        test_context().save(root.path().join("1"), &number(1), &SaveOptions::new()).unwrap();
        let context = test_context().with_multiprocessing_options(MultiprocessingOptions::new(0, 2).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        // Reading needs no coordination. Deletion must wait for readers on the other process.
        assert_eq!(
            checkpointer.delete(1),
            Err(CheckpointError::InvalidArgument {
                message: "2 processes that share a primary process need a barrier".to_string(),
            }),
        );
        assert_eq!(steps(&checkpointer), [1]);
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(1)));
    }

    #[test]
    fn test_checkpointer_delete_failed_barrier() {
        let root = tempfile::tempdir().unwrap();
        test_context().save(root.path().join("1"), &number(1), &SaveOptions::new()).unwrap();
        let barrier = failing_barrier(root.path(), &[("delete_complete", "1")]);
        let processes = MultiprocessingOptions::new(1, 2).unwrap().with_barrier(barrier);
        let context = test_context().with_multiprocessing_options(processes);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        // The primary did not remove the step. The peer must still see it after the barrier fails.
        assert_eq!(checkpointer.delete(1), Err(barrier_failure(root.path(), "delete_complete", "1")));
        assert_eq!(steps(&checkpointer), [1]);
    }

    #[test]
    fn test_checkpointer_delete_async() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        let reader = checkpointer.loads.start();
        assert_eq!(checkpointer.delete_async(1), Ok(()));
        assert_eq!(steps(&checkpointer), [1]);
        assert_eq!(checkpointer.directory().join("1").is_checkpoint_finalized(), Ok(true));

        // Deletion waits for the last reader to finish before it can remove the checkpoint.
        drop(reader);

        // Reusing the number joins the deletion before making the next decision.
        assert_eq!(checkpointer.save(1, &number(2), &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(2)));
        assert_eq!(checkpointer.delete_async(1), Ok(()));
        assert_eq!(checkpointer.close(), Ok(()));
        let reopened = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(reopened.latest(), None);
    }

    #[test]
    fn test_checkpointer_cleanup_generations() {
        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let timeout = Some(Duration::from_secs(10));
        let context = paused_load_context(&barrier, timeout);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        let path = checkpointer.latest().unwrap().path().clone();
        let editor = test_context();
        let mut first = editor.begin_edit(&path, &path, "first").unwrap();
        first.save("state", editor.handler(), &number(2)).unwrap();
        first.finalize().unwrap();
        let old = PersistedCheckpointMetadata::read(&path).unwrap().entry_directory(&path).unwrap();

        // Hold the reader on the first edit while an independent context publishes a second one.
        let mut response = checkpointer.load_async(None, number_type()).unwrap();
        barrier.wait("reading", timeout).unwrap();
        let mut second = editor.begin_edit(&path, &path, "second").unwrap();
        second.save("state", editor.handler(), &number(3)).unwrap();
        second.finalize().unwrap();
        assert_eq!(checkpointer.reload(), Ok(()));
        assert_eq!(editor.load(&path, number_type()), Ok(number(3)));

        let (finished, completion) = sync_channel(1);
        let cleanup = thread::spawn(move || finished.send(checkpointer.cleanup_generations(1)).unwrap());
        let early = completion.recv_timeout(Duration::from_millis(50));
        barrier.wait("release", timeout).unwrap();
        assert_eq!(early, Err(RecvTimeoutError::Timeout));
        assert_eq!(completion.recv_timeout(Duration::from_secs(10)), Ok(Ok(())));
        cleanup.join().unwrap();
        assert_eq!(response.result(timeout), Ok(number(2)));
        assert_eq!(old.exists(), Ok(false));
        assert_eq!(editor.load(&path, number_type()), Ok(number(3)));
    }

    #[test]
    fn test_checkpointer_reload() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // Checkpoints that another process adds or removes appear after reloading.
        test_context().save(root.path().join("5"), &number(5), &with_loss(0.1)).unwrap();
        fs::remove_file(root.path().join("1").join(CHECKPOINT_METADATA_FILE_NAME)).unwrap();
        assert_eq!(steps(&checkpointer), vec![1]);
        assert_eq!(checkpointer.reload(), Ok(()));
        assert_eq!(steps(&checkpointer), vec![5]);
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(0.1));
    }

    #[test]
    fn test_checkpointer_close() {
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("write_complete", "1")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.close(), Err(barrier_failure(root.path(), "write_complete", "1")));
    }

    #[test]
    fn test_checkpointer_drop() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));

        // Verify that dropping the checkpointer waits for publication even without an explicit `wait` or `close`.
        drop(checkpointer);
        assert_eq!(test_context().load(root.path().join("1"), number_type()), Ok(number(1)));
    }

    #[test]
    fn test_checkpointer_load_parameters() {
        let root = tempfile::tempdir().unwrap();
        let (sender, reports) = channel();
        let context = test_context().with_statistics_reporter(move |report| sender.send(report).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        let entries = OwnedCheckpointables::new().with("model", test_context().handler().clone(), vec![number(2)]);
        assert_eq!(checkpointer.save_checkpointables_async(2, entries, SaveOptions::new()), Ok(true));

        // Loading the latest step joins its save. Each load reports the actual step exactly once.
        assert_eq!(
            checkpointer.load_parameters(None, "model"),
            Ok(BTreeMap::from([(ParameterPath::root().index(0), number(2))])),
        );
        assert_eq!(
            checkpointer.load_parameters(Some(1), "state"),
            Ok(BTreeMap::from([(ParameterPath::root(), number(1))])),
        );
        let loads = reports
            .try_iter()
            .filter(|report| report.operation() == CheckpointOperation::Load)
            .map(|report| report.step())
            .collect::<Vec<_>>();
        assert_eq!(loads, vec![Some(2), Some(1)]);
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_checkpointer_load_and_broadcast() {
        let root = tempfile::tempdir().unwrap();
        let mut writer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(writer.save(1, &number(11), &SaveOptions::new()), Ok(true));
        assert_eq!(writer.save(2, &number(22), &SaveOptions::new()), Ok(true));

        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let timeout = Some(Duration::from_secs(10));
        with_two_processes(|index, runtime| {
            let options = CpuClientOptions { device_count: Some(1), ..Default::default() };
            let session = Session::builder()
                .platform(Platform::Cpu)
                .client_options(ClientOptions::CPU(options))
                .distributed_runtime(runtime.clone())
                .build()
                .unwrap();
            let mesh = session.mesh([MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(TestFormat));
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(timeout);
            let (sender, reports) = channel();
            let context = Context::new(handler)
                .with_multiprocessing_options(processes)
                .with_statistics_reporter(move |report| sender.send(report).unwrap());
            let mut reader = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

            let first = reader.load_and_broadcast(Some(1), number_type()).unwrap();
            assert_eq!(first.copy_to_host().unwrap(), number(11));

            // Different requests are valid when they identify the same checkpoint.
            let mut response = reader.load_and_broadcast_async((index == 0).then_some(2), number_type()).unwrap();
            assert_eq!(response.result(timeout).unwrap().copy_to_host().unwrap(), number(22));
            let loads = reports
                .try_iter()
                .filter(|report| report.operation() == CheckpointOperation::Load)
                .map(|report| report.step())
                .collect::<Vec<_>>();
            assert_eq!(loads, vec![Some(1), Some(2)]);

            // A missing step on one process must stop both before either worker starts.
            let error = reader.load_and_broadcast_async((index == 0).then_some(3), number_type()).unwrap_err();
            let missing = CheckpointError::MissingCheckpoint {
                message: format!("step 3 has no checkpoint in `{}`", root.path().display()),
            };
            if index == 0 {
                assert_eq!(error, missing);
            } else {
                assert_eq!(
                    error,
                    CheckpointError::Barrier {
                        key: "restore-history".to_string(),
                        message: format!("process 0 failed: {missing}"),
                    },
                );
            }

            let error = reader.load_and_broadcast((index == 0).then_some(1), number_type()).unwrap_err();
            assert_eq!(
                error,
                CheckpointError::InvalidArgument { message: "participants selected different checkpoints".to_string() },
            );
        });
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_checkpointer_load_and_broadcast_async() {
        let root = tempfile::tempdir().unwrap();
        let mut writer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(writer.save(1, &number(11), &SaveOptions::new()), Ok(true));

        let session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let mesh = session.mesh([MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let timeout = Some(Duration::from_secs(10));
        let options = paused_load_context(&barrier, timeout).handler().options().clone();
        let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(TestFormat));
        let context = Context::new(handler.with_options(options));
        let mut reader = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();

        let mut response = reader.load_and_broadcast_async(None, number_type()).unwrap();
        barrier.wait("reading", timeout).unwrap();
        assert_eq!(*reader.loads.count.lock().unwrap(), 1);
        barrier.wait("release", timeout).unwrap();
        assert_eq!(response.result(timeout).unwrap().copy_to_host().unwrap(), number(11));
        assert_eq!(*reader.loads.count.lock().unwrap(), 0);
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_checkpointer_load_checkpointables_and_broadcast() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path();
        let mut writer = Checkpointer::new(directory, test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(writer.save(1, &number(1), &SaveOptions::new()), Ok(true));
        let host = test_context();
        let model = number(22);
        let json = JsonHandler::default();
        let entries = Checkpointables::new().with("model", host.handler(), &model).with("epoch", &json, &2);
        assert_eq!(writer.save_checkpointables(2, &entries, &SaveOptions::new()), Ok(true));

        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let (sender, reports) = channel();
                let context = Context::without_handler()
                    .with_multiprocessing_options(processes)
                    .with_statistics_reporter(move |report| sender.send(report).unwrap());
                scope.spawn(move || {
                    let mut reader = Checkpointer::new(directory, context, CheckpointerOptions::new()).unwrap();
                    let host = test_context();
                    let requests = (("epoch", JsonHandler::default(), ()), ("model", host.handler(), number_type()));
                    let step = (index == 0).then_some(2);
                    assert_eq!(reader.load_checkpointables_and_broadcast(step, requests), Ok((json!(2), number(22))));
                    let loads = reports
                        .try_iter()
                        .filter(|report| report.operation() == CheckpointOperation::Load)
                        .map(|report| report.step())
                        .collect::<Vec<_>>();
                    assert_eq!(loads, [Some(2)]);

                    // Even an empty group must agree on the selected step.
                    assert_eq!(
                        reader.load_checkpointables_and_broadcast((index == 0).then_some(1), ()),
                        Err(CheckpointError::InvalidArgument {
                            message: "participants selected different checkpoints".to_string(),
                        }),
                    );
                });
            }
        });
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_checkpointer_load_checkpointables_and_broadcast_async() {
        /// A managed step restored by a single worker.
        #[derive(crate::Checkpointable, Debug, PartialEq)]
        #[checkpoint(crate = "crate")]
        struct State {
            /// Training epoch saved alongside the model.
            #[checkpoint(json)]
            epoch: u64,

            /// Array whose load pauses while the caller checks the reader count.
            model: Array,
        }

        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let timeout = Some(Duration::from_secs(10));
        let context = paused_load_context(&barrier, timeout);
        let mut reader = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        let entries = OwnedCheckpointables::new().with("model", test_context().handler().clone(), number(42)).with(
            "epoch",
            JsonHandler::default(),
            3,
        );
        assert_eq!(reader.save_checkpointables_async(7, entries, SaveOptions::new()), Ok(true));

        // Selecting the latest step joins its save and keeps it available until the last entry loads.
        let request = State::checkpoint_loads(reader.context(), number_type());
        let mut response = reader.load_checkpointables_and_broadcast_async(None, request).unwrap();
        barrier.wait("reading", timeout).unwrap();
        assert!(reader.pending.is_none());
        assert_eq!(*reader.loads.count.lock().unwrap(), 1);
        barrier.wait("release", timeout).unwrap();
        assert_eq!(response.result(timeout), Ok(State { model: number(42), epoch: 3 }));
        assert_eq!(*reader.loads.count.lock().unwrap(), 0);
    }

    #[test]
    fn test_checkpointer_debug() {
        let root = tempfile::tempdir().unwrap();
        let writer = Checkpointer::new(root.path(), Context::without_handler(), CheckpointerOptions::new()).unwrap();
        let directory = writer.directory();
        assert_eq!(
            format!("{writer:?}"),
            format!(
                "Checkpointer {{ directory: {directory:?}, checkpoint_count: 0, latest_step: None, \
                 pending: false, .. }}",
            ),
        );
    }
}
