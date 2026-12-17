//! Saving and resuming a training run.
//!
//! Give a [`Checkpointer`] a root directory, a [`Context`] for saving and loading, and [`CheckpointerOptions`] for
//! naming and managing steps. When you open the run, [`Checkpointer::new`] finds the finalized checkpoints whose names
//! match the [`StepNameFormat`]. To resume, pass [`None`] to [`Checkpointer::load`] for the latest checkpoint or
//! `Some(step)` for a particular step.
//!
//! # Choosing What to Save and Keep
//!
//! Call [`Checkpointer::save`] with a step number and the current state. The checkpointer considers only steps beyond
//! the latest checkpoint. Its [`SaveDecisionPolicy`] decides whether to save each new step. After a save, the
//! [`PreservationPolicy`] decides which older checkpoints to keep. For example, with [`FixedIntervalPolicy`] set to 10
//! and [`LatestN`] set to 2, offering steps 1 through 30 leaves steps 20 and 30 available to restore.
//!
//! Each saved step has its own directory. [`Checkpointer::save_checkpointables`] can store several named values
//! together, such as the model state and a training configuration. Both save functions use
//! [`Context::save_checkpointables`] to publish the step atomically. If every entry supplies its own handler, use
//! [`Context::without_handler`] and restore each value with [`Checkpointer::load_checkpointable`].
//!
//! The root [`CheckpointPath`] can use any [`FileSystem`](crate::FileSystem), including an object store. The context
//! selects the [publication mode](crate::PublicationMode) or uses the file system's default. On storage without real
//! directories, the root exists only while it contains data. Creating an empty root has no effect.
//!
//! The checkpointer caches [`CheckpointMetadata`] for each step so policies, [`Checkpointer::latest`] and
//! [`Checkpointer::checkpoints`] can inspect the history without reading storage. Call [`Checkpointer::reload`] to pick
//! up changes from another process. Optional [`RootMetadata`] describes the run as a whole and survives deletion of
//! individual steps.
//!
//! # Saving and Loading in the Background
//!
//! [`Checkpointer::save_async`] moves the state to a background thread. Only one save runs at a time. The new step
//! appears in the history immediately, before you know whether the save succeeded. Loading, inspecting a checkpoint,
//! deleting, reloading and saving synchronously all wait for the result. Call [`Checkpointer::wait`] to collect it
//! yourself or [`Checkpointer::check_for_errors`] to poll. The first function to join the thread reports any error
//! once. An error after publication can leave a finalized checkpoint in storage.
//!
//! [`Checkpointer::load_async`] waits for any pending save before selecting the step to read. Once the worker starts,
//! you can inspect the cached history or start another load. Call [`AsyncResponse::result`] on each response to
//! retrieve its state. Saving and deleting wait for readers to finish so that a checkpoint stays available throughout
//! the load.
//!
//! A [`PreemptionSignal`] lets the policy know when the process may have to stop. When several processes save together,
//! configure [`MultiprocessingOptions`](crate::MultiprocessingOptions) and make sure every process agrees on the steps
//! to save. See [`multiprocessing`](crate::multiprocessing) for the requirements on replicated parameters and save
//! decisions.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex};

use serde::{Deserialize, Serialize};

use crate::metadata::{read_json, write_json};
use crate::paths::read_finalized_checkpoint_metadata;
use crate::saving::timestamp_nanoseconds;
use crate::synchronization::Worker;
use crate::{
    AsyncResponse, CheckpointError, CheckpointMetadata as PathCheckpointMetadata, CheckpointPath,
    CheckpointableInspector, CheckpointableLoader, CheckpointableSaver, Checkpointables, Context, ParameterizedHandler,
    PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions, StepNameFormat, checkpointable_metadata,
    checkpointables_metadata, load_checkpointable,
};

pub mod preservation_policies;
pub mod save_decision_policies;

pub use preservation_policies::{
    AnyPreservationPolicy, BestN, EveryNSeconds, EveryNSteps, LatestN, MetricMode, PreservationPolicy, PreserveAll,
};
pub use save_decision_policies::{
    AnySavePolicy, ContinuousCheckpointingPolicy, DecisionContext, FixedIntervalPolicy, InitialSavePolicy,
    PreemptionCheckpointingPolicy, PreemptionSignal, SaveDecisionPolicy, SpecificStepsPolicy,
};

// TODO(eaplatanios): Review this module.

/// Subdirectory for [`RootMetadata`]. Its name cannot match a step, so scanning the root always skips it.
pub const ROOT_METADATA_DIRECTORY_NAME: &str = "metadata";

/// File that stores [`RootMetadata`] inside [`ROOT_METADATA_DIRECTORY_NAME`].
pub const ROOT_METADATA_FILE_NAME: &str = "_ROOT_METADATA";

/// A training step number paired with the [metadata for its checkpoint](crate::CheckpointMetadata).
///
/// Call [`step()`](Self::step) to get the training step. [`Deref`] lets you call the checkpoint's accessors directly
/// (e.g., `entry.path()` and `entry.metrics()`) or pass `&entry` to a function that takes
/// `&ryft_checkpoints::CheckpointMetadata<M>`.
///
/// The history in [`Checkpointer::checkpoints`] and the policies use `M = ()`. A pending save can appear in the history
/// before the writer creates [`PersistedCheckpointMetadata`].
///
/// For [`Checkpointer::state_metadata`] and [`Checkpointer::checkpointable_metadata`], the [`CheckpointableInspector`]
/// determines `M`. [`Checkpointer::checkpointables_metadata`] supplies a map from saved names to handler names. All
/// three queries wait for any pending save.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointMetadata<M = ()> {
    /// Training step number.
    step: u64,

    /// The same path, timestamps, custom metadata, metrics and query result available outside a training run.
    checkpoint: PathCheckpointMetadata<M>,
}

impl CheckpointMetadata {
    /// Describes a save of `step` at `path` that started at `initialization_timestamp_nanoseconds` nanoseconds since
    /// the Unix epoch. The new entry has no commit time or metrics and uses [`serde_json::Value::Null`] for custom
    /// metadata.
    #[inline]
    pub fn new(step: u64, path: CheckpointPath, initialization_timestamp_nanoseconds: u64) -> Self {
        Self { step, checkpoint: PathCheckpointMetadata::pending(path, initialization_timestamp_nanoseconds) }
    }

    /// Combines `step` and `path` with the timestamps, custom metadata and metrics from `persisted`.
    fn from_persisted_metadata(step: u64, path: CheckpointPath, persisted: &PersistedCheckpointMetadata) -> Self {
        Self { step, checkpoint: PathCheckpointMetadata::new(path, (), persisted) }
    }
}

impl<M> CheckpointMetadata<M> {
    /// Records the commit time in nanoseconds since the Unix epoch.
    #[inline]
    pub fn with_commit_timestamp_nanoseconds(self, commit_timestamp_nanoseconds: u64) -> Self {
        Self { checkpoint: self.checkpoint.with_commit_timestamp_nanoseconds(commit_timestamp_nanoseconds), ..self }
    }

    /// Replaces the custom JSON for this step.
    #[inline]
    pub fn with_custom_metadata(self, custom_metadata: serde_json::Value) -> Self {
        Self { checkpoint: self.checkpoint.with_custom_metadata(custom_metadata), ..self }
    }

    /// Sets the metrics for this step. Pass [`None`] to clear them.
    #[inline]
    pub fn with_metrics(self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        Self { checkpoint: self.checkpoint.with_metrics(metrics), ..self }
    }

    /// Attaches the query result `metadata`, replacing any previous result and preserving all other details of the
    /// step.
    #[inline]
    pub fn with_metadata<N>(self, metadata: N) -> CheckpointMetadata<N> {
        CheckpointMetadata { step: self.step, checkpoint: self.checkpoint.with_metadata(metadata) }
    }

    /// Returns the training step number.
    #[inline]
    pub fn step(&self) -> u64 {
        self.step
    }
}

impl<M> Deref for CheckpointMetadata<M> {
    type Target = PathCheckpointMetadata<M>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.checkpoint
    }
}

/// Custom JSON shared by the entire training run. The [`Checkpointer`] stores it in [`ROOT_METADATA_FILE_NAME`] under
/// [`ROOT_METADATA_DIRECTORY_NAME`], separately from the metadata of any one step.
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
    /// Returns [`CheckpointError::Io`] if the file is missing or unreadable and [`CheckpointError::InvalidFile`] if the
    /// contents do not decode as root metadata.
    pub fn read(root: &CheckpointPath) -> Result<Self, CheckpointError> {
        read_json(&Self::path(root))
    }

    /// Writes the run metadata under `root`, creating [`ROOT_METADATA_DIRECTORY_NAME`] if needed. This replaces an
    /// existing file. [`Checkpointer::new`] writes only when the file is absent.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if creating the directory or writing the file fails, or
    /// [`CheckpointError::InvalidFile`] if JSON serialization fails.
    pub fn write(&self, root: &CheckpointPath) -> Result<(), CheckpointError> {
        root.join(ROOT_METADATA_DIRECTORY_NAME).create_directory()?;
        write_json(&Self::path(root), self)
    }

    /// Returns the path to the run metadata file under `root`, whether or not it exists.
    #[inline]
    pub fn path(root: &CheckpointPath) -> CheckpointPath {
        root.join(ROOT_METADATA_DIRECTORY_NAME).join(ROOT_METADATA_FILE_NAME)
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
    #[inline]
    pub fn with_step_name_format(mut self, step_name_format: StepNameFormat) -> Self {
        self.step_name_format = step_name_format;
        self
    }

    /// Chooses which new steps to save. Use [`AnySavePolicy`] to accept a step when any of several policies accepts it.
    #[inline]
    pub fn with_save_decision_policy<P: 'static + SaveDecisionPolicy>(mut self, policy: P) -> Self {
        self.save_decision_policy = Box::new(policy);
        self
    }

    /// Chooses which older checkpoints to keep after each save. The newest step always survives this decision.
    #[inline]
    pub fn with_preservation_policy<P: 'static + PreservationPolicy>(mut self, policy: P) -> Self {
        self.preservation_policy = Box::new(policy);
        self
    }

    /// Supplies [`RootMetadata`] for the run. The checkpointer writes it at startup only if the file is missing.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = Some(custom_metadata);
        self
    }

    /// Enables or disables cleanup of interrupted saves at startup. Cleanup removes temporary directories and
    /// unfinalized step directories recognized by [`CheckpointPath::temporary_paths`]. Enable it only when no writer is
    /// using those directories.
    #[inline]
    pub fn with_cleanup_temporary_directories(mut self, cleanup_temporary_directories: bool) -> Self {
        self.cleanup_temporary_directories = cleanup_temporary_directories;
        self
    }

    /// Reports `preemption_signal` to the save policy through [`DecisionContext::reached_preemption`]. The policy still
    /// decides whether to save. To accept steps during preemption, combine [`PreemptionCheckpointingPolicy`] with your
    /// usual policy in [`AnySavePolicy`].
    #[inline]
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
}

impl Default for CheckpointerOptions {
    fn default() -> Self {
        Self {
            step_name_format: StepNameFormat::new(),
            save_decision_policy: Box::new(ContinuousCheckpointingPolicy::new(None)),
            preservation_policy: Box::new(PreserveAll),
            custom_metadata: None,
            cleanup_temporary_directories: false,
            preemption_signal: None,
        }
    }
}

/// Manages one training run in a root directory. The [default handler](Context::handler) determines how to save, load
/// and inspect `state`. With [`Context::without_handler`], you can still save, restore and inspect named entries and
/// manage the step history. See the [module documentation](crate::training) for the lifecycle of a save.
///
/// Dropping the checkpointer waits for any pending save and discards the result. Call [`Self::wait`] or [`Self::close`]
/// first to observe any save error. Each background load belongs to its [`AsyncResponse`] and can outlive the
/// checkpointer.
pub struct Checkpointer<H = ParameterizedHandler> {
    /// Join a pending save before releasing the context and policies it shares with the checkpointer.
    pending: Option<PendingSave>,

    /// Root of the run, shared by all step directories.
    directory: CheckpointPath,

    /// The checkpointer and its background thread share the same storage and coordination settings.
    context: Arc<Context<H>>,

    /// The worker needs the preservation policy after it publishes a step.
    options: Arc<CheckpointerOptions>,

    /// Checkpoints in increasing step order. Only the last entry can be provisional.
    checkpoints: Vec<CheckpointMetadata>,

    /// A save can prune older steps, so it must let readers finish before any process can remove their files.
    loads: Arc<ActiveLoads>,
}

impl<H> Checkpointer<H> {
    /// Opens the run at `directory`, creating the root if needed. The checkpointer takes ownership of `context` and
    /// `options` and loads the metadata of the finalized steps that match the configured [`StepNameFormat`].
    ///
    /// At startup the primary process can remove interrupted saves and write [`RootMetadata`] if the run has none.
    /// Processes sharing a primary must agree on whether to request cleanup or metadata. When either is requested, they
    /// wait for the primary to finish before scanning the root.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid step name format or a missing barrier when startup
    /// requires synchronization. Returns [`CheckpointError::Io`] for file system failures and propagates errors from
    /// the barrier, [`RootMetadata::write`] and [`PersistedCheckpointMetadata::read`].
    pub fn new<P: Into<CheckpointPath>>(
        directory: P,
        context: Context<H>,
        options: CheckpointerOptions,
    ) -> Result<Self, CheckpointError> {
        options.step_name_format().validate()?;

        let directory = directory.into();
        if !directory.is_directory()? {
            directory.create_directory()?;
        }

        let multiprocessing = context.multiprocessing_options();
        if multiprocessing.is_primary() {
            if options.cleanup_temporary_directories() {
                directory.cleanup_temporary_paths(options.step_name_format())?;
            }
            if let Some(custom_metadata) = options.custom_metadata()
                && !RootMetadata::path(&directory).exists()?
            {
                RootMetadata::new(custom_metadata.clone()).write(&directory)?;
            }
        }

        // Without this barrier, a peer could scan a directory that the primary is removing or miss the new root
        // metadata.
        if multiprocessing.process_count() > 1
            && multiprocessing.primary_process().is_some()
            && (options.cleanup_temporary_directories() || options.custom_metadata().is_some())
        {
            multiprocessing.synchronize(&format!("root_ready:{directory}"))?;
        }

        let mut checkpointer = Self {
            pending: None,
            directory,
            context: Arc::new(context),
            options: Arc::new(options),
            checkpoints: Vec::new(),
            loads: Arc::default(),
        };
        checkpointer.reload()?;
        Ok(checkpointer)
    }

    /// Returns the root directory of the run.
    #[inline]
    pub fn directory(&self) -> &CheckpointPath {
        &self.directory
    }

    /// Returns the context this checkpointer uses to save and load values.
    #[inline]
    pub fn context(&self) -> &Context<H> {
        &self.context
    }

    /// Returns the options of this checkpointer.
    #[inline]
    pub fn options(&self) -> &CheckpointerOptions {
        &self.options
    }

    /// Returns the cached history in increasing step order without waiting for a background save. The last entry can be
    /// provisional, and older entries may still appear until [`Self::wait`] collects the worker's result.
    #[inline]
    pub fn checkpoints(&self) -> &[CheckpointMetadata] {
        &self.checkpoints
    }

    /// Returns the cached entry with the largest step number, or [`None`] if the history is empty. A step accepted by
    /// [`Self::save_async`] appears here even before the save finishes.
    #[inline]
    pub fn latest(&self) -> Option<&CheckpointMetadata> {
        self.checkpoints.last()
    }

    /// Returns `true` while the configured [`PreemptionSignal`] is set. Without a signal this always returns `false`.
    pub fn reached_preemption(&self) -> bool {
        self.options.preemption_signal().is_some_and(PreemptionSignal::is_notified)
    }

    /// Returns `true` while the background thread is running. A finished thread may still have an error to report
    /// through [`Self::check_for_errors`] or [`Self::wait`].
    pub fn is_saving_in_progress(&self) -> bool {
        self.pending.as_ref().is_some_and(|pending| !pending.worker.is_finished())
    }

    /// Returns whether `step` exceeds the latest step and the policy would accept it for [`Self::save_async`] right
    /// now. This query does not wait for a pending save or reserve the step. The history can change before the actual
    /// call.
    ///
    /// When processes save together, the policy sees no save in progress because each process will wait for the
    /// previous save before making the actual decision.
    pub fn should_save(&self, step: u64) -> bool {
        self.accepts(step, false)
    }

    /// Saves `state` at `step` under [`STATE_CHECKPOINTABLE_NAME`] with the [default handler](Context::handler). This
    /// waits for any pending save and applies the same rules as [`Self::save_checkpointables`].
    ///
    /// Returns `Ok(true)` after saving and applying the preservation policy. Returns `Ok(false)` if `step` does not
    /// exceed the latest step or if the policy declines it and [`SaveOptions::force()`] is false.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::save_checkpointables`], including any error from the previous background save.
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

    /// Saves all named values in `checkpointables` together at `step`. This waits for any pending save before deciding
    /// whether to write. If the step is accepted, the checkpointer waits for background loads before writing.
    ///
    /// Returns `Ok(false)` if `step` is at or below the latest checkpoint. For a larger step, a policy rejection also
    /// returns `Ok(false)` unless [`SaveOptions::with_force`] bypasses the policy. Forcing a save never grants
    /// permission to overwrite a directory. If an interrupted save left the destination behind,
    /// [`SaveOptions::with_overwrite`] allows the writer to remove it before writing the replacement.
    ///
    /// After [`Context::save_checkpointables`] publishes the step, the primary process deletes older checkpoints that
    /// the preservation policy rejects. Each process updates its history. The function returns `Ok(true)` once these
    /// operations succeed on the calling process.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], [`Context::save_checkpointables`] and
    /// [`PersistedCheckpointMetadata::read`]. Returns [`CheckpointError::ExistingCheckpoint`] if the destination exists
    /// and overwrite is disabled, and [`CheckpointError::Io`] if checking the destination or deleting an older
    /// checkpoint fails.
    ///
    /// A failure after publication can leave the new step in storage. If saving or applying the policy fails, the
    /// checkpointer reloads the history. If that also fails, [`CheckpointError::Recovery`] reports both errors and the
    /// previous history stays in memory.
    pub fn save_checkpointables(
        &mut self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<bool, CheckpointError> {
        self.wait()?;
        if !self.accepts(step, options.force()) {
            return Ok(false);
        }

        let path = self.step_path(step);
        if !options.overwrite() && path.exists()? {
            return Err(CheckpointError::ExistingCheckpoint { path: path.to_string() });
        }

        self.loads.wait();

        // The final barrier or a deletion can fail after publication. Remove any new entry before reloading so a failed
        // scan leaves the previous history intact.
        let previous_count = self.checkpoints.len();
        let primary = self.context.multiprocessing_options().is_primary();
        if let Err(error) = self.context.save_checkpointables(&path, checkpointables, options).and_then(|()| {
            complete_save(&mut self.checkpoints, step, path, self.options.preservation_policy(), primary)
        }) {
            self.checkpoints.truncate(previous_count);
            return Err(error.with_recovery(self.reload()));
        }
        Ok(true)
    }

    /// Takes ownership of `state` and `options` and starts saving `step` on a background thread. Returns `Ok(true)`
    /// once the thread starts. The worker owns the state until it finishes. If the step is skipped or startup fails,
    /// the call drops the state without starting a worker.
    ///
    /// If you pass `state.clone()` for a model on XLA devices, Ryft skips buffer donation for arrays the worker still
    /// shares. Call [`Self::wait`] before the next training step if you need to limit peak device memory usage.
    ///
    /// Returns `Ok(false)` if `step` does not exceed the latest step or if the policy declines it and
    /// [`SaveOptions::force()`] is false. A single process can skip a step while the previous save runs. If the policy
    /// accepts the step, the caller waits for that save to finish. Processes that synchronize at barriers wait before
    /// deciding so that differences in local completion times cannot make them disagree.
    ///
    /// [`Self::checkpoints`] and [`Self::latest`] include a provisional entry immediately. The worker waits for any
    /// background loads, saves the state and applies the preservation policy. Call [`Self::wait`] to collect the
    /// resulting history and any error. Even after a failure, the new checkpoint may already be visible in storage.
    ///
    /// # Errors
    ///
    /// Propagates errors from the previous save when collecting its result. Returns
    /// [`CheckpointError::ExistingCheckpoint`] if the destination exists and [`SaveOptions::overwrite()`] is false, or
    /// [`CheckpointError::Io`] if checking the destination or starting the thread fails. Errors from the new worker
    /// surface when the checkpointer joins it.
    pub fn save_async<S>(&mut self, step: u64, state: S, options: SaveOptions) -> Result<bool, CheckpointError>
    where
        H: 'static + Send + Sync + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        if self.saves_together() {
            self.wait()?;
        } else {
            self.check_for_errors()?;
        }

        if !self.accepts(step, options.force()) {
            return Ok(false);
        }

        self.wait()?;
        let path = self.step_path(step);
        if !options.overwrite() && path.exists()? {
            return Err(CheckpointError::ExistingCheckpoint { path: path.to_string() });
        }

        // The worker can prune its own copy of the history. Keep ours intact except for one provisional entry so that
        // removing it restores the previous history if the worker fails.
        let provisional = CheckpointMetadata::new(step, path.clone(), timestamp_nanoseconds())
            .with_custom_metadata(options.custom_metadata().clone())
            .with_metrics(options.metrics().cloned());
        let mut checkpoints = Vec::with_capacity(self.checkpoints.len() + 1);
        checkpoints.extend_from_slice(&self.checkpoints);

        let context = self.context.clone();
        let checkpointer_options = self.options.clone();
        let loads = self.loads.clone();
        let worker = Worker::spawn("ryft-checkpointer-save", &self.directory, move || {
            loads.wait();
            context.save(&path, &state, &options)?;
            let primary = context.multiprocessing_options().is_primary();
            complete_save(&mut checkpoints, step, path, checkpointer_options.preservation_policy(), primary)?;
            Ok(checkpoints)
        })?;

        self.checkpoints.push(provisional);
        self.pending = Some(PendingSave { step, worker });
        Ok(true)
    }

    /// Waits for the background save, if any, and replaces the provisional history with the worker's results, including
    /// any deletions. With no pending save this returns `Ok(())` immediately.
    ///
    /// If the worker failed, the checkpointer reloads the history from storage. For example, a failure while deleting
    /// an older step can leave the new checkpoint finalized. If reloading also fails, the checkpointer keeps the
    /// history from before the save.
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
                self.checkpoints.pop();
                Err(error.with_recovery(self.reload()))
            }
        }
    }

    /// Collects a finished save as [`Self::wait`] would. Returns `Ok(())` immediately if no save is pending or the
    /// worker is still running. A running save can still fail after this check.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`], including [`CheckpointError::WorkerPanicked`] if the worker panicked and
    /// [`CheckpointError::Recovery`] if reloading also failed.
    pub fn check_for_errors(&mut self) -> Result<(), CheckpointError> {
        if self.pending.as_ref().is_some_and(|pending| pending.worker.is_finished()) { self.wait() } else { Ok(()) }
    }

    /// Waits for any pending save, then restores `state` at `step` with [`Context::load`]. Pass [`None`] for the latest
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
        let path = self.checkpoint_path(step)?;
        self.context.load(path, input)
    }

    /// Waits for any pending save and selects `step` before starting a background [`Context::load`]. Pass [`None`] to
    /// select the latest checkpoint at that point. The worker takes ownership of `input`. Use [`Self::load`] to restore
    /// into a borrowed object.
    ///
    /// Call [`AsyncResponse::result`] to collect the state or a read error. [`Self::wait`] only collects saves. Loads
    /// can run together. Before saving or deleting a step, this checkpointer waits for the workers to finish reading.
    /// You can collect their results later.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`]. Returns [`CheckpointError::MissingCheckpoint`] if the requested step is
    /// absent or the history is empty, or [`CheckpointError::Io`] if the thread cannot start. The response reports
    /// errors from [`Context::load`].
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
        let path = self.checkpoint_path(step)?;
        let context = self.context.clone();
        let load = self.loads.start();
        AsyncResponse::spawn("ryft-checkpointer-load", &path.to_string(), move || {
            let _load = load;
            context.load(path, input)
        })
    }

    /// Waits for any pending save, then uses [`load_checkpointable`] to restore only `name` at `step`. Pass [`None`]
    /// for the latest checkpoint. The `handler` interprets `input` and determines the result type.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] for an absent step, an empty history or a missing `name`.
    /// Propagates errors from [`Self::wait`] and [`load_checkpointable`].
    pub fn load_checkpointable<Input, L: CheckpointableLoader<Input>>(
        &mut self,
        step: Option<u64>,
        name: &str,
        handler: &L,
        input: Input,
    ) -> Result<L::Output, CheckpointError> {
        let path = self.checkpoint_path(step)?;
        load_checkpointable(path, name, handler, input)
    }

    /// Waits for any pending save, then inspects `state` at `step` with the [default handler](Context::handler). For
    /// example, [`ParameterizedHandler`] reports the storage format and each parameter's path, shape and data type. Use
    /// [`Self::checkpointable_metadata`] to supply an inspector for any named entry.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` or its `state` entry is missing. Propagates errors from
    /// [`Self::wait`] and [`Context::state_metadata`], including [`CheckpointError::UnfinalizedCheckpoint`] if the
    /// cached step is no longer finalized.
    pub fn state_metadata(&mut self, step: u64) -> Result<CheckpointMetadata<H::Metadata>, CheckpointError>
    where
        H: CheckpointableInspector,
    {
        let path = self.checkpoint_path(Some(step))?;
        Ok(CheckpointMetadata { step, checkpoint: self.context.state_metadata(path)? })
    }

    /// Waits for any pending save, then inspects `name` at `step` with the supplied `handler`. You can inspect any
    /// entry this way, even if the context has no default handler. To list the available names, use
    /// [`Self::checkpointables_metadata`].
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` or `name` is missing. Propagates errors from
    /// [`Self::wait`] and [`checkpointable_metadata`], including an invalid name or an unfinished checkpoint.
    pub fn checkpointable_metadata<I: CheckpointableInspector>(
        &mut self,
        step: u64,
        name: &str,
        handler: &I,
    ) -> Result<CheckpointMetadata<I::Metadata>, CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        Ok(CheckpointMetadata { step, checkpoint: checkpointable_metadata(path, name, handler)? })
    }

    /// Waits for any pending save, then calls [`checkpointables_metadata`] on the directory for `step`. The result
    /// includes the step number and maps each saved name to its handler without loading the saved values.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent and
    /// [`CheckpointError::UnfinalizedCheckpoint`] if the cached step is no longer finalized. Propagates errors from
    /// [`Self::wait`] and [`PersistedCheckpointMetadata::read`].
    pub fn checkpointables_metadata(
        &mut self,
        step: u64,
    ) -> Result<CheckpointMetadata<BTreeMap<String, String>>, CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        Ok(CheckpointMetadata { step, checkpoint: checkpointables_metadata(path)? })
    }

    /// Reads the run's [`RootMetadata`] without waiting for a pending step. Returns [`None`] if the file is absent.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if checking for the file fails and propagates errors from
    /// [`RootMetadata::read`].
    pub fn root_metadata(&self) -> Result<Option<RootMetadata>, CheckpointError> {
        if RootMetadata::path(&self.directory).exists()? {
            RootMetadata::read(&self.directory).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Waits for any pending save and background loads, then removes `step` with [`Context::delete`]. Processes that
    /// save together wait for one another before deletion and before reusing the step.
    ///
    /// If removal fails, the checkpointer reloads the history because the directory may already have lost its
    /// publication marker. An interrupted deletion can leave an unfinalized directory behind. See
    /// [`Self::save_checkpointables`] for the overwrite rules.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::MissingCheckpoint`] if `step` is absent and propagates errors from [`Self::wait`],
    /// [`Context::delete`] and the barriers. If removal and the subsequent reload both fail,
    /// [`CheckpointError::Recovery`] reports both errors.
    pub fn delete(&mut self, step: u64) -> Result<(), CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        self.loads.wait();

        // Finish reading the previous save's metadata on every process before the primary removes it.
        let multiprocessing = self.context.multiprocessing_options();
        if self.saves_together() {
            multiprocessing.synchronize(&format!("delete_start:{path}"))?;
        }

        if let Err(error) = self.context.delete(&path) {
            return Err(error.with_recovery(self.reload()));
        }
        self.checkpoints.retain(|checkpoint| checkpoint.step() != step);

        // Keep peers from reusing this step until the primary has removed its directory.
        if self.saves_together() {
            multiprocessing.synchronize(&format!("delete_complete:{path}"))?;
        }
        Ok(())
    }

    /// Waits for any pending save and scans the root directory for finalized checkpoints. Use this to see steps another
    /// process added or removed. The scan skips unfinalized directories and names outside the configured
    /// [`StepNameFormat`]. It replaces the cached history only after reading all matching steps successfully.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`]. Returns [`CheckpointError::Io`] if listing the root or inspecting a step
    /// fails. If a finalized checkpoint has unreadable or invalid metadata, [`PersistedCheckpointMetadata::read`]
    /// reports the error.
    pub fn reload(&mut self) -> Result<(), CheckpointError> {
        self.wait()?;

        let paths = self.options.step_name_format().step_paths(&self.directory)?;
        let mut checkpoints = Vec::with_capacity(paths.len());
        for (step, path) in paths {
            match read_finalized_checkpoint_metadata(&path) {
                Ok(metadata) => checkpoints.push(CheckpointMetadata::from_persisted_metadata(step, path, &metadata)),
                Err(CheckpointError::UnfinalizedCheckpoint { .. }) => {}
                Err(error) => return Err(error),
            }
        }

        self.checkpoints = checkpoints;
        Ok(())
    }

    /// Consumes the checkpointer and waits for any pending save. Use this at the end of training to observe a final
    /// error that dropping the checkpointer would discard.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`].
    pub fn close(mut self) -> Result<(), CheckpointError> {
        self.wait()
    }

    /// Returns whether several processes coordinate each save through barriers.
    fn saves_together(&self) -> bool {
        let multiprocessing = self.context.multiprocessing_options();
        multiprocessing.process_count() > 1 && multiprocessing.barrier().is_some()
    }

    /// Builds the [`DecisionContext`] for the next save. Processes that save together hide local progress because they
    /// wait before deciding.
    fn decision_context(&self) -> DecisionContext {
        let context = DecisionContext::new().with_reached_preemption(self.reached_preemption());
        if self.saves_together() {
            return context;
        }

        // A finished thread no longer counts as a save in progress, even before it is joined.
        let pending = self.pending.as_ref().filter(|pending| !pending.worker.is_finished());
        context.with_in_progress_step(pending.map(|pending| pending.step))
    }

    /// Checks step order before consulting the policy. A forced save still requires a strictly larger step.
    fn accepts(&self, step: u64, force: bool) -> bool {
        self.latest().is_none_or(|latest| step > latest.step())
            && (force
                || self.options.save_decision_policy().should_save(
                    &CheckpointMetadata::new(step, self.step_path(step), timestamp_nanoseconds()),
                    &self.checkpoints,
                    &self.decision_context(),
                ))
    }

    /// Waits for any pending save, then looks up `step` in the cached history. [`None`] selects the largest step.
    /// Returns [`CheckpointError::MissingCheckpoint`] when there is no matching entry.
    fn checkpoint_path(&mut self, step: Option<u64>) -> Result<CheckpointPath, CheckpointError> {
        self.wait()?;
        let checkpoint = match step {
            Some(step) => self
                .checkpoints
                .binary_search_by_key(&step, CheckpointMetadata::step)
                .map(|index| &self.checkpoints[index])
                .map_err(|_| CheckpointError::MissingCheckpoint {
                    message: format!("step {step} has no checkpoint in `{}`", self.directory),
                })?,
            None => self.latest().ok_or_else(|| CheckpointError::MissingCheckpoint {
                message: format!("`{}` holds no checkpoint", self.directory),
            })?,
        };
        Ok(checkpoint.path().clone())
    }

    /// Builds the destination path for `step` using the run's naming format.
    fn step_path(&self, step: u64) -> CheckpointPath {
        self.directory.join(self.options.step_name_format().render_name(step))
    }
}

/// A background save whose result the [`Checkpointer`] has yet to collect.
struct PendingSave {
    /// Step that is being saved.
    step: u64,

    /// The worker returns its updated history after applying the preservation policy.
    worker: Worker<Vec<CheckpointMetadata>>,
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
    /// Registers a reader before spawning the worker so a subsequent save cannot overtake it.
    fn start(self: &Arc<Self>) -> ActiveLoad {
        *self.count.lock().expect("the active load count lock was poisoned") += 1;
        ActiveLoad(self.clone())
    }

    /// Waits for all readers. Starting another load requires the checkpointer to join any pending save first.
    fn wait(&self) {
        let count = self.count.lock().expect("the active load count lock was poisoned");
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

/// Reads the newly finalized step and applies the preservation policy to the full history. Only the primary removes
/// checkpoints from storage. Each process removes the corresponding entries from its own history.
///
/// Defer changes to older entries until all deletions succeed. On error the caller can restore the previous history by
/// discarding just the new entry.
fn complete_save(
    checkpoints: &mut Vec<CheckpointMetadata>,
    step: u64,
    path: CheckpointPath,
    policy: &dyn PreservationPolicy,
    primary: bool,
) -> Result<(), CheckpointError> {
    let persisted = PersistedCheckpointMetadata::read(&path)?;
    checkpoints.push(CheckpointMetadata::from_persisted_metadata(step, path, &persisted));

    // Include the new step in rankings, then exclude it from deletion. A short decision vector also protects every step
    // without a decision.
    let mut preserve = policy.should_preserve(checkpoints);
    preserve.truncate(checkpoints.len() - 1);
    if primary {
        for (checkpoint, keep) in checkpoints.iter().zip(&preserve) {
            if !keep {
                checkpoint.path().remove_checkpoint()?;
            }
        }
    }

    let mut preserve = preserve.into_iter();
    checkpoints.retain(|_| preserve.next().unwrap_or(true));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::mpsc::{RecvTimeoutError, sync_channel};
    use std::time::{Duration, Instant};
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, ArrayType, DataType, ParameterPath};

    use crate::contexts::tests::test_context;
    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::paths::COMMIT_SUCCESS_FILE;
    use crate::tests::RecordingFileSystem;
    use crate::{
        CheckpointableHandler, JsonHandler, LocalProcessBarrier, MultiprocessingOptions, ParameterMetadata,
        ParameterizedMetadata, ParameterizedOptions, ProcessBarrier, PublicationMode, parameterized_metadata,
    };

    use super::*;

    /// Builds a policy input for `step` at `seconds` since the Unix epoch, optionally recording a `loss` metric.
    pub(super) fn checkpoint(step: u64, seconds: u64, loss: Option<f64>) -> CheckpointMetadata {
        CheckpointMetadata::new(step, CheckpointPath::local(step.to_string()), seconds * 1_000_000_000)
            .with_metrics(loss.map(|loss| BTreeMap::from([("loss".to_string(), loss)])))
    }

    /// Returns save options that record a `loss` metric.
    fn with_loss(loss: f64) -> SaveOptions {
        SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), loss)]))
    }

    /// Wraps `number` in the scalar `i64` array used as the training state.
    fn number(number: i64) -> Array {
        Array::scalar(number).unwrap()
    }

    /// Returns the array type of the scalar created by [`number`].
    fn number_type() -> ArrayType {
        ArrayType::scalar(DataType::I64)
    }

    /// Builds the expected error for a barrier failure at `phase` of `step`.
    fn barrier_failure(root: &Path, phase: &str, step: &str) -> CheckpointError {
        CheckpointError::Barrier {
            key: format!("{phase}:{}", root.join(step).display()),
            message: "failed".to_string(),
        }
    }

    /// Creates a context whose barriers fail only at the specified pairs of phase and step.
    fn failing_context(root: &Path, failures: &[(&str, &str)]) -> Context {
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
        }

        let keys = failures.iter().map(|(phase, step)| format!("{phase}:{}", root.join(step).display())).collect();
        let options = MultiprocessingOptions::default().with_barrier(Arc::new(FailingBarrier { keys }));
        test_context().with_multiprocessing_options(options)
    }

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
        checkpointer.checkpoints().iter().map(CheckpointMetadata::step).collect()
    }

    #[test]
    fn test_checkpoint_metadata_new() {
        let metadata = CheckpointMetadata::new(3, CheckpointPath::local("root/3"), 10_000_000_000)
            .with_custom_metadata(json!("note"))
            .with_metrics(Some(BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(metadata.step(), 3);
        assert_eq!(metadata.path(), &CheckpointPath::local("root/3"));
        assert_eq!(metadata.metadata(), &());
        assert_eq!(metadata.initialization_timestamp_nanoseconds(), 10_000_000_000);
        assert_eq!(metadata.commit_timestamp_nanoseconds(), None);
        assert_eq!(metadata.custom_metadata(), &json!("note"));
        assert_eq!(metadata.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));

        let committed = metadata.with_commit_timestamp_nanoseconds(20_000_000_000).with_metadata("state");
        assert_eq!(committed.commit_timestamp_nanoseconds(), Some(20_000_000_000));
        assert_eq!(committed.metadata(), &"state");
        assert_eq!(committed.step(), 3);
        assert_eq!(committed.metric("loss"), Some(0.5));
        assert_eq!(committed.with_metrics(None).metrics(), None);
    }

    #[test]
    fn test_root_metadata_read() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());
        let path = RootMetadata::path(&root);
        root.join(ROOT_METADATA_DIRECTORY_NAME).create_directory().unwrap();

        // Omitting the optional field is valid, but a truncated JSON document is not.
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
        let root = CheckpointPath::from(directory.path());
        let metadata = RootMetadata::new(json!({"model": "tiny"}));
        assert_eq!(metadata.custom_metadata(), &json!({"model": "tiny"}));
        assert_eq!(metadata.write(&root), Ok(()));
        assert_eq!(RootMetadata::path(&root), root.join("metadata").join("_ROOT_METADATA"));
        assert!(directory.path().join("metadata").join("_ROOT_METADATA").is_file());
        assert_eq!(RootMetadata::read(&root), Ok(metadata));
    }

    #[test]
    fn test_checkpointer_options_new() {
        let options = CheckpointerOptions::new();
        assert_eq!(options.step_name_format(), &StepNameFormat::new());
        assert!(!options.cleanup_temporary_directories());
        assert_eq!(options.custom_metadata(), None);
        assert!(options.preemption_signal().is_none());

        let (step, context) = (checkpoint(3, 0, None), DecisionContext::new());
        assert!(options.save_decision_policy().should_save(&step, &[], &context));
        assert_eq!(options.preservation_policy().should_preserve(&[checkpoint(1, 0, None)]), vec![true]);

        let options = CheckpointerOptions::new()
            .with_step_name_format(StepNameFormat::new().with_prefix("step"))
            .with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap())
            .with_preservation_policy(LatestN::new(0))
            .with_custom_metadata(json!(1))
            .with_cleanup_temporary_directories(true)
            .with_preemption_signal(PreemptionSignal::new());

        assert_eq!(options.step_name_format(), &StepNameFormat::new().with_prefix("step"));
        assert!(options.cleanup_temporary_directories());
        assert_eq!(options.custom_metadata(), Some(&json!(1)));
        assert!(options.preemption_signal().is_some());
        assert!(!options.save_decision_policy().should_save(&step, &[], &context));
        assert_eq!(options.preservation_policy().should_preserve(&[checkpoint(1, 0, None)]), vec![false]);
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
        fs::create_dir(root.path().join("8.ryft-checkpoint-tmp")).unwrap();

        let checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.directory(), &CheckpointPath::from(root.path()));
        assert_eq!(checkpointer.context().handler().format().name(), "test");
        assert!(!checkpointer.options().cleanup_temporary_directories());
        assert_eq!(steps(&checkpointer), vec![2, 4]);
        assert_eq!(checkpointer.latest().map(CheckpointMetadata::step), Some(4));
        assert_eq!(checkpointer.latest().unwrap().path(), &CheckpointPath::from(root.path().join("4")));
        assert_eq!(checkpointer.checkpoints()[1].metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(checkpointer.checkpoints()[0].metrics(), None);
        assert!(root.path().join("8.ryft-checkpoint-tmp").exists());

        // Cleanup must handle both an unfinished step directory and a temporary directory left by a rename.
        let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
        Checkpointer::new(root.path(), Context::without_handler(), options).unwrap();
        assert!(!root.path().join("8.ryft-checkpoint-tmp").exists());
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
            Checkpointer::new(&directory, Context::without_handler(), options).err(),
            Some(CheckpointError::InvalidArgument {
                message: "step prefix `a/b` must not contain a path separator".to_string(),
            }),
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
        assert_eq!(CheckpointPath::from(root.path().join("002")).is_checkpoint_finalized(), Ok(true));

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

        // A new best step replaces both older steps. A later nonfinite loss cannot displace it.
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
        let directory = CheckpointPath::new(filesystem, root.path());
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(1));
        let mut checkpointer = Checkpointer::new(directory, test_context(), options).unwrap();
        assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));

        // Pruning fails after publishing step 2 and removing the publication marker for step 1.
        assert_eq!(
            checkpointer.save(2, &number(2), &SaveOptions::new()),
            Err(CheckpointError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            }),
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
        assert_eq!(root.join("3").join(COMMIT_SUCCESS_FILE).exists(), Ok(true));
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
                let context = test_context().with_multiprocessing_options(multiprocessing);
                let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
                let directory = root.path();
                scope.spawn(move || {
                    let mut checkpointer = Checkpointer::new(directory, context, options).unwrap();
                    assert_eq!(checkpointer.save(1, &number(1), &SaveOptions::new()), Ok(true));
                    assert_eq!(checkpointer.delete(1), Ok(()));
                    assert_eq!(checkpointer.save(1, &number(2), &SaveOptions::new()), Ok(true));
                });
            }
        });

        assert_eq!(test_context().load(root.path().join("1"), number_type()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_save_json() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::default());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save(1, &json!(42), &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.load(None, ()), Ok(json!(42)));
        assert_eq!(
            checkpointer.checkpointables_metadata(1).unwrap().metadata(),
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
    fn test_checkpointer_save_async() {
        let root = tempfile::tempdir().unwrap();

        // A fixed interval of one makes each save wait for the previous one.
        let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(1).unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), with_loss(0.5)), Ok(true));
        assert_eq!(checkpointer.wait(), Ok(()));
        assert!(!checkpointer.is_saving_in_progress());

        // After the worker finishes, the cached entry matches the published checkpoint.
        let path = CheckpointPath::from(root.path().join("1"));
        let persisted = PersistedCheckpointMetadata::read(&path).unwrap();
        assert_eq!(checkpointer.checkpoints(), &[CheckpointMetadata::from_persisted_metadata(1, path, &persisted)]);
        assert_eq!(checkpointer.load(None, number_type()), Ok(number(1)));

        // A second asynchronous save and a synchronous save both wait for the save in flight.
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(CheckpointPath::from(root.path().join("2")).is_checkpoint_finalized(), Ok(true));
        assert_eq!(checkpointer.save(4, &number(4), &SaveOptions::new()), Ok(true));
        assert_eq!(CheckpointPath::from(root.path().join("3")).is_checkpoint_finalized(), Ok(true));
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
        assert_eq!(CheckpointPath::from(root.path().join("5")).is_checkpoint_finalized(), Ok(true));
    }

    #[test]
    fn test_checkpointer_save_async_recovery_failure() {
        let root = tempfile::tempdir().unwrap();
        let context = failing_context(root.path(), &[("write_complete", "3")]);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // If another step prevents reloading, report both errors and discard only the provisional entry.
        let invalid = CheckpointPath::from(root.path().join("2"));
        invalid.create_directory().unwrap();
        invalid.join(CHECKPOINT_METADATA_FILE_NAME).write(b"{}").unwrap();
        invalid.join(COMMIT_SUCCESS_FILE).write(b"").unwrap();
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
    fn test_checkpointer_save_async_with_default_options() {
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
        let context = test_context().with_multiprocessing_options(options);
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
        assert_eq!(checkpointer.decision_context(), DecisionContext::new().with_in_progress_step(Some(1)));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(false));

        delayed.release.wait("release", timeout).unwrap();
        wait_for_background_save(&checkpointer);
        assert_eq!(checkpointer.decision_context(), DecisionContext::new());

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
            key: format!("commit_complete:{}", root.path().join("1").display()),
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

        // Delay the second process after the commit barrier so only the first has finished its local save.
        assert_eq!(first.save_async(1, number(1), SaveOptions::new()), Ok(true));
        assert_eq!(second.save_async(1, number(1), SaveOptions::new()), Ok(true));
        first.wait().unwrap();
        assert!(second.is_saving_in_progress());

        // Both processes must choose step 2 despite seeing different local completion times.
        assert!(first.should_save(2));
        assert!(second.should_save(2));
        assert_eq!(first.save_async(2, number(2), SaveOptions::new()), Ok(true));
        delayed.release.wait("release", timeout).unwrap();
        assert_eq!(second.save_async(2, number(2), SaveOptions::new()), Ok(true));

        // Both processes update their history, but only the primary deletes the previous step.
        assert_eq!(steps(&first), vec![1, 2]);
        assert_eq!(first.wait(), Ok(()));
        assert_eq!(second.wait(), Ok(()));
        assert_eq!(steps(&first), vec![2]);
        assert_eq!(steps(&second), vec![2]);
        assert_eq!(first.directory().list().unwrap(), ["2"]);
    }

    #[test]
    fn test_checkpointer_wait() {
        /// Fails on the worker after the new checkpoint becomes visible.
        struct PanickingPolicy;

        impl PreservationPolicy for PanickingPolicy {
            fn should_preserve(&self, checkpoints: &[CheckpointMetadata]) -> Vec<bool> {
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
    fn test_checkpointer_load_async_json() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::new("position.json").unwrap());
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, json!(42), SaveOptions::new()), Ok(true));

        // Selecting the latest step must wait for the pending save before starting the reader.
        let mut load = checkpointer.load_async(None, ()).unwrap();
        assert_eq!(load.result(Some(Duration::from_secs(10))), Ok(json!(42)));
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
        let reader = barrier.clone();
        let timeout = Some(Duration::from_secs(10));
        let loading = ParameterizedOptions::new().with_names(move |path| {
            reader.wait("reading", timeout).unwrap();
            reader.wait("release", timeout).unwrap();
            path.to_string()
        });
        let context = Context::new(test_context().handler().clone().with_options(loading));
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
    fn test_checkpointer_state_metadata() {
        let root = tempfile::tempdir().unwrap();
        let options = with_loss(0.5).with_custom_metadata(json!("note"));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.save_async(1, number(1), options), Ok(true));

        let metadata = checkpointer.state_metadata(1).unwrap();
        assert!(checkpointer.pending.is_none());
        assert_eq!(metadata.step(), 1);
        let checkpoint: &PathCheckpointMetadata<ParameterizedMetadata> = &metadata;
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
        fs::remove_file(path.join(COMMIT_SUCCESS_FILE)).unwrap();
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

            fn metadata(&self, directory: &CheckpointPath) -> Result<u64, CheckpointError> {
                directory.join(self.0).size()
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
        let directory = CheckpointPath::new(filesystem, root.path());
        let mut checkpointer = Checkpointer::new(directory, test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // An interrupted deletion can leave the directory without its publication marker. Reusing this step requires
        // overwrite permission.
        assert_eq!(
            checkpointer.delete(1),
            Err(CheckpointError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            }),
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
        drop(checkpointer);

        assert_eq!(test_context().load(root.path().join("1"), number_type()), Ok(number(1)));
    }
}
