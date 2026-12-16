//! Managing the checkpoints of a training run.
//!
//! A [`Checkpointer`] owns a root directory with one finalized checkpoint per saved step, named by a
//! [`StepNameFormat`], and optionally the [`RootMetadata`] of the whole run. It saves every step atomically with
//! [`save_checkpointables`] and the [`Context`] that it owns, decides which steps to save with a
//! [`SaveDecisionPolicy`], and decides which checkpoints to keep with a [`PreservationPolicy`]. It remembers the
//! [`CheckpointMetadata`] of every checkpoint (i.e., its step, path, timestamps, custom metadata, and metrics), so that
//! policies, [`Checkpointer::latest`], and [`Checkpointer::checkpoints`] do not touch the file system.
//! [`Checkpointer::reload`] scans the root directory again after other processes changed it.
//!
//! The root directory is a [`CheckpointPath`], so it may live on any [`FileSystem`](crate::FileSystem) (e.g., an object
//! store), and steps are finalized in the [`Atomicity`](crate::Atomicity) mode that the context selects or, by default,
//! that the file system supports. On file systems without real directories, an empty root directory does not exist, and
//! creating it does nothing.
//!
//! [`Checkpointer::save_async`] runs one save at a time on a background thread. Its step appears immediately in
//! [`Checkpointer::checkpoints`] and [`Checkpointer::latest`]. Loading, reading step metadata, deleting, reloading, and
//! synchronous saving wait for it. [`Checkpointer::wait`], [`Checkpointer::check_for_errors`], or the next function
//! that joins the thread reports any error once. A failure after publication can leave a finalized checkpoint on disk.
//!
//! A [`PreemptionSignal`] tells the save policy that the process is about to be preempted. When several processes save
//! together, configure [`MultiprocessingOptions`](crate::MultiprocessingOptions) and choose a policy that agrees across
//! processes. See [`multiprocessing`](crate::multiprocessing) for the requirements on replicated parameters and save
//! decisions.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ryft_core::{ArrayType, Parameterized, ParameterizedFamily};
use serde::{Deserialize, Serialize};

use crate::loading::state_metadata;
use crate::metadata::{read_json, write_json};
use crate::paths::{cleanup_temporary_paths, read_step_metadata, remove_checkpoint};
use crate::saving::timestamp_nanoseconds;
use crate::synchronization::panic_message;
use crate::{
    CheckpointError, CheckpointPath, CheckpointableLoader, Checkpointables, Context, HostArrayHandler,
    ParameterHandler, ParameterizedMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions, StepMetadata, StepNameFormat,
    delete, load, load_checkpointable, save, save_checkpointables,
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

/// Name of the subdirectory of a root directory that holds its [`RootMetadata`]. Step names never parse from this name,
/// so the directory is never mistaken for a step.
pub const ROOT_METADATA_DIRECTORY_NAME: &str = "metadata";

/// Name of the file in the [`ROOT_METADATA_DIRECTORY_NAME`] directory that holds the [`RootMetadata`].
pub const ROOT_METADATA_FILE_NAME: &str = "_ROOT_METADATA";

/// Metadata of one training step. Policies and [`Checkpointer::checkpoints`] use `M = ()` because they need only the
/// step, path, timestamps, custom metadata, and metrics. A query can supply additional information in `M` (e.g., the
/// [`ParameterizedMetadata`] of the `state` checkpointable).
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointMetadata<M = ()> {
    /// Step of the checkpoint.
    step: u64,

    /// Path of the checkpoint.
    path: CheckpointPath,

    /// Metadata of what was asked for.
    metadata: M,

    /// Time at which saving started, in nanoseconds since the Unix epoch.
    initialization_timestamp_nanoseconds: u64,

    /// Time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if it is known.
    commit_timestamp_nanoseconds: Option<u64>,

    /// Free-form custom metadata.
    custom_metadata: serde_json::Value,

    /// Metrics of the checkpoint, if any.
    metrics: Option<BTreeMap<String, f64>>,
}

impl CheckpointMetadata {
    /// Creates a new [`CheckpointMetadata`] without commit time, custom metadata (i.e., with
    /// [`serde_json::Value::Null`] custom metadata), and metrics.
    ///
    /// # Parameters
    ///
    ///   - `step`: Step of the checkpoint.
    ///   - `path`: Path of the checkpoint.
    ///   - `initialization_timestamp_nanoseconds`: Time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn new(step: u64, path: CheckpointPath, initialization_timestamp_nanoseconds: u64) -> Self {
        Self {
            step,
            path,
            metadata: (),
            initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: None,
            custom_metadata: serde_json::Value::Null,
            metrics: None,
        }
    }

    /// Creates the [`CheckpointMetadata`] of the checkpoint of `step` at `path` from its `step_metadata`.
    fn from_step_metadata(step: u64, path: CheckpointPath, step_metadata: &StepMetadata) -> Self {
        Self {
            step,
            path,
            metadata: (),
            initialization_timestamp_nanoseconds: step_metadata.initialization_timestamp_nanoseconds(),
            commit_timestamp_nanoseconds: step_metadata.commit_timestamp_nanoseconds(),
            custom_metadata: step_metadata.custom_metadata().clone(),
            metrics: step_metadata.metrics().cloned(),
        }
    }
}

impl<M> CheckpointMetadata<M> {
    /// Returns this metadata with the provided commit time, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn with_commit_timestamp_nanoseconds(mut self, commit_timestamp_nanoseconds: u64) -> Self {
        self.commit_timestamp_nanoseconds = Some(commit_timestamp_nanoseconds);
        self
    }

    /// Returns this metadata with the provided free-form custom metadata.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns this metadata with the provided metrics.
    #[inline]
    pub fn with_metrics(mut self, metrics: Option<BTreeMap<String, f64>>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Returns this metadata with `metadata` as the metadata of what was asked for.
    #[inline]
    pub fn with_metadata<N>(self, metadata: N) -> CheckpointMetadata<N> {
        CheckpointMetadata {
            step: self.step,
            path: self.path,
            metadata,
            initialization_timestamp_nanoseconds: self.initialization_timestamp_nanoseconds,
            commit_timestamp_nanoseconds: self.commit_timestamp_nanoseconds,
            custom_metadata: self.custom_metadata,
            metrics: self.metrics,
        }
    }

    /// Returns the step of the checkpoint.
    #[inline]
    pub fn step(&self) -> u64 {
        self.step
    }

    /// Returns the path of the checkpoint.
    #[inline]
    pub fn path(&self) -> &CheckpointPath {
        &self.path
    }

    /// Returns the metadata of what was asked for.
    #[inline]
    pub fn metadata(&self) -> &M {
        &self.metadata
    }

    /// Returns the time at which saving started, in nanoseconds since the Unix epoch.
    #[inline]
    pub fn initialization_timestamp_nanoseconds(&self) -> u64 {
        self.initialization_timestamp_nanoseconds
    }

    /// Returns the time at which the checkpoint was committed, in nanoseconds since the Unix epoch, if it is known,
    /// which it is for checkpoints that were finalized by renaming.
    #[inline]
    pub fn commit_timestamp_nanoseconds(&self) -> Option<u64> {
        self.commit_timestamp_nanoseconds
    }

    /// Returns the free-form custom metadata.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Returns the metrics of the checkpoint, if any.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the value of the metric named `metric`, if the checkpoint has it.
    #[inline]
    pub fn metric(&self, metric: &str) -> Option<f64> {
        self.metrics.as_ref().and_then(|metrics| metrics.get(metric).copied())
    }

    /// Returns the time of the checkpoint, which is its commit time when that is known and the time at which saving
    /// started otherwise (e.g., for checkpoints that were finalized by a commit file, or for a step that a save is
    /// considered for).
    #[inline]
    pub fn time(&self) -> SystemTime {
        let nanoseconds = self.commit_timestamp_nanoseconds.unwrap_or(self.initialization_timestamp_nanoseconds);
        UNIX_EPOCH + Duration::from_nanos(nanoseconds)
    }
}

/// Custom metadata for the entire training run, stored in [`ROOT_METADATA_FILE_NAME`] in the
/// [`ROOT_METADATA_DIRECTORY_NAME`] subdirectory of the run directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootMetadata {
    /// Free-form custom metadata.
    #[serde(default)]
    custom_metadata: serde_json::Value,
}

impl RootMetadata {
    /// Creates a new [`RootMetadata`] with the provided free-form custom metadata.
    #[inline]
    pub fn new(custom_metadata: serde_json::Value) -> Self {
        Self { custom_metadata }
    }

    /// Returns the free-form custom metadata.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }

    /// Writes this metadata into the root directory `root`, creating the [`ROOT_METADATA_DIRECTORY_NAME`] subdirectory
    /// if necessary and replacing an existing file.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the directory cannot be created or the file cannot be written.
    pub fn write(&self, root: &CheckpointPath) -> Result<(), CheckpointError> {
        root.join(ROOT_METADATA_DIRECTORY_NAME).create_directory()?;
        write_json(&Self::path(root), self)
    }

    /// Reads the metadata of the root directory `root`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the file cannot be read, and [`CheckpointError::InvalidFile`] if it does not
    /// hold valid root metadata.
    pub fn read(root: &CheckpointPath) -> Result<Self, CheckpointError> {
        read_json(&Self::path(root))
    }

    /// Returns the path of the file that holds the root metadata of the root directory `root`.
    #[inline]
    pub fn path(root: &CheckpointPath) -> CheckpointPath {
        root.join(ROOT_METADATA_DIRECTORY_NAME).join(ROOT_METADATA_FILE_NAME)
    }
}

/// Options for naming, saving, and retaining the steps of a [`Checkpointer`]. Its [`Context`] configures storage,
/// finalization, and coordination between processes.
pub struct CheckpointerOptions {
    /// Format of the names of step directories.
    step_name_format: StepNameFormat,

    /// Policy that decides which steps to save.
    save_decision_policy: Box<dyn SaveDecisionPolicy>,

    /// Policy that decides which checkpoints to keep.
    preservation_policy: Box<dyn PreservationPolicy>,

    /// Custom metadata of the whole run to write as [`RootMetadata`] when the root directory has none, if any.
    custom_metadata: Option<serde_json::Value>,

    /// Whether to remove temporary directories of interrupted saves when the checkpointer is created.
    cleanup_temporary_directories: bool,

    /// Flag that reports an upcoming preemption to the save decision policy, if any.
    preemption_signal: Option<PreemptionSignal>,
}

impl CheckpointerOptions {
    /// Creates new [`CheckpointerOptions`] that name steps by their plain step numbers, save as often as the
    /// [`ContinuousCheckpointingPolicy`] allows, keep every checkpoint, write no root metadata, and leave temporary
    /// directories alone.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with the provided format of the names of step directories.
    #[inline]
    pub fn with_step_name_format(mut self, step_name_format: StepNameFormat) -> Self {
        self.step_name_format = step_name_format;
        self
    }

    /// Returns these options with the provided policy that decides which steps to save.
    #[inline]
    pub fn with_save_decision_policy<P: 'static + SaveDecisionPolicy>(mut self, policy: P) -> Self {
        self.save_decision_policy = Box::new(policy);
        self
    }

    /// Returns these options with the provided policy that decides which checkpoints to keep.
    #[inline]
    pub fn with_preservation_policy<P: 'static + PreservationPolicy>(mut self, policy: P) -> Self {
        self.preservation_policy = Box::new(policy);
        self
    }

    /// Returns these options with custom metadata of the whole run, which the checkpointer writes as [`RootMetadata`]
    /// when the root directory has none yet.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = Some(custom_metadata);
        self
    }

    /// Returns these options with the provided flag that says whether to remove temporary directories of interrupted
    /// saves when the checkpointer is created.
    #[inline]
    pub fn with_cleanup_temporary_directories(mut self, cleanup_temporary_directories: bool) -> Self {
        self.cleanup_temporary_directories = cleanup_temporary_directories;
        self
    }

    /// Returns these options with `preemption_signal` reported to the save decision policy as
    /// [`DecisionContext::reached_preemption`]. The configured policy stays the sole authority, so a policy that should
    /// save on preemption must include a [`PreemptionCheckpointingPolicy`] (e.g., through an [`AnySavePolicy`]).
    #[inline]
    pub fn with_preemption_signal(mut self, preemption_signal: PreemptionSignal) -> Self {
        self.preemption_signal = Some(preemption_signal);
        self
    }

    /// Returns the format of the names of step directories.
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

    /// Returns the custom metadata of the whole run that the checkpointer writes when the root directory has none, if
    /// any.
    #[inline]
    pub fn custom_metadata(&self) -> Option<&serde_json::Value> {
        self.custom_metadata.as_ref()
    }

    /// Returns whether temporary directories of interrupted saves are removed when the checkpointer is created.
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

/// Manages the step checkpoints of a training run in one root directory. See the [module documentation](self) for the
/// lifecycle of a save. Dropping the checkpointer waits for any pending save and discards its result. Call
/// [`Self::wait`] or [`Self::close`] first to observe any error.
pub struct Checkpointer<H: ParameterHandler = HostArrayHandler> {
    /// Root directory of the checkpoints.
    directory: CheckpointPath,

    /// Context of saving and loading, which is shared with the thread of an asynchronous save.
    context: Arc<Context<H>>,

    /// Options of this checkpointer, which are shared with the thread of an asynchronous save.
    options: Arc<CheckpointerOptions>,

    /// Metadata of every checkpoint, ordered by step, including the step of an asynchronous save in flight.
    checkpoints: Vec<CheckpointMetadata>,

    /// Asynchronous save in flight, if any, until it is joined.
    pending: Option<PendingSave>,
}

impl<H: ParameterHandler> Checkpointer<H> {
    /// Creates a new [`Checkpointer`] for the root directory `directory` that saves and loads with `context`. The root
    /// directory is created when it is missing, temporary directories of interrupted saves are removed when `options`
    /// ask for it, the custom metadata of `options` is written as [`RootMetadata`] when the root directory has none,
    /// and the existing finalized checkpoints are loaded. Only the primary process removes temporary directories and
    /// writes root metadata. Processes saving together must agree on whether to request cleanup or root metadata.
    /// When either is requested, they wait for the primary to finish before scanning for steps.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid step name format, [`CheckpointError::Io`] if the
    /// root directory cannot be created, listed, or cleaned up, the errors of synchronizing startup, and the errors of
    /// [`StepMetadata::read`] for a finalized checkpoint whose step metadata is invalid.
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
                cleanup_temporary_paths(&directory, options.step_name_format())?;
            }
            if let Some(custom_metadata) = options.custom_metadata()
                && !RootMetadata::path(&directory).exists()?
            {
                RootMetadata::new(custom_metadata.clone()).write(&directory)?;
            }
        }

        // Peers must see the completed root metadata and the removal of any interrupted saves.
        if multiprocessing.process_count() > 1
            && multiprocessing.primary_process().is_some()
            && (options.cleanup_temporary_directories() || options.custom_metadata().is_some())
        {
            multiprocessing.synchronize(&format!("root_ready:{directory}"))?;
        }

        let mut checkpointer = Self {
            directory,
            context: Arc::new(context),
            options: Arc::new(options),
            checkpoints: Vec::new(),
            pending: None,
        };
        checkpointer.reload()?;
        Ok(checkpointer)
    }

    /// Returns the root directory of the checkpoints.
    #[inline]
    pub fn directory(&self) -> &CheckpointPath {
        &self.directory
    }

    /// Returns the context of saving and loading.
    #[inline]
    pub fn context(&self) -> &Context<H> {
        &self.context
    }

    /// Returns the options of this checkpointer.
    #[inline]
    pub fn options(&self) -> &CheckpointerOptions {
        &self.options
    }

    /// Returns the metadata of all checkpoints, in increasing order of their steps, including the step of an
    /// asynchronous save in flight.
    #[inline]
    pub fn checkpoints(&self) -> &[CheckpointMetadata] {
        &self.checkpoints
    }

    /// Returns the metadata of the checkpoint with the largest step, including the step of an asynchronous save in
    /// flight, if there is any checkpoint.
    #[inline]
    pub fn latest(&self) -> Option<&CheckpointMetadata> {
        self.checkpoints.last()
    }

    /// Returns `true` if the [`PreemptionSignal`] of the options has been notified.
    pub fn reached_preemption(&self) -> bool {
        self.options.preemption_signal().is_some_and(PreemptionSignal::is_notified)
    }

    /// Returns `true` if an asynchronous save is still running.
    pub fn is_saving_in_progress(&self) -> bool {
        self.pending.as_ref().is_some_and(|pending| !pending.thread.is_finished())
    }

    /// Returns whether `step` is newer than the latest checkpoint and the policy accepts it for [`Self::save_async`].
    /// This query does not wait for a pending save. When processes save together, the policy sees no save in progress
    /// because the next save will wait for the previous one before deciding. The history can still change by then.
    pub fn should_save(&self, step: u64) -> bool {
        self.accepts(step, false)
    }

    /// Saves the parameter structure `state` as the checkpoint of `step` with [`Self::save_checkpointables`], as the
    /// single checkpointable [`STATE_CHECKPOINTABLE_NAME`] that the [`Context::parameterized_handler`] of the context
    /// saves. Returns whether the step was saved.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::save_checkpointables`].
    pub fn save<S: Parameterized<H::Parameter>>(
        &mut self,
        step: u64,
        state: &S,
        options: &SaveOptions,
    ) -> Result<bool, CheckpointError> {
        let context = self.context.clone();
        let handler = context.parameterized_handler();
        self.save_checkpointables(
            step,
            &Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, &handler, state),
            options,
        )
    }

    /// Saves `checkpointables` as the checkpoint of `step` and then deletes every older checkpoint that the
    /// preservation policy does not keep. An asynchronous save in flight is waited for first. Nothing is saved when
    /// `step` is not larger than the latest step, or when the save decision policy declines and `options` do not force
    /// the save. An existing directory of `step` (e.g., an unfinalized directory that another process left behind) is
    /// replaced only when `options` ask to overwrite it. With several processes, only the primary process deletes
    /// checkpoints. Returns whether the step was saved.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::ExistingCheckpoint`] if
    /// the directory of `step` exists and is not overwritten, the errors of [`save_checkpointables`], and
    /// [`CheckpointError::Io`] if a checkpoint that is not preserved cannot be deleted. If reloading the history also
    /// fails, [`CheckpointError::Recovery`] reports both errors.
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

        // A failure at the final barrier or during pruning can leave a published checkpoint. Reload to determine which
        // steps survived. Keep the original history if that also fails.
        let previous_count = self.checkpoints.len();
        let primary = self.context.multiprocessing_options().is_primary();
        if let Err(error) = save_checkpointables(&path, checkpointables, options, &self.context).and_then(|()| {
            complete_save(&mut self.checkpoints, step, path, self.options.preservation_policy(), primary)
        }) {
            self.checkpoints.truncate(previous_count);
            return Err(error.with_recovery(self.reload()));
        }
        Ok(true)
    }

    /// Starts saving `state` as the checkpoint of `step` on a background thread and returns whether the save started. A
    /// single process can skip a step while a previous save is still running. If it decides to save, it waits for that
    /// save before starting the next one. Processes that synchronize at barriers wait before deciding, so a difference
    /// in local completion times cannot cause one process to skip a step that the others save.
    ///
    /// [`Self::checkpoints`] and [`Self::latest`] include the new step immediately. After publication, the background
    /// thread deletes older checkpoints according to the preservation policy. Call [`Self::wait`] to observe the result
    /// and reconcile the list of checkpoints with storage.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::ExistingCheckpoint`] if
    /// the directory of `step` exists and is not overwritten, and [`CheckpointError::Io`] if the background thread
    /// cannot be started.
    pub fn save_async<S>(&mut self, step: u64, state: S, options: SaveOptions) -> Result<bool, CheckpointError>
    where
        H: 'static + Send + Sync,
        S: 'static + Send + Parameterized<H::Parameter>,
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

        // The worker owns a snapshot of the previous steps. Only the new entry is provisional in our copy, so a failed
        // save can roll it back by removing the last entry.
        let provisional = CheckpointMetadata::new(step, path.clone(), timestamp_nanoseconds())
            .with_custom_metadata(options.custom_metadata().clone())
            .with_metrics(options.metrics().cloned());
        let mut checkpoints = Vec::with_capacity(self.checkpoints.len() + 1);
        checkpoints.extend_from_slice(&self.checkpoints);

        let context = self.context.clone();
        let checkpointer_options = self.options.clone();
        let thread = Builder::new()
            .name("ryft-checkpointer-save".to_string())
            .spawn(move || {
                save(&path, &state, &options, &context)?;
                let primary = context.multiprocessing_options().is_primary();
                complete_save(&mut checkpoints, step, path, checkpointer_options.preservation_policy(), primary)?;
                Ok(checkpoints)
            })
            .map_err(|error| CheckpointError::Io { path: self.directory.to_string(), message: error.to_string() })?;

        self.checkpoints.push(provisional);
        self.pending = Some(PendingSave { step, thread });
        Ok(true)
    }

    /// Waits for any pending save and updates the list of checkpoints to reflect the save and its deletions. On
    /// failure, this function returns the error once and reloads the list from the root directory. A checkpoint may
    /// already have been finalized when an error occurred (e.g., while deleting an older checkpoint). If reloading also
    /// fails, the list reverts to its state before the save.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save or [`CheckpointError::Panic`] if its thread panicked. If reloading
    /// the history also fails, [`CheckpointError::Recovery`] reports both errors.
    pub fn wait(&mut self) -> Result<(), CheckpointError> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };

        match pending
            .thread
            .join()
            .unwrap_or_else(|payload| Err(CheckpointError::Panic { message: panic_message(payload) }))
        {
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

    /// Returns the error of the asynchronous save in flight if it has finished and failed, without waiting for it, and
    /// otherwise behaves like [`Self::wait`] for a finished save.
    ///
    /// # Errors
    ///
    /// Returns the error of the finished asynchronous save, and [`CheckpointError::Panic`] if its thread panicked.
    pub fn check_for_errors(&mut self) -> Result<(), CheckpointError> {
        if self.pending.as_ref().is_some_and(|pending| pending.thread.is_finished()) { self.wait() } else { Ok(()) }
    }

    /// Loads the parameter structure of the checkpoint of `step`, or of the latest checkpoint when `step` is [`None`],
    /// into the structure that `abstract_state` describes with [`load`], after waiting for an asynchronous save in
    /// flight.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::MissingCheckpoint`] if
    /// there is no checkpoint or if `step` has no checkpoint, and the errors of [`load`].
    pub fn load<S: Parameterized<ArrayType>>(
        &mut self,
        step: Option<u64>,
        abstract_state: S,
    ) -> Result<S::To<H::Parameter>, CheckpointError>
    where
        S::Family: ParameterizedFamily<H::Parameter>,
    {
        let path = self.checkpoint_path(step)?;
        load(path, abstract_state, &self.context)
    }

    /// Loads the checkpointable named `name` of the checkpoint of `step`, or of the latest checkpoint when `step` is
    /// [`None`], with [`load_checkpointable`], after waiting for an asynchronous save in flight.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::MissingCheckpoint`] if
    /// there is no checkpoint or if `step` has no checkpoint, and the errors of [`load_checkpointable`].
    pub fn load_checkpointable<A, L: CheckpointableLoader<A>>(
        &mut self,
        step: Option<u64>,
        name: &str,
        handler: &L,
        abstract_checkpointable: A,
    ) -> Result<L::Output, CheckpointError> {
        let path = self.checkpoint_path(step)?;
        load_checkpointable(path, name, handler, abstract_checkpointable)
    }

    /// Reads the [`CheckpointMetadata`] of the checkpoint of `step`, with the [`ParameterizedMetadata`] of its
    /// [`STATE_CHECKPOINTABLE_NAME`] checkpointable, after waiting for an asynchronous save in flight. A checkpoint
    /// that [`Self::save_checkpointables`] saved without that checkpointable is described by
    /// [`Self::checkpointables_metadata`] instead.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::MissingCheckpoint`] if
    /// `step` or its [`STATE_CHECKPOINTABLE_NAME`] checkpointable is missing, and
    /// [`CheckpointError::UnfinalizedCheckpoint`] if the checkpoint is no longer finalized. Reading the files can
    /// return the errors of [`StepMetadata::read`] and [`ParameterizedMetadata::read`].
    pub fn metadata(&mut self, step: u64) -> Result<CheckpointMetadata<ParameterizedMetadata>, CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        let step_metadata = read_step_metadata(&path)?;
        let metadata = state_metadata(&path, &step_metadata)?;
        Ok(CheckpointMetadata::from_step_metadata(step, path, &step_metadata).with_metadata(metadata))
    }

    /// Reads the [`CheckpointMetadata`] of the checkpoint of `step`, with the name of the handler of every
    /// checkpointable keyed by the name of the checkpointable, after waiting for an asynchronous save in flight.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::MissingCheckpoint`] if
    /// `step` has no checkpoint, [`CheckpointError::UnfinalizedCheckpoint`] if the checkpoint is no longer finalized,
    /// and the errors of [`StepMetadata::read`].
    pub fn checkpointables_metadata(
        &mut self,
        step: u64,
    ) -> Result<CheckpointMetadata<BTreeMap<String, String>>, CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;
        let step_metadata = read_step_metadata(&path)?;
        let handlers = step_metadata.checkpointable_handlers().clone();
        Ok(CheckpointMetadata::from_step_metadata(step, path, &step_metadata).with_metadata(handlers))
    }

    /// Reads the [`RootMetadata`] of the root directory, or returns [`None`] if it has none.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`RootMetadata::read`] if the root metadata file exists but cannot be read.
    pub fn root_metadata(&self) -> Result<Option<RootMetadata>, CheckpointError> {
        if RootMetadata::path(&self.directory).exists()? {
            RootMetadata::read(&self.directory).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Waits for any pending save and deletes the checkpoint of `step` with [`delete`]. Processes that save together
    /// wait for deletion to finish before reusing the step. On failure the checkpointer reloads its history because the
    /// checkpoint may already have lost its publication marker.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::MissingCheckpoint`] if
    /// `step` has no checkpoint, and the errors of [`delete`] or the barrier. If reloading the history also fails,
    /// [`CheckpointError::Recovery`] reports both errors.
    pub fn delete(&mut self, step: u64) -> Result<(), CheckpointError> {
        let path = self.checkpoint_path(Some(step))?;

        // Finish reading the previous save's metadata on every process before the primary removes it.
        let multiprocessing = self.context.multiprocessing_options();
        if self.saves_together() {
            multiprocessing.synchronize(&format!("delete_start:{path}"))?;
        }

        if let Err(error) = delete(&path, &self.context) {
            return Err(error.with_recovery(self.reload()));
        }
        self.checkpoints.retain(|checkpoint| checkpoint.step() != step);

        // Keep peers from reusing this step until the primary has removed its directory.
        if self.saves_together() {
            multiprocessing.synchronize(&format!("delete_complete:{path}"))?;
        }
        Ok(())
    }

    /// Scans the root directory again for finalized checkpoints and loads their step metadata, which picks up changes
    /// that other processes made, after waiting for an asynchronous save in flight.
    ///
    /// # Errors
    ///
    /// Returns the error of the asynchronous save in flight, if it failed, [`CheckpointError::Io`] if the root
    /// directory cannot be listed, and the errors of [`StepMetadata::read`] for a finalized checkpoint whose step
    /// metadata is invalid.
    pub fn reload(&mut self) -> Result<(), CheckpointError> {
        self.wait()?;

        let paths = self.options.step_name_format().step_paths(&self.directory)?;
        let mut checkpoints = Vec::with_capacity(paths.len());
        for (step, path) in paths {
            match read_step_metadata(&path) {
                Ok(metadata) => checkpoints.push(CheckpointMetadata::from_step_metadata(step, path, &metadata)),
                Err(CheckpointError::UnfinalizedCheckpoint { .. }) => {}
                Err(error) => return Err(error),
            }
        }

        self.checkpoints = checkpoints;
        Ok(())
    }

    /// Waits for the asynchronous save in flight, if any, and closes this checkpointer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::wait`].
    pub fn close(mut self) -> Result<(), CheckpointError> {
        self.wait()
    }

    /// Returns whether the processes synchronize each save at barriers.
    fn saves_together(&self) -> bool {
        let multiprocessing = self.context.multiprocessing_options();
        multiprocessing.process_count() > 1 && multiprocessing.barrier().is_some()
    }

    /// Returns the [`DecisionContext`] of the next save.
    fn decision_context(&self) -> DecisionContext {
        let context = DecisionContext::new().with_reached_preemption(self.reached_preemption());
        if self.saves_together() {
            return context;
        }

        // A finished thread no longer counts as a save in progress, even before it is joined.
        let pending = self.pending.as_ref().filter(|pending| !pending.thread.is_finished());
        context.with_in_progress_step(pending.map(|pending| pending.step))
    }

    /// Returns `true` if a save of `step` goes ahead, which is when `step` is larger than the latest step and the save
    /// is forced or the save decision policy agrees.
    fn accepts(&self, step: u64, force: bool) -> bool {
        self.latest().is_none_or(|latest| step > latest.step())
            && (force
                || self.options.save_decision_policy().should_save(
                    &CheckpointMetadata::new(step, self.step_path(step), timestamp_nanoseconds()),
                    &self.checkpoints,
                    &self.decision_context(),
                ))
    }

    /// Waits for an asynchronous save in flight and returns the path of the checkpoint of `step`, or of the latest
    /// checkpoint when `step` is [`None`].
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

    /// Returns the path of the directory of `step`.
    fn step_path(&self, step: u64) -> CheckpointPath {
        self.directory.join(self.options.step_name_format().build_name(step))
    }
}

impl<H: ParameterHandler> Drop for Checkpointer<H> {
    fn drop(&mut self) {
        // Joining keeps the save from being cut short when the process exits. Its result has no caller to go to.
        if let Some(pending) = self.pending.take() {
            pending.thread.join().ok();
        }
    }
}

/// Asynchronous save of a [`Checkpointer`] that has not been joined yet.
struct PendingSave {
    /// Step that is being saved.
    step: u64,

    /// Background thread, which returns the checkpoints after the save and its deletions.
    thread: JoinHandle<Result<Vec<CheckpointMetadata>, CheckpointError>>,
}

/// Appends the newly finalized checkpoint of `step` to the earlier `checkpoints`. The primary process removes older
/// checkpoints selected for deletion. Each process compacts its own list.
fn complete_save(
    checkpoints: &mut Vec<CheckpointMetadata>,
    step: u64,
    path: CheckpointPath,
    policy: &dyn PreservationPolicy,
    primary: bool,
) -> Result<(), CheckpointError> {
    let step_metadata = StepMetadata::read(&path)?;
    checkpoints.push(CheckpointMetadata::from_step_metadata(step, path, &step_metadata));

    // Only the older steps are eligible for deletion. A checkpoint without a policy decision is always kept.
    let mut preserve = policy.should_preserve(checkpoints);
    preserve.truncate(checkpoints.len() - 1);
    if primary {
        for (checkpoint, keep) in checkpoints.iter().zip(&preserve) {
            if !keep {
                remove_checkpoint(checkpoint.path())?;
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
    use std::time::Instant;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, DataType, ParameterPath};
    use serde_json::json;

    use crate::contexts::tests::test_context;
    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::metadata::STEP_METADATA_FILE_NAME;
    use crate::paths::{COMMIT_SUCCESS_FILE, is_checkpoint_finalized};
    use crate::tests::RecordingFileSystem;
    use crate::{
        Atomicity, JsonHandler, LocalProcessBarrier, MultiprocessingOptions, ParameterMetadata, ProcessBarrier,
    };

    use super::*;

    /// Returns the metadata of a checkpoint of `step` saved `seconds` after the Unix epoch, with a `loss` metric if one
    /// is provided, which the tests of the policies decide on.
    pub(super) fn checkpoint(step: u64, seconds: u64, loss: Option<f64>) -> CheckpointMetadata {
        CheckpointMetadata::new(step, CheckpointPath::local(step.to_string()), seconds * 1_000_000_000)
            .with_metrics(loss.map(|loss| BTreeMap::from([("loss".to_string(), loss)])))
    }

    /// Returns save options that record a `loss` metric.
    fn with_loss(loss: f64) -> SaveOptions {
        SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), loss)]))
    }

    /// Returns the state that the tests save for `number`, which is one `i64` scalar.
    fn number(number: i64) -> Array {
        Array::scalar(number).unwrap()
    }

    /// Returns the abstract state of [`number`].
    fn abstract_number() -> ArrayType {
        ArrayType::scalar(DataType::I64)
    }

    /// Returns the expected barrier failure at `phase` of saving `step`.
    fn barrier_failure(root: &Path, phase: &str, step: &str) -> CheckpointError {
        CheckpointError::Barrier {
            key: format!("{phase}:{}", root.join(step).display()),
            message: "failed".to_string(),
        }
    }

    /// Returns a context that fails saves at the specified pairs of phase and step.
    fn failing_context(root: &Path, failures: &[(&str, &str)]) -> Context {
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

    /// Returns the steps of the checkpoints of `checkpointer`.
    fn steps<H: ParameterHandler>(checkpointer: &Checkpointer<H>) -> Vec<u64> {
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
        assert_eq!(metadata.metric("loss"), Some(0.5));
        assert_eq!(metadata.metric("accuracy"), None);

        // The time of a checkpoint is its commit time when that is known and the start of its save otherwise.
        assert_eq!(metadata.time(), UNIX_EPOCH + Duration::from_secs(10));
        let committed = metadata.with_commit_timestamp_nanoseconds(20_000_000_000).with_metadata("state");
        assert_eq!(committed.time(), UNIX_EPOCH + Duration::from_secs(20));
        assert_eq!(committed.metadata(), &"state");
        assert_eq!(committed.step(), 3);
        assert_eq!(checkpoint(3, 10, None).metric("loss"), None);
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
    fn test_checkpointer_new() {
        // An existing root directory is scanned for finalized checkpoints with their metrics.
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        save(root.path().join("4"), &number(4), &with_loss(0.5), &context).unwrap();
        save(root.path().join("2"), &number(2), &SaveOptions::new(), &context).unwrap();
        fs::create_dir(root.path().join("6")).unwrap();
        fs::create_dir(root.path().join("8.ryft-checkpoint-tmp")).unwrap();

        let checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.directory(), &CheckpointPath::from(root.path()));
        assert_eq!(checkpointer.context().array_format().name(), "test");
        assert_eq!(steps(&checkpointer), vec![2, 4]);
        assert_eq!(checkpointer.latest().map(CheckpointMetadata::step), Some(4));
        assert_eq!(checkpointer.latest().unwrap().path(), &CheckpointPath::from(root.path().join("4")));
        assert_eq!(checkpointer.checkpoints()[1].metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(checkpointer.checkpoints()[0].metrics(), None);
        assert!(root.path().join("8.ryft-checkpoint-tmp").exists());

        // Temporary directories are removed on request.
        let options = CheckpointerOptions::new().with_cleanup_temporary_directories(true);
        Checkpointer::new(root.path(), test_context(), options).unwrap();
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
        let context = test_context().with_multiprocessing_options(multiprocessing);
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
        let checkpointer = Checkpointer::new(&missing, test_context(), CheckpointerOptions::new()).unwrap();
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
            Checkpointer::new(&directory, test_context(), options).err(),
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
        assert_eq!(is_checkpoint_finalized(&CheckpointPath::from(root.path().join("002"))), Ok(true));

        // Steps must increase, the policy may decline, and forcing bypasses the policy.
        let force = SaveOptions::new().with_force(true);
        assert_eq!(checkpointer.save(2, &number(2), &force), Ok(false));
        assert_eq!(checkpointer.save(1, &number(1), &force), Ok(false));
        assert_eq!(checkpointer.save(3, &number(3), &SaveOptions::new()), Ok(false));
        assert!(!root.path().join("003").exists());
        assert_eq!(checkpointer.save(3, &number(3), &force), Ok(true));
        assert_eq!(steps(&checkpointer), vec![2, 3]);

        // A directory that is in the way is replaced only when the save overwrites it, which forcing does not do.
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
        // A save that fails after its checkpoint was finalized keeps the step, which is read back from storage, so the
        // step is not saved again and preservation accounts for it.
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

        // A save that fails before its checkpoint is finalized leaves no step behind.
        assert_eq!(
            checkpointer.save(4, &number(4), &SaveOptions::new()),
            Err(barrier_failure(root.path(), "write_complete", "4"))
        );
        assert_eq!(steps(&checkpointer), vec![3]);
        assert!(!root.path().join("4").exists());
    }

    #[test]
    fn test_checkpointer_save_preservation() {
        let root = tempfile::tempdir().unwrap();
        let options = CheckpointerOptions::new().with_preservation_policy(BestN::new("loss", MetricMode::Minimize, 1));
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), options).unwrap();

        // These adjacent losses must remain distinct after reading back the step metadata. The older step is better,
        // and the newest is always kept.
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

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpointer_save_object_store() {
        // Steps in an object store are finalized with commit files, and the preservation policy deletes their objects.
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
        assert_eq!(checkpointer.metadata(3).unwrap().commit_timestamp_nanoseconds(), None);
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(3.0));
        assert_eq!(checkpointer.load(None, abstract_number()), Ok(number(3)));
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

        assert_eq!(load(root.path().join("1"), abstract_number(), &test_context()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_save_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        let context = test_context();
        let (json_handler, parameterized_handler) = (JsonHandler::default(), context.parameterized_handler());
        let (config, state) = (json!({"layers": 2}), number(1));
        let checkpointables = Checkpointables::new().with("config", &json_handler, &config);
        let checkpointables = checkpointables.with(STATE_CHECKPOINTABLE_NAME, &parameterized_handler, &state);

        assert_eq!(checkpointer.save_checkpointables(1, &checkpointables, &SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.load(Some(1), abstract_number()).unwrap(), state);
        assert_eq!(checkpointer.load_checkpointable(None, "config", &json_handler, ()).unwrap(), config);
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

        // Once joined, the entry matches the published step metadata.
        let path = CheckpointPath::from(root.path().join("1"));
        let step_metadata = StepMetadata::read(&path).unwrap();
        assert_eq!(checkpointer.checkpoints(), &[CheckpointMetadata::from_step_metadata(1, path, &step_metadata)]);
        assert_eq!(checkpointer.load(None, abstract_number()), Ok(number(1)));

        // A second asynchronous save and a synchronous save both wait for the save in flight.
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(is_checkpoint_finalized(&CheckpointPath::from(root.path().join("2"))), Ok(true));
        assert_eq!(checkpointer.save(4, &number(4), &SaveOptions::new()), Ok(true));
        assert_eq!(is_checkpoint_finalized(&CheckpointPath::from(root.path().join("3"))), Ok(true));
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

        // A failing background save is rolled back and its error is returned exactly once.
        assert_eq!(checkpointer.save_async(1, number(1), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.save_async(2, number(2), SaveOptions::new()), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1, 2]);
        assert_eq!(checkpointer.wait(), Err(barrier_failure(root.path(), "write_complete", "2")));
        assert_eq!(steps(&checkpointer), vec![1]);
        assert_eq!(checkpointer.wait(), Ok(()));
        assert!(!root.path().join("2").exists());

        // The error of an unchecked failure is returned by the next asynchronous save, which then does not start.
        assert_eq!(checkpointer.save_async(3, number(3), SaveOptions::new()), Ok(true));
        assert_eq!(
            checkpointer.save_async(4, number(4), SaveOptions::new()),
            Err(barrier_failure(root.path(), "write_complete", "3"))
        );
        assert_eq!(steps(&checkpointer), vec![1]);

        // A save that fails after its checkpoint was finalized keeps the step, which is read back from storage.
        assert_eq!(checkpointer.save_async(5, number(5), SaveOptions::new()), Ok(true));
        assert_eq!(checkpointer.wait(), Err(barrier_failure(root.path(), "commit_complete", "5")));
        assert_eq!(steps(&checkpointer), vec![1, 5]);
        assert_eq!(is_checkpoint_finalized(&CheckpointPath::from(root.path().join("5"))), Ok(true));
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
        invalid.join(STEP_METADATA_FILE_NAME).write(b"{}").unwrap();
        invalid.join(COMMIT_SUCCESS_FILE).write(b"").unwrap();
        let recovery = StepMetadata::read(&invalid).unwrap_err();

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
        // The default policy declines while a save is running, and saves again once it has finished, without the caller
        // having to wait for it explicitly.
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
        assert_eq!(checkpointer.save_async(1, number(1), with_loss(0.5)), Ok(true));
        assert_eq!(steps(&checkpointer), vec![1]);
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(0.5));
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
            checkpointer.load(None, abstract_number()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("`{}` holds no checkpoint", root.path().display()),
            }),
        );

        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();
        checkpointer.save(2, &number(2), &SaveOptions::new()).unwrap();
        assert_eq!(checkpointer.load(None, abstract_number()), Ok(number(2)));
        assert_eq!(checkpointer.load(Some(1), abstract_number()), Ok(number(1)));
        assert_eq!(
            checkpointer.load(Some(3), abstract_number()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("step 3 has no checkpoint in `{}`", root.path().display()),
            }),
        );
    }

    #[test]
    fn test_checkpointer_load_checkpointable() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        let json_handler = JsonHandler::default();
        let config = json!({"layers": 2});
        let checkpointables = Checkpointables::new().with("config", &json_handler, &config);
        checkpointer.save_checkpointables(1, &checkpointables, &SaveOptions::new()).unwrap();

        assert_eq!(checkpointer.load_checkpointable(Some(1), "config", &json_handler, ()).unwrap(), config);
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
    fn test_checkpointer_metadata() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &with_loss(0.5).with_custom_metadata(json!("note"))).unwrap();

        let metadata = checkpointer.metadata(1).unwrap();
        assert_eq!(metadata.step(), 1);
        assert_eq!(
            metadata.metadata(),
            &ParameterizedMetadata::new("test", vec![ParameterMetadata::new(ParameterPath::root(), "I64", [])]),
        );
        assert_eq!(metadata.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert_eq!(metadata.custom_metadata(), &json!("note"));
    }

    #[test]
    fn test_checkpointer_metadata_unfinalized() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context().with_atomicity(Atomicity::CommitFile);
        let mut checkpointer = Checkpointer::new(root.path(), context, CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // Neither metadata query can rely on a cached step after its commit file is removed.
        let path = root.path().join("1");
        fs::remove_file(path.join(COMMIT_SUCCESS_FILE)).unwrap();
        let error = CheckpointError::UnfinalizedCheckpoint { path: path.display().to_string() };
        assert_eq!(checkpointer.metadata(1), Err(error.clone()));
        assert_eq!(checkpointer.checkpointables_metadata(1), Err(error));
    }

    #[test]
    fn test_checkpointer_checkpointables_metadata() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();
        assert_eq!(
            checkpointer.checkpointables_metadata(1).map(|metadata| metadata.metadata().clone()),
            Ok(BTreeMap::from([("state".to_string(), "ParameterizedHandler".to_string())])),
        );
    }

    #[test]
    fn test_checkpointer_root_metadata() {
        let root = tempfile::tempdir().unwrap();
        let checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        assert_eq!(checkpointer.root_metadata(), Ok(None));

        // Root metadata is written once and never replaced by later checkpointers.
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

        // The interrupted deletion left an incomplete directory. The step can be saved again with overwrite enabled.
        assert_eq!(
            checkpointer.delete(1),
            Err(CheckpointError::Io {
                path: root.path().join("1").display().to_string(),
                message: "interrupted removal".to_string(),
            }),
        );
        assert_eq!(checkpointer.latest(), None);
        assert_eq!(checkpointer.save(1, &number(2), &SaveOptions::new().with_overwrite(true)), Ok(true));
        assert_eq!(checkpointer.load(None, abstract_number()), Ok(number(2)));
    }

    #[test]
    fn test_checkpointer_reload() {
        let root = tempfile::tempdir().unwrap();
        let mut checkpointer = Checkpointer::new(root.path(), test_context(), CheckpointerOptions::new()).unwrap();
        checkpointer.save(1, &number(1), &SaveOptions::new()).unwrap();

        // Checkpoints that another process adds or removes appear after reloading.
        save(root.path().join("5"), &number(5), &with_loss(0.1), &test_context()).unwrap();
        fs::remove_file(root.path().join("1").join(STEP_METADATA_FILE_NAME)).unwrap();
        assert_eq!(steps(&checkpointer), vec![1]);
        assert_eq!(checkpointer.reload(), Ok(()));
        assert_eq!(steps(&checkpointer), vec![5]);
        assert_eq!(checkpointer.latest().unwrap().metric("loss"), Some(0.1));
    }
}
