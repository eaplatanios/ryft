//! Resume a job from the newest complete step that survives a failure.
//!
//! A [`MultiTierCheckpointer`] saves ordinary Ryft checkpoints on two or more independently mounted nodes. Every
//! process writes its share to the first mount. The primary hashes the files as it copies them to the first peer and
//! validates the source arrays. It reads back every peer's files and compares them with the source before announcing
//! the snapshot. One surviving copy then suffices, even if the primary is gone.
//!
//! [`SnapshotOptions`] controls the local copies. [`CheckpointerOptions`] controls which steps go to durable storage.
//! With borrowed state, enable [background replication](SnapshotOptions::with_async_replication) to resume training
//! while Ryft copies a local-only snapshot. [`MultiTierCheckpointer::save_async`] takes ownership so
//! a worker can write the first copy, verify the replicas and promote the snapshot even when both schedules coincide.
//! Until Ryft announces a snapshot, a restart may have to use the previous step. Call [`MultiTierCheckpointer::close`]
//! to collect any errors before stopping.
//!
//! On restart, reopen the same run and call [`MultiTierCheckpointer::recover`]. Each process can read a different
//! copy of the same generation. If any process cannot verify one, all processes try the next candidate. Load all
//! entries from the returned path before resuming saves.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::filesystems::is_child_name;
use ryft_core::filesystems::publications::PUBLICATION_SUFFIX;
use ryft_core::{FileSystemError, FileSystemPath, TransferContext};

use crate::contexts::CheckpointTransferContext;
use crate::manifests::sha256_hex;
use crate::paths::{copy_tree, copy_tree_until, read_finalized_checkpoint_metadata};
use crate::recovery::manifest::{Inspection, Inventory, reject_symlink, validate_deadline, visit_files};
use crate::synchronization::Worker;
use crate::{
    Cancellation, CheckpointDirectory, CheckpointError, CheckpointOperation, CheckpointableHandler,
    CheckpointableSaver, Checkpointables, Checkpointer, CheckpointerOptions, Context, MultiprocessingOptions,
    OwnedCheckpointables, ParameterizedHandler, PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions,
    StepMetadata,
};

mod manifest;

/// The presence of this record distinguishes announced snapshots from staging directories and incomplete copies.
const SNAPSHOT: &str = "_SNAPSHOT";

/// Reject an unreasonable inventory before allocating a buffer for a record supplied by storage.
const MAXIMUM_SNAPSHOT_BYTES: u64 = 100_000_000;

/// Configures the local tier of a [`MultiTierCheckpointer`]. All participants must see the same ordered mounts.
/// A node name identifies a failure domain. Make sure different names refer to independent storage.
/// Ryft can detect duplicate names and overlapping paths, but it cannot infer the physical topology.
#[derive(Clone, Debug)]
pub struct SnapshotOptions {
    /// Directory component shared by both tiers.
    run: String,

    /// Node names and their run directories, with the shared staging mount first.
    nodes: Vec<(String, FileSystemPath)>,

    /// Maximum stored bytes per node for this run.
    capacity: u64,

    /// Number of steps between offers to the local tier.
    interval: u64,

    /// Number of recent generations to retain on each node.
    max_to_keep: usize,

    /// Time available to copy and verify a local snapshot.
    timeout: Duration,

    /// Whether a local-only save can return before its replicas are ready.
    async_replication: bool,
}

impl SnapshotOptions {
    /// Uses the same run name under each node root and the durable root. Supply at least two distinct nodes for
    /// one-node tolerance. With `n` nodes Ryft requires `n` verified copies and can lose up to `n - 1` of them.
    ///
    /// `capacity` is the byte limit per node for the run, including manifests. Leave room for a replacement alongside
    /// the retained snapshots. The first node also needs temporary workspace for one save of unknown size. By default,
    /// Ryft offers every step, keeps the latest local snapshot and allows a minute for replication.
    /// [`MultiTierCheckpointer::new`] validates these settings.
    #[inline]
    pub fn new<N: Into<String>, P: Into<FileSystemPath>>(
        run: impl Into<String>,
        nodes: impl IntoIterator<Item = (N, P)>,
        capacity: u64,
    ) -> Self {
        let run = run.into();
        let nodes = nodes.into_iter().map(|(name, root)| (name.into(), root.into().join(&run))).collect();
        Self {
            run,
            nodes,
            capacity,
            interval: 1,
            max_to_keep: 1,
            timeout: Duration::from_secs(60),
            async_replication: false,
        }
    }

    /// Offers steps divisible by `interval` to the local tier. The durable policy still sees every step.
    pub fn with_interval(mut self, interval: u64) -> Self {
        self.interval = interval;
        self
    }

    /// Retains the newest `max_to_keep` local snapshots. Only a verified replacement permits deletion.
    pub fn with_max_to_keep(mut self, max_to_keep: usize) -> Self {
        self.max_to_keep = max_to_keep;
        self
    }

    /// Limits replication time after the writers finish. Ryft checks the deadline between transfers. Configure
    /// storage timeouts separately because an individual file system call can block past the deadline.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Copies local-only snapshots in the background after all processes finish writing the first mount.
    ///
    /// By default, the caller waits for verified replicas. When enabled, [`SaveOutcome::Replicating`] means the
    /// borrowed state can be reused. Call [`MultiTierCheckpointer::wait_for_replication`] to check whether the snapshot
    /// became a recovery point. A step accepted by both tiers still replicates synchronously so Ryft can save the
    /// borrowed state directly to durable storage if local storage fails. In a shared run, the barrier must support
    /// concurrent exchanges on different keys.
    ///
    /// This option only affects borrowed saves. [`MultiTierCheckpointer::save_async`] always runs on a worker.
    pub fn with_async_replication(mut self, async_replication: bool) -> Self {
        self.async_replication = async_replication;
        self
    }

    /// Checks the failure domains and the directories before creating the durable checkpointer.
    fn validate(&self, durable: &FileSystemPath) -> Result<(), CheckpointError> {
        if !is_child_name(&self.run) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("invalid snapshot run name `{}`", self.run),
            });
        }

        if self.capacity == 0 || self.interval == 0 || self.max_to_keep == 0 || self.timeout.is_zero() {
            return Err(CheckpointError::InvalidArgument {
                message: "snapshot capacity, interval, retention count and timeout must be positive".to_string(),
            });
        }

        if Instant::now().checked_add(self.timeout).is_none() {
            return Err(CheckpointError::InvalidArgument {
                message: "snapshot timeout exceeds the clock range".to_string(),
            });
        }

        let mut names = BTreeSet::new();
        if self.nodes.len() < 2 || self.nodes.iter().any(|(name, _)| name.is_empty() || !names.insert(name)) {
            return Err(CheckpointError::InvalidArgument {
                message: "snapshots require at least two distinct, non-empty node names".to_string(),
            });
        }

        let mut locations = vec![durable.filesystem().storage_location(durable.path())?];
        for (_, path) in &self.nodes {
            let location = path.filesystem().storage_location(path.path())?;
            if locations.iter().any(|other| other.contains(&location) || location.contains(other)) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("snapshot directory `{path}` overlaps another storage location"),
                });
            }
            locations.push(location);
        }

        Ok(())
    }

    /// Reclaims interrupted writes before the first local save. The writer group owns these roots exclusively.
    /// Leave all announcements intact, even if a manifest is corrupt or only one mount received it.
    fn cleanup_unannounced(&self, operation: &TransferContext) -> Result<(), CheckpointError> {
        for (_, root) in &self.nodes {
            let root = root.clone().with_context(operation);
            reject_symlink(&root)?;
            for name in root.list()? {
                operation.validate_not_canceled()?;
                let generation = name.strip_suffix(PUBLICATION_SUFFIX).unwrap_or(&name);
                if generation_step(generation).is_none() {
                    continue;
                }

                let path = root.join(&name);
                reject_symlink(&path)?;
                if path.is_directory()? && !path.join(SNAPSHOT).exists()? {
                    path.remove_checkpoint()?;
                }
            }
        }
        Ok(())
    }

    /// Writes an ordinary checkpoint on the staging mount. A local commit alone never elects this generation.
    fn stage<H>(
        &self,
        context: &Context<H>,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        operation: &TransferContext,
        cleaned: &OnceLock<()>,
    ) -> Result<Option<StagedSnapshot>, CheckpointError> {
        let processes = context.multiprocessing_options();
        let recorder = operation.recorder();
        let name = generation_name(step, processes.attempt_id());
        let source = self.nodes[0].1.join(&name).with_context(operation);

        let stage = || {
            // Each stage joins the previous worker. Retry cleanup if the first attempt failed or was canceled.
            if cleaned.get().is_none() {
                let result = if processes.is_primary() { self.cleanup_unannounced(operation) } else { Ok(()) };
                processes.agree("snapshot_cleanup", result, recorder)?;
                cleaned.set(()).unwrap();
            }
            context.stage_entries(source.clone(), checkpointables, options)
        };

        if let Err(error) = stage() {
            // A full staging disk can fail the primary while its peers see only a failed vote. Retry on the durable
            // schedule only when the failure was confined to local I/O and coordination is still usable.
            if processes.interruption().is_some() {
                return Err(error);
            }

            let failure = match &error {
                CheckpointError::FileSystem(FileSystemError::Io { .. }) => 1,
                CheckpointError::Barrier { .. } => 0,
                _ => 2,
            };

            let reports = processes.exchange("snapshot_failure", &[failure], recorder)?;
            if reports.iter().any(|report| report == &[1])
                && reports.iter().all(|report| matches!(report.as_slice(), [0] | [1]))
            {
                return Ok(None);
            }

            return Err(error);
        }

        let metadata = processes.agree("snapshot_record", read_finalized_checkpoint_metadata(&source), recorder)?;

        Ok(Some(StagedSnapshot { step, name, metadata, processes: processes.clone(), snapshots: self.clone() }))
    }

    /// Records the verified inventory of a direct durable save, which has no local replicas.
    fn write_manifest(
        &self,
        processes: &MultiprocessingOptions,
        step: u64,
        directory: &FileSystemPath,
        metadata: &mut PersistedCheckpointMetadata,
    ) -> Result<(), CheckpointError> {
        let inventory = Inventory::read(directory, metadata.checkpointable_handlers(), None, Inspection::Full)?;
        let snapshot = Snapshot::new(self, processes, step, metadata, inventory)?;
        snapshot.write_durable(directory, metadata)
    }

    /// Retires the generations found during the capacity check only after all nodes acknowledge the new copy.
    fn prune(&self, root: &FileSystemPath, mut older: Vec<(u64, String)>) -> Result<(), CheckpointError> {
        older.sort_unstable();
        for (_, name) in older.into_iter().rev().skip(self.max_to_keep - 1) {
            root.join(name).remove_checkpoint()?;
        }
        Ok(())
    }
}

/// Result of offering one step to a [`MultiTierCheckpointer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SaveOutcome {
    /// Neither tier saved the step. This includes a declined durable save when local storage was full.
    Skipped,

    /// A worker owns the values. Neither tier has confirmed publication yet. Call [`MultiTierCheckpointer::wait`].
    Saving,

    /// The first mount is complete. Call [`MultiTierCheckpointer::wait_for_replication`] for the local outcome.
    Replicating,

    /// The local copies are ready. The durable policy declined this step.
    Local,

    /// The local copies are ready and promotion has started. Call [`MultiTierCheckpointer::wait`] to learn the result.
    Promoting,

    /// A direct save to durable storage committed without a local snapshot.
    Durable,
}

/// Manages one run with independent local and durable save schedules.
///
/// Use one writer group per run. All participants must offer the same steps in the same order. Before replacing
/// workers, stop the previous group and assign a fresh [attempt ID](MultiprocessingOptions::with_attempt_id). Each
/// local step is immutable within its attempt. Dedicate the run directories to this group and keep the mounts stable
/// until all writers have stopped.
///
/// This example uses separate temporary directories to simulate node loss. The durable tier accepts step 20.
/// When the first node disappears, the second still has step 25.
///
/// ```rust
/// # use ryft_checkpoints::{
/// #     CheckpointerOptions, Context, FixedIntervalPolicy, JsonHandler, MultiTierCheckpointer, SaveOptions,
/// #     SaveOutcome, SnapshotOptions,
/// # };
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let directory = tempfile::tempdir()?;
/// let root = directory.path();
/// let nodes = [("a", root.join("a")), ("b", root.join("b"))];
/// let snapshots = SnapshotOptions::new("run", nodes, 64 << 20).with_interval(5).with_async_replication(true);
/// let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(20)?);
/// let context = Context::new(JsonHandler::default());
/// let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options, snapshots)?;
///
/// let save = SaveOptions::new();
/// assert_eq!(writer.save_async(20, serde_json::json!(20), save.clone())?, SaveOutcome::Saving);
/// writer.wait()?;
/// assert_eq!(writer.save(25, &serde_json::json!(25), &save)?, SaveOutcome::Replicating);
/// assert_eq!(writer.wait_for_replication()?, Some(SaveOutcome::Local));
///
/// std::fs::remove_dir_all(root.join("a"))?;
/// let step = writer.recover()?.unwrap();
/// assert_eq!(step.step(), 25);
/// assert_eq!(writer.context().load(step.path(), ())?, serde_json::json!(25));
/// writer.close()?;
/// # Ok(())
/// # }
/// ```
pub struct MultiTierCheckpointer<H = ParameterizedHandler> {
    /// The durable history owns the background worker and applies the usual retention policy after commit.
    durable: Checkpointer<H>,

    /// The local tier has no queue. Before replacing a snapshot, the writer joins the previous promotion.
    snapshots: SnapshotOptions,

    /// A local-only step and its worker. A step accepted by both tiers uses the durable worker for the entire save.
    replication: Option<(u64, Worker<SaveOutcome>)>,

    /// Once per writer group, before the first stage needs space on disk.
    cleaned: Arc<OnceLock<()>>,
}

impl<H> MultiTierCheckpointer<H> {
    /// Opens `directory/<run>` and loads readable durable steps. A malformed step record cannot prevent recovery from
    /// another copy. The local directories are created on the first snapshot. Every node must expose its files through
    /// a [`FileSystem`](ryft_core::FileSystem) that supports conditional writes.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for overlapping directories, invalid snapshot limits, duplicate
    /// nodes or a distributed group without a primary. Propagates storage and coordination errors.
    pub fn new<P: Into<FileSystemPath>>(
        directory: P,
        context: Context<H>,
        options: CheckpointerOptions,
        snapshots: SnapshotOptions,
    ) -> Result<Self, CheckpointError> {
        let directory = directory.into().join(&snapshots.run);
        let processes = context.multiprocessing_options();
        if processes.primary_process().is_none() {
            return Err(CheckpointError::InvalidArgument {
                message: "snapshot replication requires a primary process".to_string(),
            });
        }

        let validated = snapshots.validate(&directory);
        if processes.is_shared() {
            let recorder = directory.context().recorder();
            processes.agree("snapshot_options", validated, recorder)?;
            let nodes = snapshots.nodes.iter().map(|(name, root)| (name, root.to_string())).collect::<Vec<_>>();
            let plan = serde_json::to_vec(&(
                directory.to_string(),
                nodes,
                snapshots.interval,
                snapshots.capacity,
                snapshots.max_to_keep,
                snapshots.timeout,
                snapshots.async_replication,
            ))
            .unwrap();
            let plans = processes.exchange("snapshot_mounts", &plan, recorder)?;
            if plans.iter().any(|other| other != &plan) {
                return Err(CheckpointError::InvalidArgument {
                    message: "participants disagree on snapshot settings".to_string(),
                });
            }
        } else {
            validated?;
        }

        let mut durable = Checkpointer::open(directory, context, options)?;
        durable.reload_for_recovery()?;
        Ok(Self { durable, snapshots, replication: None, cleaned: Arc::default() })
    }

    /// Returns the context shared by both tiers. Use it to load a [recovered step](Self::recover).
    #[inline]
    pub fn context(&self) -> &Context<H> {
        self.durable.context()
    }

    /// Offers `state` to both tiers under [`STATE_CHECKPOINTABLE_NAME`]. See [`Self::save_checkpointables`]
    /// for publication and retention behavior.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::save_checkpointables`].
    pub fn save<S: ?Sized>(
        &mut self,
        step: u64,
        state: &S,
        options: &SaveOptions,
    ) -> Result<SaveOutcome, CheckpointError>
    where
        H: CheckpointableSaver<S>,
    {
        let context = self.durable.shared_context();
        let entries = Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), state);
        self.save_checkpointables(step, &entries, options)
    }

    /// Offers the named values at `step` to both tiers. The writer borrows the values until this call returns.
    /// For a local snapshot, all writers finish staging their values on the first mount before returning.
    /// Background replication and promotion read only files, so neither keeps device buffers alive.
    ///
    /// With [background replication](SnapshotOptions::with_async_replication), the durable policy decides before
    /// staging. A local-only step returns [`SaveOutcome::Replicating`] once the worker starts. Steps declined by both
    /// tiers can proceed while it runs. The next accepted save waits for the worker. An error still pending on any
    /// writer stops the save for all writers. Call [`Self::wait_for_replication`] first if you need to know whether
    /// the local snapshot was published.
    ///
    /// If local I/O fails before publication or a snapshot exceeds its space or time limit, the durable policy still
    /// decides whether to save directly. Handlers must be able to save the same borrowed value again.
    /// [`SaveOptions::with_force`] bypasses that policy. Check [`SaveOutcome`] and call [`Self::wait`] after promotion.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an overwrite request or an entry named `_SNAPSHOT`. Propagates
    /// handler, coordination and verification failures. An error after announcement can leave a usable local copy. Call
    /// [`Self::recover`] after a restart to discover it.
    pub fn save_checkpointables(
        &mut self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<SaveOutcome, CheckpointError> {
        let context = self.durable.shared_context();
        let processes = context.multiprocessing_options();
        let (local, mut selected) = match self.prepare_save(step, checkpointables, options, false)? {
            SavePlan::Skip => return self.skip(step),
            SavePlan::Replicate => {
                return context.measure(CheckpointOperation::Save, Some(step), |operation| {
                    let Some(staged) =
                        self.snapshots.stage(&context, step, checkpointables, options, operation, &self.cleaned)?
                    else {
                        operation.recorder().skip();
                        return Ok(SaveOutcome::Skipped);
                    };

                    self.replication = Some((step, staged.start(operation)?));
                    Ok(SaveOutcome::Replicating)
                });
            }
            SavePlan::Save { local, selected } => (local, selected),
        };

        if local {
            let snapshot = context.measure(CheckpointOperation::Save, Some(step), |operation| {
                let snapshot =
                    match self.snapshots.stage(&context, step, checkpointables, options, operation, &self.cleaned)? {
                        Some(staged) => staged.replicate(operation, false)?,
                        None => None,
                    };

                if snapshot.is_none() {
                    operation.recorder().skip();
                } else if selected.is_none() {
                    // Charge the policy decision to this save. Only a promotion needs a second operation.
                    selected = self.durable.decide_save(step, options, None, operation.recorder())?;
                }

                Ok(snapshot)
            })?;

            if let Some(snapshot) = snapshot {
                if selected.is_none() {
                    return Ok(SaveOutcome::Local);
                }

                let context = context.without_default_handler();
                let accepted = self.durable.start_save(
                    step,
                    options.clone(),
                    selected,
                    |_| Ok(snapshot),
                    move |snapshot, path, options| snapshot.promote(&context, path, options),
                )?;

                return Ok(if accepted { SaveOutcome::Promoting } else { SaveOutcome::Local });
            }
        }

        let settings = &self.snapshots;
        let saved = self.durable.save_checkpointables_with(
            step,
            checkpointables,
            options,
            selected,
            |directory, metadata| settings.write_manifest(processes, step, directory, metadata),
        )?;

        Ok(if saved { SaveOutcome::Durable } else { SaveOutcome::Skipped })
    }

    /// Moves `state` to a worker that writes the [`STATE_CHECKPOINTABLE_NAME`] entry with the default handler.
    /// See [`Self::save_checkpointables_async`] for scheduling, cancellation and completion.
    ///
    /// If you clone XLA arrays, the worker shares their buffers. The next update may need additional device memory
    /// because it cannot donate a shared buffer. Use [`Self::save`] to release the borrow before training resumes.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::save_checkpointables_async`].
    #[inline]
    pub fn save_async<S>(&mut self, step: u64, state: S, options: SaveOptions) -> Result<SaveOutcome, CheckpointError>
    where
        H: 'static + Send + Sync + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        self.start_save(step, (self.durable.shared_context(), state), options, |(context, state)| {
            Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), state)
        })
    }

    /// Moves the named values and their handlers to one worker. Pass a snapshot of any mutable state, including the
    /// data loader cursor. The caller decides which tiers accept the step and waits for conflicting saves.
    ///
    /// [`SaveOutcome::Skipped`] means neither tier accepted. [`SaveOutcome::Saving`] means the worker started. For
    /// local steps it writes and verifies the copies even when [`SnapshotOptions::with_async_replication`] is disabled.
    /// If both tiers accept, the worker retains the values for a direct durable save if local storage fails. After
    /// local success it releases the values before promoting the files.
    ///
    /// All writers must use the same form of save for each step. Their barrier must support concurrent exchanges on
    /// different keys. The primary can decline a nonlocal step while a durable save runs.
    ///
    /// Call [`Self::wait`] to collect the result. For a local-only step, [`Self::wait_for_replication`] distinguishes
    /// a verified snapshot from a skipped copy. A cancellation after the local vote can still prevent durable commit.
    ///
    /// # Errors
    ///
    /// Reports invalid offers, coordination errors, failures from previous workers and errors starting the worker.
    /// Errors writing, verifying or retaining checkpoints surface when the worker is collected.
    #[inline]
    pub fn save_checkpointables_async(
        &mut self,
        step: u64,
        checkpointables: OwnedCheckpointables,
        options: SaveOptions,
    ) -> Result<SaveOutcome, CheckpointError> {
        self.start_save(step, checkpointables, options, OwnedCheckpointables::borrow)
    }

    /// Returns whether a local-only worker is running, including staging for an owned save. A step accepted by the
    /// durable tier uses a separate worker. Call [`Self::wait`] to collect errors from either kind of worker.
    #[inline]
    pub fn is_replication_in_progress(&self) -> bool {
        self.replication.as_ref().is_some_and(|(_, worker)| !worker.is_finished())
    }

    /// Collects a local-only save once. Returns [`SaveOutcome::Local`] after all mounts acknowledge the snapshot or
    /// [`SaveOutcome::Skipped`] if space, time or local I/O prevented publication. Steps declined by both tiers leave
    /// this result available until the next accepted save or wait.
    ///
    /// Returns `None` when no local-only result remains. This includes steps accepted by both tiers, even during
    /// replication. Use [`Self::wait`] for those steps.
    ///
    /// # Errors
    ///
    /// Reports cancellation, verification, publication and cleanup failures, including a worker panic.
    pub fn wait_for_replication(&mut self) -> Result<Option<SaveOutcome>, CheckpointError> {
        let Some((_, mut worker)) = self.replication.take() else { return Ok(None) };
        worker.join().map(Some)
    }

    /// Requests cancellation of the pending step. Before the local vote, cancellation prevents both saves. After the
    /// local vote, cancellation can still prevent durable commit and leaves the verified copies intact. Call
    /// [`Self::wait`] to collect the result.
    pub fn cancel(&self, step: u64) -> Cancellation {
        match &self.replication {
            Some((pending, worker)) if step == *pending => worker.cancel(),
            _ => self.durable.cancel(step),
        }
    }

    /// Waits for staging, replication, durable writes and retention. If the durable tier accepted the pending step,
    /// success confirms its commit. A local-only save can skip publication when storage is full. Call
    /// [`Self::wait_for_replication`] first if you need that outcome.
    ///
    /// # Errors
    ///
    /// Reports the worker error once, including cancellation or a failure pruning older steps.
    pub fn wait(&mut self) -> Result<(), CheckpointError> {
        self.wait_for_replication()?;
        self.durable.wait()
    }

    /// Collects a finished worker as [`Self::wait`] would, without waiting for a running worker. This consumes any
    /// completed local outcome. To inspect that outcome, poll [`Self::is_replication_in_progress`] and call
    /// [`Self::wait_for_replication`] instead.
    ///
    /// # Errors
    ///
    /// Propagates errors from completed replication, promotion or retention.
    pub fn check_for_errors(&mut self) -> Result<(), CheckpointError> {
        if !self.is_replication_in_progress() {
            self.wait_for_replication()?;
        }
        self.durable.check_for_errors()
    }

    /// Waits for pending writes and finds the newest verified step available to every participant. Returns `Ok(None)`
    /// for a fresh run. Use [`Context::load`] or [`Context::load_checkpointables`] on the returned path before saving
    /// again.
    ///
    /// Ordinary durable steps are also eligible. Ryft checks their entries and compares inventories across readers,
    /// but cannot detect changes since publication without a stored checksum. A multi-tier step must still match its
    /// original manifest.
    ///
    /// A replacement worker can take over an original process index. Changing the participant set or global count
    /// requires a checkpoint without [per-process state](crate::StatefulHandler::PerProcess). Arrays can use a
    /// different mesh. The caller supplies the desired structure, data types and placement at load time.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if per-process state prevents recovery and no compatible
    /// generation remains. Reports verification failures if all copies fail, and propagates coordination and
    /// pending worker errors.
    pub fn recover(&mut self) -> Result<Option<StepMetadata>, CheckpointError> {
        let context = self.durable.shared_context();
        context.measure(CheckpointOperation::Load, None, |operation| {
            let processes = context.multiprocessing_options();
            let recorder = operation.recorder();

            // A failed worker or history scan must stop every reader before they exchange candidates.
            let history = self.wait_for_replication().and_then(|_| self.durable.reload_for_recovery());
            let error =
                if processes.is_shared() { processes.agree("recovery_history", history, recorder)? } else { history? };

            let mut candidates = Candidates { error, ..Candidates::default() };
            for (_, root) in &self.snapshots.nodes {
                let root = root.clone().with_context(operation);
                if let Err(error) = candidates.list(&root) {
                    candidates.error = Some(error);
                }
            }

            for step in self.durable.checkpoints() {
                candidates.add(step.path().clone().with_context(operation), Some(step.step()));
            }

            // Exchange identities, never paths. Two processes can reach different copies of the same generation.
            let ids = candidates.paths.keys().collect::<Vec<_>>();
            let proposal = serde_json::to_vec(&ids).unwrap();
            let lists = processes.exchange("recovery_candidates", &proposal, recorder)?;
            let mut generations = BTreeSet::new();
            for list in lists {
                let ids: Vec<Generation> = serde_json::from_slice(&list).map_err(|error| CheckpointError::Barrier {
                    key: "recovery_candidates".to_string(),
                    message: error.to_string(),
                })?;
                generations.extend(ids);
            }

            for generation in generations.iter().rev() {
                let selected = candidates.verify(generation, &self.snapshots.run, processes);
                let vote = selected.as_ref().map_or(&[][..], |(_, digest)| digest.as_slice());
                let votes = processes.exchange("recovery_verified", vote, recorder)?;
                if votes.iter().all(|other| other == vote)
                    && let Some((step, _)) = selected
                {
                    recorder.set_step(step.step());
                    return Ok(Some(step));
                }
            }

            let result = match candidates.error {
                Some(error) => Err(error),
                None if generations.is_empty() => Ok(None),
                None => Err(CheckpointError::MissingCheckpoint {
                    message: "no verified generation is available to every participant".to_string(),
                }),
            };

            processes.agree("recovery_complete", result, recorder)
        })
    }

    /// Consumes the checkpointer and waits for pending work on both tiers. Call this at the end of a run to observe
    /// a final error that dropping the checkpointer would discard.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::wait`].
    #[inline]
    pub fn close(mut self) -> Result<(), CheckpointError> {
        self.wait()
    }

    /// Borrows the owned values only for validation and while invoking handlers. Each accepted step has one worker,
    /// including when a failed local copy requires a second call to the handlers.
    fn start_save<T: 'static + Send>(
        &mut self,
        step: u64,
        values: T,
        options: SaveOptions,
        borrow: impl 'static + Send + Fn(&T) -> Checkpointables<'_>,
    ) -> Result<SaveOutcome, CheckpointError> {
        let plan = self.prepare_save(step, &borrow(&values), &options, true)?;
        if matches!(plan, SavePlan::Skip) {
            return self.skip(step);
        }

        let cleaned = self.cleaned.clone();
        let context = self.context().without_default_handler();
        let mut settings = self.snapshots.clone();
        settings.async_replication = true;

        let SavePlan::Save { local, selected } = plan else {
            let processes = self.context().multiprocessing_options();
            let worker = self.context().measure(CheckpointOperation::Save, Some(step), |operation| {
                Worker::spawn_coordinated(
                    "ryft-snapshot-save",
                    self.durable.directory(),
                    operation,
                    processes,
                    Ok(move |operation: &TransferContext| {
                        let staged = settings.stage(&context, step, &borrow(&values), &options, operation, &cleaned)?;

                        // A local-only save needs no fallback. Release device buffers before copying files.
                        drop(values);

                        StagedSnapshot::finish_local(staged, operation)
                    }),
                )
            })?;
            self.replication = Some((step, worker));
            return Ok(SaveOutcome::Saving);
        };

        let accepted = self.durable.start_save(
            step,
            options,
            selected,
            |_| Ok(values),
            move |values, path, options| {
                if local {
                    let staged = settings.stage(&context, step, &borrow(&values), options, path.context(), &cleaned)?;
                    if let Some(staged) = staged
                        && let Some(snapshot) = staged.replicate(path.context(), true)?
                    {
                        // Verified copies make the original values unnecessary for the rest of the promotion.
                        drop(values);
                        return snapshot.promote(&context, path, options);
                    }
                }

                context.save_entries_with(path, &borrow(&values), options, |directory, metadata| {
                    settings.write_manifest(context.multiprocessing_options(), step, directory, metadata)
                })
            },
        )?;

        Ok(if accepted { SaveOutcome::Saving } else { SaveOutcome::Skipped })
    }

    /// Checks the offer on every writer. Decide early when releasing the borrowed state or choosing a worker
    /// depends on whether the durable tier accepts the step.
    fn prepare_save(
        &mut self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        owned: bool,
    ) -> Result<SavePlan, CheckpointError> {
        let context = self.durable.shared_context();
        let processes = context.multiprocessing_options();
        let valid = !options.overwrite() && !checkpointables.names().any(|name| name.eq_ignore_ascii_case(SNAPSHOT));

        let shared = processes.is_shared();
        if shared {
            let proposal = serde_json::to_vec(&(step, valid, owned)).unwrap();
            let votes =
                processes.exchange("snapshot_step", &proposal, self.durable.directory().context().recorder())?;
            if votes.iter().any(|vote| vote != &proposal) {
                return Err(CheckpointError::InvalidArgument {
                    message: "participants disagree on the snapshot step or save options".to_string(),
                });
            }
        }

        if !valid {
            return Err(CheckpointError::InvalidArgument {
                message: "multi-tier saves cannot overwrite steps or use the reserved name `_SNAPSHOT`".to_string(),
            });
        }

        let local = step.is_multiple_of(self.snapshots.interval);
        if local {
            self.wait_before_save()?;
        }

        // On shared runs every writer must take the same branch even if one already collected the local result. A
        // skipped step must leave that result available, even when switching between owned and borrowed saves.
        let decide_early =
            if local { owned || self.snapshots.async_replication } else { shared || self.replication.is_some() };
        let selected = if decide_early {
            let recorder = self.durable.directory().context().recorder().clone();
            self.durable.decide_save(step, options, self.durable.in_progress_step(), &recorder)?
        } else {
            None
        };

        if decide_early && selected.is_none() {
            return Ok(if local { SavePlan::Replicate } else { SavePlan::Skip });
        }

        if !local && decide_early {
            self.wait_before_save()?;
        }

        Ok(SavePlan::Save { local, selected })
    }

    /// Collects the previous result before staging a snapshot or starting an accepted durable save. A writer that
    /// already collected its own result must still learn about any outstanding failure on a peer.
    fn wait_before_save(&mut self) -> Result<(), CheckpointError> {
        let result = self.wait();
        let processes = self.context().multiprocessing_options();
        if processes.is_shared() {
            processes.agree("snapshot_previous", result, self.durable.directory().context().recorder())
        } else {
            result
        }
    }

    /// Records an offer declined by both tiers without collecting the previous local worker.
    fn skip(&self, step: u64) -> Result<SaveOutcome, CheckpointError> {
        self.context().measure(CheckpointOperation::Save, Some(step), |operation| {
            operation.recorder().skip();
            Ok(SaveOutcome::Skipped)
        })
    }
}

impl<H> Debug for MultiTierCheckpointer<H> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MultiTierCheckpointer")
            .field("durable", &self.durable)
            .field("snapshots", &self.snapshots)
            .field("replication_step", &self.replication.as_ref().map(|(step, _)| step))
            .finish_non_exhaustive()
    }
}

/// The durable policy can decide before staging or when the caller starts a durable write.
enum SavePlan {
    /// Neither tier accepts the offer.
    Skip,

    /// Only the local tier accepted. It can finish in the background.
    Replicate,

    /// Try the local tier when scheduled. Reuse a durable destination if the policy already selected one.
    Save { local: bool, selected: Option<FileSystemPath> },
}

/// A completed first mount contains all the bytes the worker needs, even for a borrowed handler or loader.
struct StagedSnapshot {
    /// Number of completed updates.
    step: u64,

    /// Generation directory shared by all mounts.
    name: String,

    /// Handler names and checkpoint identity agreed on by the writers.
    metadata: PersistedCheckpointMetadata,

    /// Writers that must agree before publishing.
    processes: MultiprocessingOptions,

    /// Placement and retention settings for this run.
    snapshots: SnapshotOptions,
}

impl StagedSnapshot {
    /// Starts replication after a borrowed save has finished staging.
    fn start(self, operation: &TransferContext) -> Result<Worker<SaveOutcome>, CheckpointError> {
        let source = self.snapshots.nodes[0].1.join(&self.name);
        let processes = self.processes.clone();
        Worker::spawn_coordinated(
            "ryft-snapshot-replication",
            &source,
            operation,
            &processes,
            Ok(move |operation: &TransferContext| Self::finish_local(Some(self), operation)),
        )
        .map_err(|error| {
            if processes.is_primary() && processes.interruption().is_none() {
                return error.with_recovery(source.remove_checkpoint());
            }
            error
        })
    }

    /// A skipped copy only makes the whole save a skip when the durable policy declined the step.
    fn finish_local(staged: Option<Self>, operation: &TransferContext) -> Result<SaveOutcome, CheckpointError> {
        if let Some(staged) = staged
            && staged.replicate(operation, false)?.is_some()
        {
            return Ok(SaveOutcome::Local);
        }
        operation.recorder().skip();
        Ok(SaveOutcome::Skipped)
    }

    /// Agrees on the outcome before any process starts a promotion or reports local success.
    fn replicate(self, operation: &TransferContext, promoting: bool) -> Result<Option<Promotion>, CheckpointError> {
        let processes = &self.processes;
        let recorder = operation.recorder();
        let paths = self
            .snapshots
            .nodes
            .iter()
            .map(|(_, root)| root.join(&self.name).with_context(operation))
            .collect::<Vec<_>>();

        let result = self.copy(&paths, operation, promoting);
        let snapshot = processes.agree("snapshot_copies", result, recorder)?;
        let votes = processes.exchange("snapshot_ready", &[u8::from(snapshot.is_some())], recorder)?;
        match votes[processes.primary_participant_index()].as_slice() {
            [0] => Ok(None),
            [1] => Ok(Some(Promotion {
                source: self.snapshots.nodes[0].1.join(self.name),
                metadata: self.metadata,
                snapshot,
            })),
            _ => Err(CheckpointError::Barrier {
                key: "snapshot_ready".to_string(),
                message: "invalid replication acknowledgment from the primary".to_string(),
            }),
        }
    }

    /// Requires independent read-back on every node. Until the first announcement, a failed copy can be removed without
    /// consulting readers. After that, a partial announcement is already a safe recovery point.
    fn copy(
        &self,
        paths: &[FileSystemPath],
        operation: &TransferContext,
        promoting: bool,
    ) -> Result<Option<Snapshot>, CheckpointError> {
        let step = self.step;
        let name = &self.name;
        let metadata = &self.metadata;
        let processes = &self.processes;

        let deadline = Instant::now().checked_add(self.snapshots.timeout);
        let source = &paths[0];
        let mut created = usize::from(processes.is_primary());
        let mut older = Vec::with_capacity(paths.len());

        let mut copy = || {
            // The primary already holds the staged bytes. Every other mount needs room for the entire copy.
            let mut required = 0;
            let mut remaining = self.snapshots.capacity;
            for (index, (_, root)) in self.snapshots.nodes.iter().enumerate() {
                let root = root.clone().with_context(source.context());
                let usage = NodeUsage::read(&root, name, step, deadline)?;

                let available = self.snapshots.capacity.saturating_sub(usage.total);
                if available <= required {
                    return Ok(None);
                }

                remaining = remaining.min(available - required);

                if index == 0 {
                    required = usage.staged;
                }

                older.push(usage.older);
            }

            let mut transfer = |destination: &FileSystemPath, digests: Option<&mut HashMap<_, _>>| {
                if destination.exists()? {
                    return Err(CheckpointError::ExistingCheckpoint { path: destination.to_string() });
                }
                created += 1;
                copy_tree_until(source, destination, deadline, digests)
            };

            // SnapshotOptions requires at least one peer. Hash the source while sending it to that peer.
            let inventory = {
                let mut digests = HashMap::new();
                transfer(&paths[1], Some(&mut digests))?;
                Inventory::read(source, metadata.checkpointable_handlers(), deadline, Inspection::Source(&digests))?
            };

            let mut snapshot = Snapshot::new(&self.snapshots, processes, step, metadata, inventory)?;
            snapshot.nodes = self.snapshots.nodes.iter().map(|(node, _)| node.clone()).collect();

            let bytes = snapshot.bytes()?;
            if bytes.len() as u64 > remaining {
                return Ok(None);
            }

            for (index, destination) in paths.iter().enumerate().skip(1) {
                if index > 1 {
                    transfer(destination, None)?;
                }
                let record = read_finalized_checkpoint_metadata(destination)?;
                // A corrupt peer cannot establish local redundancy. The original values are still available for a
                // direct durable save. Keep surfacing defects in the source inventory and publication itself.
                match snapshot.verify(destination, &record, deadline, Inspection::Replica) {
                    Err(CheckpointError::ManifestMismatch { .. }) => return Ok(None),
                    result => result?,
                }
            }

            validate_deadline(deadline)?;
            Ok(Some((snapshot, bytes)))
        };

        let copied = if processes.is_primary() { copy() } else { Ok(None) };
        let result = match copied {
            Err(CheckpointError::Timeout { .. } | CheckpointError::FileSystem(FileSystemError::Io { .. })) => Ok(None),
            other => other,
        };

        // A cancellation before the local vote prevents announcement. After voting for a verified copy, the worker can
        // still cancel a pending durable write without retracting the local copy.
        let result = if self.snapshots.async_replication {
            let recorder = operation.recorder();
            processes
                .synchronize("snapshot_verified", recorder)
                .and_then(|()| {
                    let vote = if promoting { operation.validate_not_canceled() } else { operation.begin_commit() };
                    processes.agree("snapshot_publish", vote.map_err(CheckpointError::from), recorder)
                })
                .and(result)
        } else {
            result
        };

        let (snapshot, bytes) = match result {
            Ok(Some(result)) => result,
            result => {
                let cleanup = paths[..created].iter().try_for_each(|path| {
                    if path.exists()? {
                        path.remove_checkpoint()?;
                    }
                    Ok(())
                });
                return match result {
                    Ok(_) => cleanup.map(|()| None),
                    Err(error) => Err(error.with_recovery(cleanup)),
                };
            }
        };

        for path in paths {
            let manifest = path.join(SNAPSHOT);
            manifest.compare_and_swap(None, &bytes)?;
            Snapshot::verify_write(&manifest, &bytes)?;
        }

        for ((_, root), older) in self.snapshots.nodes.iter().zip(older) {
            self.snapshots.prune(root, older)?;
        }

        Ok(Some(snapshot))
    }
}

/// One traversal accounts for every byte on a mount and finds the generations eligible for retention.
#[derive(Debug, Default, PartialEq, Eq)]
struct NodeUsage {
    /// Bytes in the run, including incomplete attempts and publication records.
    total: u64,

    /// Bytes already written for the current generation on the first mount.
    staged: u64,

    /// Announced generations no newer than the current one, excluding the current attempt.
    older: Vec<(u64, String)>,
}

impl NodeUsage {
    /// Recognizes announcements by their location so a damaged old manifest cannot block its replacement.
    fn read(
        root: &FileSystemPath,
        current: &str,
        step: u64,
        deadline: Option<Instant>,
    ) -> Result<Self, CheckpointError> {
        reject_symlink(root)?;
        let mut usage = Self::default();
        if !root.exists()? {
            return Ok(usage);
        }

        visit_files(root, deadline, |_, relative, size| {
            usage.total = usage.total.checked_add(size).ok_or_else(|| CheckpointError::InvalidManifest {
                message: format!("total size of files under `{root}` overflows"),
            })?;

            if let Some((name, file)) = relative.split_once('/') {
                if name == current {
                    usage.staged += size;
                } else if file == SNAPSHOT
                    && let Some(previous) = generation_step(name)
                    && previous <= step
                {
                    usage.older.push((previous, name.to_string()));
                }
            }

            Ok(())
        })?;

        Ok(usage)
    }
}

/// Only the primary needs the full inventory. Every writer needs the same entry names for the save protocol.
struct Promotion {
    /// Immutable source protected by the writer until the worker exits.
    source: FileSystemPath,

    /// Handler names as recorded when the local snapshot committed.
    metadata: PersistedCheckpointMetadata,

    /// The primary's expected file and array inventory.
    snapshot: Option<Snapshot>,
}

impl Promotion {
    /// Reuses the normal publication path without invoking user handlers a second time.
    fn promote(
        self,
        context: &Context<()>,
        path: FileSystemPath,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError> {
        let source = self.source.with_context(path.context());
        let copies = self
            .metadata
            .checkpointable_handlers()
            .iter()
            .map(|(name, handler)| (name, SavedEntry(handler.clone()), source.join(name)))
            .collect::<Vec<_>>();
        let entries = copies
            .iter()
            .fold(Checkpointables::new(), |entries, (name, handler, path)| entries.with(*name, handler, path));
        context.save_entries_with(path, &entries, options, |directory, metadata| {
            let mut snapshot = self.snapshot.unwrap();
            snapshot.metadata = metadata_digest(metadata);
            snapshot.verify(directory, metadata, None, Inspection::Replica)?;
            snapshot.write_durable(directory, metadata)
        })
    }
}

/// Preserves the original handler name when copying a saved entry into a durable checkpoint.
struct SavedEntry(String);

impl CheckpointableHandler for SavedEntry {
    fn name(&self) -> String {
        self.0.clone()
    }
}

impl CheckpointableSaver<FileSystemPath> for SavedEntry {
    fn save(
        &self,
        directory: &FileSystemPath,
        source: &FileSystemPath,
        processes: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        if processes.is_primary() {
            for entry in source.entries()? {
                copy_tree(&source.join(entry.name()), &directory.join(entry.name()))?;
            }
        }
        Ok(())
    }
}

/// Binds one immutable inventory to its writers, logical step and failure domains.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    /// Run name under both tiers.
    run: String,

    /// Number of completed updates.
    step: u64,

    /// Writer group that produced the snapshot.
    attempt: String,

    /// Global size of the original job.
    process_count: usize,

    /// Original global indices of the writers.
    participants: Vec<usize>,

    /// Verified replica locations. A direct durable save has no local replicas.
    nodes: Vec<String>,

    /// Digest of the checkpoint record, excluding the final commit timestamp.
    metadata: [u8; 32],

    /// Complete logical and physical coverage of all named values.
    inventory: Inventory,
}

impl Snapshot {
    /// Binds the completed entries to the processes that wrote them.
    fn new(
        settings: &SnapshotOptions,
        processes: &MultiprocessingOptions,
        step: u64,
        metadata: &PersistedCheckpointMetadata,
        inventory: Inventory,
    ) -> Result<Self, CheckpointError> {
        let participants = processes.participants().collect::<Vec<_>>();
        inventory.validate_participants(processes.process_count(), &participants)?;
        Ok(Self {
            run: settings.run.clone(),
            step,
            attempt: processes.attempt_id().to_string(),
            process_count: processes.process_count(),
            participants,
            nodes: Vec::new(),
            metadata: metadata_digest(metadata),
            inventory,
        })
    }

    /// Checks the identity before following any entry named in the checkpoint record.
    fn verify(
        &self,
        path: &FileSystemPath,
        metadata: &PersistedCheckpointMetadata,
        deadline: Option<Instant>,
        inspection: Inspection,
    ) -> Result<(), CheckpointError> {
        if self.metadata != metadata_digest(metadata)
            || !self.inventory.matches(path, metadata.checkpointable_handlers(), deadline, inspection)?
        {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("snapshot files at `{path}` differ from the verified inventory"),
            });
        }
        self.inventory.validate_participants(self.process_count, &self.participants)
    }

    /// Bounds the allocation even if the file grows between inspection and reading.
    fn read(path: &FileSystemPath) -> Result<Self, CheckpointError> {
        let manifest = path.join(SNAPSHOT);
        reject_symlink(&manifest)?;
        let size = manifest.size()?;
        Self::validate_size(size)?;
        serde_json::from_slice(&manifest.read_range(0..size)?)
            .map_err(|error| CheckpointError::InvalidFile { path: manifest.to_string(), message: error.to_string() })
    }

    /// Applies the same limit at publication and recovery so every published inventory can be read.
    fn validate_size(size: u64) -> Result<(), CheckpointError> {
        if size > MAXIMUM_SNAPSHOT_BYTES {
            return Err(CheckpointError::InvalidManifest {
                message: format!("snapshot inventory exceeds {MAXIMUM_SNAPSHOT_BYTES} bytes"),
            });
        }
        Ok(())
    }

    /// Encodes the same bytes for the capacity check and for every node's announcement.
    fn bytes(&self) -> Result<Vec<u8>, CheckpointError> {
        let bytes = serde_json::to_vec(self)
            .map_err(|error| CheckpointError::InvalidManifest { message: error.to_string() })?;
        Self::validate_size(bytes.len() as u64)?;
        Ok(bytes)
    }

    /// The durable checkpoint is still private until the ordinary commit vote. Only a local announcement needs a
    /// conditional write because its directory already contains a finalized checkpoint.
    fn write_durable(
        &self,
        directory: &FileSystemPath,
        metadata: &mut PersistedCheckpointMetadata,
    ) -> Result<(), CheckpointError> {
        let bytes = self.bytes()?;
        let manifest = directory.join(SNAPSHOT);
        manifest.write(&bytes)?;
        Self::verify_write(&manifest, &bytes)?;
        metadata.set_snapshot_digest(Some(Sha256::digest(bytes).into()));
        Ok(())
    }

    /// Checks that the stored announcement matches the inventory the primary verified.
    fn verify_write(manifest: &FileSystemPath, bytes: &[u8]) -> Result<(), CheckpointError> {
        let length = bytes.len() as u64;
        if manifest.size()? != length || manifest.read_range(0..length)? != bytes {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("written snapshot manifest `{manifest}` failed verification"),
            });
        }
        Ok(())
    }
}

/// Orders proposals by step and then creation time. The digest prevents votes for different attempts from combining.
type Generation = (u64, u64, Identity);

/// Identifies the record that every reader must verify before voting for a generation.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Identity {
    /// Ordinary durable checkpoints have no inventory from publication.
    Checkpoint([u8; 32]),

    /// A snapshot must match its published inventory, even if the manifest has since disappeared.
    Snapshot([u8; 32]),
}

/// The candidate paths reachable from this worker. A corrupt peer does not invalidate an independent copy.
#[derive(Default)]
struct Candidates {
    /// Paths grouped by the digest of the entire announcement.
    paths: BTreeMap<Generation, Vec<FileSystemPath>>,

    /// A failed read must not make a damaged run look like a fresh start.
    error: Option<CheckpointError>,
}

impl Candidates {
    /// Discovers announced generations without requiring the original primary to be reachable.
    fn list(&mut self, root: &FileSystemPath) -> Result<(), CheckpointError> {
        if root.exists()? {
            for name in root.list()? {
                if generation_step(&name).is_some() {
                    let path = root.join(&name);
                    if path.join(SNAPSHOT).exists()? {
                        self.add(path, None);
                    }
                }
            }
        }
        Ok(())
    }

    /// Checks the storage name against the manifest before allowing a step into the election.
    fn add(&mut self, path: FileSystemPath, durable: Option<u64>) {
        match generation(&path, durable) {
            Ok(id) => self.paths.entry(id).or_default().push(path),
            Err(error) => self.error = Some(error),
        }
    }

    /// Tries whole replicas in mount order. No files are combined across manifests.
    fn verify(
        &mut self,
        generation: &Generation,
        run: &str,
        processes: &MultiprocessingOptions,
    ) -> Option<(StepMetadata, [u8; 32])> {
        for path in self.paths.get(generation)? {
            let result = verify_candidate(path, generation, run, processes);
            match result {
                Ok(step) => return Some(step),
                Err(error) => self.error = Some(error),
            }
        }
        None
    }
}

/// Keeps arbitrary attempt identifiers out of paths, including separators and empty strings.
fn generation_name(step: u64, attempt: &str) -> String {
    let digest = sha256_hex(&Sha256::digest(attempt).into());
    format!("{step}-{digest}")
}

/// Accepts only canonical generation names. In particular, retention never follows a path from a manifest.
fn generation_step(name: &str) -> Option<u64> {
    let (step, digest) = name.split_once('-')?;
    let number = step.parse::<u64>().ok()?;
    if step != number.to_string()
        || digest.len() != 64
        || !digest.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    Some(number)
}

/// The commit timestamp is assigned after the durable verification hook.
fn metadata_digest(metadata: &PersistedCheckpointMetadata) -> [u8; 32] {
    let mut record = metadata.clone().with_commit_timestamp_nanoseconds(0);
    record.set_snapshot_digest(None);
    Sha256::digest(serde_json::to_vec(&record).unwrap()).into()
}

/// Identifies the candidate without transferring array data.
fn generation(path: &FileSystemPath, durable: Option<u64>) -> Result<Generation, CheckpointError> {
    let metadata = read_finalized_checkpoint_metadata(path)?;
    let time = metadata.initialization_timestamp_nanoseconds();
    if let Some(step) = durable {
        // Defer reading the inventory until this step wins a vote. Plain checkpoints use the record as their identity
        // and compare fresh inventories across readers. A lost required manifest must never downgrade.
        if let Some(digest) = metadata.snapshot_digest() {
            return Ok((step, time, Identity::Snapshot(digest)));
        }
        if !path.join(SNAPSHOT).exists()? {
            let digest = Sha256::digest(serde_json::to_vec(&metadata).unwrap()).into();
            return Ok((step, time, Identity::Checkpoint(digest)));
        }
    }

    let snapshot = Snapshot::read(path)?;
    let valid = match durable {
        Some(step) => step == snapshot.step,
        None => {
            snapshot.nodes.len() >= 2
                && snapshot.nodes.iter().collect::<BTreeSet<_>>().len() == snapshot.nodes.len()
                && path.file_name() == Some(generation_name(snapshot.step, &snapshot.attempt).as_str())
        }
    };
    if !valid {
        return Err(CheckpointError::InvalidManifest {
            message: format!("invalid snapshot identity or replica set at `{path}`"),
        });
    }

    Ok((snapshot.step, time, Identity::Snapshot(Sha256::digest(snapshot.bytes()?).into())))
}

/// Rechecks the elected identity when reading the contents so a changed record cannot inherit a previous vote.
fn verify_candidate(
    path: &FileSystemPath,
    generation: &Generation,
    run: &str,
    processes: &MultiprocessingOptions,
) -> Result<(StepMetadata, [u8; 32]), CheckpointError> {
    let metadata = read_finalized_checkpoint_metadata(path)?;
    let detached = path.clone().with_context(&TransferContext::default());
    let step = StepMetadata::from_persisted_metadata(generation.0, detached, &metadata);
    if let Identity::Checkpoint(expected) = generation.2 {
        let digest: [u8; 32] = Sha256::digest(serde_json::to_vec(&metadata).unwrap()).into();
        if digest != expected {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("checkpoint at `{path}` changed during recovery"),
            });
        }

        let directory = metadata.entry_directory(path)?;
        let inventory = Inventory::read(&directory, metadata.checkpointable_handlers(), None, Inspection::Full)?;
        let participants = processes.participants().collect::<Vec<_>>();
        inventory.validate_participants(processes.process_count(), &participants)?;
        return Ok((step, Sha256::digest(serde_json::to_vec(&inventory).unwrap()).into()));
    }

    let snapshot = Snapshot::read(path)?;
    let digest: [u8; 32] = Sha256::digest(snapshot.bytes()?).into();
    if snapshot.run != run || snapshot.step != generation.0 || Identity::Snapshot(digest) != generation.2 {
        return Err(CheckpointError::ManifestMismatch {
            message: format!("snapshot at `{path}` does not match the selected generation of run `{run}`"),
        });
    }

    if snapshot.inventory.per_process()
        && (snapshot.process_count != processes.process_count()
            || !processes.participants().eq(snapshot.participants.iter().copied()))
    {
        return Err(CheckpointError::InvalidArgument {
            message: format!(
                "per-process state at step `{}` requires participants `{:?}` of `{}`",
                snapshot.step, snapshot.participants, snapshot.process_count,
            ),
        });
    }

    snapshot.verify(path, &metadata, None, Inspection::Full)?;
    Ok((step, digest))
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{TryRecvError, channel};
    use std::{fs, io, thread};

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use ryft_core::MemoryLimits;
    use ryft_core::filesystems::read_buffer;

    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::tests::RecordingFileSystem;
    use crate::{
        CheckpointOutcome, FixedIntervalPolicy, JsonHandler, LatestN, LocalProcessBarrier, ProcessBarrier,
        PublicationMode, SaveDecisionContext, SaveDecisionPolicy, StatefulCheckpointable, StatefulHandler,
    };

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Two mounts on one test machine simulate independent node losses.
    fn snapshots(root: &Path) -> SnapshotOptions {
        SnapshotOptions::new("run", [("a", root.join("a")), ("b", root.join("b"))], 1 << 20)
    }

    /// The durable tier accepts even steps and keeps the last committed one.
    fn options() -> CheckpointerOptions {
        CheckpointerOptions::new()
            .with_save_decision_policy(FixedIntervalPolicy::new(2).unwrap())
            .with_preservation_policy(LatestN::new(1))
    }

    /// Uses small transfer limits so that even the checkpoint record takes multiple reads during replication.
    fn writer(root: &Path, snapshots: SnapshotOptions) -> MultiTierCheckpointer<JsonHandler> {
        let limits = MemoryLimits::new().with_read_bytes(16).with_write_bytes(16);
        let context = Context::new(JsonHandler::default()).with_memory_limits(limits);
        MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots).unwrap()
    }

    /// Returns the path to a copy in the initial attempt.
    fn replica(root: &Path, node: &str, step: u64) -> FileSystemPath {
        root.join(node).join("run").join(generation_name(step, "")).into()
    }

    /// A process-specific batch cursor.
    struct Cursor(u8);

    impl StatefulCheckpointable for Cursor {
        fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            Ok(directory.join("cursor").write(&[self.0])?)
        }

        fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
            self.0 = directory.join("cursor").read()?[0];
            Ok(())
        }
    }

    /// Pauses the primary on either side of the publication vote.
    #[derive(Debug)]
    struct PauseReplication(LocalProcessBarrier, &'static str);

    impl ProcessBarrier for PauseReplication {
        fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
            if key == self.1 {
                self.0.wait("copied", timeout)?;
                self.0.wait("release", timeout)?;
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
            if processes.is_primary() {
                self.wait(key, timeout)?;
            }
            self.0.exchange(key, processes, value, timeout)
        }
    }

    #[test]
    fn test_snapshot_options_new() {
        let directory = tempdir().unwrap();
        let options = snapshots(directory.path());
        assert_eq!(options.run, "run");
        assert_eq!(options.nodes[1].1.path(), directory.path().join("b/run"));
        assert_eq!(options.capacity, 1 << 20);
        assert_eq!(options.interval, 1);
        assert_eq!(options.max_to_keep, 1);
        assert_eq!(options.timeout, Duration::from_secs(60));
        assert!(!options.async_replication);
    }

    #[test]
    fn test_snapshot_options_with_interval() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root).with_interval(3));

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Skipped));
        assert_eq!(writer.save(2, &json!(2), &SaveOptions::new()), Ok(SaveOutcome::Durable));
        assert_eq!(writer.save(3, &json!(3), &SaveOptions::new()), Ok(SaveOutcome::Local));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));
        assert!(root.join("durable/run/2").exists());
    }

    #[test]
    fn test_snapshot_options_with_max_to_keep() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root).with_max_to_keep(2));
        let options = SaveOptions::new();

        writer.save(1, &json!(1), &options).unwrap();
        writer.save(3, &json!(3), &options).unwrap();
        writer.save(5, &json!(5), &options).unwrap();

        for node in ["a", "b"] {
            assert_eq!(replica(root, node, 1).exists(), Ok(false));
            assert_eq!(replica(root, node, 3).exists(), Ok(true));
            assert_eq!(replica(root, node, 5).exists(), Ok(true));
        }
    }

    #[test]
    fn test_snapshot_options_with_max_to_keep_corrupt_manifest() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let save = SaveOptions::new();
        writer.save(1, &json!(1), &save).unwrap();
        replica(root, "a", 1).join(SNAPSHOT).write(b"broken").unwrap();

        // A similarly named directory outside the snapshot namespace is never eligible for pruning.
        let other = root.join("a/run/1-backup");
        fs::create_dir(&other).unwrap();
        fs::write(other.join(SNAPSHOT), b"unrelated").unwrap();
        assert_eq!(writer.save(2, &json!(2), &save), Ok(SaveOutcome::Promoting));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
        assert_eq!(fs::read(other.join(SNAPSHOT)).unwrap(), b"unrelated");
    }

    #[test]
    fn test_snapshot_options_with_timeout() {
        let directory = tempdir().unwrap();
        let root = directory.path();

        // Expire the copy deadline deterministically after staging, bypassing the constructor's positive limit.
        let settings = snapshots(root).with_timeout(Duration::ZERO);
        let context = Context::without_handler();
        let operation = TransferContext::default();
        let handler = JsonHandler::default();
        let state = json!(1);
        let entries = Checkpointables::new().with("state", &handler, &state);
        let staged = settings
            .stage(&context, 1, &entries, &SaveOptions::new(), &operation, &OnceLock::new())
            .unwrap()
            .unwrap();
        assert!(matches!(staged.replicate(&operation, false), Ok(None)));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
        assert_eq!(replica(root, "b", 1).exists(), Ok(false));
    }

    #[test]
    fn test_snapshot_options_with_async_replication() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root).with_async_replication(true));
        let save = SaveOptions::new();

        assert_eq!(writer.save(1, &json!(1), &save), Ok(SaveOutcome::Replicating));
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
        assert_eq!(writer.save(2, &json!(2), &save), Ok(SaveOutcome::Promoting));
        assert_eq!(writer.save(3, &json!(3), &save.with_force(true)), Ok(SaveOutcome::Promoting));
        writer.wait().unwrap();
        assert!(root.join("durable/run/3").exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_new() {
        fn assert_sync<T: Sync>() {}
        assert_sync::<MultiTierCheckpointer<JsonHandler>>();

        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        assert_eq!(writer.recover(), Ok(None));
        assert!(root.join("durable/run").is_dir());
        assert!(!root.join("a").exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_new_invalid_settings() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let durable = root.join("durable");
        let context = Context::without_handler();

        let processes = MultiprocessingOptions::default().with_primary_process(None).unwrap();
        let independent = context.clone().with_multiprocessing_options(processes);
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, independent, options(), snapshots(root)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "snapshot replication requires a primary process",
        ));

        let repeated = SnapshotOptions::new("run", [("a", root.join("a")), ("a", root.join("b"))], 42);
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, context.clone(), options(), repeated),
            Err(CheckpointError::InvalidArgument { message })
                if message == "snapshots require at least two distinct, non-empty node names"
        ));

        let aliases = SnapshotOptions::new("run", [("a", root.join("a")), ("b", root.join("a"))], 42);
        let path = root.join("a/run");
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, context.clone(), options(), aliases),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("snapshot directory `{}` overlaps another storage location", path.display())
        ));

        let invalid = SnapshotOptions::new("..", [("a", root.join("a")), ("b", root.join("b"))], 42);
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, context.clone(), options(), invalid),
            Err(CheckpointError::InvalidArgument { message }) if message == "invalid snapshot run name `..`"
        ));
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, context, options(), snapshots(root).with_interval(0)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "snapshot capacity, interval, retention count and timeout must be positive"
        ));
        assert!(!durable.exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_new_mismatched_replication() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    let processes = MultiprocessingOptions::new(index, 2)
                        .unwrap()
                        .with_barrier(barrier)
                        .with_barrier_timeout(Some(Duration::from_secs(10)));
                    let context = Context::without_handler().with_multiprocessing_options(processes);
                    let settings = snapshots(root).with_async_replication(index == 0);
                    assert!(matches!(
                        MultiTierCheckpointer::new(root.join("durable"), context, options(), settings),
                        Err(CheckpointError::InvalidArgument { message })
                            if message == "participants disagree on snapshot settings"
                    ));
                });
            }
        });
    }

    #[test]
    fn test_multi_tier_checkpointer_context() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let writer = writer(root, snapshots(root));
        assert_eq!(writer.context().handler(), &JsonHandler::default());
    }

    #[test]
    fn test_multi_tier_checkpointer_save() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let options = SaveOptions::new().with_custom_metadata(json!("epoch"));

        assert_eq!(writer.save(1, &json!(1), &options), Ok(SaveOutcome::Local));
        let primary = replica(root, "a", 1);
        let peer = replica(root, "b", 1);
        assert_eq!(primary.join(SNAPSHOT).read(), peer.join(SNAPSHOT).read());
        assert_eq!(writer.context().load(&peer, ()), Ok(json!(1)));

        // Replaying a message cannot replace either copy or announce a different value.
        assert_eq!(
            writer.save(1, &json!(9), &options),
            Err(CheckpointError::ExistingCheckpoint { path: primary.to_string() })
        );
        let selected = writer.recover().unwrap().unwrap();
        assert_eq!(selected.custom_metadata(), &json!("epoch"));
        assert_eq!(writer.context().load(selected.path(), ()), Ok(json!(1)));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_local_statistics() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let (sender, reports) = channel();
        let context = Context::new(JsonHandler::default()).with_statistics_reporter(move |report| {
            sender.send(report).unwrap();
        });
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots(root)).unwrap();

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Local));
        let report = reports.try_recv().unwrap();
        assert_eq!(report.step(), Some(1));
        assert_eq!(report.outcome(), CheckpointOutcome::Completed);
        assert_eq!(reports.try_recv(), Err(TryRecvError::Empty));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_capacity() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let options = SaveOptions::new();
        writer(root, snapshots(root)).save(1, &json!(1), &options).unwrap();
        let mut limits = snapshots(root);
        limits.capacity = NodeUsage::read(&limits.nodes[0].1, &generation_name(1, ""), 1, None).unwrap().total;

        let mut restarted = writer(root, limits);
        assert_eq!(restarted.save(2, &json!(2), &options), Ok(SaveOutcome::Durable));
        assert_eq!(restarted.save(3, &json!(3), &options), Ok(SaveOutcome::Skipped));
        assert_eq!(replica(root, "a", 1).exists(), Ok(true));
        assert_eq!(replica(root, "b", 1).exists(), Ok(true));
        assert_eq!(replica(root, "a", 3).exists(), Ok(false));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_manifest_capacity() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let options = SaveOptions::new();
        writer(root, snapshots(root)).save(1, &json!(1), &options).unwrap();
        let mut limits = snapshots(root);
        let size = NodeUsage::read(&limits.nodes[1].1, &generation_name(1, ""), 1, None).unwrap().total;
        let manifest = replica(root, "b", 1).join(SNAPSHOT).size().unwrap();

        // Unrelated files on the peer still count toward capacity, leaving no space for the announcement.
        limits.capacity = 2 * size;
        let orphan = limits.nodes[1].1.join("unrelated");
        orphan.create_directory().unwrap();
        orphan.join("data").write(&vec![0; manifest as usize / 2]).unwrap();
        let mut restarted = writer(root, limits);
        assert_eq!(restarted.save(3, &json!(3), &options), Ok(SaveOutcome::Skipped));
        assert_eq!(replica(root, "a", 3).exists(), Ok(false));
        assert_eq!(replica(root, "b", 3).exists(), Ok(false));
        assert_eq!(restarted.recover().unwrap().unwrap().step(), 1);
        assert_eq!(orphan.exists(), Ok(true));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_reclaims_interrupted_generations() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let settings = snapshots(root).with_max_to_keep(2);
        let options = SaveOptions::new();
        writer(root, settings.clone()).save(1, &json!(1), &options).unwrap();

        let staged = replica(root, "a", 3).temporary_path();
        let peer = replica(root, "b", 3);
        for path in [&staged, &peer] {
            path.create_directory().unwrap();
            path.join("data").write(&vec![0; settings.capacity as usize]).unwrap();
        }

        let mut restarted = writer(root, settings);
        assert_eq!(restarted.recover().unwrap().unwrap().step(), 1);
        assert_eq!(peer.exists(), Ok(true));
        assert_eq!(restarted.save(3, &json!(3), &options), Ok(SaveOutcome::Local));
        assert_eq!(staged.exists(), Ok(false));
        assert_eq!(peer.join("data").exists(), Ok(false));
        assert_eq!(restarted.context().load(&peer, ()), Ok(json!(3)));
        assert_eq!(restarted.context().load(replica(root, "a", 1), ()), Ok(json!(1)));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_retries_cleanup() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let orphan = replica(root, "b", 1);
        orphan.create_directory().unwrap();
        orphan.join("data").write(&vec![0; 1 << 20]).unwrap();

        // The first mount is unavailable, so the worker cannot finish the sweep.
        fs::create_dir(root.join("a")).unwrap();
        fs::write(root.join("a/run"), b"blocked").unwrap();
        assert_eq!(writer.save_async(1, json!(1), SaveOptions::new()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait_for_replication(), Ok(Some(SaveOutcome::Skipped)));
        assert_eq!(orphan.exists(), Ok(true));

        fs::remove_file(root.join("a/run")).unwrap();
        assert_eq!(writer.save(3, &json!(3), &SaveOptions::new()), Ok(SaveOutcome::Local));
        assert_eq!(orphan.exists(), Ok(false));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_corrupt_peer() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let corrupt = RecordingFileSystem::default().with_corrupt_read("state/metadata");
        settings.nodes[1].1 = FileSystemPath::new(Arc::new(corrupt), root.join("b/run"));
        let mut writer = writer(root, settings);

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Skipped));
        assert_eq!(writer.save_async(2, json!(2), SaveOptions::new()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));
        assert_eq!(replica(root, "b", 2).exists(), Ok(false));
        assert_eq!(writer.context().load(root.join("durable/run/2"), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_allocation_failure() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let peer = RecordingFileSystem::default().with_failed_allocation("state/metadata");
        settings.nodes[1].1 = FileSystemPath::new(Arc::new(peer), root.join("b/run"));
        let mut writer = writer(root, settings);
        let path = replica(root, "b", 1).join("state/metadata");
        let error = CheckpointError::from(read_buffer(&path, usize::MAX).unwrap_err());

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Err(error));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
        assert_eq!(replica(root, "b", 1).exists(), Ok(false));
        assert_eq!(writer.recover(), Ok(None));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_full_staging_disk() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("state"));
        settings.nodes[0].1 = FileSystemPath::new(full, root.join("a/run"));
        let mut writer = writer(root, settings);

        assert_eq!(writer.save(2, &json!(2), &SaveOptions::new()), Ok(SaveOutcome::Durable));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));
        assert_eq!(writer.recover().unwrap().unwrap().step(), 2);
    }

    #[test]
    fn test_multi_tier_checkpointer_save_full_peer() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("state"));
        settings.nodes[1].1 = FileSystemPath::new(full, root.join("b/run"));
        let mut writer = writer(root, settings);

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Skipped));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
        assert_eq!(replica(root, "b", 1).exists(), Ok(false));
        assert_eq!(writer.recover(), Ok(None));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_missing_acknowledgment() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        writer(root, snapshots(root)).save(1, &json!(1), &SaveOptions::new()).unwrap();

        // This peer can store the checkpoint but cannot acknowledge a conditional write of the announcement.
        let mut settings = snapshots(root);
        settings.nodes[1].1 = FileSystemPath::new(Arc::new(RecordingFileSystem::default()), root.join("b/run"));
        let mut writer = writer(root, settings);
        let manifest = replica(root, "b", 3).join(SNAPSHOT);
        assert!(matches!(
            writer.save(3, &json!(3), &SaveOptions::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Unsupported { path, message }))
                if path == manifest.to_string()
                && message == "the file system does not support conditional writes"
        ));

        // The primary announced a fully verified snapshot. Failed acknowledgment prevented pruning the older one.
        assert_eq!(writer.recover().unwrap().unwrap().step(), 3);
        fs::remove_dir_all(root.join("a")).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async_replication_fallback() {
        struct Policy(Arc<AtomicUsize>);

        impl SaveDecisionPolicy for Policy {
            fn should_save(
                &self,
                step: &StepMetadata,
                previous: &[StepMetadata],
                context: &SaveDecisionContext,
            ) -> bool {
                let _ = (previous, context);
                self.0.fetch_add(1, Ordering::Relaxed);
                step.step() == 2
            }
        }

        let directory = tempdir().unwrap();
        let root = directory.path();
        let decisions = Arc::new(AtomicUsize::new(0));
        let options = options().with_save_decision_policy(Policy(decisions.clone()));
        let mut settings = snapshots(root).with_async_replication(true);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("state"));
        settings.nodes[1].1 = FileSystemPath::new(full, root.join("b/run"));
        let context = Context::new(JsonHandler::default());
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options, settings).unwrap();
        let save = SaveOptions::new();

        assert_eq!(writer.save(1, &json!(1), &save), Ok(SaveOutcome::Replicating));
        assert_eq!(writer.wait_for_replication(), Ok(Some(SaveOutcome::Skipped)));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
        assert_eq!(replica(root, "b", 1).exists(), Ok(false));

        // The second offer still has access to the borrowed value when replication fails.
        assert_eq!(writer.save(2, &json!(2), &save), Ok(SaveOutcome::Durable));
        assert_eq!(decisions.load(Ordering::Relaxed), 2);
        assert_eq!(writer.context().load(root.join("durable/run/2"), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_checkpointables() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let model = JsonHandler::default();
        let loader = StatefulHandler::per_process(writer.context().multiprocessing_options());
        let cursor = Cursor(17);
        let state = json!({"weight": 5, "momentum": 4});
        let entries = Checkpointables::new().with("model", &model, &state).with("loader", &loader, &cursor);
        let options = SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), 1.25)]));

        assert_eq!(writer.save_checkpointables(2, &entries, &options), Ok(SaveOutcome::Promoting));
        writer.wait().unwrap();
        fs::remove_dir_all(root.join("a")).unwrap();
        fs::remove_dir_all(root.join("b")).unwrap();

        let step = writer.recover().unwrap().unwrap();
        assert_eq!(step.metric("loss"), Some(1.25));
        let mut restored = Cursor(0);
        let requests = (("model", &model, ()), ("loader", &loader, &mut restored));
        assert_eq!(writer.context().load_checkpointables(step.path(), requests).unwrap().0, state);
        assert_eq!(restored.0, 17);
    }

    #[test]
    fn test_multi_tier_checkpointer_save_checkpointables_reserved_name() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let json = JsonHandler::default();
        let value = json!(1);
        let entries = Checkpointables::new().with("_snapshot", &json, &value);
        assert!(matches!(
            writer.save_checkpointables(1, &entries, &SaveOptions::new()),
            Err(CheckpointError::InvalidArgument { message })
                if message == "multi-tier saves cannot overwrite steps or use the reserved name `_SNAPSHOT`"
        ));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root).with_interval(3));
        let save = SaveOptions::new();

        assert_eq!(writer.save_async(1, json!(1), save.clone()), Ok(SaveOutcome::Skipped));
        assert_eq!(writer.save_async(2, json!(2), save.clone()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(writer.context().load(root.join("durable/run/2"), ()), Ok(json!(2)));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));

        // An intervening borrowed offer must leave the local result available.
        assert_eq!(writer.save_async(3, json!(3), save.clone()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.save(5, &json!(5), &save), Ok(SaveOutcome::Skipped));
        assert_eq!(writer.wait_for_replication(), Ok(Some(SaveOutcome::Local)));
        assert_eq!(writer.context().load(replica(root, "b", 3), ()), Ok(json!(3)));

        assert_eq!(writer.save_async(9, json!(9), save.with_force(true)), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait_for_replication(), Ok(None));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(writer.context().load(replica(root, "a", 9), ()), Ok(json!(9)));
        assert_eq!(writer.context().load(root.join("durable/run/9"), ()), Ok(json!(9)));
        assert!(!root.join("durable/run/2").exists());
        assert_eq!(replica(root, "b", 3).exists(), Ok(false));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async_staging_failure() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("state"));
        settings.nodes[0].1 = FileSystemPath::new(full, root.join("a/run"));
        let mut writer = writer(root, settings);

        assert_eq!(writer.save_async(1, json!(1), SaveOptions::new()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait_for_replication(), Ok(Some(SaveOutcome::Skipped)));
        assert_eq!(writer.save_async(2, json!(2), SaveOptions::new()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.recover().unwrap().unwrap().step(), 2);
        assert_eq!(writer.context().load(root.join("durable/run/2"), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async_cancellation() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let timeout = Some(Duration::from_secs(10));
        let pause = Arc::new(PauseReplication(LocalProcessBarrier::new(2), "snapshot_verified"));
        let processes = MultiprocessingOptions::default().with_barrier(pause.clone()).with_barrier_timeout(timeout);
        let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots(root)).unwrap();

        assert_eq!(writer.save_async(2, json!(2), SaveOptions::new()), Ok(SaveOutcome::Saving));
        pause.0.wait("copied", timeout).unwrap();
        assert_eq!(writer.check_for_errors(), Ok(()));
        assert_eq!(writer.cancel(2), Cancellation::Requested);
        pause.0.wait("release", timeout).unwrap();

        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));
        assert_eq!(replica(root, "b", 2).exists(), Ok(false));
        assert!(!root.join("durable/run/2").exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async_shared_overlap() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let timeout = Some(Duration::from_secs(10));
        let pause = Arc::new(PauseReplication(LocalProcessBarrier::new(2), "snapshot_verified"));
        thread::scope(|scope| {
            for index in 0..2 {
                let pause = pause.clone();
                scope.spawn(move || {
                    let processes = MultiprocessingOptions::new(index, 2)
                        .unwrap()
                        .with_barrier(pause.clone())
                        .with_barrier_timeout(timeout);
                    let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
                    let mut writer = MultiTierCheckpointer::new(
                        root.join("durable"),
                        context,
                        CheckpointerOptions::new(),
                        snapshots(root).with_interval(3),
                    )
                    .unwrap();

                    // Pause the durable worker before its local publication vote. Both kinds of offer can still consult
                    // the primary's policy without joining the worker.
                    assert_eq!(writer.save_async(3, json!(3), SaveOptions::new()), Ok(SaveOutcome::Saving));
                    if index == 1 {
                        pause.0.wait("copied", timeout).unwrap();
                    }
                    assert_eq!(writer.save(4, &json!(4), &SaveOptions::new()), Ok(SaveOutcome::Skipped));
                    assert_eq!(writer.save_async(5, json!(5), SaveOptions::new()), Ok(SaveOutcome::Skipped));
                    if index == 1 {
                        pause.0.wait("release", timeout).unwrap();
                    }

                    writer.wait().unwrap();
                    assert_eq!(writer.recover().unwrap().unwrap().step(), 3);
                });
            }
        });
        assert!(root.join("durable/run/3").exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_save_async_worker_error() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Local));
        let existing = replica(root, "b", 2);
        existing.create_directory().unwrap();

        assert_eq!(writer.save_async(2, json!(2), SaveOptions::new()), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait(), Err(CheckpointError::ExistingCheckpoint { path: existing.to_string() }));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
        assert!(existing.exists().unwrap());
    }

    #[test]
    fn test_multi_tier_checkpointer_save_checkpointables_async() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let (sender, reports) = channel();
        let context = Context::without_handler().with_statistics_reporter(move |report| {
            sender.send(report).unwrap();
        });
        let loader = StatefulHandler::per_process(context.multiprocessing_options());
        let mut settings = snapshots(root);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("model"));
        settings.nodes[1].1 = FileSystemPath::new(full, root.join("b/run"));
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options(), settings).unwrap();
        let entries = OwnedCheckpointables::new().with("model", JsonHandler::default(), json!(42)).with(
            "loader",
            loader,
            Cursor(17),
        );
        let save = SaveOptions::new().with_metrics(BTreeMap::from([("loss".to_string(), 1.25)]));

        // A failed peer copy needs the original model and cursor for a direct durable save.
        assert_eq!(writer.save_checkpointables_async(2, entries, save), Ok(SaveOutcome::Saving));
        assert_eq!(writer.wait(), Ok(()));
        let report = reports.try_recv().unwrap();
        assert_eq!(report.step(), Some(2));
        assert_eq!(report.outcome(), CheckpointOutcome::Completed);
        assert_eq!(reports.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(replica(root, "a", 2).exists(), Ok(false));

        let step = writer.recover().unwrap().unwrap();
        assert_eq!(step.metric("loss"), Some(1.25));
        let mut restored = Cursor(0);
        let requests = (("model", &JsonHandler::default(), ()), ("loader", &loader, &mut restored));
        assert_eq!(writer.context().load_checkpointables(step.path(), requests).unwrap().0, json!(42));
        assert_eq!(restored.0, 17);
    }

    #[test]
    fn test_multi_tier_checkpointer_save_checkpointables_async_reserved_name() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let entries = OwnedCheckpointables::new().with("_snapshot", JsonHandler::default(), json!(1));

        assert!(matches!(
            writer.save_checkpointables_async(1, entries, SaveOptions::new()),
            Err(CheckpointError::InvalidArgument { message })
                if message == "multi-tier saves cannot overwrite steps or use the reserved name `_SNAPSHOT`"
        ));
    }

    #[test]
    fn test_multi_tier_checkpointer_is_replication_in_progress() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let timeout = Some(Duration::from_secs(10));
        let pause = Arc::new(PauseReplication(LocalProcessBarrier::new(2), "snapshot_copies"));
        let processes = MultiprocessingOptions::default().with_barrier(pause.clone()).with_barrier_timeout(timeout);
        let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
        let settings = snapshots(root).with_interval(3).with_async_replication(true);
        let policy = options().with_save_decision_policy(FixedIntervalPolicy::new(5).unwrap());
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, policy, settings).unwrap();
        let save = SaveOptions::new();

        assert!(!writer.is_replication_in_progress());
        assert_eq!(writer.save(3, &json!(3), &save), Ok(SaveOutcome::Replicating));
        pause.0.wait("copied", timeout).unwrap();
        assert!(writer.is_replication_in_progress());
        assert_eq!(writer.check_for_errors(), Ok(()));
        assert_eq!(writer.save(4, &json!(4), &save), Ok(SaveOutcome::Skipped));
        assert_eq!(replica(root, "a", 3).join(SNAPSHOT).exists(), Ok(true));
        assert_eq!(writer.cancel(3), Cancellation::TooLate);
        pause.0.wait("release", timeout).unwrap();

        // A durable-only save joins the local worker even though the local interval excludes this step.
        assert_eq!(writer.save(5, &json!(5), &save), Ok(SaveOutcome::Durable));
        assert!(!writer.is_replication_in_progress());
        assert_eq!(writer.wait_for_replication(), Ok(None));
        assert_eq!(replica(root, "b", 3).join(SNAPSHOT).exists(), Ok(true));
    }

    #[test]
    fn test_multi_tier_checkpointer_cancel() {
        struct State(Arc<u8>);

        impl StatefulCheckpointable for State {
            fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                Ok(directory.join("value").write(&[*self.0])?)
            }

            fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                self.0 = Arc::new(directory.join("value").read()?[0]);
                Ok(())
            }
        }

        #[derive(Debug)]
        struct PausePromotion(LocalProcessBarrier);

        impl ProcessBarrier for PausePromotion {
            fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
                if key.starts_with("write_complete:")
                    && (key.ends_with("durable/run/4") || key.ends_with("durable/run/6"))
                {
                    self.0.wait("copied", timeout)?;
                    self.0.wait("release", timeout)?;
                }
                Ok(())
            }
        }

        let directory = tempdir().unwrap();
        let root = directory.path();
        let pause = Arc::new(PausePromotion(LocalProcessBarrier::new(2)));
        let timeout = Some(Duration::from_secs(10));
        let processes = MultiprocessingOptions::default().with_barrier(pause.clone()).with_barrier_timeout(timeout);
        let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots(root)).unwrap();
        let save = SaveOptions::new();
        writer.save(2, &json!(2), &save).unwrap();
        writer.wait().unwrap();

        assert_eq!(writer.save(4, &json!(4), &save), Ok(SaveOutcome::Promoting));
        pause.0.wait("copied", timeout).unwrap();
        assert_eq!(writer.cancel(4), Cancellation::Requested);
        pause.0.wait("release", timeout).unwrap();
        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
        assert!(root.join("durable/run/2").exists());
        assert!(!root.join("durable/run/4").exists());
        assert_eq!(writer.recover().unwrap().unwrap().step(), 4);

        // A failed promotion releases its pin, so the next snapshot can reclaim the canceled step.
        assert_eq!(writer.save(5, &json!(5), &save), Ok(SaveOutcome::Local));
        assert_eq!(replica(root, "a", 4).exists(), Ok(false));

        // The owned worker releases the original buffers before promotion, which can still be canceled.
        let state = State(Arc::new(6));
        let buffer = Arc::downgrade(&state.0);
        let entries = OwnedCheckpointables::new().with("state", StatefulHandler::Replicated, state);
        assert_eq!(writer.save_checkpointables_async(6, entries, save), Ok(SaveOutcome::Saving));
        pause.0.wait("copied", timeout).unwrap();
        assert!(buffer.upgrade().is_none());
        assert_eq!(writer.cancel(6), Cancellation::Requested);
        pause.0.wait("release", timeout).unwrap();

        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
        assert!(!root.join("durable/run/6").exists());
        assert_eq!(writer.recover().unwrap().unwrap().step(), 6);
    }

    #[test]
    fn test_multi_tier_checkpointer_cancel_replication() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let timeout = Some(Duration::from_secs(10));
        let pause = Arc::new(PauseReplication(LocalProcessBarrier::new(2), "snapshot_verified"));
        writer(root, snapshots(root)).save(1, &json!(1), &SaveOptions::new()).unwrap();

        thread::scope(|scope| {
            for index in 0..2 {
                let pause = pause.clone();
                scope.spawn(move || {
                    let processes = MultiprocessingOptions::new(index, 2)
                        .unwrap()
                        .with_barrier(pause.clone())
                        .with_barrier_timeout(timeout);
                    let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
                    let settings = snapshots(root).with_interval(3).with_async_replication(true);
                    let mut writer =
                        MultiTierCheckpointer::new(root.join("durable"), context, options(), settings).unwrap();

                    assert_eq!(writer.save(3, &json!(3), &SaveOptions::new()), Ok(SaveOutcome::Replicating));
                    if index == 1 {
                        pause.0.wait("copied", timeout).unwrap();
                        assert_eq!(replica(root, "a", 3).join(SNAPSHOT).exists(), Ok(false));
                        assert_eq!(writer.cancel(4), Cancellation::TooLate);
                        assert_eq!(writer.cancel(3), Cancellation::Requested);
                        pause.0.wait("release", timeout).unwrap();
                        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
                    }

                    // A declined offer leaves the primary's failure pending. Both writers must still stop before
                    // starting the next accepted durable save.
                    assert_eq!(writer.save(5, &json!(5), &SaveOptions::new()), Ok(SaveOutcome::Skipped));
                    assert_eq!(writer.save(8, &json!(8), &SaveOptions::new()), Err(CheckpointError::Canceled));
                    assert_eq!(writer.wait(), Ok(()));
                    assert_eq!(writer.recover().unwrap().unwrap().step(), 1);

                    // Both writers must abandon the durable save as well if a peer cancels before the local vote.
                    assert_eq!(writer.save_async(12, json!(12), SaveOptions::new()), Ok(SaveOutcome::Saving));
                    if index == 1 {
                        pause.0.wait("copied", timeout).unwrap();
                        assert_eq!(writer.cancel(12), Cancellation::Requested);
                        pause.0.wait("release", timeout).unwrap();
                    } else {
                        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
                    }

                    // Only the peer has an outstanding error when both writers offer another local snapshot.
                    assert_eq!(writer.save_async(15, json!(15), SaveOptions::new()), Err(CheckpointError::Canceled));
                    assert_eq!(writer.save_async(15, json!(15), SaveOptions::new()), Ok(SaveOutcome::Saving));
                    if index == 1 {
                        pause.0.wait("copied", timeout).unwrap();
                        assert_eq!(writer.cancel(15), Cancellation::Requested);
                        pause.0.wait("release", timeout).unwrap();
                        assert_eq!(writer.wait(), Err(CheckpointError::Canceled));
                    }

                    // Recovery must also report the pending failure on both readers before comparing candidates.
                    assert_eq!(writer.recover(), Err(CheckpointError::Canceled));
                    assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
                });
            }
        });

        for step in [3, 12, 15] {
            assert_eq!(replica(root, "a", step).exists(), Ok(false));
            assert_eq!(replica(root, "b", step).exists(), Ok(false));
        }
        assert!(!root.join("durable/run/8").exists());
        assert!(!root.join("durable/run/12").exists());
    }

    #[test]
    fn test_multi_tier_checkpointer_wait_for_replication() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let (sender, reports) = channel();
        let context = Context::new(JsonHandler::default()).with_statistics_reporter(move |report| {
            sender.send(report).unwrap();
        });
        let settings = snapshots(root).with_async_replication(true);
        let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options(), settings).unwrap();

        assert_eq!(writer.save(1, &json!(17), &SaveOptions::new()), Ok(SaveOutcome::Replicating));

        assert_eq!(writer.wait_for_replication(), Ok(Some(SaveOutcome::Local)));
        assert_eq!(writer.wait_for_replication(), Ok(None));
        assert_eq!(writer.cancel(1), Cancellation::TooLate);

        let report = reports.try_recv().unwrap();
        assert_eq!(report.step(), Some(1));
        assert_eq!(report.outcome(), CheckpointOutcome::Completed);
        assert!(report.completion_time() >= report.blocking_time());
        assert_eq!(reports.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(writer.context().load(replica(root, "b", 1), ()), Ok(json!(17)));
    }

    #[test]
    fn test_multi_tier_checkpointer_wait() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let save = SaveOptions::new();
        assert_eq!(writer.save(2, &json!(2), &save), Ok(SaveOutcome::Promoting));
        assert_eq!(writer.wait(), Ok(()));
        assert_eq!(writer.cancel(2), Cancellation::TooLate);
        assert_eq!(writer.save(3, &json!(3), &save), Ok(SaveOutcome::Local));
        assert!(root.join("durable/run/2").exists());

        assert_eq!(writer.save(4, &json!(4), &save), Ok(SaveOutcome::Promoting));
        assert_eq!(writer.wait(), Ok(()));
        assert!(!root.join("durable/run/2").exists());
        assert_eq!(writer.context().load(root.join("durable/run/4"), ()), Ok(json!(4)));
    }

    #[test]
    fn test_multi_tier_checkpointer_check_for_errors() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root).with_async_replication(true));
        writer.save(0, &json!(0), &SaveOptions::new()).unwrap();
        writer.wait().unwrap();
        let existing = replica(root, "b", 1);
        existing.create_directory().unwrap();

        assert_eq!(writer.save(1, &json!(1), &SaveOptions::new()), Ok(SaveOutcome::Replicating));
        let deadline = Instant::now() + Duration::from_secs(10);
        while writer.is_replication_in_progress() {
            assert!(Instant::now() < deadline, "timed out waiting for replication");
            thread::yield_now();
        }

        assert_eq!(writer.check_for_errors(), Err(CheckpointError::ExistingCheckpoint { path: existing.to_string() }));
        assert_eq!(writer.check_for_errors(), Ok(()));
        assert_eq!(existing.exists(), Ok(true));
        assert_eq!(replica(root, "a", 1).exists(), Ok(false));
    }

    #[test]
    fn test_multi_tier_checkpointer_recover() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let save = SaveOptions::new();
        writer.save(2, &json!(2), &save).unwrap();
        writer.save(3, &json!(3), &save).unwrap();

        // A same-size change is invisible to a length check. The peer still has a complete copy.
        replica(root, "a", 3).join("state/metadata").write(b"7").unwrap();
        let selected = writer.recover().unwrap().unwrap();
        assert_eq!(selected.path().path(), replica(root, "b", 3).path());
        assert_eq!(writer.context().load(selected.path(), ()), Ok(json!(3)));

        fs::remove_dir_all(root.join("a")).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 3);
        fs::remove_dir_all(root.join("b")).unwrap();
        let step = writer.recover().unwrap().unwrap();
        assert_eq!(step.step(), 2);
        assert_eq!(writer.context().load(step.path(), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_ordinary_durable_steps() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let durable = root.join("durable/run");
        let save = SaveOptions::new();
        writer(root, snapshots(root)).save(1, &json!(1), &save).unwrap();
        let context = Context::new(JsonHandler::default());
        let mut original = Checkpointer::new(&durable, context.clone(), options()).unwrap();
        assert_eq!(original.save(2, &json!(2), &save), Ok(true));

        let (sender, reports) = channel();
        let measured = context.clone().with_statistics_reporter(move |report| sender.send(report).unwrap());
        let mut writer =
            MultiTierCheckpointer::new(root.join("durable"), measured, options(), snapshots(root)).unwrap();
        let step = writer.recover().unwrap().unwrap();
        assert_eq!(step.step(), 2);
        assert_eq!(reports.try_recv().unwrap().step(), Some(2));
        assert_eq!(context.load(step.path(), ()), Ok(json!(2)));

        context.save(durable.join("3"), &json!(3), &save).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 3);
        fs::remove_file(durable.join("3/state/metadata")).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 2);
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_disagreeing_readers() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let context = Context::new(JsonHandler::default());
        let save = SaveOptions::new();
        context.save(root.join("durable/run/1"), &json!(1), &save).unwrap();
        context.save(root.join("durable/run/2"), &json!(2), &save).unwrap();

        // Both processes see identical checkpoint records, but only one sees the original bytes at step 2.
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let context = context.clone().with_multiprocessing_options(processes);
                scope.spawn(move || {
                    let mut storage = RecordingFileSystem::default();
                    if index == 1 {
                        storage = storage.with_corrupt_read("2/state/metadata");
                    }
                    let durable = FileSystemPath::new(Arc::new(storage), root.join("durable"));
                    let mut writer = MultiTierCheckpointer::new(durable, context, options(), snapshots(root)).unwrap();
                    assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
                });
            }
        });
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_missing_required_manifest() {
        let directory = tempdir().unwrap();
        let root = directory.path();

        // Durable publication uses the normal checkpoint commit protocol even without conditional writes.
        let durable = FileSystemPath::new(Arc::new(RecordingFileSystem::default()), root.join("durable"));
        let context = Context::new(JsonHandler::default());
        let mut writer =
            MultiTierCheckpointer::new(durable, context, options(), snapshots(root).with_interval(3)).unwrap();

        assert_eq!(writer.save(2, &json!(2), &SaveOptions::new()), Ok(SaveOutcome::Durable));
        assert_eq!(writer.recover().unwrap().unwrap().step(), 2);
        let manifest = root.join("durable/run/2").join(SNAPSHOT);
        fs::remove_file(&manifest).unwrap();
        assert!(matches!(
            writer.recover(),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. }))
                if path == manifest.display().to_string(),
        ));
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_corrupt_durable_record() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let durable = root.join("durable");
        let context = Context::new(JsonHandler::default()).with_publication_mode(PublicationMode::CommitFile);
        let mut run = MultiTierCheckpointer::new(&durable, context, options(), snapshots(root)).unwrap();
        run.save(2, &json!(2), &SaveOptions::new()).unwrap();
        run.wait().unwrap();

        // The commit marker is still present, so the ordinary history scan reports the invalid record.
        let record = durable.join("run/2").join(CHECKPOINT_METADATA_FILE_NAME);
        fs::write(&record, b"broken").unwrap();
        assert!(matches!(
            Checkpointer::new(durable.join("run"), Context::without_handler(), options()),
            Err(CheckpointError::InvalidFile { path, .. }) if path == record.display().to_string()
        ));

        let mut restarted = writer(root, snapshots(root));
        assert_eq!(restarted.recover().unwrap().unwrap().step(), 2);
        fs::remove_dir_all(root.join("a")).unwrap();
        fs::remove_dir_all(root.join("b")).unwrap();
        assert!(matches!(
            restarted.recover(),
            Err(CheckpointError::InvalidFile { path, .. }) if path == record.display().to_string()
        ));
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_incomplete_majority() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        settings.nodes.push(("c".to_string(), root.join("c/run").into()));
        let mut writer = writer(root, settings);
        let save = SaveOptions::new();
        writer.save(2, &json!(2), &save).unwrap();
        writer.save(3, &json!(3), &save).unwrap();

        fs::remove_dir_all(root.join("a")).unwrap();
        replica(root, "b", 3).join("state/metadata").remove().unwrap();
        replica(root, "c", 3).join("state/metadata").remove().unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 2);
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_stale_attempt() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        writer.save(1, &json!(1), &SaveOptions::new()).unwrap();

        // An ordinary commit is insufficient. Neither an unannounced step nor a stale announcement can win.
        let staging = replica(root, "a", 9);
        writer.context().save(&staging, &json!(9), &SaveOptions::new()).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
        copy_tree(&replica(root, "b", 1).join(SNAPSHOT), &staging.join(SNAPSHOT)).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
    }

    #[test]
    fn test_multi_tier_checkpointer_recover_per_process() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in [0, 3] {
                let barrier = barrier.clone();
                scope.spawn(move || {
                    let processes = MultiprocessingOptions::new(index, 4)
                        .unwrap()
                        .with_primary_process(Some(3))
                        .unwrap()
                        .with_participants([0, 3])
                        .unwrap()
                        .with_barrier(barrier)
                        .with_barrier_timeout(Some(Duration::from_secs(10)));
                    let handler = StatefulHandler::per_process(&processes);
                    let context = Context::new(handler).with_multiprocessing_options(processes);
                    let mut writer =
                        MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots(root)).unwrap();

                    let cursor = Cursor(index as u8 + 10);
                    assert_eq!(writer.save(2, &cursor, &SaveOptions::new()), Ok(SaveOutcome::Promoting));
                    let selected = writer.recover().unwrap().unwrap();
                    let mut restored = Cursor(0);
                    writer.context().load(selected.path(), &mut restored).unwrap();
                    assert_eq!(restored.0, cursor.0);
                });
            }
        });

        let mut replacement = writer(root, snapshots(root));
        assert_eq!(
            replacement.recover(),
            Err(CheckpointError::InvalidArgument {
                message: "per-process state at step `2` requires participants `[0, 3]` of `4`".to_string(),
            })
        );
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_multi_tier_checkpointer_recover_object_store() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let context = Context::new(JsonHandler::default());
        let durable = test_object_store_root();
        let mut writer = MultiTierCheckpointer::new(&durable, context, options(), snapshots(root)).unwrap();
        assert_eq!(writer.save(2, &json!(2), &SaveOptions::new()), Ok(SaveOutcome::Promoting));
        writer.wait().unwrap();

        fs::remove_dir_all(root.join("a")).unwrap();
        fs::remove_dir_all(root.join("b")).unwrap();
        let selected = writer.recover().unwrap().unwrap();
        assert_eq!(selected.commit_time(), None);
        assert_eq!(writer.context().load(selected.path(), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_close() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut writer = writer(root, snapshots(root));
        let context = Context::new(JsonHandler::default());

        assert_eq!(writer.save(2, &json!(2), &SaveOptions::new()), Ok(SaveOutcome::Promoting));
        assert_eq!(writer.close(), Ok(()));
        assert_eq!(context.load(root.join("durable/run/2"), ()), Ok(json!(2)));
        assert_eq!(context.load(replica(root, "b", 2), ()), Ok(json!(2)));
    }

    #[test]
    fn test_multi_tier_checkpointer_close_custom_error() {
        /// A loader that cannot access its cursor.
        struct FailedCursor(CheckpointError);

        impl StatefulCheckpointable for FailedCursor {
            fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                let _ = directory;
                Err(self.0.clone())
            }

            fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                let _ = directory;
                Err(self.0.clone())
            }
        }

        // Both the local-only worker and the durable worker must preserve the loader's error. A custom I/O error
        // belongs to the loader, so a full staging disk's fallback policy does not apply.
        for step in [1, 2] {
            let directory = tempdir().unwrap();
            let root = directory.path();
            let context = Context::new(StatefulHandler::Replicated);
            let mut writer =
                MultiTierCheckpointer::new(root.join("durable"), context, options(), snapshots(root)).unwrap();
            let error = CheckpointError::custom(io::Error::other("cursor unavailable"));
            let cursor = FailedCursor(error.clone());

            assert_eq!(writer.save_async(step, cursor, SaveOptions::new()), Ok(SaveOutcome::Saving));
            assert_eq!(writer.close(), Err(error));
            assert_eq!(replica(root, "b", step).exists(), Ok(false));
            assert!(!root.join("durable/run").join(step.to_string()).exists());
        }
    }

    #[test]
    fn test_multi_tier_checkpointer_debug() {
        let root = tempdir().unwrap();
        let writer = writer(root.path(), snapshots(root.path()));
        let durable = &writer.durable;
        let snapshots = &writer.snapshots;
        assert_eq!(
            format!("{writer:?}"),
            format!(
                "MultiTierCheckpointer {{ durable: {durable:?}, snapshots: {snapshots:?}, \
                 replication_step: None, .. }}",
            ),
        );
    }

    #[test]
    fn test_node_usage_read() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("run"));
        assert_eq!(NodeUsage::read(&directory, "step", 1, None), Ok(NodeUsage::default()));

        directory.join("step/loader").create_directory().unwrap();
        directory.join("step/loader/cursor").write(b"123").unwrap();
        directory.join("step/manifest").write(b"record").unwrap();
        for step in [1, 3] {
            let path = directory.join(generation_name(step, ""));
            path.create_directory().unwrap();
            path.join(SNAPSHOT).write(b"broken").unwrap();
        }
        assert_eq!(
            NodeUsage::read(&directory, "step", 2, None),
            Ok(NodeUsage { total: 21, staged: 9, older: vec![(1, generation_name(1, ""))] })
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_node_usage_read_symlink() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        directory.join("loader").create_directory().unwrap();
        let link = directory.join("loader/parent");
        symlink(root.path(), link.path()).unwrap();

        let handlers = BTreeMap::from([("loader".to_string(), "StatefulHandler".to_string())]);
        let error = CheckpointError::InvalidFile {
            path: link.to_string(),
            message: "snapshot paths cannot be symbolic links".to_string(),
        };
        assert_eq!(Inventory::read(&directory, &handlers, None, Inspection::Full), Err(error.clone()));
        assert_eq!(NodeUsage::read(&directory, "step", 1, None), Err(error));
    }

    #[test]
    fn test_snapshot_read_oversized() {
        let root = tempdir().unwrap();
        let path = FileSystemPath::local(root.path());
        fs::File::create(root.path().join(SNAPSHOT)).unwrap().set_len(MAXIMUM_SNAPSHOT_BYTES + 1).unwrap();
        assert!(matches!(
            Snapshot::read(&path),
            Err(CheckpointError::InvalidManifest { message })
                if message == format!("snapshot inventory exceeds {MAXIMUM_SNAPSHOT_BYTES} bytes"),
        ));
    }

    #[test]
    fn test_generation_step() {
        let name = generation_name(42, "attempt");
        assert_eq!(generation_step(&name), Some(42));
        assert_eq!(generation_step(&format!("0{name}")), None);
        assert_eq!(generation_step(&name.to_uppercase()), None);
        assert_eq!(generation_step(&name[..name.len() - 1]), None);
        assert_eq!(generation_step("42-backup"), None);
    }
}
