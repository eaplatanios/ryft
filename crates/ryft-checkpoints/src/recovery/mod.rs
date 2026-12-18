//! Resume a job from the newest complete step that survives a failure.
//!
//! A [`MultiTierCheckpointer`] saves ordinary Ryft checkpoints on two or more independently mounted nodes. Every
//! process writes its share to the first mount. The primary hashes the files as it copies them to the first peer and
//! validates the source arrays. It reads back every peer's files and compares them with the source before announcing
//! the snapshot. One surviving copy then suffices, even if the primary is gone.
//!
//! [`SnapshotOptions`] controls the local copies. [`CheckpointerOptions`] controls which steps go to durable storage.
//! When the two schedules coincide, a single worker copies the snapshot in the background. Call
//! [`MultiTierCheckpointer::wait`] to check that the durable save committed.
//!
//! On restart, reopen the same run and call [`MultiTierCheckpointer::recover`]. Each process can read a different
//! copy of the same generation. If any process cannot verify one, all processes try the next candidate. Load all
//! entries from the returned path before resuming saves.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::metadata::read_json;
use crate::paths::{is_child_name, read_finalized_checkpoint_metadata};
use crate::recovery::manifest::{Inspection, Inventory, reject_symlink, validate_deadline, visit_files};
use crate::{
    Cancellation, CheckpointError, CheckpointOperation, CheckpointOperationContext, CheckpointPath,
    CheckpointableHandler, CheckpointableSaver, Checkpointables, Checkpointer, CheckpointerOptions, Context,
    MultiprocessingOptions, ParameterizedHandler, PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME, SaveOptions,
    StepMetadata,
};

pub mod manifest;

/// The presence of this record distinguishes announced snapshots from staging directories and incomplete copies.
const SNAPSHOT: &str = "_SNAPSHOT";

/// Configures the local tier of a [`MultiTierCheckpointer`]. All participants must see the same ordered mounts.
/// A node name identifies a failure domain. Make sure different names refer to independent storage.
/// Ryft can detect duplicate names and overlapping paths, but it cannot infer the physical topology.
#[derive(Clone, Debug)]
pub struct SnapshotOptions {
    /// Directory component shared by both tiers.
    run: String,

    /// Node names and their run directories, with the shared staging mount first.
    nodes: Vec<(String, CheckpointPath)>,

    /// Maximum stored bytes per node for this run.
    capacity: u64,

    /// Number of steps between offers to the local tier.
    interval: u64,

    /// Number of recent generations to retain on each node.
    max_to_keep: usize,

    /// Time available to copy and verify a local snapshot.
    timeout: Duration,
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
    pub fn new<N: Into<String>, P: Into<CheckpointPath>>(
        run: impl Into<String>,
        nodes: impl IntoIterator<Item = (N, P)>,
        capacity: u64,
    ) -> Self {
        let run = run.into();
        let nodes = nodes.into_iter().map(|(name, root)| (name.into(), root.into().join(&run))).collect();
        Self { run, nodes, capacity, interval: 1, max_to_keep: 1, timeout: Duration::from_secs(60) }
    }

    /// Offers steps divisible by `interval` to the local tier. The durable policy still sees every step.
    #[inline]
    pub fn with_interval(mut self, interval: u64) -> Self {
        self.interval = interval;
        self
    }

    /// Retains the newest `max_to_keep` local snapshots. Only a verified replacement permits deletion.
    #[inline]
    pub fn with_max_to_keep(mut self, max_to_keep: usize) -> Self {
        self.max_to_keep = max_to_keep;
        self
    }

    /// Limits replication time after the writers finish. Ryft checks the deadline between transfers. Configure
    /// storage timeouts separately because an individual file system call can block past the deadline.
    #[inline]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Checks the failure domains and the directories before creating the durable checkpointer.
    fn validate(&self, durable: &CheckpointPath) -> Result<(), CheckpointError> {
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
                message: "snapshots require at least two distinct, nonempty node names".to_string(),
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

    /// Retires the generations found during the capacity check only after all nodes acknowledge the new copy.
    fn prune(&self, root: &CheckpointPath, mut older: Vec<(u64, String)>) -> Result<(), CheckpointError> {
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
/// let snapshots = SnapshotOptions::new("run", nodes, 64 << 20).with_interval(5);
/// let options = CheckpointerOptions::new().with_save_decision_policy(FixedIntervalPolicy::new(20)?);
/// let context = Context::new(JsonHandler::default());
/// let mut writer = MultiTierCheckpointer::new(root.join("durable"), context, options, snapshots)?;
///
/// let save = SaveOptions::new();
/// assert_eq!(writer.save(20, &serde_json::json!(20), &save)?, SaveOutcome::Promoting);
/// writer.wait()?;
/// assert_eq!(writer.save(25, &serde_json::json!(25), &save)?, SaveOutcome::Local);
///
/// std::fs::remove_dir_all(root.join("a"))?;
/// let step = writer.recover()?.unwrap();
/// assert_eq!(step.step(), 25);
/// assert_eq!(writer.context().load(step.path(), ())?, serde_json::json!(25));
/// # Ok(())
/// # }
/// ```
pub struct MultiTierCheckpointer<H = ParameterizedHandler> {
    /// The durable history owns the background worker and applies the usual retention policy after commit.
    durable: Checkpointer<H>,

    /// The local tier has no queue. Before replacing a snapshot, the writer joins the previous promotion.
    snapshots: SnapshotOptions,
}

impl<H> MultiTierCheckpointer<H> {
    /// Opens `directory/<run>` and loads readable durable steps. A malformed step record cannot prevent recovery
    /// from another copy. The local directories are created on the first snapshot. Every node must expose its files
    /// through a [`FileSystem`](crate::FileSystem) that supports conditional writes.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for overlapping directories, invalid snapshot limits, duplicate
    /// nodes or a distributed group without a primary. Propagates storage and coordination errors.
    pub fn new<P: Into<CheckpointPath>>(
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
        Ok(Self { durable, snapshots })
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
    /// Promotion reads only files, so it can overlap training without retaining device buffers. A new local snapshot
    /// waits for the previous promotion before it can remove any files.
    ///
    /// If local I/O fails before publication or a snapshot exceeds its space or time limit, the durable
    /// policy still decides whether to save directly. Handlers must be able to save the same borrowed value again.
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
        let valid = !options.overwrite() && !checkpointables.names().any(|name| name.eq_ignore_ascii_case(SNAPSHOT));

        if processes.is_shared() {
            self.wait()?;
            let proposal = serde_json::to_vec(&(step, valid)).unwrap();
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

        let settings = &self.snapshots;
        if step.is_multiple_of(settings.interval) {
            // The only operation that prunes local history is another snapshot from this writer group.
            self.durable.wait()?;

            let snapshot = context.measure(CheckpointOperation::Save, Some(step), |operation| {
                self.snapshot(step, checkpointables, options, operation)
            })?;

            if let Some(snapshot) = snapshot {
                let context = context.without_default_handler();
                let accepted = self.durable.start_save(step, options.clone(), move |path, options| {
                    snapshot.promote(&context, path, options)
                })?;

                return Ok(if accepted { SaveOutcome::Promoting } else { SaveOutcome::Local });
            }
        }

        let saved = self.durable.save_checkpointables_with(step, checkpointables, options, |directory, metadata| {
            let inventory = Inventory::read(directory, metadata.checkpointable_handlers(), None, Inspection::Full)?;
            let snapshot = Snapshot::new(settings, processes, step, metadata, inventory)?;
            Snapshot::write(directory, &snapshot.bytes()?)
        })?;

        Ok(if saved { SaveOutcome::Durable } else { SaveOutcome::Skipped })
    }

    /// Requests cancellation of a promotion before the durable commit vote. The verified local copies remain.
    /// Call [`Self::wait`] to collect the result.
    #[inline]
    pub fn cancel(&self, step: u64) -> Cancellation {
        self.durable.cancel(step)
    }

    /// Waits for promotion and durable retention. A successful return after [`SaveOutcome::Promoting`] means
    /// the durable checkpoint committed.
    ///
    /// # Errors
    ///
    /// Returns the worker error once, including cancellation or a failure pruning older durable steps.
    #[inline]
    pub fn wait(&mut self) -> Result<(), CheckpointError> {
        self.durable.wait()
    }

    /// Finds the newest verified step available to every participant. Returns `Ok(None)` for a fresh run.
    /// Use [`Context::load`] or [`Context::load_checkpointables`] on the returned path before saving again.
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
        let error = self.durable.reload_for_recovery()?;
        self.context().measure(CheckpointOperation::Load, None, |operation| {
            let processes = self.context().multiprocessing_options();
            let recorder = operation.recorder();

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
                let votes = processes.exchange("recovery_verified", &[u8::from(selected.is_some())], recorder)?;
                if votes.iter().all(|vote| vote == &[1]) {
                    return Ok(selected);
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

    /// Writes an ordinary checkpoint on the staging mount. A local commit alone never elects this generation.
    fn snapshot(
        &self,
        step: u64,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        operation: &CheckpointOperationContext,
    ) -> Result<Option<Promotion>, CheckpointError> {
        let processes = self.context().multiprocessing_options();
        let recorder = operation.recorder();
        let name = generation_name(step, processes.attempt_id());
        let paths = self
            .snapshots
            .nodes
            .iter()
            .map(|(_, root)| root.join(&name).with_context(operation))
            .collect::<Vec<_>>();
        let source = &paths[0];

        if let Err(error) = self.context().save_entries(source.clone(), checkpointables, options) {
            // A full staging disk can fail the primary while its peers see only a failed vote. Retry on the
            // durable schedule only when the failure was confined to local I/O and coordination is still usable.
            if processes.interruption().is_some() {
                return Err(error);
            }

            let failure = match &error {
                CheckpointError::Io { .. } => 1,
                CheckpointError::Barrier { .. } => 0,
                _ => 2,
            };

            let reports = processes.exchange("snapshot_failure", &[failure], recorder)?;
            if reports.iter().any(|report| report == &[1])
                && reports.iter().all(|report| matches!(report.as_slice(), [0] | [1]))
            {
                recorder.skip();
                return Ok(None);
            }

            return Err(error);
        }

        let metadata = processes.agree("snapshot_record", read_finalized_checkpoint_metadata(source), recorder)?;

        let result = if processes.is_primary() { self.replicate(step, &name, &metadata, &paths) } else { Ok(None) };
        let snapshot = processes.agree("snapshot_copies", result, recorder)?;
        let votes = processes.exchange("snapshot_ready", &[u8::from(snapshot.is_some())], recorder)?;
        match votes[processes.primary_participant_index()].as_slice() {
            [0] => {
                recorder.skip();
                Ok(None)
            }
            [1] => Ok(Some(Promotion { source: self.snapshots.nodes[0].1.join(name), metadata, snapshot })),
            _ => Err(CheckpointError::Barrier {
                key: "snapshot_ready".to_string(),
                message: "invalid replication acknowledgment from the primary".to_string(),
            }),
        }
    }

    /// Requires independent read-back on every node. Until the first announcement, a failed copy can be removed
    /// without consulting readers. Afterwards a partial announcement is already a safe recovery point.
    fn replicate(
        &self,
        step: u64,
        name: &str,
        metadata: &PersistedCheckpointMetadata,
        paths: &[CheckpointPath],
    ) -> Result<Option<Snapshot>, CheckpointError> {
        let deadline = Instant::now().checked_add(self.snapshots.timeout);
        let source = &paths[0];
        let mut created = 1;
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

            let mut transfer = |destination: &CheckpointPath, digests: Option<&mut HashMap<_, _>>| {
                if destination.exists()? {
                    return Err(CheckpointError::ExistingCheckpoint { path: destination.to_string() });
                }
                created += 1;
                source.copy_to_until(destination, deadline, digests)
            };

            // SnapshotOptions requires at least one peer. Hash the source while sending it to that peer.
            let inventory = {
                let mut digests = HashMap::new();
                transfer(&paths[1], Some(&mut digests))?;
                Inventory::read(source, metadata.checkpointable_handlers(), deadline, Inspection::Source(&digests))?
            };

            let processes = self.context().multiprocessing_options();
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
                snapshot.verify(destination, &record, deadline, Inspection::Replica)?;
            }

            validate_deadline(deadline)?;
            Ok(Some((snapshot, bytes)))
        };

        let (snapshot, bytes) = match copy() {
            Ok(Some(result)) => result,
            result => {
                let cleanup = paths[..created].iter().try_for_each(|path| {
                    if path.exists()? {
                        path.remove_checkpoint()?;
                    }
                    Ok(())
                });
                return match result {
                    Ok(_) | Err(CheckpointError::Timeout { .. } | CheckpointError::Io { .. }) => cleanup.map(|()| None),
                    Err(error) => Err(error.with_recovery(cleanup)),
                };
            }
        };

        for path in paths {
            Snapshot::write(path, &bytes)?;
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
        root: &CheckpointPath,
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
    source: CheckpointPath,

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
        path: CheckpointPath,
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
            Snapshot::write(directory, &snapshot.bytes()?)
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

impl CheckpointableSaver<CheckpointPath> for SavedEntry {
    fn save(
        &self,
        directory: &CheckpointPath,
        source: &CheckpointPath,
        processes: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        if processes.is_primary() {
            for entry in source.entries()? {
                source.join(entry.name()).copy_to(&directory.join(entry.name()))?;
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
        path: &CheckpointPath,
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

    /// Encodes the same bytes for the capacity check and for every node's announcement.
    fn bytes(&self) -> Result<Vec<u8>, CheckpointError> {
        serde_json::to_vec(self).map_err(|error| CheckpointError::InvalidManifest { message: error.to_string() })
    }

    /// Publishes the inventory once. A failed acknowledgment cannot overwrite an older announcement.
    fn write(path: &CheckpointPath, bytes: &[u8]) -> Result<(), CheckpointError> {
        let manifest = path.join(SNAPSHOT);
        manifest.compare_and_swap(None, bytes)?;
        if manifest.read()? != bytes {
            return Err(CheckpointError::ManifestMismatch {
                message: format!("written snapshot manifest `{manifest}` failed verification"),
            });
        }
        Ok(())
    }
}

/// Orders proposals by step and then creation time. The digest prevents votes for different attempts from combining.
type Generation = (u64, u64, [u8; 32]);

/// The candidate paths reachable from this worker. A corrupt peer does not invalidate an independent copy.
#[derive(Default)]
struct Candidates {
    /// Paths grouped by the digest of the entire announcement.
    paths: BTreeMap<Generation, Vec<CheckpointPath>>,

    /// A failed read must not make a damaged run look like a fresh start.
    error: Option<CheckpointError>,
}

impl Candidates {
    /// Discovers announced generations without requiring the original primary to be reachable.
    fn list(&mut self, root: &CheckpointPath) -> Result<(), CheckpointError> {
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
    fn add(&mut self, path: CheckpointPath, durable: Option<u64>) {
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
    ) -> Option<StepMetadata> {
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
    let digest: String = Sha256::digest(attempt).iter().map(|byte| format!("{byte:02x}")).collect();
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
    let record = metadata.clone().with_commit_timestamp_nanoseconds(0);
    Sha256::digest(serde_json::to_vec(&record).unwrap()).into()
}

/// Identifies the candidate without transferring array data.
fn generation(path: &CheckpointPath, durable: Option<u64>) -> Result<Generation, CheckpointError> {
    let metadata = read_finalized_checkpoint_metadata(path)?;
    let snapshot: Snapshot = read_json(&path.join(SNAPSHOT))?;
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

    Ok((snapshot.step, metadata.initialization_timestamp_nanoseconds(), Sha256::digest(snapshot.bytes()?).into()))
}

/// Rechecks the elected identity when reading the contents so a changed record cannot inherit a previous vote.
fn verify_candidate(
    path: &CheckpointPath,
    generation: &Generation,
    run: &str,
    processes: &MultiprocessingOptions,
) -> Result<StepMetadata, CheckpointError> {
    let snapshot: Snapshot = read_json(&path.join(SNAPSHOT))?;
    let digest: [u8; 32] = Sha256::digest(snapshot.bytes()?).into();
    if snapshot.run != run || digest != generation.2 {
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

    let metadata = read_finalized_checkpoint_metadata(path)?;
    snapshot.verify(path, &metadata, None, Inspection::Full)?;
    let path = path.clone().with_context(&CheckpointOperationContext::detached());
    Ok(StepMetadata::from_persisted_metadata(snapshot.step, path, &metadata))
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::{fs, thread};

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;
    use tempfile::tempdir;

    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::tests::RecordingFileSystem;
    use crate::{
        FixedIntervalPolicy, JsonHandler, LatestN, LocalProcessBarrier, MemoryLimits, ProcessBarrier, PublicationMode,
        StatefulCheckpointable, StatefulHandler,
    };

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;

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
    fn replica(root: &Path, node: &str, step: u64) -> CheckpointPath {
        root.join(node).join("run").join(generation_name(step, "")).into()
    }

    /// A process-specific batch cursor.
    struct Cursor(u8);

    impl StatefulCheckpointable for Cursor {
        fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
            directory.join("cursor").write(&[self.0])
        }

        fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
            self.0 = directory.join("cursor").read()?[0];
            Ok(())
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
        let timeout = Duration::from_secs(5);
        assert_eq!(snapshots(root).with_timeout(timeout).timeout, timeout);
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

        let repeated = SnapshotOptions::new("run", [("a", root.join("a")), ("a", root.join("b"))], 42);
        assert!(matches!(
            MultiTierCheckpointer::new(&durable, context.clone(), options(), repeated),
            Err(CheckpointError::InvalidArgument { message })
                if message == "snapshots require at least two distinct, nonempty node names"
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

        // Only the peer lacks space for the announcement. Its unannounced files count toward capacity.
        limits.capacity = 2 * size;
        let orphan = replica(root, "b", 7);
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
    fn test_multi_tier_checkpointer_save_full_staging_disk() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let mut settings = snapshots(root);
        let full = Arc::new(RecordingFileSystem::default().with_failing_write("state"));
        settings.nodes[0].1 = CheckpointPath::new(full, root.join("a/run"));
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
        settings.nodes[1].1 = CheckpointPath::new(full, root.join("b/run"));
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
        settings.nodes[1].1 = CheckpointPath::new(Arc::new(RecordingFileSystem::default()), root.join("b/run"));
        let mut writer = writer(root, settings);
        let manifest = replica(root, "b", 3).join(SNAPSHOT);
        assert!(matches!(
            writer.save(3, &json!(3), &SaveOptions::new()),
            Err(CheckpointError::Io { path, message }) if path == manifest.to_string()
                && message == "the file system does not support conditional writes"
        ));

        // The primary announced a fully verified snapshot. Failed acknowledgment prevented pruning the older one.
        assert_eq!(writer.recover().unwrap().unwrap().step(), 3);
        fs::remove_dir_all(root.join("a")).unwrap();
        assert_eq!(writer.recover().unwrap().unwrap().step(), 1);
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
    fn test_multi_tier_checkpointer_cancel() {
        #[derive(Debug)]
        struct PausePromotion(LocalProcessBarrier);

        impl ProcessBarrier for PausePromotion {
            fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
                if key.starts_with("write_complete:") && key.ends_with("durable/run/4") {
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
        assert_eq!(writer.wait(), Err(CheckpointError::Cancelled));
        assert!(root.join("durable/run/2").exists());
        assert!(!root.join("durable/run/4").exists());
        assert_eq!(writer.recover().unwrap().unwrap().step(), 4);

        // A failed promotion releases its pin, so the next snapshot can reclaim the cancelled step.
        assert_eq!(writer.save(5, &json!(5), &save), Ok(SaveOutcome::Local));
        assert_eq!(replica(root, "a", 4).exists(), Ok(false));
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
        replica(root, "b", 1).join(SNAPSHOT).copy_to(&staging.join(SNAPSHOT)).unwrap();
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
    fn test_node_usage_read() {
        let root = tempdir().unwrap();
        let directory = CheckpointPath::local(root.path().join("run"));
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
        let directory = CheckpointPath::local(root.path());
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
}
