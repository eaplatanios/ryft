//! Build a checkpoint over several calls or edit a published one.
//!
//! [`Context::begin_save`] starts a new checkpoint. Each [`save`](CheckpointSession::save) can borrow a different
//! value, so you can release one layer before computing the next. Use [`CheckpointSession::save_parameters`] to
//! combine disjoint parameter subtrees in one entry. Only [`CheckpointSession::finalize`] publishes the result.
//!
//! [`Context::begin_edit`] starts from a published checkpoint. Save replacements by name and
//! [remove](CheckpointSession::remove) entries you no longer need. Finalization copies the remaining entries without
//! decoding them. To edit in place, pass the same path twice. Readers that already opened the checkpoint keep using
//! their original generation until they finish. Wait for them before [reclaiming space](Context::cleanup_generations).
//!
//! Every process sharing a primary must make the same changes in the same order. You can correct a rejected name
//! or subtree and try again. After a write fails, abort the session or stop its writers and use
//! [`Context::cleanup_session`]. Dropping a session performs no storage operations.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Debug, Formatter};

use serde::Serialize;
use sha2::{Digest, Sha256};

use ryft_core::filesystems::local::{LOCK_SUFFIX, PENDING_SUFFIX};
use ryft_core::{FileSystemPath, ParameterPath, Parameterized};

use crate::contexts::CheckpointTransferContext;
use crate::generations::{cleanup, publish};
use crate::manifests::sha256_hex;
use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
use crate::parts::ParameterParts;
use crate::paths::{COMMIT_SUCCESS_FILE_NAME, TEMPORARY_DIRECTORY_SUFFIX, checkpoint_name, copy_tree, file_size};
use crate::saving::{timestamp_nanoseconds, validate_checkpointable_name};
use crate::statistics::Scope;
use crate::{
    CheckpointDirectory, CheckpointError, CheckpointOperation, CheckpointableHandler, CheckpointableLoader,
    CheckpointableSaver, Context, MultiprocessingOptions, ParameterHandler, ParameterizedHandler,
    PersistedCheckpointMetadata, PublicationMode, SaveOptions,
};

impl<H> Context<H> {
    /// Starts a staged save at a new destination. Choose a non-empty `attempt_id` shared by all participating writers
    /// and unique to this attempt. [`CheckpointSession::finalize`] makes the checkpoint visible to ordinary loads.
    ///
    /// # Errors
    ///
    /// Returns an error for an existing destination, an invalid name, overwrite mode, inconsistent writers or a
    /// file system that cannot claim the staging directory with a conditional write.
    #[inline]
    pub fn begin_save<'o, P: Into<FileSystemPath>>(
        &self,
        path: P,
        attempt_id: &str,
        options: SaveOptions,
    ) -> Result<CheckpointSession<'o>, CheckpointError> {
        self.begin_session(None, path.into(), attempt_id, options)
    }

    /// Starts an edit from a published checkpoint. Supply a fresh `attempt_id` as for [`Self::begin_save`]. Choose a
    /// new `destination` outside the source for a separate checkpoint. To replace the original atomically, pass the
    /// same path twice. Both forms preserve the source metrics and custom metadata. At finalization, the primary copies
    /// every unchanged entry, so even a small edit can require space for another complete checkpoint.
    ///
    /// Keep the source available until the edit finishes. For in-place edits, [`CheckpointSession::finalize`] fails
    /// if another editor publishes first. Wait for all readers before calling [`Self::cleanup_generations`].
    ///
    /// # Errors
    ///
    /// Propagates errors from opening the source and starting the session, including unsupported conditional writes.
    #[inline]
    pub fn begin_edit<'o, P: Into<FileSystemPath>, Q: Into<FileSystemPath>>(
        &self,
        source: P,
        destination: Q,
        attempt_id: &str,
    ) -> Result<CheckpointSession<'o>, CheckpointError> {
        self.begin_session(Some(source.into()), destination.into(), attempt_id, SaveOptions::new())
    }

    /// Removes only the staging files for `attempt_id`. Stop that attempt's writers first. Other attempts at
    /// `path` may remain active. If setup stopped before the attempt marker was published, cleanup accepts only
    /// an empty staging directory, an empty claim lock file and an optional unfinished marker for this attempt.
    /// An unfinished marker without a lock is also valid for attempts started by older writers.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid path or attempt identifier, a failed collective or a storage failure.
    pub fn cleanup_session<P: Into<FileSystemPath>>(&self, path: P, attempt_id: &str) -> Result<(), CheckpointError> {
        self.measure(CheckpointOperation::Delete, None, |context| {
            let destination = path.into().with_context(context);
            let processes = self.multiprocessing_options();
            agree_plan(processes, &destination, &("cleanup", attempt_id))?;
            let (id, staging) = session_path(&destination, attempt_id)?;
            primary(processes, &staging, "cleanup", || remove_staging(&staging, &id))
        })
    }

    /// Reclaims old and abandoned generations of a published checkpoint. First stop editors and wait
    /// for all readers of that checkpoint, including readers on other processes. For a managed step, use
    /// [`Checkpointer::cleanup_generations`](crate::Checkpointer::cleanup_generations) to wait for tracked loads.
    ///
    /// # Errors
    ///
    /// Returns an error if the current generation cannot be identified, coordination fails or removal fails.
    /// Retry after resolving the failure.
    pub fn cleanup_generations<P: Into<FileSystemPath>>(&self, path: P) -> Result<(), CheckpointError> {
        self.measure(CheckpointOperation::Delete, None, |context| {
            let path = path.into().with_context(context);
            let processes = self.multiprocessing_options();
            processes.synchronize(&format!("generation_readers:{path}"), context.recorder())?;
            primary(processes, &path, "reclaim", || cleanup(&path))
        })
    }

    /// Agrees on a source snapshot before the primary claims storage for the session.
    fn begin_session<'o>(
        &self,
        source: Option<FileSystemPath>,
        destination: FileSystemPath,
        attempt_id: &str,
        mut options: SaveOptions,
    ) -> Result<CheckpointSession<'o>, CheckpointError> {
        self.measure(CheckpointOperation::Save, None, |context| {
            let destination = destination.with_context(context);
            let processes = self.multiprocessing_options();
            let recorder = context.recorder();
            let mode = self
                .publication_mode()
                .unwrap_or_else(|| PublicationMode::for_filesystem(destination.filesystem().as_ref()));
            let in_place = source.as_ref() == Some(&destination);
            let prepared = (|| {
                let (id, staging) = session_path(&destination, attempt_id)?;
                if options.overwrite()
                    || (!in_place
                        && mode == PublicationMode::AtomicRename
                        && !destination.filesystem().supports_atomic_renames())
                {
                    return Err(CheckpointError::InvalidArgument {
                        message: "a staged save requires a supported publication mode without overwrite".to_string(),
                    });
                }

                if !in_place && destination.exists()? {
                    return Err(CheckpointError::ExistingCheckpoint { path: destination.to_string() });
                }

                if !in_place
                    && let Some(path) = &source
                    && path.is_ancestor_of(&destination)?
                {
                    return Err(CheckpointError::InvalidArgument {
                        message: "the edited checkpoint cannot be nested inside its source".to_string(),
                    });
                }

                let source = source.map(|path| Source::open(path.with_context(context), in_place)).transpose()?;

                Ok((id, staging, source))
            })();

            let (id, staging, source) = processes.agree(&format!("session_start:{destination}"), prepared, recorder)?;
            if let Some(source) = &source {
                if let Some(metrics) = source.metadata.metrics() {
                    options = options.with_metrics(metrics.clone());
                }
                options = options.with_custom_metadata(source.metadata.custom_metadata().clone());
            }

            // All writers must validate later changes against the same record. A path alone cannot distinguish two
            // versions of an entry directory or a stale view on one writer.
            let plan = (
                &id,
                mode == PublicationMode::AtomicRename,
                in_place,
                source.as_ref().map(|source| (source.entries.to_string(), source.digest)),
            );

            agree_plan(processes, &destination, &plan)?;

            primary(processes, &destination, "claim", || {
                if staging.exists()? || staging.filesystem().is_symlink(staging.path())? {
                    return Err(CheckpointError::ExistingCheckpoint { path: staging.to_string() });
                }
                staging.create_directory()?;
                staging.join("attempt").compare_and_swap(None, id.as_bytes())?;
                staging.join("manifest").write(b"[]")?;
                Ok(staging.join("data").create_directory()?)
            })?;

            Ok(CheckpointSession {
                destination,
                staging,
                id,
                source,
                mode,
                processes: processes.clone(),
                options,
                start: timestamp_nanoseconds(),
                handlers: BTreeMap::new(),
                parts: BTreeMap::new(),
                removed: BTreeSet::new(),
                manifest: Vec::new(),
                state: SessionState::Open,
                measurement: recorder.session(),
            })
        })
    }
}

/// One unpublished checkpoint. The session borrows the handlers until publication so their finalization hooks can
/// run at the published paths. Each value only needs to live for the call that saves it.
///
/// Use a fresh attempt identifier for each session. The identifier chooses a private staging directory and lets
/// [`Context::cleanup_session`] remove just this attempt after a crash. If a name or subtree fails validation before
/// storage is reserved, you can retry. Once a write starts, a failure prevents publication because the entry may be
/// incomplete.
#[must_use = "call finalize to publish the checkpoint or abort to discard staged data"]
pub struct CheckpointSession<'o> {
    /// Logical checkpoint path with this operation's memory limits and statistics.
    destination: FileSystemPath,

    /// Private sibling containing the manifest, complete entries and individual parameter subtrees.
    staging: FileSystemPath,

    /// Digest of the destination name and attempt identifier.
    id: String,

    /// Source snapshot, present only for edits.
    source: Option<Source>,

    /// How to publish a new destination. In-place edits retain the original publication mode.
    mode: PublicationMode,

    /// Writer roles and collectives shared with the handlers.
    processes: MultiprocessingOptions,

    /// Checkpoint metrics and custom metadata.
    options: SaveOptions,

    /// Start time of this attempt in nanoseconds since the Unix epoch.
    start: u64,

    /// Handlers for new entries and replacements.
    handlers: BTreeMap<String, &'o dyn CheckpointableHandler>,

    /// Subtrees to assemble before publication, grouped by entry.
    parts: BTreeMap<String, ParameterParts<'o>>,

    /// Entries omitted from the source.
    removed: BTreeSet<String>,

    /// Ordered record of changes acknowledged by every writer.
    manifest: Vec<Contribution>,

    /// Only an open session can accept contributions or publish.
    state: SessionState,

    /// Holds one measurement across all calls, including readback and publication.
    measurement: Option<Scope>,
}

impl<'o> CheckpointSession<'o> {
    /// Reads a completed [`Self::save`] before publication. This does not run a finalization hook.
    ///
    /// # Errors
    ///
    /// Returns an error if the session is inactive, the entry is incomplete or the handler cannot load it.
    pub fn load<Input, H: CheckpointableLoader<Input>>(
        &self,
        name: &str,
        handler: &H,
        input: Input,
    ) -> Result<H::Output, CheckpointError> {
        self.require_open()?;
        if !self.handlers.contains_key(name) || self.parts.contains_key(name) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("no complete entry `{name}` in this session"),
            });
        }
        handler.load(&self.staging.join("data").join(name), input)
    }

    /// Reads a completed [`Self::save_parameters`] contribution using its original, unprefixed structure.
    ///
    /// # Errors
    ///
    /// Returns an error if the session is inactive, the subtree is absent or the handler cannot load it.
    pub fn load_parameters<Input, H: CheckpointableLoader<Input>>(
        &self,
        name: &str,
        prefix: &ParameterPath,
        handler: &H,
        input: Input,
    ) -> Result<H::Output, CheckpointError> {
        self.require_open()?;
        let directory = self.parts.get(name).and_then(|parts| parts.directory(prefix)).ok_or_else(|| {
            CheckpointError::InvalidArgument { message: format!("no subtree `{prefix}` for `{name}` in this session") }
        })?;
        handler.load(directory, input)
    }

    /// Saves a complete entry. In an edit this replaces the entry of the same name, if present.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid or repeated name, an inactive session or a failure on any writer.
    pub fn save<H: CheckpointableSaver<T>, T: ?Sized>(
        &mut self,
        name: &str,
        handler: &'o H,
        value: &T,
    ) -> Result<(), CheckpointError> {
        let contribution = self.prepare_change(name, Change::Save { handler: handler.name(), inventory: None })?;
        let directory = self.staging.join("data").join(name);
        self.write(contribution, handler, &directory, |processes| handler.save(&directory, value, processes))
    }

    /// Saves one subtree under `prefix` in `name`. For example, saving a vector at `$.0` contributes `$.0[0]`,
    /// `$.0[1]` and so on. Every subtree of this entry must use the same format and a disjoint prefix. The subtrees
    /// use the final parameter paths for layout settings, including chunk shapes. Together they replace the whole
    /// entry in an edit. Unspecified parameters from that entry are omitted.
    ///
    /// Each call writes its subtree to staging. During [finalization](Self::finalize) the primary streams those arrays
    /// into the final format, so the staged and assembled files coexist until publication.
    ///
    /// # Errors
    ///
    /// Returns an error for overlapping paths, ambiguous array names, incompatible formats or any [`Self::save`] error.
    pub fn save_parameters<H: ParameterHandler, T: Parameterized<H::Parameter>>(
        &mut self,
        name: &str,
        prefix: ParameterPath,
        handler: &'o ParameterizedHandler<H>,
        value: &T,
    ) -> Result<(), CheckpointError> {
        let contribution = self.prepare_change(name, Change::Subtree(prefix.clone()))?;
        agree_plan(&self.processes, &self.staging, &handler.format().distributed_write_key())?;
        let directory = self.staging.join("parts").join(self.manifest.len().to_string());
        let format = handler.format().for_subtree(&prefix);

        // A rejected first subtree must not reserve the entry or its layout.
        let mut first = ParameterParts::new(handler.format());
        self.parts.get_mut(name).unwrap_or(&mut first).add(
            prefix,
            handler.format(),
            directory.clone(),
            value,
            &self.processes,
        )?;
        self.parts.entry(name.to_string()).or_insert(first);
        self.write(contribution, handler, &directory, |processes| {
            handler.save_with_format(&directory, value, processes, format.as_deref().unwrap_or(handler.format()))
        })
    }

    /// Omits an entry from the edited checkpoint. The source stays intact until publication.
    ///
    /// # Errors
    ///
    /// Returns an error when the source lacks this name, a prior change already used it or the session is inactive.
    /// [`Self::finalize`] rejects an empty result. Use [`Context::delete`] to remove the entire checkpoint.
    pub fn remove(&mut self, name: &str) -> Result<(), CheckpointError> {
        let contribution = self.prepare_change(name, Change::Remove)?;
        self.state = SessionState::Failed;
        self.removed.insert(name.to_string());
        self.complete_change(contribution)
    }

    /// Publishes all contributions together. The primary checks the names and sizes of each complete entry's files,
    /// assembles parameter subtrees and runs finalization hooks after publication. The check does not detect changes
    /// that preserve file sizes. After this call the session is closed, even on error.
    ///
    /// # Errors
    ///
    /// Returns an error if any contribution is missing, the result is empty, another writer won publication or a
    /// storage operation or hook failed. A failed hook leaves the checkpoint published. After an interrupted publish,
    /// reopen the destination to check which generation is current before reclaiming storage. If coordination or
    /// cleanup failed, stop all writers for this attempt and call [`Context::cleanup_session`] with the same
    /// destination and attempt identifier.
    pub fn finalize(&mut self) -> Result<(), CheckpointError> {
        self.require_open()?;
        self.state = SessionState::Closed;
        let measurement = self.measurement.take();

        agree_plan(&self.processes, &self.staging, &"finalize")?;
        let context = self.destination.context();
        self.processes.agree(
            &format!("session_commit:{}", self.staging),
            context.begin_commit().map_err(CheckpointError::from),
            context.recorder(),
        )?;

        primary(&self.processes, &self.staging, "publish", || {
            let result = self.publish();
            let cleanup = remove_staging(&self.staging, &self.id);
            match result {
                Ok(()) => cleanup,
                Err(error) => Err(error.with_recovery(cleanup)),
            }
        })?;

        if let Some(measurement) = measurement {
            measurement.finish(false);
        }

        Ok(())
    }

    /// Discards the unpublished attempt, including partial writes from a failed contribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the session is closed or coordination or cleanup fails. After a lost peer, stop all
    /// writers for this attempt and call [`Context::cleanup_session`] with a fresh coordination context.
    pub fn abort(&mut self) -> Result<(), CheckpointError> {
        if self.state == SessionState::Closed {
            return Err(CheckpointError::InvalidArgument { message: "the session is closed".to_string() });
        }

        self.state = SessionState::Closed;
        let measurement = self.measurement.take();

        agree_plan(&self.processes, &self.staging, &"abort")?;
        primary(&self.processes, &self.staging, "abort", || remove_staging(&self.staging, &self.id))?;

        if let Some(measurement) = measurement {
            measurement.finish(true);
        }

        Ok(())
    }

    /// Rejects changes and reads after failure or publication.
    fn require_open(&self) -> Result<(), CheckpointError> {
        if self.state != SessionState::Open {
            return Err(CheckpointError::InvalidArgument { message: "the session is no longer open".to_string() });
        }
        Ok(())
    }

    /// Checks the plan before any writer enters a handler, which may perform collectives of its own.
    fn prepare_change(&self, name: &str, change: Change) -> Result<Contribution, CheckpointError> {
        self.require_open()?;
        agree_plan(&self.processes, &self.staging, &(name, &change))?;
        validate_checkpointable_name(name)?;

        let original = self.source.as_ref().map(|source| source.metadata.checkpointable_handlers());
        if matches!(change, Change::Remove) && original.is_none_or(|entries| !entries.contains_key(name)) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("cannot remove absent checkpointable `{name}`"),
            });
        }

        let folded = name.to_lowercase();
        let collision = self
            .handlers
            .keys()
            .chain(&self.removed)
            .chain(original.into_iter().flat_map(|map| map.keys()))
            .any(|key| key != name && key.to_lowercase() == folded);
        if collision
            || self.removed.contains(name)
            || (self.handlers.contains_key(name)
                && (!matches!(change, Change::Subtree(_)) || !self.parts.contains_key(name)))
        {
            return Err(CheckpointError::InvalidArgument {
                message: format!("checkpointable `{name}` conflicts with another entry"),
            });
        }

        Ok(Contribution { name: name.to_string(), change })
    }

    /// Writes one contribution and makes it readable once all writers have finished and the primary recorded it.
    fn write(
        &mut self,
        contribution: Contribution,
        handler: &'o dyn CheckpointableHandler,
        directory: &FileSystemPath,
        save: impl FnOnce(&MultiprocessingOptions) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        let name = &contribution.name;
        self.state = SessionState::Failed;
        primary(&self.processes, directory, "create", || {
            if !self.handlers.contains_key(name) {
                // Reserve the final directory even for subtrees. The file system can treat distinct Unicode spellings
                // as the same name, so checking the Rust strings alone cannot prevent an overwrite.
                let entry = self.staging.join("data").join(name);
                if entry.exists()? || entry.filesystem().is_symlink(entry.path())? {
                    return Err(CheckpointError::InvalidArgument {
                        message: format!("checkpointable `{name}` conflicts with another entry"),
                    });
                }
                entry.create_directory()?;
            }

            if self.parts.contains_key(name) {
                directory.create_directory()?;
            }

            Ok(())
        })?;

        let result = save(&self.processes);
        self.processes
            .agree(&format!("session_write:{directory}"), result, directory.context().recorder())?;
        self.handlers.insert(name.clone(), handler);
        self.complete_change(contribution)
    }

    /// Replaces the manifest atomically so an interrupted update leaves the previous contributions intact.
    fn complete_change(&mut self, contribution: Contribution) -> Result<(), CheckpointError> {
        self.manifest.push(contribution);
        primary(&self.processes, &self.staging, "record", || {
            let contribution = self.manifest.last_mut().unwrap();
            if let Change::Save { inventory, .. } = &mut contribution.change {
                *inventory = Some(entry_inventory(&self.staging.join("data").join(&contribution.name))?);
            }

            let previous = serde_json::to_vec(&self.manifest[..self.manifest.len() - 1]).unwrap();
            let current = serde_json::to_vec(&self.manifest).unwrap();
            Ok(self.staging.join("manifest").compare_and_swap(Some(&previous), &current)?)
        })?;
        self.state = SessionState::Open;
        Ok(())
    }

    /// Assembles subtrees, copies untouched entries and publishes one complete directory before invoking any hook.
    fn publish(&self) -> Result<(), CheckpointError> {
        let data = self.staging.join("data");
        if self.staging.join("manifest").read()? != serde_json::to_vec(&self.manifest).unwrap() {
            return Err(CheckpointError::InvalidArgument {
                message: "the session manifest no longer matches its contributions".to_string(),
            });
        }

        for contribution in &self.manifest {
            if let Change::Save { inventory: Some(expected), .. } = contribution.change
                && entry_inventory(&data.join(&contribution.name))? != expected
            {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("the files of staged entry `{}` changed after saving", contribution.name),
                });
            }
        }

        for (name, parts) in &self.parts {
            parts.assemble(&data.join(name))?;
        }

        let mut names = self
            .handlers
            .iter()
            .map(|(name, handler)| (name.clone(), handler.name()))
            .collect::<BTreeMap<_, _>>();

        if let Some(source) = &self.source {
            for (name, handler) in source.metadata.checkpointable_handlers() {
                if !names.contains_key(name) && !self.removed.contains(name) {
                    copy_tree(&source.entries.join(name), &data.join(name))?;
                    names.insert(name.clone(), handler.clone());
                }
            }
        }

        if names.is_empty() {
            return Err(CheckpointError::InvalidArgument {
                message: "cannot publish an empty checkpoint. Use `Context::delete` to remove it".to_string(),
            });
        }

        for name in names.keys() {
            if !data.join(name).is_directory()? {
                return Err(CheckpointError::InvalidArgument { message: format!("missing staged entry `{name}`") });
            }
        }

        let metadata = PersistedCheckpointMetadata::new(names, self.start)
            .with_metrics(self.options.metrics().cloned())
            .with_custom_metadata(self.options.custom_metadata().clone());
        let destination = &self.destination;
        let entries = destination.context().recorder().publication(|| {
            if let Some(source) = &self.source
                && let Some(expected) = &source.expected
            {
                let metadata = if source.metadata.commit_timestamp_nanoseconds().is_some() {
                    metadata.with_commit_timestamp_nanoseconds(timestamp_nanoseconds())
                } else {
                    metadata
                };

                return publish(destination, Some(expected), metadata, &data, &self.id);
            }

            if destination.exists()? || destination.filesystem().is_symlink(destination.path())? {
                return Err(CheckpointError::ExistingCheckpoint { path: destination.to_string() });
            }

            match self.mode {
                PublicationMode::AtomicRename => {
                    metadata.with_commit_timestamp_nanoseconds(timestamp_nanoseconds()).write(&data)?;
                    data.rename(destination)?;
                    Ok(destination.clone())
                }
                PublicationMode::CommitFile => {
                    let entries = publish(destination, None, metadata, &data, &self.id)?;
                    destination.join(COMMIT_SUCCESS_FILE_NAME).compare_and_swap(None, &[])?;
                    Ok(entries)
                }
            }
        })?;

        let mut result = Ok(());
        for (name, handler) in &self.handlers {
            result = result.and(handler.finalize(&entries.join(name)));
        }
        result
    }
}

impl Debug for CheckpointSession<'_> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CheckpointSession")
            .field("destination", &self.destination)
            .field("staging", &self.staging)
            .field("state", &self.state)
            .field("contributions", &self.manifest.len())
            .finish_non_exhaustive()
    }
}

/// Captures both the logical record and its exact bytes for conditional replacement.
struct Source {
    /// Directory selected by the source record.
    entries: FileSystemPath,

    /// Original handler names and metadata.
    metadata: PersistedCheckpointMetadata,

    /// Digest of the record each writer read, including its entry names and generation.
    digest: [u8; 32],

    /// Expected contents of the pointer for in-place edits only.
    expected: Option<Vec<u8>>,
}

impl Source {
    /// Reads the exact file bytes, including any insignificant whitespace, for a later comparison under the lock.
    fn open(path: FileSystemPath, in_place: bool) -> Result<Self, CheckpointError> {
        let record = path.join(CHECKPOINT_METADATA_FILE_NAME);
        if path.has_temporary_suffix() || !path.is_directory()? || !record.exists()? {
            return Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() });
        }

        let bytes = record.read()?;
        let metadata = serde_json::from_slice::<PersistedCheckpointMetadata>(&bytes);
        if !metadata.as_ref().is_ok_and(|metadata| metadata.commit_timestamp_nanoseconds().is_some())
            && !path.join(COMMIT_SUCCESS_FILE_NAME).exists()?
        {
            return Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() });
        }

        let metadata = metadata
            .map_err(|error| CheckpointError::InvalidFile { path: record.to_string(), message: error.to_string() })?;
        Ok(Self {
            entries: metadata.entry_directory(&path)?,
            metadata,
            digest: Sha256::digest(&bytes).into(),
            expected: in_place.then_some(bytes),
        })
    }
}

/// An interrupted or failed write can leave incomplete files. Never resume publication after such a failure.
#[derive(Debug, PartialEq, Eq)]
enum SessionState {
    /// Ready for another contribution.
    Open,

    /// A write started and has yet to complete successfully. Only abort remains safe.
    Failed,

    /// Publication or cleanup has started. The session cannot be reused.
    Closed,
}

/// The order in the manifest also determines the directory number of each parameter part.
#[derive(Serialize)]
struct Contribution {
    /// Entry added, replaced or removed.
    name: String,

    /// Operation accepted by every writer.
    change: Change,
}

/// The operation determines which files the primary must verify before publication.
#[derive(Serialize)]
enum Change {
    /// A whole entry. The primary records a digest of the file names and sizes after the handler returns.
    Save { handler: String, inventory: Option<[u8; 32]> },

    /// A parameter subtree. Assembly checks its arrays and prepends this prefix to their paths.
    Subtree(ParameterPath),

    /// An existing entry to omit when copying the source.
    Remove,
}

/// Checks a handler's entire directory without reading array contents. Sorted listings give the same traversal order on
/// every pass. Include empty directories because a handler may use them to represent state.
fn entry_inventory(directory: &FileSystemPath) -> Result<[u8; 32], CheckpointError> {
    let mut digest = Sha256::new();
    let mut pending = vec![(directory.clone(), None)];
    while let Some((path, size)) = pending.pop() {
        path.context().validate_not_canceled()?;
        if path.filesystem().is_symlink(path.path())? {
            return Err(CheckpointError::InvalidArgument {
                message: format!("staged entry contains a symbolic link at `{path}`"),
            });
        }

        // A path component cannot contain a null byte. Separate the path from the kind and size encoded with a fixed
        // width.
        digest.update(path.path().strip_prefix(directory.path()).unwrap().as_os_str().as_encoded_bytes());
        digest.update([0]);
        if let Some(size) = file_size(&path, size)? {
            digest.update([0]);
            digest.update(size.to_le_bytes());
        } else {
            digest.update([1]);
            for entry in path.entries()? {
                pending.push((path.join(entry.name()), entry.size()));
            }
        }
    }

    Ok(digest.finalize().into())
}

/// Derives one sibling name without embedding untrusted path components from an attempt identifier.
fn session_path(destination: &FileSystemPath, attempt_id: &str) -> Result<(String, FileSystemPath), CheckpointError> {
    let name = checkpoint_name(destination)?;
    if attempt_id.is_empty() || destination.has_temporary_suffix() {
        return Err(CheckpointError::InvalidArgument {
            message: "a session needs a non-empty attempt identifier and a non-temporary destination".to_string(),
        });
    }
    let id = sha256_hex(&Sha256::digest(format!("{name}\0{attempt_id}")).into());
    let staging = destination.parent().unwrap().join(format!(".ryft-session-{id}{TEMPORARY_DIRECTORY_SUFFIX}"));
    Ok((id, staging))
}

/// Removes a stopped attempt. Before the claim completes, only the lock and unfinished marker can exist.
fn remove_staging(staging: &FileSystemPath, id: &str) -> Result<(), CheckpointError> {
    let filesystem = staging.filesystem();
    if !staging.exists()? {
        return Ok(());
    }

    let marker = staging.join("attempt");

    let owned = if filesystem.is_symlink(staging.path())? || !staging.is_directory()? {
        false
    } else if marker.exists()? {
        !filesystem.is_symlink(marker.path())? && marker.read()? == id.as_bytes()
    } else {
        // Listings are sorted. The optional lock sorts before the pending marker.
        let entries = staging.entries()?;
        let remaining = match entries.as_slice() {
            [lock, rest @ ..]
                if lock.name() == format!("attempt{LOCK_SUFFIX}")
                    && lock.size() == Some(0)
                    && !filesystem.is_symlink(staging.join(lock.name()).path())? =>
            {
                rest
            }
            entries => entries,
        };
        match remaining {
            [] => true,
            [entry] if entry.name() == format!("attempt{PENDING_SUFFIX}") => {
                let pending = staging.join(entry.name());
                !filesystem.is_symlink(pending.path())?
                    && !pending.is_directory()?
                    && pending.size()? <= id.len() as u64
                    && id.as_bytes().starts_with(&pending.read()?)
            }
            _ => false,
        }
    };

    if !owned {
        return Err(CheckpointError::InvalidArgument {
            message: format!("the directory `{staging}` does not belong to this attempt"),
        });
    }

    // A recursive delete can remove the marker first, leaving files that no retry can safely identify. Keep the marker
    // until it is the only remaining child, including on stores that delete keys concurrently.
    for entry in staging.entries()? {
        if entry.name() != "attempt" {
            staging.join(entry.name()).remove()?;
        }
    }

    Ok(staging.remove()?)
}

/// All changes use the same round key so disagreement about the next action fails before a collective handler runs.
fn agree_plan(
    processes: &MultiprocessingOptions,
    path: &FileSystemPath,
    plan: &impl Serialize,
) -> Result<(), CheckpointError> {
    if processes.is_shared() {
        let bytes = serde_json::to_vec(plan).unwrap();
        let plans = processes.exchange(&format!("session_plan:{path}"), &bytes, path.context().recorder())?;
        if plans.iter().any(|other| other != &bytes) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("writers disagree on the next session action at `{path}`"),
            });
        }
    }
    Ok(())
}

/// Runs a storage operation on the primary and propagates its result to all writers.
fn primary(
    processes: &MultiprocessingOptions,
    path: &FileSystemPath,
    phase: &str,
    run: impl FnOnce() -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let result = if processes.is_primary() { run() } else { Ok(()) };
    processes.agree(&format!("session_{phase}:{path}"), result, path.context().recorder())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::{TryRecvError, channel};
    use std::thread;
    use std::time::Duration;

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;

    use ryft_core::{Array, ArrayType, DataType, FileSystemError, LocalFileSystem};

    #[cfg(feature = "zarr")]
    use ryft_core::MemoryLimits;
    #[cfg(feature = "object-store")]
    use ryft_core::ObjectStoreFileSystem;

    use crate::contexts::tests::test_context;
    use crate::metadata::PARAMETERIZED_METADATA_FILE_NAME;
    use crate::tests::RecordingFileSystem;
    use crate::{CheckpointOutcome, JsonHandler, LocalProcessBarrier, StepNameFormat, load_checkpointable};

    #[cfg(feature = "zarr")]
    use crate::{HostArrayHandler, ZarrFormat};

    use super::*;

    #[test]
    fn test_context_begin_save() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::without_handler();
        let session = context.begin_save(&path, "attempt", SaveOptions::new()).unwrap();
        assert!(!path.exists().unwrap());
        assert!(matches!(
            context.begin_save(&path, "attempt", SaveOptions::new()),
            Err(CheckpointError::ExistingCheckpoint { path }) if path == session.staging.to_string(),
        ));
        assert!(matches!(
            context.begin_save(&path, "", SaveOptions::new()),
            Err(CheckpointError::InvalidArgument { message })
                if message == "a session needs a non-empty attempt identifier and a non-temporary destination",
        ));
        assert!(matches!(
            context.begin_save(&path, "other", SaveOptions::new().with_overwrite(true)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "a staged save requires a supported publication mode without overwrite",
        ));
    }

    #[test]
    fn test_context_begin_edit() {
        let root = tempfile::tempdir().unwrap();
        let source = FileSystemPath::local(root.path().join("1"));
        let destination = FileSystemPath::local(root.path().join("2"));
        let context = Context::new(JsonHandler::default());
        let options = SaveOptions::new()
            .with_custom_metadata(json!("v1"))
            .with_metrics(BTreeMap::from([("loss".to_string(), 0.25)]));
        context.save(&source, &json!(42), &options).unwrap();

        // A direct copy preserves non-canonical JSON and files unknown to the handler.
        let entry = source.join("state");
        entry.join(context.handler().filename()).write(b"  42\n").unwrap();
        entry.join("extra").write(b"unchanged").unwrap();
        let mut edit = context.begin_edit(&source, &destination, "copy").unwrap();
        edit.save("config", context.handler(), &json!(true)).unwrap();
        assert_eq!(edit.finalize(), Ok(()));
        assert_eq!(destination.join("state/extra").read().unwrap(), b"unchanged");
        assert_eq!(destination.join("state").join(context.handler().filename()).read().unwrap(), b"  42\n");
        assert!(!source.join("config").exists().unwrap());

        let metadata = PersistedCheckpointMetadata::read(&destination).unwrap();
        assert_eq!(metadata.metric("loss"), Some(0.25));
        assert_eq!(metadata.custom_metadata(), &json!("v1"));
    }

    #[test]
    fn test_context_begin_edit_nested_destination() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::default());
        let source = FileSystemPath::local(root.path().join("source"));
        context.save(&source, &json!(1), &SaveOptions::new()).unwrap();
        let before = source.list().unwrap();

        // A second local handle and a different spelling still point inside the published checkpoint.
        let nested = FileSystemPath::new(Arc::new(LocalFileSystem), root.path().join("source/../source/new/child"));
        assert!(matches!(
            context.begin_edit(&source, &nested, "nested"),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the edited checkpoint cannot be nested inside its source",
        ));
        assert_eq!(source.list(), Ok(before));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_begin_edit_nested_object_prefix() {
        let store = Arc::new(InMemory::new());
        let source = FileSystemPath::new(Arc::new(ObjectStoreFileSystem::new(store.clone()).unwrap()), "run/1");
        let nested = ObjectStoreFileSystem::new(store).unwrap().with_prefix("run").unwrap();
        let destination = FileSystemPath::new(Arc::new(nested), "./1/child");
        let context = Context::new(JsonHandler::default());
        context.save(&source, &json!(1), &SaveOptions::new()).unwrap();
        assert!(matches!(
            context.begin_edit(&source, destination, "nested"),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the edited checkpoint cannot be nested inside its source",
        ));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_begin_edit_nested_object_clients() {
        let store = Arc::new(InMemory::new());
        let first = ObjectStoreFileSystem::new(store.clone()).unwrap().with_storage_id("models");
        let second = ObjectStoreFileSystem::new(Arc::new(store))
            .unwrap()
            .with_storage_id("models")
            .with_prefix("run/1")
            .unwrap();
        let source = FileSystemPath::new(Arc::new(first), "run/1");
        let destination = FileSystemPath::new(Arc::new(second), "child");
        let context = Context::new(JsonHandler::default());
        context.save(&source, &json!(1), &SaveOptions::new()).unwrap();
        assert!(matches!(
            context.begin_edit(&source, &destination, "nested"),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the edited checkpoint cannot be nested inside its source",
        ));
        assert_eq!(destination.exists(), Ok(false));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_begin_edit_different_source_records() {
        let root = tempfile::tempdir().unwrap();
        let destination = FileSystemPath::local(root.path().join("copy"));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let destination = destination.clone();
                scope.spawn(move || {
                    // Each writer sees the same logical source directory but a different set of entries.
                    let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
                    let source = FileSystemPath::new(Arc::new(store), "source");
                    let handlers = BTreeMap::from([(format!("state{index}"), "JsonHandler".to_string())]);
                    PersistedCheckpointMetadata::new(handlers, 1)
                        .with_commit_timestamp_nanoseconds(2)
                        .write(&source)
                        .unwrap();

                    let context = Context::without_handler().with_multiprocessing_options(processes);
                    assert_eq!(
                        context.begin_edit(source, &destination, "copy").unwrap_err(),
                        CheckpointError::InvalidArgument {
                            message: format!("writers disagree on the next session action at `{destination}`"),
                        },
                    );
                });
            }
        });
        assert_eq!(destination.parent().unwrap().list(), Ok(Vec::new()));
    }

    #[test]
    fn test_context_begin_edit_conflict() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let mut first = context.begin_edit(&path, root.path().join("./1"), "first").unwrap();
        let mut second = context.begin_edit(&path, &path, "second").unwrap();
        first.save("state", context.handler(), &json!(2)).unwrap();
        second.save("state", context.handler(), &json!(3)).unwrap();

        assert_eq!(context.load(&path, ()), Ok(json!(1)));
        assert_eq!(first.finalize(), Ok(()));
        assert_eq!(
            second.finalize(),
            Err(CheckpointError::FileSystem(FileSystemError::Conflict {
                path: path.join(CHECKPOINT_METADATA_FILE_NAME).display().to_string(),
            })),
        );
        assert_eq!(Context::new(JsonHandler::default()).load(&path, ()), Ok(json!(2)));
    }

    #[test]
    fn test_context_begin_edit_interrupted_publication() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let mut edit = context.begin_edit(&path, &path, "interrupted").unwrap();
        edit.save("state", context.handler(), &json!(2)).unwrap();

        // Block replacement of the record after the new files have moved into their generation.
        let pending = path.join(format!("{CHECKPOINT_METADATA_FILE_NAME}{PENDING_SUFFIX}"));
        pending.create_directory().unwrap();
        assert!(matches!(
            edit.finalize(),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == pending.to_string(),
        ));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));

        assert_eq!(context.cleanup_generations(&path), Ok(()));
        assert_eq!(pending.is_directory(), Ok(true));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
    }

    #[test]
    fn test_context_begin_edit_unsupported() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::new(Arc::new(RecordingFileSystem::default()), root.path().join("1"));
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let (_, staging) = session_path(&path, "attempt").unwrap();
        assert_eq!(
            context.begin_edit(&path, &path, "attempt").unwrap_err(),
            CheckpointError::FileSystem(FileSystemError::Unsupported {
                path: staging.join("attempt").to_string(),
                message: "the file system does not support conditional writes".to_string(),
            }),
        );
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
    }

    #[test]
    fn test_context_cleanup_session() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::new(JsonHandler::default());
        let mut stale = context.begin_save(&path, "../first", SaveOptions::new()).unwrap();
        stale.save("state", context.handler(), &json!(1)).unwrap();
        let abandoned = stale.staging.clone();

        // Simulate a stopped writer that left its files behind without calling abort.
        drop(stale);

        let mut active = context.begin_save(&path, "second", SaveOptions::new()).unwrap();
        active.save("state", context.handler(), &json!(2)).unwrap();

        assert_eq!(context.cleanup_session(&path, "../first"), Ok(()));
        assert!(!abandoned.exists().unwrap());
        assert_eq!(active.finalize(), Ok(()));
        assert_eq!(context.load(&path, ()), Ok(json!(2)));
    }

    #[test]
    fn test_context_cleanup_session_interrupted_claim() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::without_handler();
        let (id, staging) = session_path(&path, "first").unwrap();

        // Setup can stop before the conditional write starts or while its temporary file is being written.
        staging.create_directory().unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));
        staging.create_directory().unwrap();
        staging.join(format!("attempt{PENDING_SUFFIX}")).write(&id.as_bytes()[..8]).unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));

        // Without a complete claim, another file must never be mistaken for abandoned session data.
        staging.create_directory().unwrap();
        staging.join("other").write(b"keep").unwrap();
        assert!(matches!(
            context.cleanup_session(&path, "first"),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("the directory `{staging}` does not belong to this attempt"),
        ));

        staging.join("attempt").write(b"another writer").unwrap();
        assert!(matches!(
            context.cleanup_session(&path, "first"),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("the directory `{staging}` does not belong to this attempt"),
        ));
        assert_eq!(staging.join("other").read(), Ok(b"keep".to_vec()));
    }

    #[test]
    fn test_context_cleanup_session_claim_lock() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::without_handler();
        let (id, staging) = session_path(&path, "first").unwrap();
        let lock = staging.join("attempt.ryft-lock");
        let pending = staging.join("attempt.ryft-pending");
        let invalid = Err(CheckpointError::InvalidArgument {
            message: format!("the directory `{staging}` does not belong to this attempt"),
        });

        // A stopped writer can leave only its lock, or the lock and part of the claim.
        staging.create_directory().unwrap();
        lock.write(&[]).unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));

        staging.create_directory().unwrap();
        lock.write(&[]).unwrap();
        pending.write(&id.as_bytes()[..8]).unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));

        // The lock alone cannot establish ownership of arbitrary staging data.
        staging.create_directory().unwrap();
        lock.write(&[]).unwrap();
        pending.write(b"wrong").unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), invalid);
        assert_eq!(pending.read(), Ok(b"wrong".to_vec()));
        pending.remove().unwrap();
        lock.write(b"keep").unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), invalid);
        assert_eq!(lock.read(), Ok(b"keep".to_vec()));
        lock.remove().unwrap();
        lock.create_directory().unwrap();
        assert_eq!(context.cleanup_session(&path, "first"), invalid);
        assert_eq!(lock.is_directory(), Ok(true));
    }

    #[cfg(unix)]
    #[test]
    fn test_context_cleanup_session_claim_lock_symlink() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::without_handler();
        let (_, staging) = session_path(&path, "first").unwrap();
        staging.create_directory().unwrap();
        let lock = staging.join("attempt.ryft-lock");
        let other = FileSystemPath::local(root.path().join("other"));
        other.write(&[]).unwrap();
        symlink(other.path(), lock.path()).unwrap();
        assert_eq!(
            context.cleanup_session(&path, "first"),
            Err(CheckpointError::InvalidArgument {
                message: format!("the directory `{staging}` does not belong to this attempt"),
            })
        );
        assert_eq!(lock.exists(), Ok(true));
        assert_eq!(other.exists(), Ok(true));
    }

    #[test]
    fn test_context_cleanup_session_interrupted_removal() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(&path, "first", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();
        let staging = session.staging.clone();
        let marker = staging.join("attempt");
        let id = marker.read().unwrap();

        // Stop all writers before interrupting cleanup partway through removing the data directory.
        drop(session);

        let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("data"));
        let interrupted = FileSystemPath::new(filesystem, path.path());
        assert_eq!(
            context.cleanup_session(&interrupted, "first"),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: staging.join("data").to_string(),
                message: "interrupted removal".to_string(),
            })),
        );
        assert_eq!(staging.join("data/state").exists(), Ok(false));
        assert_eq!(marker.read(), Ok(id));

        assert_eq!(context.cleanup_session(&path, "first"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));
    }

    #[test]
    fn test_context_cleanup_generations() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let mut edit = context.begin_edit(&path, &path, "replace").unwrap();
        edit.save("state", context.handler(), &json!(2)).unwrap();
        edit.finalize().unwrap();
        assert_eq!(context.handler().load(&path.join("state"), ()), Ok(json!(1)));

        assert_eq!(context.cleanup_generations(&path), Ok(()));
        assert!(!path.join("state").exists().unwrap());
        assert_eq!(context.load(&path, ()), Ok(json!(2)));
    }

    #[test]
    fn test_checkpoint_session_load() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(root.path().join("1"), "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();

        assert_eq!(session.load("state", context.handler(), ()), Ok(json!(1)));
        assert_eq!(
            session.load("other", context.handler(), ()),
            Err(CheckpointError::InvalidArgument { message: "no complete entry `other` in this session".to_string() }),
        );
    }

    #[test]
    fn test_checkpoint_session_load_parameters() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let mut session = context.begin_save(root.path().join("1"), "one", SaveOptions::new()).unwrap();
        let prefix = ParameterPath::root().index(2);
        let array = Array::scalar(5u8).unwrap();
        session.save_parameters("model", prefix.clone(), context.handler(), &array).unwrap();

        let scalar = ArrayType::scalar(DataType::U8);
        assert_eq!(
            session.load_parameters("model", &ParameterPath::root(), context.handler(), scalar.clone()),
            Err(CheckpointError::InvalidArgument { message: "no subtree `$` for `model` in this session".to_string() }),
        );
        assert_eq!(session.load_parameters("model", &prefix, context.handler(), scalar), Ok(array));
    }

    #[test]
    fn test_checkpoint_session_save() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let (sender, receiver) = channel();
        let context =
            Context::new(JsonHandler::default()).with_statistics_reporter(move |report| sender.send(report).unwrap());
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();

        assert_eq!(session.save("state", context.handler(), &json!(1)), Ok(()));
        assert_eq!(session.save("config", context.handler(), &json!(2)), Ok(()));
        assert_eq!(receiver.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(session.finalize(), Ok(()));

        let report = receiver.try_recv().unwrap();
        assert_eq!(report.operation(), CheckpointOperation::Save);
        assert_eq!(report.outcome(), CheckpointOutcome::Completed);

        // The claim and empty manifest, two entries and their manifest updates, then the final record.
        assert_eq!(report.write_requests(), 7);
        assert_eq!(receiver.try_recv(), Err(TryRecvError::Empty));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
        assert_eq!(load_checkpointable(&path, "config", context.handler(), ()), Ok(json!(2)));
    }

    #[test]
    fn test_checkpoint_session_save_collision() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();
        assert!(matches!(
            session.save("State", context.handler(), &json!(2)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "checkpointable `State` conflicts with another entry",
        ));

        assert_eq!(session.load("state", context.handler(), ()), Ok(json!(1)));
        assert_eq!(session.save("config", context.handler(), &json!(2)), Ok(()));
        assert_eq!(session.finalize(), Ok(()));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
    }

    #[test]
    fn test_checkpoint_session_save_physical_collision() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(root.path().join("1"), "one", SaveOptions::new()).unwrap();
        session.save("café", context.handler(), &json!(1)).unwrap();
        let alias = "cafe\u{301}";
        let occupied = session.staging.join("data").join(alias);

        // On normalizing file systems the first save already occupies both spellings. Simulate an occupied directory on
        // file systems that distinguish them.
        if !occupied.exists().unwrap() {
            occupied.create_directory().unwrap();
            occupied.join(context.handler().filename()).write(b"1").unwrap();
        }
        assert!(matches!(
            session.save(alias, context.handler(), &json!(2)),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("checkpointable `{alias}` conflicts with another entry"),
        ));
        assert_eq!(context.handler().load(&occupied, ()), Ok(json!(1)));

        // Once the primary tries to reserve storage, a failure may have left a partial entry.
        assert_eq!(
            session.finalize(),
            Err(CheckpointError::InvalidArgument { message: "the session is no longer open".to_string() }),
        );
        assert_eq!(session.abort(), Ok(()));
    }

    #[test]
    fn test_checkpoint_session_save_parameters() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = test_context();
        let handler = context.handler();
        let mut session = context.begin_save(&path, "pair", SaveOptions::new()).unwrap();
        let first = ParameterPath::root().tuple_index(0);
        let second = ParameterPath::root().tuple_index(1);
        let pair = (Array::scalar(1u8).unwrap(), Array::scalar(2u8).unwrap());
        assert_eq!(session.save_parameters("state", first.clone(), handler, &pair.0), Ok(()));
        assert_eq!(
            session.save_parameters("state", first, handler, &pair.1),
            Err(CheckpointError::InvalidArgument {
                message: "parameter subtree `$.0` overlaps the staged subtree `$.0`".to_string(),
            }),
        );

        // Retrying with the correct prefix must leave the earlier part in its original slot.
        assert_eq!(session.save_parameters("state", second, handler, &pair.1), Ok(()));
        assert_eq!(session.finalize(), Ok(()));
        let scalar = ArrayType::scalar(DataType::U8);
        assert_eq!(context.load(&path, (scalar.clone(), scalar)), Ok(pair));
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_checkpoint_session_save_parameters_layout() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let format = ZarrFormat::new()
            .with_chunk_shape("$", vec![])
            .with_chunk_shape("$.0", [4])
            .with_shard_shape("$.0", [8]);
        #[cfg(feature = "zstd")]
        let format = format.with_zstd(1);
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(format));
        let limits = MemoryLimits::new().with_write_bytes(256).with_read_bytes(256);
        let context = Context::new(handler).with_memory_limits(limits);
        let mut session = context.begin_save(&path, "layout", SaveOptions::new()).unwrap();
        let prefix = ParameterPath::root().tuple_index(0);
        let weights = Array::vector(vec![7u8; 512]).unwrap();
        let structure = ArrayType::new_static(DataType::U8, [512]);

        // Only the final name has the right rank and fits the budget. A staged read still uses the local root.
        session.save_parameters("state", prefix.clone(), context.handler(), &weights).unwrap();
        assert_eq!(
            session.load_parameters("state", &prefix, context.handler(), structure.clone()),
            Ok(weights.clone())
        );
        session.finalize().unwrap();
        assert_eq!(context.load(&path, (structure,)), Ok((weights,)));
    }

    #[test]
    fn test_checkpoint_session_remove() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let mut empty = context.begin_edit(&path, &path, "empty").unwrap();
        assert_eq!(empty.remove("state"), Ok(()));
        assert!(matches!(empty.finalize(), Err(CheckpointError::InvalidArgument { message })
            if message == "cannot publish an empty checkpoint. Use `Context::delete` to remove it"));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));

        let mut edit = context.begin_edit(&path, &path, "rename").unwrap();
        assert_eq!(
            edit.remove("other"),
            Err(CheckpointError::InvalidArgument {
                message: "cannot remove absent checkpointable `other`".to_string()
            }),
        );
        assert_eq!(edit.remove("state"), Ok(()));
        edit.save("other", context.handler(), &json!(2)).unwrap();
        assert_eq!(edit.finalize(), Ok(()));

        let record = PersistedCheckpointMetadata::read(&path.into()).unwrap();
        assert_eq!(
            record.checkpointable_handlers(),
            &BTreeMap::from([("other".to_string(), "JsonHandler".to_string())])
        );
    }

    #[test]
    fn test_checkpoint_session_finalize() {
        struct Hook(FileSystemPath);

        impl CheckpointableHandler for Hook {
            fn name(&self) -> String {
                "Hook".to_string()
            }

            fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                assert!(self.0.is_checkpoint_finalized()?);
                Ok(directory.join("done").write(b"ready")?)
            }
        }

        impl CheckpointableSaver<()> for Hook {
            fn save(
                &self,
                directory: &FileSystemPath,
                value: &(),
                processes: &MultiprocessingOptions,
            ) -> Result<(), CheckpointError> {
                let _ = (directory, value, processes);
                Ok(())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let handler = Hook(path.clone());
        let mut session = Context::without_handler().begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("first", &handler, &()).unwrap();
        assert!(!session.staging.join("data/first/done").exists().unwrap());

        assert_eq!(session.finalize(), Ok(()));
        assert_eq!(path.join("first/done").read().unwrap(), b"ready");

        assert!(matches!(session.finalize(), Err(CheckpointError::InvalidArgument { message })
            if message == "the session is no longer open"));
        assert!(matches!(session.abort(), Err(CheckpointError::InvalidArgument { message })
            if message == "the session is closed"));
        assert!(path.is_checkpoint_finalized().unwrap());
    }

    #[test]
    fn test_checkpoint_session_finalize_commit_file() {
        let root = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        let path = directory.join("1");
        let context = Context::new(JsonHandler::default()).with_publication_mode(PublicationMode::CommitFile);
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();
        assert_eq!(context.load(&path, ()), Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() }),);
        assert_eq!(StepNameFormat::new().find_all(&directory), Ok(Vec::new()));

        assert_eq!(session.finalize(), Ok(()));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
        assert_eq!(path.join(COMMIT_SUCCESS_FILE_NAME).exists(), Ok(true));
    }

    #[test]
    fn test_checkpoint_session_finalize_missing_part() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let mut session = context.begin_save(root.path().join("1"), "one", SaveOptions::new()).unwrap();
        let array = Array::scalar(5u8).unwrap();
        session.save_parameters("model", ParameterPath::root(), context.handler(), &array).unwrap();

        let part = session.staging.join("parts/0");
        part.remove().unwrap();
        assert!(matches!(
            session.finalize(),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. }))
                if path == part.join(PARAMETERIZED_METADATA_FILE_NAME).to_string(),
        ));
        assert_eq!(session.destination.exists(), Ok(false));
    }

    #[test]
    fn test_checkpoint_session_finalize_missing_file() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        let mut edit = context.begin_edit(&path, &path, "replace").unwrap();
        edit.save("state", context.handler(), &json!(2)).unwrap();

        edit.staging.join("data/state").join(context.handler().filename()).remove().unwrap();
        assert!(matches!(
            edit.finalize(),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the files of staged entry `state` changed after saving",
        ));
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
    }

    #[test]
    fn test_checkpoint_session_finalize_truncated_file() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(123)).unwrap();

        session.staging.join("data/state").join(context.handler().filename()).write(b"1").unwrap();
        assert!(matches!(
            session.finalize(),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the files of staged entry `state` changed after saving",
        ));
        assert!(!path.exists());
    }

    #[test]
    fn test_checkpoint_session_finalize_incomplete_manifest() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::new(JsonHandler::default());
        let path = root.path().join("1");
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();
        let manifest = session.staging.join("manifest");
        let first = manifest.read().unwrap();
        session.save("config", context.handler(), &json!(2)).unwrap();

        manifest.write(&first).unwrap();
        assert!(matches!(
            session.finalize(),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the session manifest no longer matches its contributions",
        ));
        assert!(!path.exists());
    }

    #[test]
    fn test_checkpoint_session_finalize_shared() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("1"));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        thread::scope(|scope| {
            for index in 0..2 {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(Some(Duration::from_secs(10)));
                let path = path.clone();
                scope.spawn(move || {
                    let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
                    let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
                    session.save("state", context.handler(), &json!(index)).unwrap();
                    assert_eq!(session.load("state", context.handler(), ()), Ok(json!(0)));
                    session.finalize().unwrap();

                    // Mismatched operations must fail on both processes before either starts writing.
                    let mut edit = context.begin_edit(&path, &path, "two").unwrap();
                    let result = if index == 0 { edit.remove("state") } else { edit.finalize() };
                    assert!(matches!(result, Err(CheckpointError::InvalidArgument { message })
                        if message == format!("writers disagree on the next session action at `{}`", edit.staging)));
                });
            }
        });

        // The failed vote closed the session before the primary could remove staging.
        let context = Context::new(JsonHandler::default());
        let (_, staging) = session_path(&path, "two").unwrap();
        assert_eq!(staging.exists(), Ok(true));
        assert_eq!(context.cleanup_session(&path, "two"), Ok(()));
        assert_eq!(staging.exists(), Ok(false));
        assert_eq!(context.load(&path, ()), Ok(json!(0)));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpoint_session_finalize_ambiguous_object() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let path = FileSystemPath::new(Arc::new(filesystem), "run/1");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();
        let object = path.join("state/a");
        object.write(b"parent").unwrap();
        object.join("b").write(b"child").unwrap();

        let mut edit = context.begin_edit(&path, &path, "copy").unwrap();
        assert_eq!(
            edit.finalize(),
            Err(CheckpointError::InvalidFile {
                path: object.to_string(),
                message: "an object and a directory share the same key".to_string(),
            }),
        );
        assert_eq!(context.load(&path, ()), Ok(json!(1)));
        assert_eq!(object.read(), Ok(b"parent".to_vec()));
        assert_eq!(object.join("b").read(), Ok(b"child".to_vec()));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpoint_session_finalize_object_store() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let path = FileSystemPath::new(Arc::new(filesystem), "run/1");
        let context = Context::new(JsonHandler::default());
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();
        session.save("config", context.handler(), &json!("v1")).unwrap();
        assert_eq!(session.finalize(), Ok(()));
        let mut edit = context.begin_edit(&path, &path, "two").unwrap();
        edit.save("config", context.handler(), &json!("v2")).unwrap();
        assert_eq!(edit.finalize(), Ok(()));

        assert_eq!(context.cleanup_generations(&path), Ok(()));
        let requests = (("state", context.handler(), ()), ("config", context.handler(), ()));
        assert_eq!(context.load_checkpointables(&path, requests), Ok((json!(1), json!("v2"))));
    }

    #[test]
    fn test_checkpoint_session_abort() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let (sender, receiver) = channel();
        let context = Context::new(JsonHandler::default())
            .with_statistics_reporter(move |report| sender.send(report.outcome()).unwrap());
        let mut session = context.begin_save(&path, "one", SaveOptions::new()).unwrap();
        session.save("state", context.handler(), &json!(1)).unwrap();

        assert_eq!(session.abort(), Ok(()));
        assert!(!session.staging.exists().unwrap());
        assert!(!path.exists());
        assert_eq!(receiver.try_recv(), Ok(CheckpointOutcome::Canceled));
    }

    #[test]
    fn test_source_open() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("source"));
        let record = path.join(CHECKPOINT_METADATA_FILE_NAME);
        assert!(matches!(
            Source::open(path.clone(), false),
            Err(CheckpointError::UnfinalizedCheckpoint { path: missing }) if missing == path.to_string(),
        ));

        path.create_directory().unwrap();
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::new(), 1);
        metadata.write(&path).unwrap();
        assert!(matches!(
            Source::open(path.clone(), true),
            Err(CheckpointError::UnfinalizedCheckpoint { path: pending }) if pending == path.to_string(),
        ));

        // Conditional publication must compare the original bytes, including otherwise insignificant whitespace.
        let mut bytes = record.read().unwrap();
        bytes.extend_from_slice(b" \n");
        record.write(&bytes).unwrap();
        path.join(COMMIT_SUCCESS_FILE_NAME).write(&[]).unwrap();
        assert_eq!(Source::open(path.clone(), true).unwrap().expected, Some(bytes));
        assert_eq!(Source::open(path.clone(), false).unwrap().expected, None);

        record.write(b"{").unwrap();
        assert!(matches!(
            Source::open(path, true),
            Err(CheckpointError::InvalidFile { path, .. }) if path == record.to_string(),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_entry_inventory_symlink() {
        let root = tempfile::tempdir().unwrap();
        let entry = FileSystemPath::local(root.path().join("entry"));
        entry.create_directory().unwrap();
        let link = entry.join("link");
        symlink(root.path(), link.path()).unwrap();

        assert_eq!(
            entry_inventory(&entry),
            Err(CheckpointError::InvalidArgument {
                message: format!("staged entry contains a symbolic link at `{link}`"),
            }),
        );
    }
}
