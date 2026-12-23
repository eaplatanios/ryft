//! Save one value or publish several named values together.
//!
//! [`Context::save`] writes the `state` entry with the [default handler](Context::handler). For example,
//! [`ParameterizedHandler`](crate::ParameterizedHandler) stores model parameters as arrays and
//! [`JsonHandler`](crate::JsonHandler) writes a JSON value. To save a model and its configuration together, add `state`
//! and `config` to [`Checkpointables`] and call [`Context::save_checkpointables`]. Each entry pairs a borrowed value
//! with a [`CheckpointableSaver`] that writes to a subdirectory of the same name.
//!
//! # When Readers Can Load the Checkpoint
//!
//! A directory can exist while a save is still in progress. Once every writer finishes, the primary process writes
//! [`PersistedCheckpointMetadata`] and publishes all the entries together. The file system determines the default
//! [`PublicationMode`]. The [publication rules](crate::paths#publication-modes) let readers recognize both modes.
//!
//!   - [`PublicationMode::Atomic`] records a commit timestamp and makes all files visible in one step. On local disks
//!     it writes to `<path>.ryft-publication` and renames the directory to `path`.
//!   - [`PublicationMode::CommitFile`] writes directly to `path` and creates `commit_success.txt` last. The metadata
//!     omits the commit timestamp so readers wait for the file.
//!
//! The primary then calls [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize) for each entry.
//! An error from a hook leaves the published checkpoint in place. [Overwriting](SaveOptions::with_overwrite) can
//! remove the previous checkpoint before writing begins, so a failure earlier in the save can leave no checkpoint.
//!
//! # Saving in the Background
//!
//! Use [`Context::save_async`] for a single state or [`Context::save_checkpointables_async`] for a group of
//! [`OwnedCheckpointables`]. Each call starts an independent worker. Wait for its [`AsyncResponse`] before loading the
//! checkpoint or starting another save at the same path. A [`Checkpointer`](crate::Checkpointer) manages this wait for
//! you and keeps at most one save in flight.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::time::{SystemTime, UNIX_EPOCH};

use ryft_core::filesystems::is_child_name;
use ryft_core::filesystems::local::is_reserved_sibling;
use ryft_core::filesystems::publications::PUBLICATION_SUFFIX;
use ryft_core::{FileSystemPath, Publication};

use crate::contexts::CheckpointTransferContext;
use crate::generations::GENERATIONS;
use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
use crate::paths::{COMMIT_SUCCESS_FILE_NAME, checkpoint_name};
use crate::{
    AsyncResponse, CheckpointDirectory, CheckpointError, CheckpointOperation, CheckpointableSaver, Context,
    MultiprocessingOptions, PersistedCheckpointMetadata, PublicationMode,
};

/// Name of the entry written by [`Context::save`] and restored by [`Context::load`].
pub const STATE_CHECKPOINTABLE_NAME: &str = "state";

/// Controls one save and the metrics and custom metadata it records.
///
/// [`Self::with_overwrite`] controls what happens if the destination exists. [`Self::with_force`] controls whether a
/// [`Checkpointer`](crate::Checkpointer) consults its save policy. The two choices are independent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SaveOptions {
    /// Whether to remove the existing destination before writing.
    overwrite: bool,

    /// Whether a [`Checkpointer`](crate::Checkpointer) should bypass its save decision policy.
    force: bool,

    /// Named measurements to include in [`PersistedCheckpointMetadata`].
    metrics: Option<BTreeMap<String, f64>>,

    /// Custom JSON value to include in [`PersistedCheckpointMetadata`].
    custom_metadata: serde_json::Value,
}

impl SaveOptions {
    /// Creates options that preserve existing checkpoints and respect the save decision policy. Metrics are absent and
    /// custom metadata is JSON `null`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets whether to replace an existing checkpoint. With `true`, the writer can remove the previous checkpoint
    /// before writing its replacement, so a failed save can lose both versions. On the Hugging Face Hub, the default
    /// publication mode replaces the previous checkpoint in one commit. With `false`, an existing destination yields
    /// [`CheckpointError::ExistingCheckpoint`].
    pub fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Sets whether a [`Checkpointer`](crate::Checkpointer) skips its save decision policy. Even a forced save requires
    /// a step newer than the latest checkpoint. Saving directly through a [`Context`] ignores this flag.
    pub fn with_force(mut self, force: bool) -> Self {
        self.force = force;
        self
    }

    /// Records named measurements for this checkpoint. For example, [`BestN`](crate::BestN) can use a loss metric to
    /// decide which checkpoints to keep.
    pub fn with_metrics(mut self, metrics: BTreeMap<String, f64>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Stores a JSON value for the checkpoint. See [`PersistedCheckpointMetadata::custom_metadata`].
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns whether the writer may remove an existing destination before saving.
    #[inline]
    pub fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Returns whether a [`Checkpointer`](crate::Checkpointer) bypasses its save decision policy.
    #[inline]
    pub fn force(&self) -> bool {
        self.force
    }

    /// Returns the checkpoint's metrics, or `None` if no metrics were supplied.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the checkpoint's custom JSON value, which defaults to `null`.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }
}

/// A state whose fields can be saved together as named [`Checkpointables`] using a [`Context`] with handler `H`.
/// Derive [`Checkpointable`](derive@crate::Checkpointable) on a struct to generate this implementation and a
/// `checkpoint_loads` function that reconstructs it. See the
/// [mixed checkpoint example](crate#deriving-a-mixed-checkpoint).
pub trait Checkpointable<H> {
    /// Borrows the state for a synchronous save. The entries own their handlers, so the caller can pass them back
    /// to the same [`Checkpointer`](crate::Checkpointer) that provided `context`.
    fn checkpointables<'o>(&'o self, context: &Context<H>) -> Checkpointables<'o>
    where
        H: 'o;

    /// Moves the state and a clone of `context` into a group for a background save. The worker borrows the fields
    /// through [`Self::checkpointables`], preserving their order and the lifetime of the entire state.
    #[inline]
    fn into_checkpointables(self, context: &Context<H>) -> OwnedCheckpointables
    where
        Self: 'static + Sized + Send,
        H: 'static + Clone + Send,
    {
        OwnedCheckpointables { entries: vec![Box::new((context.clone(), self))] }
    }
}

/// A collection of borrowed values to publish together. Each entry borrows its [`CheckpointableSaver`] with
/// [`Self::with`] or takes ownership of the handler with [`Self::with_handler`].
/// Handlers can differ between entries, so the same checkpoint can hold both model parameters and JSON.
///
/// [`Context::save_checkpointables`] validates names before writing. Each name must be one non-empty path component
/// other than `.` or `..`. Slashes, backslashes, NUL and the reserved names [`CHECKPOINT_METADATA_FILE_NAME`],
/// [`COMMIT_SUCCESS_FILE_NAME`], `_ryft_generations` and names ending in `.ryft-lock` or `.ryft-pending` are invalid.
/// Reserved names ignore ASCII case. Names must also be unique after lowercasing, so `Config` and `config` cannot
/// collide when moving a checkpoint between file systems.
#[derive(Default)]
pub struct Checkpointables<'o> {
    /// Names paired with their values and savers in the order in which handlers run.
    entries: Vec<(String, Box<dyn 'o + BoundCheckpointable>)>,
}

impl<'o> Checkpointables<'o> {
    /// Creates an empty collection. Add entries with [`Self::with`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `checkpointable` under `name`. The collection borrows both the value and `handler`. Validation and writes
    /// wait until [`Context::save_checkpointables`] runs.
    #[inline]
    pub fn with<N: Into<String>, H: CheckpointableSaver<T>, T: ?Sized>(
        self,
        name: N,
        handler: &'o H,
        checkpointable: &'o T,
    ) -> Self {
        self.with_handler(name, handler, checkpointable)
    }

    /// Adds a borrowed value like [`Self::with`], moving `handler` into the collection. This lets a function construct
    /// a handler locally and return the collection to the caller for saving.
    pub fn with_handler<N: Into<String>, H: 'o + CheckpointableSaver<T>, T: ?Sized>(
        mut self,
        name: N,
        handler: H,
        checkpointable: &'o T,
    ) -> Self {
        self.entries.push((name.into(), Box::new(HandledCheckpointable { handler, checkpointable })));
        self
    }

    /// Returns the names of the checkpointables, in insertion order.
    #[inline]
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(name, _)| name.as_str())
    }

    /// Lists names and handlers in insertion order, including duplicates until validation.
    fn handlers(&self) -> impl Iterator<Item = (String, String)> {
        self.entries.iter().map(|(name, checkpointable)| (name.clone(), checkpointable.handler_name()))
    }

    /// Checks the [name restrictions](Self) before a save can alter the destination.
    fn validate(&self) -> Result<(), CheckpointError> {
        let mut names = HashSet::with_capacity(self.entries.len());
        for (name, _) in &self.entries {
            validate_checkpointable_name(name)?;
            if !names.insert(name.to_lowercase()) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("checkpointable `{name}` is saved more than once ignoring case"),
                });
            }
        }
        Ok(())
    }
}

impl Debug for Checkpointables<'_> {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_map().entries(self.handlers()).finish()
    }
}

/// A worker takes ownership of these values and handlers when you call [`Context::save_checkpointables_async`],
/// [`Checkpointer::save_checkpointables_async`](crate::Checkpointer::save_checkpointables_async) or
/// [`MultiTierCheckpointer::save_checkpointables_async`](crate::MultiTierCheckpointer::save_checkpointables_async).
/// Use [`Checkpointables`] to borrow them on the calling thread.
#[derive(Default)]
pub struct OwnedCheckpointables {
    /// Entries in the order in which the worker saves and finalizes them.
    entries: Vec<Box<dyn Send + OwnedEntry>>,
}

impl OwnedCheckpointables {
    /// Creates an empty group. Add values with [`Self::with`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Moves `handler` and `checkpointable` into the group under `name`. The worker checks the names against the rules
    /// for [`Checkpointables`] before changing the destination.
    #[inline]
    pub fn with<N: Into<String>, H: 'static + Send + CheckpointableSaver<T>, T: 'static + Send>(
        mut self,
        name: N,
        handler: H,
        checkpointable: T,
    ) -> Self {
        self.entries.push(Box::new((name.into(), handler, checkpointable)));
        self
    }

    /// Borrows each entry on the worker so both forms use the same validation and publication path.
    pub(crate) fn borrow(&self) -> Checkpointables<'_> {
        self.entries.iter().fold(Checkpointables::new(), |entries, entry| entry.add_to(entries))
    }
}

impl Debug for OwnedCheckpointables {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        self.borrow().fmt(formatter)
    }
}

impl<H> Context<H> {
    /// Saves `state` at `path` under [`STATE_CHECKPOINTABLE_NAME`] with the [default handler](Self::handler). Restore
    /// it with [`Self::load`]. For a parameterized structure, saving includes all parameters even when the handler
    /// allows partial loads.
    ///
    /// This call borrows `state` until the save finishes. Use [`Self::save_async`] to continue working while a worker
    /// writes the checkpoint. See [`Self::save_checkpointables`] for overwrite behavior and when readers can see the
    /// new checkpoint.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::save_checkpointables`], including failures from the handler.
    #[inline]
    pub fn save<P: Into<FileSystemPath>, S: ?Sized>(
        &self,
        path: P,
        state: &S,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError>
    where
        H: CheckpointableSaver<S>,
    {
        self.save_checkpointables(
            path,
            &Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, self.handler(), state),
            options,
        )
    }

    /// Runs [`Self::save`] on a worker thread and returns an [`AsyncResponse`]. The worker owns `state`, `options` and
    /// a clone of this context. Returning a response confirms that the worker started. The checkpoint may still be
    /// incomplete.
    ///
    /// Keep the response while training continues. Call [`AsyncResponse::result`] with `None` to wait for the outcome
    /// before reusing `path`. Dropping the response also waits but discards the result.
    ///
    /// Cloning XLA arrays for the worker shares their device buffers. To keep those buffers eligible for donation,
    /// wait for the save before passing the arrays to the next training step.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the thread cannot start. Once started, the worker reports save errors
    /// through the response.
    #[inline]
    pub fn save_async<P: Into<FileSystemPath>, S>(
        &self,
        path: P,
        state: S,
        options: SaveOptions,
    ) -> Result<AsyncResponse<()>, CheckpointError>
    where
        H: 'static + Clone + Send + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        self.measure(CheckpointOperation::Save, None, |operation_context| {
            let path = path.into().with_context(operation_context);
            let context = self.clone();
            AsyncResponse::spawn("ryft-checkpoint-save", &path.to_string(), operation_context, move |_| {
                let entries = Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), &state);
                context.save_entries(path, &entries, &options)
            })
        })
    }

    /// Writes all `checkpointables` to `path` and waits for the save to finish. Each entry borrows a value and its
    /// handler. The primary creates one subdirectory per entry. Each process calls [`CheckpointableSaver::save`] in
    /// insertion order. The primary publishes the checkpoint after all writers finish. See [`crate::saving`] for the
    /// full sequence and [`crate::multiprocessing`] for the barriers between phases.
    ///
    /// If you supply all handlers yourself, [`Context::without_handler`] provides the publication and synchronization
    /// settings without requiring an array format.
    ///
    /// Choose a named directory and wait for any independent loads or saves at that path to finish first. By default,
    /// the destination must be absent. [`SaveOptions::with_overwrite`] allows the primary to remove the previous
    /// checkpoint before writing the new one. If the destination is a symbolic link, removal affects only the link.
    /// When publishing by rename, the primary also removes a stale temporary directory with the exact expected name.
    ///
    /// If writing fails, the primary tries to remove the working directory unless it has lost contact with a writer. In
    /// that case, stop all writers before [cleaning up](CheckpointDirectory::cleanup_temporary_paths). Overwriting can
    /// remove an old checkpoint before cancellation or failure. After publication, the primary runs every finalization
    /// hook in order. A failed hook or final barrier leaves the published checkpoint in place.
    ///
    /// # Example
    ///
    /// Save the weights and configuration together, then read the configuration without loading the weights.
    /// [`Context::load`] restores the weights because the example names that entry `state`.
    ///
    /// ```rust
    /// # #[cfg(feature = "safetensors")]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ryft_checkpoints::{Checkpointables, Context, JsonHandler, SaveOptions, load_checkpointable};
    /// use ryft_core::{Array, ArrayType, DataType};
    ///
    /// let directory = tempfile::tempdir()?;
    /// let path = directory.path().join("model");
    /// let context = Context::default();
    /// let json = JsonHandler::default();
    ///
    /// let weights = Array::vector(vec![2.0f32, -1.0])?;
    /// let config = serde_json::json!({"width": 2});
    /// let entries = Checkpointables::new().with("state", context.handler(), &weights).with("config", &json, &config);
    /// context.save_checkpointables(&path, &entries, &SaveOptions::new())?;
    ///
    /// let config = load_checkpointable(&path, "config", &json, ())?;
    /// let width: usize = serde_json::from_value(config["width"].clone())?;
    /// let structure = ArrayType::new_static(DataType::F32, [width]);
    /// assert_eq!(context.load(&path, structure)?, weights);
    /// # Ok(())
    /// # }
    /// # #[cfg(not(feature = "safetensors"))]
    /// # fn main() {}
    /// ```
    ///
    /// # Errors
    ///
    ///   - [`CheckpointError::InvalidArgument`] indicates an invalid [entry name](Checkpointables), a path without
    ///     a directory name or one ending in [`PUBLICATION_SUFFIX`] ignoring case. It also covers requesting atomic
    ///     publication on a file system that lacks it, saving shards from several processes to a file system that
    ///     publishes without renames, or sharing a primary without a barrier.
    ///   - [`CheckpointError::ExistingCheckpoint`] indicates an existing destination with [`SaveOptions::overwrite`]
    ///     disabled.
    ///   - [`CheckpointError::FileSystem`] reports file system failures and [`CheckpointError::Barrier`] reports
    ///     synchronization failures, including an error reported by a peer. Errors from local handlers propagate.
    ///   - [`CheckpointError::Canceled`] indicates that a participant canceled its save before publication.
    ///   - [`CheckpointError::Recovery`] preserves both the original error and a subsequent cleanup failure.
    #[inline]
    pub fn save_checkpointables<P: Into<FileSystemPath>>(
        &self,
        path: P,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError> {
        self.measure(CheckpointOperation::Save, None, |operation_context| {
            self.save_entries(path.into().with_context(operation_context), checkpointables, options)
        })
    }

    /// Saves named values together on a worker thread. The worker owns the [`OwnedCheckpointables`] and uses each
    /// entry's handler. The context's default handler stays on the calling thread.
    ///
    /// Wait for [`AsyncResponse::result`] before reading the checkpoint or writing to the same path again.
    /// Dropping the response waits for the worker and discards its result.
    ///
    /// For example, save the configuration and the next batch index together, then read them back in reverse order.
    ///
    /// ```rust
    /// # use ryft_checkpoints::{Context, JsonHandler, OwnedCheckpointables, SaveOptions};
    /// # use serde_json::json;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let directory = tempfile::tempdir()?;
    /// let path = directory.path().join("checkpoint");
    /// let context = Context::without_handler();
    /// let entries = OwnedCheckpointables::new()
    ///     .with("config", JsonHandler::default(), json!({"batch_size": 16}))
    ///     .with("next_batch", JsonHandler::default(), json!(42));
    /// let mut save = context.save_checkpointables_async(&path, entries, SaveOptions::new())?;
    /// save.result(None)?;
    ///
    /// let requests = (("next_batch", JsonHandler::default(), ()), ("config", JsonHandler::default(), ()));
    /// let mut load = context.load_checkpointables_async(&path, requests)?;
    /// let (next_batch, config) = load.result(None)?;
    /// assert_eq!(next_batch, 42);
    /// assert_eq!(config["batch_size"], 16);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the worker cannot start. The response reports errors from
    /// [`Self::save_checkpointables`], including invalid names and failed writes.
    pub fn save_checkpointables_async<P: Into<FileSystemPath>>(
        &self,
        path: P,
        checkpointables: OwnedCheckpointables,
        options: SaveOptions,
    ) -> Result<AsyncResponse<()>, CheckpointError> {
        self.measure(CheckpointOperation::Save, None, |operation_context| {
            let path = path.into().with_context(operation_context);
            let context = self.without_default_handler();
            AsyncResponse::spawn("ryft-checkpoint-save", &path.to_string(), operation_context, move |_| {
                context.save_entries(path, &checkpointables.borrow(), &options)
            })
        })
    }

    /// Validates the plan on all writers before preparing the destination. Only the primary may publish or remove it.
    pub(crate) fn save_entries(
        &self,
        directory: FileSystemPath,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError> {
        self.write_entries(directory, checkpointables, options, false, None::<fn(&_, &mut _) -> _>)
    }

    /// Finishes the first mount without closing cancellation. Readers still need a verified snapshot announcement.
    pub(crate) fn stage_entries(
        &self,
        directory: FileSystemPath,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError> {
        self.write_entries(directory, checkpointables, options, true, None::<fn(&_, &mut _) -> _>)
    }

    /// Lets the primary verify all entries in the working directory before the writers vote to publish. The metadata
    /// includes the initialization time. Only a successful vote can add a commit time or publish a marker.
    pub(crate) fn save_entries_with(
        &self,
        directory: FileSystemPath,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        before_commit: impl FnOnce(&FileSystemPath, &mut PersistedCheckpointMetadata) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        self.write_entries(directory, checkpointables, options, false, Some(before_commit))
    }

    /// Coordinates preparation, writes and publication. Only saves with a verification hook need the extra barriers
    /// that keep each writer's cancellation window open while the primary inspects the entries.
    fn write_entries(
        &self,
        directory: FileSystemPath,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
        staging: bool,
        before_commit: Option<
            impl FnOnce(&FileSystemPath, &mut PersistedCheckpointMetadata) -> Result<(), CheckpointError>,
        >,
    ) -> Result<(), CheckpointError> {
        let operation_context = directory.context();
        let recorder = operation_context.recorder();
        let multiprocessing = self.multiprocessing_options();
        let primary = multiprocessing.is_primary();
        let publication_mode = self
            .publication_mode()
            .unwrap_or_else(|| PublicationMode::for_filesystem(directory.filesystem().as_ref()));

        let validated = checkpointables.validate().and_then(|()| {
            // Reserve every case variant for new saves. Older checkpoints can have a differently capitalized suffix.
            if checkpoint_name(&directory)?.to_ascii_lowercase().ends_with(PUBLICATION_SUFFIX) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "checkpoint path `{directory}` ends in the reserved suffix `{PUBLICATION_SUFFIX}`"
                    ),
                });
            }

            let filesystem = directory.filesystem();
            if publication_mode == PublicationMode::Atomic && !filesystem.supports_publications() {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("the file system of `{directory}` does not support atomic publication"),
                });
            }

            // A commit file cannot coordinate writers that each publish their own changes to the same branch.
            if multiprocessing.is_shared()
                && filesystem.supports_publications()
                && !filesystem.supports_atomic_renames()
            {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("several processes cannot publish `{directory}` together on its file system"),
                });
            }

            Ok(operation_context.validate_not_canceled()?)
        });

        multiprocessing.agree(&format!("save_start:{directory}"), validated, recorder)?;

        // A handler can exchange shard assignments internally. Check the ordered entries before any writer enters the
        // first handler, even if only the primary writes that entry.
        if multiprocessing.is_shared() {
            let entries =
                checkpointables.entries.iter().map(|(name, entry)| (name, entry.handler_name())).collect::<Vec<_>>();
            let atomic = publication_mode == PublicationMode::Atomic;
            let plan = serde_json::to_vec(&(atomic, options.overwrite(), before_commit.is_some(), entries)).unwrap();
            let plans = multiprocessing.exchange(&format!("save_plan:{directory}"), &plan, recorder)?;
            if plans.iter().any(|other| other != &plan) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("writers disagree on checkpointables or publication options for `{directory}`"),
                });
            }
        }

        let prepared = if primary {
            operation_context
                .validate_not_canceled()
                .map_err(CheckpointError::from)
                .and_then(|()| prepare_directory(&directory, checkpointables, options, publication_mode))
        } else {
            Ok(None)
        };

        let created = primary && prepared.is_ok();
        let (prepared, publication) = match prepared {
            Ok(publication) => (Ok(()), publication),
            Err(error) => (Err(error), None),
        };

        // The other processes derive the directory that the primary created from its name.
        let working = match (&publication, publication_mode) {
            (Some(publication), _) => publication.directory().clone(),
            (None, PublicationMode::Atomic) => directory.temporary_path(),
            (None, PublicationMode::CommitFile) => directory.clone(),
        };

        let mut metadata = created.then(|| {
            PersistedCheckpointMetadata::new(checkpointables.handlers().collect(), timestamp_nanoseconds())
                .with_metrics(options.metrics().cloned())
                .with_custom_metadata(options.custom_metadata().clone())
        });

        let prepared = multiprocessing.agree(&format!("directory_created:{directory}"), prepared, recorder);
        let written = prepared.and_then(|()| {
            let mut result = Ok(());
            for (name, checkpointable) in &checkpointables.entries {
                let ready = result.and_then(|()| Ok(operation_context.validate_not_canceled()?));
                if multiprocessing.is_shared() {
                    multiprocessing.agree(&format!("entry:{directory}:{name}"), ready, recorder)?;
                } else {
                    ready?;
                }
                result = checkpointable.save(&working.join(name), multiprocessing);
            }

            if let Some(before_commit) = before_commit {
                // Wait for every entry, then keep cancellation open on every writer until verification finishes.
                let written = result.and_then(|()| Ok(operation_context.validate_not_canceled()?));
                multiprocessing.agree(&format!("entries_written:{directory}"), written, recorder)?;
                result = metadata.as_mut().map_or(Ok(()), |metadata| before_commit(&working, metadata));
                if multiprocessing.is_shared() {
                    multiprocessing.agree(&format!("verified:{directory}"), result, recorder)?;
                    result = Ok(());
                }
            }

            // Only a final publication closes cancellation. A staged generation can still be discarded.
            let vote = || -> Result<(), CheckpointError> {
                if staging {
                    operation_context.validate_not_canceled()?;
                } else {
                    operation_context.begin_commit()?;
                }
                Ok(())
            };

            let key = format!("write_complete:{directory}");
            if multiprocessing.is_shared() {
                let vote = result.and_then(|()| vote());
                multiprocessing.agree(&key, vote, recorder)
            } else {
                result?;
                multiprocessing.synchronize(&key, recorder)?;
                vote()
            }
        });

        if let Err(error) = written {
            // After a transport failure a missing peer can still be writing to the temporary directory.
            if multiprocessing.interruption().is_some() {
                if let Some(publication) = publication {
                    publication.abandon();
                }
                return Err(error);
            }

            let mut cleanup = match publication {
                Some(publication) => publication.discard().map_err(CheckpointError::from),
                None if created => working.remove_checkpoint(),
                None => Ok(()),
            };
            if multiprocessing.is_shared() {
                cleanup = multiprocessing.agree(&format!("cleanup:{directory}"), cleanup, recorder);
            }

            return Err(error.with_recovery(cleanup));
        }

        let mut result = Ok::<_, CheckpointError>(());
        if let Some(metadata) = metadata {
            result = recorder.publication(|| match publication {
                Some(publication) => {
                    match metadata.with_commit_timestamp_nanoseconds(timestamp_nanoseconds()).write(&working) {
                        Ok(()) => Ok(publication.finish()?),
                        Err(error) => Err(error.with_recovery(publication.discard().map_err(CheckpointError::from))),
                    }
                }
                None => metadata
                    .write(&working)
                    .and_then(|()| Ok(working.join(COMMIT_SUCCESS_FILE_NAME).write(&[])?))
                    .map_err(|error| {
                        // A failed flush can leave a visible commit file. Remove markers before deleting any data.
                        error.with_recovery(working.remove_checkpoint())
                    }),
            });

            if result.is_ok() {
                // Run every hook even after a failure, preserving the first error and the published checkpoint.
                for (name, checkpointable) in &checkpointables.entries {
                    result = result.and(checkpointable.finalize(&directory.join(name)));
                }
            }
        }

        multiprocessing.agree(&format!("commit_complete:{directory}"), result, recorder)
    }
}

/// Keeps each value paired with its saver while the worker borrows the group.
trait OwnedEntry {
    /// Adds the borrowed value and handler to the synchronous save.
    fn add_to<'o>(&'o self, entries: Checkpointables<'o>) -> Checkpointables<'o>;
}

impl<H: CheckpointableSaver<T>, T> OwnedEntry for (String, H, T) {
    #[inline]
    fn add_to<'o>(&'o self, entries: Checkpointables<'o>) -> Checkpointables<'o> {
        let (name, handler, checkpointable) = self;
        entries.with(name, handler, checkpointable)
    }
}

impl<H, T: Checkpointable<H>> OwnedEntry for (Context<H>, T) {
    fn add_to<'o>(&'o self, mut entries: Checkpointables<'o>) -> Checkpointables<'o> {
        let (context, state) = self;
        entries.entries.extend(state.checkpointables(context).entries);
        entries
    }
}

/// Erases the concrete types of a borrowed value and its saver so that [`Checkpointables`] can mix different kinds
/// of entries.
trait BoundCheckpointable {
    /// Returns the [handler name](crate::CheckpointableHandler::name) to store in the checkpoint metadata.
    fn handler_name(&self) -> String;

    /// Passes the bound value and this process's role to [`CheckpointableSaver::save`] in the working directory.
    fn save(&self, directory: &FileSystemPath, multiprocessing: &MultiprocessingOptions)
    -> Result<(), CheckpointError>;

    /// Calls [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize) with the published directory.
    fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError>;
}

/// Pairs a value of type `T` with a compatible saver of type `H` before [`BoundCheckpointable`] erases both types.
struct HandledCheckpointable<'o, H, T: ?Sized> {
    /// Owned or borrowed handler retained through the finalization hook.
    handler: H,

    /// Value passed to the handler during the write.
    checkpointable: &'o T,
}

impl<H: CheckpointableSaver<T>, T: ?Sized> BoundCheckpointable for HandledCheckpointable<'_, H, T> {
    #[inline]
    fn handler_name(&self) -> String {
        self.handler.name()
    }

    #[inline]
    fn save(
        &self,
        directory: &FileSystemPath,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        self.handler.save(directory, self.checkpointable, multiprocessing)
    }

    #[inline]
    fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.handler.finalize(directory)
    }
}

/// Prepares an unpublished directory with one subdirectory per entry on the primary. Returns the publication that owns
/// it, or [`None`] if the writers fill `directory` itself until a commit file publishes it.
fn prepare_directory(
    directory: &FileSystemPath,
    checkpointables: &Checkpointables<'_>,
    options: &SaveOptions,
    publication_mode: PublicationMode,
) -> Result<Option<Box<dyn Publication>>, CheckpointError> {
    let exists = directory.exists()?;
    if exists && !options.overwrite() {
        return Err(CheckpointError::ExistingCheckpoint { path: directory.to_string() });
    }

    let publication = match publication_mode {
        PublicationMode::Atomic => Some(directory.publication()?),
        PublicationMode::CommitFile => None,
    };

    // A publication that does not rename shows the previous checkpoint at the same path. Removing it there keeps it
    // available to readers until the new one replaces it.
    let working = publication.as_ref().map_or(directory, |publication| publication.directory());
    if exists {
        let previous = if working.path() == directory.path() { working } else { directory };
        previous.remove_checkpoint()?;
    }

    // A publication already provides a writable directory. In commit file mode, only clean up after we create it.
    if publication.is_none() {
        working.create_directory()?;
    }

    let created = checkpointables.names().try_for_each(|name| working.join(name).create_directory());
    match (created, publication) {
        (Ok(()), publication) => Ok(publication),
        (Err(error), Some(publication)) => {
            Err(CheckpointError::from(error).with_recovery(publication.discard().map_err(CheckpointError::from)))
        }
        (Err(error), None) => Err(CheckpointError::from(error).with_recovery(directory.remove_checkpoint())),
    }
}

/// Checks that `name` identifies a single child directory and avoids the reserved files listed in [`Checkpointables`].
pub(crate) fn validate_checkpointable_name(name: &str) -> Result<(), CheckpointError> {
    if !is_child_name(name) {
        return Err(CheckpointError::InvalidArgument {
            message: format!("`{name}` is not a valid checkpointable name, which must be a single path component"),
        });
    }

    if is_reserved_sibling(name)
        || [CHECKPOINT_METADATA_FILE_NAME, COMMIT_SUCCESS_FILE_NAME, GENERATIONS]
            .iter()
            .any(|reserved| name.eq_ignore_ascii_case(reserved))
    {
        return Err(CheckpointError::InvalidArgument {
            message: format!("`{name}` is a reserved file name of checkpoints and cannot name a checkpointable"),
        });
    }

    Ok(())
}

/// Returns the current time in nanoseconds since the Unix epoch, saturating at the limits of `u64`.
pub(crate) fn timestamp_nanoseconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use std::{fs, thread};

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, ArrayType, DataType, FileSystemError, TransferContext};

    use crate::contexts::tests::test_context;
    use crate::tests::RecordingFileSystem;
    use crate::{
        Cancellation, CheckpointableHandler, JsonHandler, LocalProcessBarrier, ProcessBarrier, load_checkpointable,
    };

    #[cfg(all(feature = "hugging-face", feature = "safetensors"))]
    use crate::tests::hugging_face::TestRepository;
    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Returns `true` if `path` is a finalized checkpoint on the local file system.
    fn is_finalized(path: &Path) -> bool {
        FileSystemPath::from(path).is_checkpoint_finalized().unwrap()
    }

    /// Returns the temporary sibling used to publish `path` by rename.
    fn temporary(path: &Path) -> PathBuf {
        FileSystemPath::from(path).temporary_path().path().to_path_buf()
    }

    /// Saves `value` under `config` in a checkpoint containing only JSON.
    fn save_json<P: Into<FileSystemPath>>(
        path: P,
        value: &serde_json::Value,
        options: &SaveOptions,
        context: &Context<()>,
    ) -> Result<(), CheckpointError> {
        context.save_checkpointables(
            path,
            &Checkpointables::new().with("config", &JsonHandler::default(), value),
            options,
        )
    }

    /// Loads the `config` entry as JSON from the checkpoint at `path`.
    fn load_json<P: Into<FileSystemPath>>(path: P) -> Result<serde_json::Value, CheckpointError> {
        load_checkpointable(path, "config", &JsonHandler::default(), ())
    }

    #[test]
    fn test_save_options_new() {
        let options = SaveOptions::new();
        assert!(!options.overwrite());
        assert!(!options.force());
        assert_eq!(options.metrics(), None);
        assert_eq!(options.custom_metadata(), &json!(null));

        let options = options
            .with_overwrite(true)
            .with_force(true)
            .with_metrics(BTreeMap::from([("loss".to_string(), 1.0)]))
            .with_custom_metadata(json!("note"));
        assert!(options.overwrite());
        assert!(options.force());
        assert_eq!(options.metrics(), Some(&BTreeMap::from([("loss".to_string(), 1.0)])));
        assert_eq!(options.custom_metadata(), &json!("note"));
    }

    #[test]
    fn test_checkpointable_into_checkpointables() {
        #[derive(crate::Checkpointable)]
        #[checkpoint(crate = "crate")]
        struct Counters {
            #[checkpoint(json)]
            step: u64,

            #[checkpoint(json)]
            epoch: u64,
        }

        // A worker can borrow the entire group repeatedly, even after the caller drops its context.
        let entries = Counters { step: 10, epoch: 2 }.into_checkpointables(&Context::without_handler()).with(
            "config",
            JsonHandler::default(),
            json!({"width": 8}),
        );
        assert_eq!(entries.borrow().names().collect::<Vec<_>>(), ["step", "epoch", "config"]);
        let root = tempfile::tempdir().unwrap();
        let context = Context::without_handler();
        let path = root.path().join("1");
        context.save_checkpointables(&path, &entries.borrow(), &SaveOptions::new()).unwrap();
        assert_eq!(load_json(&path), Ok(json!({"width": 8})));
        let counters = context.load_checkpointables(&path, Counters::checkpoint_loads(&context)).unwrap();
        assert_eq!((counters.step, counters.epoch), (10, 2));
    }

    #[test]
    fn test_checkpointables_with() {
        let handler = JsonHandler::default();
        let (first, second) = (json!(1), json!(2));
        let checkpointables = Checkpointables::new().with("second", &handler, &second).with("first", &handler, &first);
        assert_eq!(checkpointables.names().collect::<Vec<_>>(), vec!["second", "first"]);
        assert_eq!(checkpointables.validate(), Ok(()));

        // Case variants must collide even on a case-sensitive file system.
        let duplicate = Checkpointables::new().with("Config", &handler, &first).with("config", &handler, &second);
        assert_eq!(
            duplicate.validate(),
            Err(CheckpointError::InvalidArgument {
                message: "checkpointable `config` is saved more than once ignoring case".to_string(),
            }),
        );

        for name in ["", ".", "..", "a/b"] {
            assert_eq!(
                Checkpointables::new().with(name, &handler, &first).validate(),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "`{name}` is not a valid checkpointable name, which must be a single path component",
                    ),
                }),
            );
        }

        for name in [COMMIT_SUCCESS_FILE_NAME, "_checkpoint_metadata", "COMMIT_SUCCESS.TXT"] {
            assert_eq!(
                Checkpointables::new().with(name, &handler, &first).validate(),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "`{name}` is a reserved file name of checkpoints and cannot name a checkpointable",
                    ),
                }),
            );
        }
    }

    #[test]
    fn test_checkpointables_with_handler() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let config = json!({"step": 5});
        let entries = {
            let handler = JsonHandler::default();
            Checkpointables::new().with_handler("config", handler, &config)
        };

        assert_eq!(Context::without_handler().save_checkpointables(&path, &entries, &SaveOptions::new()), Ok(()));
        assert_eq!(load_json(&path).as_ref(), Ok(&config));
    }

    #[test]
    fn test_checkpointables_debug() {
        let handler = JsonHandler::default();
        let entries = Checkpointables::new().with("state", &handler, &1).with("state", &handler, &2);
        assert_eq!(format!("{entries:?}"), r#"{"state": "JsonHandler", "state": "JsonHandler"}"#);
    }

    #[test]
    fn test_owned_checkpointables_new() {
        assert_eq!(OwnedCheckpointables::new().borrow().names().next(), None);
    }

    #[test]
    fn test_owned_checkpointables_with() {
        let json = JsonHandler::default();
        let entries = OwnedCheckpointables::new().with("second", json.clone(), json!(2)).with("first", json, json!(1));
        assert_eq!(entries.borrow().names().collect::<Vec<_>>(), ["second", "first"]);
    }

    #[test]
    fn test_owned_checkpointables_debug() {
        let handler = JsonHandler::default();
        let entries = OwnedCheckpointables::new().with("state", handler.clone(), 1).with("state", handler, 2);
        assert_eq!(format!("{entries:?}"), r#"{"state": "JsonHandler", "state": "JsonHandler"}"#);
    }

    #[test]
    fn test_context_save() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), vec![Array::scalar(3u8).unwrap()]);
        assert_eq!(context.save(&directory, &state, &SaveOptions::new()), Ok(()));
        assert!(is_finalized(&directory));
        assert!(directory.join(STATE_CHECKPOINTABLE_NAME).is_dir());

        // The one-entry shortcut must record the same handler name as an explicit collection.
        let metadata = PersistedCheckpointMetadata::read(&FileSystemPath::from(directory.as_path())).unwrap();
        assert_eq!(
            metadata.checkpointable_handlers(),
            &BTreeMap::from([("state".to_string(), "ParameterizedHandler".to_string())]),
        );
        let structure = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
        assert_eq!(context.load(&directory, structure), Ok(state));
    }

    #[cfg(all(feature = "hugging-face", feature = "safetensors"))]
    #[test]
    fn test_context_save_hugging_face() {
        let repository = TestRepository::new();
        let root = repository.root();
        let path = root.join("step");
        let context = Context::default();
        let initial = Array::vector(vec![0f32, 1.]).unwrap();
        let updated = Array::vector(vec![1f32, 1.]).unwrap();

        // Each save is one commit, including the one that overwrites the checkpoint.
        assert_eq!(context.save(&path, &initial, &SaveOptions::new()), Ok(()));
        assert_eq!(context.save(&path, &updated, &SaveOptions::new().with_overwrite(true)), Ok(()));
        assert_eq!(context.load(&path, ArrayType::new_static(DataType::F32, [2])), Ok(updated));

        let files = ["step/_CHECKPOINT_METADATA", "step/state/_METADATA", "step/state/parameters.safetensors"];
        let commits = repository.commits();
        assert_eq!(commits.len(), 3);
        assert_eq!(commits[1].keys().collect::<Vec<_>>(), files);
        assert_eq!(commits[2].keys().collect::<Vec<_>>(), files);
    }

    #[cfg(all(feature = "hugging-face", feature = "safetensors"))]
    #[test]
    fn test_context_save_hugging_face_multiprocessing() {
        let repository = TestRepository::new();
        let root = repository.root();
        let state = Array::scalar(0f32).unwrap();

        // Several processes cannot add files to the same commit, even with a separate commit file.
        for mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let barrier = Arc::new(LocalProcessBarrier::new(2)) as Arc<dyn ProcessBarrier>;
            thread::scope(|scope| {
                let saves = [0, 1].map(|index| {
                    let processes = MultiprocessingOptions::new(index, 2).unwrap().with_barrier(barrier.clone());
                    let context =
                        Context::default().with_publication_mode(mode).with_multiprocessing_options(processes);
                    let path = root.join("shared");
                    let state = &state;
                    scope.spawn(move || context.save(&path, state, &SaveOptions::new()))
                });

                for save in saves {
                    assert_eq!(
                        save.join().unwrap(),
                        Err(CheckpointError::InvalidArgument {
                            message: "several processes cannot publish `shared` together on its file system"
                                .to_string(),
                        }),
                    );
                }
            });
        }

        assert_eq!(repository.commits().len(), 1);
    }

    #[test]
    fn test_context_save_async() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let state = vec![Array::scalar(3i64).unwrap()];
        let timeout = Some(Duration::from_secs(10));
        let mut response = context.save_async(root.path().join("1"), state.clone(), SaveOptions::new()).unwrap();
        assert_eq!(response.result(timeout), Ok(()));
        assert!(is_finalized(&root.path().join("1")));
        assert_eq!(context.load(root.path().join("1"), vec![ArrayType::scalar(DataType::I64)]), Ok(state.clone()));

        // Starting a worker can succeed even when the destination already exists. The wait reports that error.
        let mut existing = context.save_async(root.path().join("1"), state.clone(), SaveOptions::new()).unwrap();
        assert_eq!(
            existing.result(timeout),
            Err(CheckpointError::ExistingCheckpoint { path: root.path().join("1").display().to_string() }),
        );

        // Verify that dropping the response waits for publication even when the caller never asks for the result.
        drop(context.save_async(root.path().join("2"), state, SaveOptions::new()).unwrap());
        assert!(is_finalized(&root.path().join("2")));
    }

    #[test]
    fn test_context_save_async_json() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let context = Context::new(JsonHandler::new("position.json").unwrap());
        let mut save = context.save_async(&path, json!({"batch": 42}), SaveOptions::new()).unwrap();
        assert_eq!(save.result(Some(Duration::from_secs(10))), Ok(()));
        assert!(path.join("state/position.json").is_file());
        assert_eq!(context.load(path, ()), Ok(json!({"batch": 42})));
    }

    #[test]
    fn test_context_save_async_cancel_shared() {
        /// Stops the second writer after a partial write and before its vote to publish.
        #[derive(Clone)]
        struct PausedWriter(Arc<LocalProcessBarrier>);

        impl CheckpointableHandler for PausedWriter {
            fn name(&self) -> String {
                "PausedWriter".to_string()
            }
        }

        impl CheckpointableSaver<()> for PausedWriter {
            fn save(
                &self,
                directory: &FileSystemPath,
                checkpointable: &(),
                multiprocessing: &MultiprocessingOptions,
            ) -> Result<(), CheckpointError> {
                let _ = checkpointable;
                if !multiprocessing.is_primary() {
                    directory.join("partial").write(&[1])?;
                    self.0.wait("paused", multiprocessing.barrier_timeout())?;
                    self.0.wait("resume", multiprocessing.barrier_timeout())?;
                }
                Ok(())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let timeout = Some(Duration::from_secs(10));
        let release = Arc::new(LocalProcessBarrier::new(2));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let cancel = |path: &FileSystemPath, mode| {
            let [mut primary, mut peer] = [0, 1].map(|index| {
                let processes = MultiprocessingOptions::new(index, 2)
                    .unwrap()
                    .with_barrier(barrier.clone())
                    .with_barrier_timeout(timeout);
                Context::new(PausedWriter(release.clone()))
                    .with_multiprocessing_options(processes)
                    .with_publication_mode(mode)
                    .save_async(path, (), SaveOptions::new())
                    .unwrap()
            });

            release.wait("paused", timeout).unwrap();
            assert_eq!(peer.cancel(), Cancellation::Requested);
            release.wait("resume", timeout).unwrap();
            (primary.result(timeout), peer.result(timeout))
        };

        for mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let path = FileSystemPath::local(root.path().join("checkpoint"));
            let (primary, peer) = cancel(&path, mode);
            assert_eq!(primary, Err(CheckpointError::Canceled));
            assert_eq!(peer, Err(CheckpointError::Canceled));
            assert_eq!(path.exists(), Ok(false));
            assert_eq!(path.temporary_path().exists(), Ok(false));
        }

        // Report both the cancellation and a failed cleanup on every participant. Discovery skips the leftovers.
        let filesystem = RecordingFileSystem::default().with_interrupted_removal("checkpoint");
        let path = FileSystemPath::new(Arc::new(filesystem), root.path().join("checkpoint"));
        let (primary, peer) = cancel(&path, PublicationMode::CommitFile);
        let error = CheckpointError::FileSystem(FileSystemError::Io {
            path: path.to_string(),
            message: "interrupted removal".to_string(),
        });
        assert_eq!(primary, Err(CheckpointError::Canceled.with_recovery(Err(error.clone()))));
        assert_eq!(
            peer,
            Err(CheckpointError::Canceled.with_recovery(Err(CheckpointError::Barrier {
                key: format!("cleanup:{path}"),
                message: format!("process 0 failed: {error}"),
            }))),
        );
        assert_eq!(path.is_checkpoint_finalized(), Ok(false));
    }

    #[test]
    fn test_context_save_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        let options = SaveOptions::new()
            .with_metrics(BTreeMap::from([("accuracy".to_string(), 0.75)]))
            .with_custom_metadata(json!({"epoch": 2}));

        let handler = JsonHandler::default();
        let config = json!([1, 2]);
        let state = vec![Array::scalar(1u8).unwrap()];
        let checkpointables =
            Checkpointables::new().with("config", &handler, &config).with("state", context.handler(), &state);

        assert_eq!(context.save_checkpointables(&directory, &checkpointables, &options), Ok(()));
        assert!(is_finalized(&directory));
        assert!(!temporary(&directory).exists());
        assert!(!directory.join(COMMIT_SUCCESS_FILE_NAME).exists());

        assert_eq!(load_json(&directory), Ok(json!([1, 2])));
        assert_eq!(context.load(&directory, vec![ArrayType::scalar(DataType::U8)]), Ok(state.clone()));

        // The two values share metrics and timestamps but use different handlers.
        let metadata = PersistedCheckpointMetadata::read(&FileSystemPath::from(directory.as_path())).unwrap();
        assert_eq!(
            metadata.checkpointable_handlers(),
            &BTreeMap::from([
                ("config".to_string(), "JsonHandler".to_string()),
                ("state".to_string(), "ParameterizedHandler".to_string()),
            ]),
        );
        assert_eq!(metadata.metrics(), Some(&BTreeMap::from([("accuracy".to_string(), 0.75)])));
        assert_eq!(metadata.custom_metadata(), &json!({"epoch": 2}));
        assert!(metadata.initialization_timestamp_nanoseconds() > 0);
        assert!(metadata.commit_timestamp_nanoseconds().unwrap() >= metadata.initialization_timestamp_nanoseconds());

        // Invalid names are rejected before anything is written.
        let name = CHECKPOINT_METADATA_FILE_NAME;
        let invalid = Checkpointables::new().with(name, &handler, &config);
        let destination = root.path().join("2");
        assert_eq!(
            context.save_checkpointables(&destination, &invalid, &options),
            Err(CheckpointError::InvalidArgument {
                message: format!("`{name}` is a reserved file name of checkpoints and cannot name a checkpointable"),
            }),
        );
        assert!(!destination.exists());

        // A parent directory has no checkpoint name from which to derive a temporary sibling.
        let parent = directory.join("..");
        assert_eq!(
            context.save_checkpointables(&parent, &checkpointables, &options),
            Err(CheckpointError::InvalidArgument {
                message: format!("checkpoint path `{}` must end in a directory name", parent.display()),
            }),
        );

        for reserved in [temporary(&destination), root.path().join("2.RYFT-PUBLICATION")] {
            assert_eq!(
                context.save_checkpointables(&reserved, &checkpointables, &options),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "checkpoint path `{}` ends in the reserved suffix `{PUBLICATION_SUFFIX}`",
                        reserved.display(),
                    ),
                }),
            );
            assert!(!reserved.exists());
        }
    }

    #[test]
    fn test_context_save_checkpointables_finalize() {
        /// Records where each hook ran and whether the checkpoint was already visible. Fails for zero so the test can
        /// check that the next hook still runs.
        #[derive(Default)]
        struct FinalizingHandler {
            finalized: Mutex<Vec<(FileSystemPath, bool)>>,
        }

        impl CheckpointableHandler for FinalizingHandler {
            fn name(&self) -> String {
                "FinalizingHandler".to_string()
            }

            fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                let finalized = directory.parent().unwrap().is_checkpoint_finalized()?;
                self.finalized.lock().unwrap().push((directory.clone(), finalized));
                match directory.join("number").read()?.as_slice() {
                    b"0" => Err(CheckpointError::InvalidArgument { message: "cannot finalize 0".to_string() }),
                    _ => Ok(()),
                }
            }
        }

        impl CheckpointableSaver<u32> for FinalizingHandler {
            fn save(
                &self,
                directory: &FileSystemPath,
                checkpointable: &u32,
                multiprocessing: &MultiprocessingOptions,
            ) -> Result<(), CheckpointError> {
                if multiprocessing.is_primary() {
                    directory.join("number").write(checkpointable.to_string().as_bytes())?;
                }
                Ok(())
            }
        }

        // Both hooks run once in the published directory, even if the first fails.
        let root = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::from(root.path().join("1"));
        let handler = FinalizingHandler::default();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let save = |index| {
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let entries = Checkpointables::new().with("zero", &handler, &0u32).with("next", &handler, &1u32);
            let context = Context::without_handler().with_multiprocessing_options(processes);
            context.save_checkpointables(&directory, &entries, &SaveOptions::new())
        };

        std::thread::scope(|scope| {
            let peer = scope.spawn(|| save(1));
            let error = CheckpointError::InvalidArgument { message: "cannot finalize 0".to_string() };
            assert_eq!(save(0), Err(error.clone()));
            assert_eq!(
                peer.join().unwrap(),
                Err(CheckpointError::Barrier {
                    key: format!("commit_complete:{directory}"),
                    message: format!("process 0 failed: {error}"),
                }),
            );
        });
        assert_eq!(directory.is_checkpoint_finalized(), Ok(true));
        assert_eq!(
            handler.finalized.lock().unwrap().as_slice(),
            &[(directory.join("zero"), true), (directory.join("next"), true)],
        );
    }

    #[test]
    fn test_context_save_checkpointables_commit_file() {
        // The commit file is the only publication marker for an in-place save. A timestamp would let readers see the
        // checkpoint before the marker was written.
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = Context::without_handler().with_publication_mode(PublicationMode::CommitFile);

        assert_eq!(save_json(&directory, &json!("committed"), &SaveOptions::new(), &context), Ok(()));
        assert!(is_finalized(&directory));
        assert!(directory.join(COMMIT_SUCCESS_FILE_NAME).is_file());
        assert!(!temporary(&directory).exists());
        assert_eq!(
            PersistedCheckpointMetadata::read(&FileSystemPath::from(directory.as_path()))
                .unwrap()
                .commit_timestamp_nanoseconds(),
            None,
        );
        assert_eq!(load_json(&directory), Ok(json!("committed")));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_save_checkpointables_unsupported_publication() {
        let directory = test_object_store_root().join("1");
        let context = Context::without_handler().with_publication_mode(PublicationMode::Atomic);
        assert_eq!(
            save_json(&directory, &json!(1), &SaveOptions::new(), &context),
            Err(CheckpointError::InvalidArgument {
                message: "the file system of `run/1` does not support atomic publication".to_string(),
            }),
        );
        assert_eq!(directory.exists(), Ok(false));
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing() {
        // Each thread offers its own process index as the JSON value. Reading back zero proves that the primary
        // supplied the value in both publication modes.
        for publication_mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let barrier: Arc<dyn ProcessBarrier> = Arc::new(LocalProcessBarrier::new(3));
            let threads = (0..3)
                .map(|process_index| {
                    let directory = root.path().join("1");
                    let multiprocessing = MultiprocessingOptions::new(process_index, 3)
                        .unwrap()
                        .with_barrier(barrier.clone())
                        .with_barrier_timeout(Some(Duration::from_secs(60)));
                    let context = Context::without_handler()
                        .with_publication_mode(publication_mode)
                        .with_multiprocessing_options(multiprocessing);
                    std::thread::spawn(move || {
                        save_json(&directory, &json!(process_index), &SaveOptions::new(), &context)
                    })
                })
                .collect::<Vec<_>>();

            for thread in threads {
                assert_eq!(thread.join().unwrap(), Ok(()));
            }

            let directory = FileSystemPath::from(root.path().join("1"));
            assert_eq!(load_json(&directory), Ok(json!(0)));
            assert_eq!(
                directory.join(COMMIT_SUCCESS_FILE_NAME).exists(),
                Ok(publication_mode == PublicationMode::CommitFile),
            );
        }
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing_disagreement() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let mut saves = [0, 1].map(|index| {
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let entries = OwnedCheckpointables::new().with(["state", "model"][index], JsonHandler::default(), json!(1));
            Context::without_handler()
                .with_multiprocessing_options(processes)
                .save_checkpointables_async(&path, entries, SaveOptions::new())
                .unwrap()
        });

        for save in &mut saves {
            assert_eq!(
                save.result(Some(Duration::from_secs(10))),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "writers disagree on checkpointables or publication options for `{}`",
                        path.display(),
                    ),
                }),
            );
        }
        assert_eq!(FileSystemPath::from(root.path()).list(), Ok(Vec::new()));
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing_failure() {
        // The non-zero primary fails at directory creation, data write or publication. A peer must receive the
        // primary's diagnostic before returning, and the previous step must remain usable in both publication modes.
        for mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let previous = root.path().join("1");
            let context = Context::new(JsonHandler::default()).with_publication_mode(mode);
            context.save(&previous, &json!(1), &SaveOptions::new()).unwrap();

            for (phase, failed) in [
                ("directory_created", "state"),
                ("write_complete", "state/metadata"),
                ("commit_complete", CHECKPOINT_METADATA_FILE_NAME),
            ] {
                let filesystem = Arc::new(RecordingFileSystem::default().with_failing_write(failed));
                let path = FileSystemPath::new(filesystem, root.path().join("2"));
                let barrier = Arc::new(LocalProcessBarrier::new(2));
                let timeout = Some(Duration::from_secs(10));
                let [mut peer, mut primary] = [0, 1].map(|index| {
                    let processes = MultiprocessingOptions::new(index, 2)
                        .unwrap()
                        .with_primary_process(Some(1))
                        .unwrap()
                        .with_barrier(barrier.clone())
                        .with_barrier_timeout(timeout);
                    context
                        .clone()
                        .with_multiprocessing_options(processes)
                        .save_async(&path, json!(2), SaveOptions::new())
                        .unwrap()
                });
                let working = if mode == PublicationMode::Atomic { path.temporary_path() } else { path.clone() };
                let error = CheckpointError::FileSystem(FileSystemError::Io {
                    path: working.join(failed).to_string(),
                    message: "full".to_string(),
                });
                assert_eq!(primary.result(timeout), Err(error.clone()));
                assert_eq!(
                    peer.result(timeout),
                    Err(CheckpointError::Barrier {
                        key: format!("{phase}:{path}"),
                        message: format!("process 1 failed: {error}"),
                    }),
                );
                assert_eq!(working.exists(), Ok(false));
                assert_eq!(path.exists(), Ok(false));
                assert_eq!(context.load(&previous, ()), Ok(json!(1)));
            }
        }
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing_timeout() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let multiprocessing = MultiprocessingOptions::new(0, 2)
            .unwrap()
            .with_barrier(Arc::new(LocalProcessBarrier::new(2)))
            .with_barrier_timeout(Some(Duration::from_millis(10)));
        let context = Context::without_handler().with_multiprocessing_options(multiprocessing);

        // A missing peer fails the first barrier before the primary process can write anything.
        assert_eq!(
            save_json(&directory, &json!(1), &SaveOptions::new(), &context),
            Err(CheckpointError::Barrier {
                key: format!("save_start:{}", directory.display()),
                message: "timed out after 1 of 2 participants arrived".to_string(),
            }),
        );
        assert!(!directory.exists());
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing_without_barrier() {
        // Catch a missing barrier before creating the working directory.
        let root = tempfile::tempdir().unwrap();
        let context =
            Context::without_handler().with_multiprocessing_options(MultiprocessingOptions::new(0, 2).unwrap());
        assert_eq!(
            save_json(root.path().join("1"), &json!(1), &SaveOptions::new(), &context),
            Err(CheckpointError::InvalidArgument {
                message: "2 processes that share a primary process need a barrier".to_string(),
            }),
        );
        assert!(!root.path().join("1").exists());
    }

    #[test]
    fn test_context_save_checkpointables_existing() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = Context::without_handler();
        save_json(&directory, &json!(1), &SaveOptions::new(), &context).unwrap();

        // A rejected overwrite must leave the old value readable.
        assert_eq!(
            save_json(&directory, &json!(2), &SaveOptions::new(), &context),
            Err(CheckpointError::ExistingCheckpoint { path: directory.display().to_string() }),
        );
        assert_eq!(load_json(&directory), Ok(json!(1)));
        assert_eq!(save_json(&directory, &json!(2), &SaveOptions::new().with_overwrite(true), &context), Ok(()));
        assert_eq!(load_json(&directory), Ok(json!(2)));

        // A case-insensitive lookup may find a checkpoint with a similar name. Only remove an exact suffix match.
        let previous = root.path().join("1.RYFT-PUBLICATION");
        fs::rename(&directory, &previous).unwrap();
        let working = temporary(&directory);
        let expected = if working.exists() {
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: working.display().to_string(),
                message: "the path is reserved for publications but something else exists there".to_string(),
            }))
        } else {
            Ok(())
        };
        assert_eq!(save_json(&directory, &json!(3), &SaveOptions::new(), &context), expected);
        assert_eq!(load_json(&previous), Ok(json!(2)));

        // An exact match identifies leftover work from an interrupted save.
        let stale = root.path().join(format!("2{PUBLICATION_SUFFIX}"));
        fs::create_dir(&stale).unwrap();
        fs::write(stale.join("stale"), "").unwrap();
        assert_eq!(save_json(root.path().join("2"), &json!(3), &SaveOptions::new(), &context), Ok(()));
        assert!(!stale.exists());
        assert!(!root.path().join("2").join("stale").exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_context_save_checkpointables_overwrite_symlink() {
        let root = tempfile::tempdir().unwrap();
        let (original, latest) = (root.path().join("1"), root.path().join("latest"));
        let context = Context::without_handler();
        save_json(&original, &json!(1), &SaveOptions::new(), &context).unwrap();
        symlink(&original, &latest).unwrap();

        save_json(&latest, &json!(2), &SaveOptions::new().with_overwrite(true), &context).unwrap();
        assert_eq!(load_json(&original), Ok(json!(1)));
        assert_eq!(load_json(&latest), Ok(json!(2)));
    }

    #[test]
    fn test_context_save_checkpointables_interrupted_overwrite() {
        let state = Array::scalar(7u8).unwrap();
        for publication_mode in [PublicationMode::Atomic, PublicationMode::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
            let path = FileSystemPath::new(filesystem, root.path().join("1"));
            let context = test_context().with_publication_mode(publication_mode);
            context.save(&path, &state, &SaveOptions::new()).unwrap();

            // If removal stops after losing the arrays, discovery must already ignore the old checkpoint.
            assert_eq!(
                context.save(&path, &state, &SaveOptions::new().with_overwrite(true)),
                Err(CheckpointError::FileSystem(FileSystemError::Io {
                    path: path.to_string(),
                    message: "interrupted removal".to_string(),
                })),
            );
            assert_eq!(path.is_checkpoint_finalized(), Ok(false));
        }
    }

    #[test]
    fn test_context_save_checkpointables_failed_directory_sync() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = RecordingFileSystem::default().with_failing_write("1");
        let path = FileSystemPath::new(Arc::new(filesystem), root.path().join("1"));
        let context = test_context().with_publication_mode(PublicationMode::Atomic);
        let value = Array::scalar(7u8).unwrap();

        // An error synchronizing the parent after a successful rename must leave the published data intact.
        assert_eq!(
            context.save(&path, &value, &SaveOptions::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: path.to_string(),
                message: "full".to_string(),
            })),
        );
        assert_eq!(path.is_checkpoint_finalized(), Ok(true));
        assert_eq!(context.load(&path, ArrayType::scalar(DataType::U8)), Ok(value));
    }

    #[test]
    fn test_context_save_checkpointables_failed_commit() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = RecordingFileSystem::default()
            .with_failing_write(COMMIT_SUCCESS_FILE_NAME)
            .with_interrupted_removal("1");
        let path = FileSystemPath::new(Arc::new(filesystem), root.path().join("1"));
        let context = test_context().with_publication_mode(PublicationMode::CommitFile);

        // Fail the commit after creating its marker, then interrupt cleanup after marker removal. Readers must still
        // skip this checkpoint.
        assert_eq!(
            context.save(&path, &Array::scalar(7u8).unwrap(), &SaveOptions::new()),
            Err(CheckpointError::Recovery {
                source: Box::new(CheckpointError::FileSystem(FileSystemError::Io {
                    path: path.join(COMMIT_SUCCESS_FILE_NAME).to_string(),
                    message: "full".to_string(),
                })),
                recovery: Box::new(CheckpointError::FileSystem(FileSystemError::Io {
                    path: path.to_string(),
                    message: "interrupted removal".to_string(),
                })),
            }),
        );
        assert_eq!(path.is_checkpoint_finalized(), Ok(false));
    }

    #[test]
    fn test_context_save_checkpointables_failure() {
        // Overwrite has already removed the old checkpoint. A failure creating the entry directory or writing its
        // contents must remove the partial replacement as well.
        for (publication_mode, failed) in [
            (PublicationMode::Atomic, "config"),
            (PublicationMode::Atomic, "config/metadata"),
            (PublicationMode::CommitFile, "config/metadata"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let context = Context::without_handler().with_publication_mode(publication_mode);
            let directory = root.path().join("1");
            save_json(&directory, &json!(1), &SaveOptions::new(), &context).unwrap();

            let filesystem = RecordingFileSystem::default().with_failing_write(failed);
            let path = FileSystemPath::new(Arc::new(filesystem), &directory);
            let working =
                if publication_mode == PublicationMode::Atomic { path.temporary_path() } else { path.clone() };
            assert_eq!(
                save_json(&path, &json!(2), &SaveOptions::new().with_overwrite(true), &context),
                Err(CheckpointError::FileSystem(FileSystemError::Io {
                    path: working.join(failed).to_string(),
                    message: "full".to_string(),
                })),
            );
            assert_eq!(FileSystemPath::from(root.path()).list(), Ok(Vec::new()));
        }
    }

    #[test]
    fn test_context_save_checkpointables_async() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("step");
        let context = test_context();
        let mut save = {
            let entries = OwnedCheckpointables::new()
                .with("config", JsonHandler::default(), json!({"layers": 2}))
                .with("state", context.handler().clone(), Array::scalar(3u8).unwrap());
            Context::without_handler().save_checkpointables_async(&path, entries, SaveOptions::new()).unwrap()
        };
        assert_eq!(save.result(Some(Duration::from_secs(10))), Ok(()));
        assert_eq!(load_json(&path), Ok(json!({"layers": 2})));
        assert_eq!(context.load(&path, ArrayType::scalar(DataType::U8)), Ok(Array::scalar(3u8).unwrap()));
    }

    #[test]
    fn test_context_save_checkpointables_async_failure() {
        let root = tempfile::tempdir().unwrap();
        let context = Context::without_handler();
        let timeout = Some(Duration::from_secs(10));
        let path = root.path().join("checkpoint");

        let json = JsonHandler::default();
        let duplicate =
            OwnedCheckpointables::new()
                .with("Config", json.clone(), json!(1))
                .with("config", json.clone(), json!(2));
        let mut save = context.save_checkpointables_async(&path, duplicate, SaveOptions::new()).unwrap();
        assert_eq!(
            save.result(timeout),
            Err(CheckpointError::InvalidArgument {
                message: "checkpointable `config` is saved more than once ignoring case".to_string(),
            }),
        );
        assert_eq!(FileSystemPath::from(root.path()).list(), Ok(Vec::new()));

        // The second write fails after the first entry has already reached disk. Neither entry can be published.
        let filesystem = RecordingFileSystem::default().with_failing_write("config/metadata");
        let path = FileSystemPath::new(Arc::new(filesystem), path);
        let entries = OwnedCheckpointables::new().with("state", json.clone(), json!(1)).with("config", json, json!(2));
        let mut save = context.save_checkpointables_async(&path, entries, SaveOptions::new()).unwrap();
        assert_eq!(
            save.result(timeout),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: path.temporary_path().join("config/metadata").to_string(),
                message: "full".to_string(),
            })),
        );
        assert_eq!(FileSystemPath::from(root.path()).list(), Ok(Vec::new()));
    }

    #[test]
    fn test_context_save_entries_canceled_overwrite() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(1), &SaveOptions::new()).unwrap();

        // Hold the worker before validation. A canceled overwrite must leave the old value in place.
        let timeout = Some(Duration::from_secs(10));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let release = barrier.clone();
        let destination = FileSystemPath::local(&path);
        let mut response =
            AsyncResponse::spawn("test", "checkpoint", &TransferContext::default(), move |operation_context| {
                barrier.wait("start", timeout)?;
                let state = json!(2);
                let entries = Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, context.handler(), &state);
                context.save_entries(
                    destination.with_context(operation_context),
                    &entries,
                    &SaveOptions::new().with_overwrite(true),
                )
            })
            .unwrap();

        assert_eq!(response.cancel(), Cancellation::Requested);
        release.wait("start", timeout).unwrap();
        assert_eq!(response.result(timeout), Err(CheckpointError::Canceled));
        assert_eq!(Context::new(JsonHandler::default()).load(&path, ()), Ok(json!(1)));
    }

    #[test]
    fn test_context_save_entries_with() {
        let root = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(root.path().join("checkpoint"));
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let operations = [TransferContext::default(), TransferContext::default()];
        let save = |index| {
            let processes = MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)));
            let context = Context::new(JsonHandler::default()).with_multiprocessing_options(processes);
            let directory = path.clone().with_context(&operations[index]);
            let value = json!(index);
            let entries = Checkpointables::new().with("state", context.handler(), &value);
            context.save_entries_with(directory, &entries, &SaveOptions::new(), |_, _| {
                // Only the primary verifies the entries. A peer can still cancel during verification.
                assert_eq!(index, 0);
                assert!(operations[1].cancel());
                Ok(())
            })
        };

        thread::scope(|scope| {
            let peer = scope.spawn(|| save(1));
            assert_eq!(save(0), Err(CheckpointError::Canceled));
            assert_eq!(peer.join().unwrap(), Err(CheckpointError::Canceled));
        });
        assert_eq!(path.exists(), Ok(false));
        assert_eq!(path.temporary_path().exists(), Ok(false));
    }

    #[test]
    fn test_validate_checkpointable_name() {
        assert_eq!(validate_checkpointable_name("weights.pending"), Ok(()));
        assert_eq!(validate_checkpointable_name("weights.lock"), Ok(()));
        for name in ["_checkpoint_metadata.RYFT-PENDING", "state.ryft-lock", "_checkpoint_metadata.Ryft-Lock"] {
            assert_eq!(
                validate_checkpointable_name(name),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "`{name}` is a reserved file name of checkpoints and cannot name a checkpointable",
                    ),
                }),
            );
        }
    }
}
