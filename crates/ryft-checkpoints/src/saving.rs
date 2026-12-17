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
//!   - [`PublicationMode::AtomicRename`] writes to `<path>.ryft-checkpoint-tmp`, records a commit timestamp and
//!     renames the directory to `path`.
//!   - [`PublicationMode::CommitFile`] writes directly to `path` and creates `commit_success.txt` last. The metadata
//!     omits the commit timestamp so readers wait for the file.
//!
//! The primary then calls [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize) for each entry.
//! An error from a hook leaves the published checkpoint in place. Overwriting removes the previous checkpoint before
//! writing begins, so a failure earlier in the save can leave no checkpoint at all.
//!
//! # Saving While Training Continues
//!
//! [`Context::save_async`] runs [`Context::save`] on a background thread. Each call starts an independent worker.
//! Wait for its [`AsyncResponse`] before loading the checkpoint or starting another save at the same path.
//! A [`Checkpointer`](crate::training::Checkpointer) manages this wait for you and keeps at most one save in flight.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
use crate::paths::{COMMIT_SUCCESS_FILE, TEMPORARY_DIRECTORY_SUFFIX, is_child_name};
use crate::{
    AsyncResponse, CheckpointError, CheckpointPath, CheckpointableSaver, Context, MultiprocessingOptions,
    PersistedCheckpointMetadata, PublicationMode,
};

/// Name of the entry written by [`Context::save`] and restored by [`Context::load`].
pub const STATE_CHECKPOINTABLE_NAME: &str = "state";

/// Controls one save and the metrics and custom metadata it records.
///
/// [`Self::with_overwrite`] controls what happens if the destination exists. [`Self::with_force`] controls whether a
/// [`training::Checkpointer`](crate::training::Checkpointer) consults its save policy. The two choices are independent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SaveOptions {
    /// Whether to remove the existing destination before writing.
    overwrite: bool,

    /// Whether a [`training::Checkpointer`](crate::training::Checkpointer) should bypass its save decision policy.
    force: bool,

    /// Named measurements to include in [`PersistedCheckpointMetadata`].
    metrics: Option<BTreeMap<String, f64>>,

    /// Custom JSON value to include in [`PersistedCheckpointMetadata`].
    custom_metadata: serde_json::Value,
}

impl SaveOptions {
    /// Creates options that preserve existing checkpoints and respect the training save policy. Metrics are absent and
    /// custom metadata is JSON `null`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets whether to replace an existing checkpoint. With `true`, the writer removes the previous checkpoint before
    /// writing its replacement. A failed save can therefore lose the previous checkpoint. With `false`, an existing
    /// destination yields [`CheckpointError::ExistingCheckpoint`].
    #[inline]
    pub fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Sets whether a [`training::Checkpointer`](crate::training::Checkpointer) skips its save decision policy. Even a
    /// forced save requires a step newer than the latest checkpoint. The functions in this module ignore this flag.
    #[inline]
    pub fn with_force(mut self, force: bool) -> Self {
        self.force = force;
        self
    }

    /// Records named measurements for this checkpoint. For example, [`training::BestN`](crate::training::BestN) can use
    /// a loss metric to decide which checkpoints to keep.
    #[inline]
    pub fn with_metrics(mut self, metrics: BTreeMap<String, f64>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Stores a JSON value for the checkpoint. See [`PersistedCheckpointMetadata::custom_metadata`].
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns whether the writer may remove an existing destination before saving.
    #[inline]
    pub fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Returns whether a [`training::Checkpointer`](crate::training::Checkpointer) bypasses its save decision policy.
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

/// A collection of values to publish together. Each entry borrows a value and its [`CheckpointableSaver`].
/// Handlers can differ between entries, so the same checkpoint can hold both model parameters and JSON.
///
/// [`Context::save_checkpointables`] validates names before writing. Each name must be one non-empty path component
/// other than `.` or `..`. Slashes, backslashes, NUL and the reserved names [`CHECKPOINT_METADATA_FILE_NAME`] and
/// [`COMMIT_SUCCESS_FILE`] are invalid. Reserved names ignore ASCII case. Names must also be unique after lowercasing,
/// so `Config` and `config` cannot collide when moving a checkpoint between file systems.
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
        mut self,
        name: N,
        handler: &'o H,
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

    /// Maps each checkpointable name to the handler name recorded in [`PersistedCheckpointMetadata`].
    fn handlers(&self) -> BTreeMap<String, String> {
        self.entries
            .iter()
            .map(|(name, checkpointable)| (name.clone(), checkpointable.handler_name()))
            .collect()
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
    pub fn save<P: Into<CheckpointPath>, S: ?Sized>(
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
    /// Returns [`CheckpointError::Io`] if the thread cannot start. Once started, the worker reports save errors
    /// through the response.
    #[inline]
    pub fn save_async<P: Into<CheckpointPath>, S>(
        &self,
        path: P,
        state: S,
        options: SaveOptions,
    ) -> Result<AsyncResponse<()>, CheckpointError>
    where
        H: 'static + Clone + Send + CheckpointableSaver<S>,
        S: 'static + Send,
    {
        let path = path.into();
        let context = self.clone();
        AsyncResponse::spawn("ryft-checkpoint-save", &path.to_string(), move || context.save(path, &state, &options))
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
    /// With [`PublicationMode::AtomicRename`], the primary also removes a stale temporary directory with the exact
    /// expected name.
    ///
    /// If writing fails, the primary attempts to remove the working directory. It cannot restore a checkpoint removed
    /// by an overwrite. After publication, a failed barrier or handler hook leaves the new checkpoint in place. The
    /// primary runs every finalization hook in insertion order and returns the first error, including any error from
    /// the final barrier.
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
    ///     a directory name or one ending in [`TEMPORARY_DIRECTORY_SUFFIX`] ignoring case. It also covers requesting
    ///     atomic renames on a file system that lacks them or sharing a primary without a barrier.
    ///   - [`CheckpointError::ExistingCheckpoint`] indicates an existing destination with [`SaveOptions::overwrite`]
    ///     disabled or a collision at the temporary path.
    ///   - [`CheckpointError::Io`] reports file system failures and [`CheckpointError::Barrier`] reports
    ///     synchronization failures. Errors from handlers also propagate.
    ///   - [`CheckpointError::Recovery`] preserves both the original error and a subsequent cleanup failure.
    pub fn save_checkpointables<P: Into<CheckpointPath>>(
        &self,
        path: P,
        checkpointables: &Checkpointables<'_>,
        options: &SaveOptions,
    ) -> Result<(), CheckpointError> {
        checkpointables.validate()?;
        let directory = path.into();

        // Reserve every case variant for new saves. Older checkpoints can still have a differently capitalized suffix.
        if directory.checkpoint_name()?.to_ascii_lowercase().ends_with(TEMPORARY_DIRECTORY_SUFFIX) {
            return Err(CheckpointError::InvalidArgument {
                message: format!(
                    "checkpoint path `{directory}` ends in the reserved suffix `{TEMPORARY_DIRECTORY_SUFFIX}`"
                ),
            });
        }

        let multiprocessing = self.multiprocessing_options();
        let primary = multiprocessing.is_primary();
        let publication_mode = self
            .publication_mode()
            .unwrap_or_else(|| PublicationMode::for_filesystem(directory.filesystem().as_ref()));
        if publication_mode == PublicationMode::AtomicRename && !directory.filesystem().supports_atomic_renames() {
            return Err(CheckpointError::InvalidArgument {
                message: format!("the file system of `{directory}` does not support atomic renames"),
            });
        }

        let working = match publication_mode {
            PublicationMode::AtomicRename => directory.temporary_path(),
            PublicationMode::CommitFile => directory.clone(),
        };

        multiprocessing.synchronize(&format!("save_start:{directory}"))?;

        if primary {
            let exists = directory.exists()?;
            if exists && !options.overwrite() {
                return Err(CheckpointError::ExistingCheckpoint { path: directory.to_string() });
            }

            // A case-insensitive lookup can find a real checkpoint with a differently capitalized suffix. Verify the
            // exact spelling in the parent listing before deleting anything. Joining `.` also handles a bare relative
            // path.
            if publication_mode == PublicationMode::AtomicRename && working.exists()? {
                let siblings = working.parent().unwrap().join(".").list()?;
                let name = working.checkpoint_name()?;
                if !working.is_directory()? || !siblings.iter().any(|sibling| sibling == name) {
                    return Err(CheckpointError::ExistingCheckpoint { path: working.to_string() });
                }
                working.remove()?;
            }

            if exists {
                directory.remove_checkpoint()?;
            }

            working.create_directory()?;
            if let Err(error) = checkpointables.names().try_for_each(|name| working.join(name).create_directory()) {
                return Err(error.with_recovery(working.remove_checkpoint()));
            }
        }

        // Handlers can coordinate shard writes internally. All processes must enter the same handlers in the same
        // order, even when only the primary writes the data.
        let initialization_timestamp_nanoseconds = timestamp_nanoseconds();
        let written = multiprocessing.synchronize(&format!("directory_created:{directory}")).and_then(|()| {
            for (name, checkpointable) in &checkpointables.entries {
                checkpointable.save(&working.join(name), multiprocessing)?;
            }
            multiprocessing.synchronize(&format!("write_complete:{directory}"))
        });

        if !primary {
            written?;
            return multiprocessing.synchronize(&format!("commit_complete:{directory}"));
        }

        // Only the primary publishes or cleans up. Peers wait for the publication barrier before returning.
        let published = written.and_then(|()| {
            let metadata =
                PersistedCheckpointMetadata::new(checkpointables.handlers(), initialization_timestamp_nanoseconds)
                    .with_metrics(options.metrics().cloned())
                    .with_custom_metadata(options.custom_metadata().clone());

            match publication_mode {
                PublicationMode::AtomicRename => {
                    metadata.with_commit_timestamp_nanoseconds(timestamp_nanoseconds()).write(&working)?;
                    working.rename(&directory)
                }
                PublicationMode::CommitFile => {
                    metadata.write(&working)?;
                    working.join(COMMIT_SUCCESS_FILE).write(&[])
                }
            }
        });

        if let Err(error) = published {
            // The commit file can be visible even if flushing it failed. Remove the markers before deleting data so
            // readers skip the checkpoint if cleanup itself fails midway.
            return Err(error.with_recovery(working.remove_checkpoint()));
        }

        // Peers can return as soon as publication finishes. Use eager `and` below so every hook runs even if the
        // barrier or an earlier hook failed, while preserving the first error.
        let mut result = multiprocessing.synchronize(&format!("commit_complete:{directory}"));
        for (name, checkpointable) in &checkpointables.entries {
            result = result.and(checkpointable.finalize(&directory.join(name)));
        }
        result
    }
}

/// Erases the concrete types of a borrowed value and its saver so that [`Checkpointables`] can mix different kinds
/// of entries.
trait BoundCheckpointable {
    /// Returns the [handler name](crate::CheckpointableHandler::name) to store in the checkpoint metadata.
    fn handler_name(&self) -> String;

    /// Passes the bound value and this process's role to [`CheckpointableSaver::save`] in the working directory.
    fn save(&self, directory: &CheckpointPath, multiprocessing: &MultiprocessingOptions)
    -> Result<(), CheckpointError>;

    /// Calls [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize) with the published directory.
    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError>;
}

/// Pairs a value of type `T` with a compatible saver of type `H` before [`BoundCheckpointable`] erases both types.
struct HandledCheckpointable<'o, H, T: ?Sized> {
    /// Handler borrowed through the finalization hook.
    handler: &'o H,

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
        directory: &CheckpointPath,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        self.handler.save(directory, self.checkpointable, multiprocessing)
    }

    #[inline]
    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        self.handler.finalize(directory)
    }
}

/// Checks that `name` identifies a single child directory and avoids the reserved files listed in [`Checkpointables`].
pub(crate) fn validate_checkpointable_name(name: &str) -> Result<(), CheckpointError> {
    if !is_child_name(name) {
        return Err(CheckpointError::InvalidArgument {
            message: format!("`{name}` is not a valid checkpointable name, which must be a single path component"),
        });
    }

    if name.eq_ignore_ascii_case(CHECKPOINT_METADATA_FILE_NAME) || name.eq_ignore_ascii_case(COMMIT_SUCCESS_FILE) {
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
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, ArrayType, DataType};

    use crate::contexts::tests::test_context;
    use crate::tests::RecordingFileSystem;
    use crate::{CheckpointableHandler, JsonHandler, LocalProcessBarrier, ProcessBarrier, load_checkpointable};

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;

    use super::*;

    /// Returns `true` if `path` is a finalized checkpoint on the local file system.
    fn is_finalized(path: &Path) -> bool {
        CheckpointPath::from(path).is_checkpoint_finalized().unwrap()
    }

    /// Returns the temporary sibling used to publish `path` by rename.
    fn temporary(path: &Path) -> PathBuf {
        CheckpointPath::from(path).temporary_path().path().to_path_buf()
    }

    /// Saves `value` under `config` in a checkpoint containing only JSON.
    fn save_json<P: Into<CheckpointPath>>(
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
    fn load_json<P: Into<CheckpointPath>>(path: P) -> Result<serde_json::Value, CheckpointError> {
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
    fn test_checkpointables_with() {
        let handler = JsonHandler::default();
        let (first, second) = (json!(1), json!(2));
        let checkpointables = Checkpointables::new().with("second", &handler, &second).with("first", &handler, &first);
        assert_eq!(checkpointables.names().collect::<Vec<_>>(), vec!["second", "first"]);
        assert_eq!(format!("{checkpointables:?}"), r#"{"first": "JsonHandler", "second": "JsonHandler"}"#);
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

        for name in [COMMIT_SUCCESS_FILE, "_checkpoint_metadata", "COMMIT_SUCCESS.TXT"] {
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
    fn test_context_save() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), vec![Array::scalar(3u8).unwrap()]);
        assert_eq!(context.save(&directory, &state, &SaveOptions::new()), Ok(()));
        assert!(is_finalized(&directory));
        assert!(directory.join(STATE_CHECKPOINTABLE_NAME).is_dir());

        // The one-entry shortcut must record the same handler name as an explicit collection.
        let metadata = PersistedCheckpointMetadata::read(&CheckpointPath::from(directory.as_path())).unwrap();
        assert_eq!(
            metadata.checkpointable_handlers(),
            &BTreeMap::from([("state".to_string(), "ParameterizedHandler".to_string())]),
        );
        let structure = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
        assert_eq!(context.load(&directory, structure), Ok(state));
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
        assert!(!directory.join(COMMIT_SUCCESS_FILE).exists());

        assert_eq!(load_json(&directory), Ok(json!([1, 2])));
        assert_eq!(context.load(&directory, vec![ArrayType::scalar(DataType::U8)]), Ok(state.clone()));

        // The two values share metrics and timestamps but use different handlers.
        let metadata = PersistedCheckpointMetadata::read(&CheckpointPath::from(directory.as_path())).unwrap();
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

        for reserved in [temporary(&destination), root.path().join("2.RYFT-CHECKPOINT-TMP")] {
            assert_eq!(
                context.save_checkpointables(&reserved, &checkpointables, &options),
                Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "checkpoint path `{}` ends in the reserved suffix `{TEMPORARY_DIRECTORY_SUFFIX}`",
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
            finalized: Mutex<Vec<(CheckpointPath, bool)>>,
        }

        impl CheckpointableHandler for FinalizingHandler {
            fn name(&self) -> String {
                "FinalizingHandler".to_string()
            }

            fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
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
                directory: &CheckpointPath,
                checkpointable: &u32,
                multiprocessing: &MultiprocessingOptions,
            ) -> Result<(), CheckpointError> {
                let _ = multiprocessing;
                directory.join("number").write(checkpointable.to_string().as_bytes())
            }
        }

        // Both hooks run once in the published directory, even if the first fails.
        let root = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(root.path().join("1"));
        let handler = FinalizingHandler::default();
        let checkpointables = Checkpointables::new().with("zero", &handler, &0u32).with("next", &handler, &1u32);

        assert_eq!(
            Context::without_handler().save_checkpointables(&directory, &checkpointables, &SaveOptions::new()),
            Err(CheckpointError::InvalidArgument { message: "cannot finalize 0".to_string() }),
        );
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
        assert!(directory.join(COMMIT_SUCCESS_FILE).is_file());
        assert!(!temporary(&directory).exists());
        assert_eq!(
            PersistedCheckpointMetadata::read(&CheckpointPath::from(directory.as_path()))
                .unwrap()
                .commit_timestamp_nanoseconds(),
            None,
        );
        assert_eq!(load_json(&directory), Ok(json!("committed")));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_context_save_checkpointables_unsupported_rename() {
        let directory = test_object_store_root().join("1");
        let context = Context::without_handler().with_publication_mode(PublicationMode::AtomicRename);
        assert_eq!(
            save_json(&directory, &json!(1), &SaveOptions::new(), &context),
            Err(CheckpointError::InvalidArgument {
                message: "the file system of `run/1` does not support atomic renames".to_string(),
            }),
        );
        assert_eq!(directory.exists(), Ok(false));
    }

    #[test]
    fn test_context_save_checkpointables_multiprocessing() {
        // Each thread offers its own process index as the JSON value. Reading back zero proves that the primary
        // supplied the value in both publication modes.
        for publication_mode in [PublicationMode::AtomicRename, PublicationMode::CommitFile] {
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

            let directory = CheckpointPath::from(root.path().join("1"));
            assert_eq!(load_json(&directory), Ok(json!(0)));
            assert_eq!(
                directory.join(COMMIT_SUCCESS_FILE).exists(),
                Ok(publication_mode == PublicationMode::CommitFile),
            );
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
                message: "2 processes that share a primary process need a barrier to save a checkpoint together"
                    .to_string(),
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

        // Older writers allowed case variants of the reserved suffix. Even a case-insensitive lookup must preserve this
        // checkpoint.
        let previous = root.path().join("1.RYFT-CHECKPOINT-TMP");
        fs::rename(&directory, &previous).unwrap();
        let working = temporary(&directory);
        let expected = if working.exists() {
            Err(CheckpointError::ExistingCheckpoint { path: working.display().to_string() })
        } else {
            Ok(())
        };
        assert_eq!(save_json(&directory, &json!(3), &SaveOptions::new(), &context), expected);
        assert_eq!(load_json(&previous), Ok(json!(2)));

        // An exact match identifies leftover work from an interrupted save.
        let stale = root.path().join(format!("2{TEMPORARY_DIRECTORY_SUFFIX}"));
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
        for publication_mode in [PublicationMode::AtomicRename, PublicationMode::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
            let path = CheckpointPath::new(filesystem, root.path().join("1"));
            let context = test_context().with_publication_mode(publication_mode);
            context.save(&path, &state, &SaveOptions::new()).unwrap();

            // If removal stops after losing the arrays, discovery must already ignore the old checkpoint.
            assert_eq!(
                context.save(&path, &state, &SaveOptions::new().with_overwrite(true)),
                Err(CheckpointError::Io { path: path.to_string(), message: "interrupted removal".to_string() }),
            );
            assert_eq!(path.is_checkpoint_finalized(), Ok(false));
        }
    }

    #[test]
    fn test_context_save_checkpointables_failed_commit() {
        let root = tempfile::tempdir().unwrap();
        let filesystem =
            RecordingFileSystem::default().with_failing_write(COMMIT_SUCCESS_FILE).with_interrupted_removal("1");
        let path = CheckpointPath::new(Arc::new(filesystem), root.path().join("1"));
        let context = test_context().with_publication_mode(PublicationMode::CommitFile);

        // Fail the commit after creating its marker, then interrupt cleanup after marker removal. Readers must still
        // skip this checkpoint.
        assert_eq!(
            context.save(&path, &Array::scalar(7u8).unwrap(), &SaveOptions::new()),
            Err(CheckpointError::Recovery {
                source: Box::new(CheckpointError::Io {
                    path: path.join(COMMIT_SUCCESS_FILE).to_string(),
                    message: "full".to_string(),
                }),
                recovery: Box::new(CheckpointError::Io {
                    path: path.to_string(),
                    message: "interrupted removal".to_string(),
                }),
            }),
        );
        assert_eq!(path.is_checkpoint_finalized(), Ok(false));
    }

    #[test]
    fn test_context_save_checkpointables_failure() {
        // Overwrite has already removed the old checkpoint. A failure creating the entry directory or writing its
        // contents must remove the partial replacement as well.
        for (publication_mode, failed) in [
            (PublicationMode::AtomicRename, "config"),
            (PublicationMode::AtomicRename, "config/metadata"),
            (PublicationMode::CommitFile, "config/metadata"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let context = Context::without_handler().with_publication_mode(publication_mode);
            let directory = root.path().join("1");
            save_json(&directory, &json!(1), &SaveOptions::new(), &context).unwrap();

            let filesystem = RecordingFileSystem::default().with_failing_write(failed);
            let path = CheckpointPath::new(Arc::new(filesystem), &directory);
            let working =
                if publication_mode == PublicationMode::AtomicRename { path.temporary_path() } else { path.clone() };
            assert_eq!(
                save_json(&path, &json!(2), &SaveOptions::new().with_overwrite(true), &context),
                Err(CheckpointError::Io { path: working.join(failed).to_string(), message: "full".to_string() }),
            );
            assert_eq!(CheckpointPath::from(root.path()).list(), Ok(Vec::new()));
        }
    }
}
