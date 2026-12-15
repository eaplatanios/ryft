//! Saving parameter structures and other named values in a checkpoint directory.
//!
//! [`save`] stores one parameter structure under [`STATE_CHECKPOINTABLE_NAME`] using the
//! [`ParameterizedHandler`](crate::handlers::ParameterizedHandler) of its [`Context`]. Use [`save_checkpointables`] to
//! store several values together. [`Checkpointables`] binds each value to a name and a [`CheckpointableSaver`] that
//! writes it into a subdirectory of that name.
//!
//! The writer records [`StepMetadata`] after all the values have been written. How it publishes the checkpoint depends
//! on the [`Atomicity`] mode, which defaults to the mode supported by the file system (see the
//! [`paths`](crate::paths#atomicity) module).
//!
//! ```text
//!   save_checkpointables(path, checkpointables, options, context)
//!     │
//!     ├─▶ remove `path` when `overwrite`, or fail when it exists
//!     ├─▶ create the working directory and one subdirectory per checkpointable
//!     │     (`<path>.ryft-checkpoint-tmp` for `Rename`, `path` itself for `CommitFile`)
//!     ├─▶ `CheckpointableSaver::save` into every subdirectory ┄┄▶ remove the working directory and return the error
//!     ├─▶ `StepMetadata::write`, with the commit timestamp for `Rename` only
//!     ├─▶ rename the working directory to `path` (`Rename`) or write `commit_success.txt` (`CommitFile`)
//!     └─▶ `CheckpointableHandler::finalize` of every checkpointable
//! ```
//!
//! [`save_async`] runs the same steps on a background thread and returns an [`AsyncResponse`]. Every call is
//! independent, so callers that save to the same path must wait for one save before they start the next. A
//! [`training::Checkpointer`](crate::training::Checkpointer) keeps at most one save in flight instead.

use std::collections::{BTreeMap, HashSet};
use std::fmt::{Debug, Formatter};
use std::time::{SystemTime, UNIX_EPOCH};

use ryft_core::Parameterized;

use crate::metadata::STEP_METADATA_FILE_NAME;
use crate::paths::{
    COMMIT_SUCCESS_FILE, TEMPORARY_DIRECTORY_SUFFIX, checkpoint_name, is_child_name, remove_checkpoint, temporary_path,
};
use crate::{
    AsyncResponse, Atomicity, CheckpointError, CheckpointPath, CheckpointableSaver, Context, LeafHandler,
    MultiprocessingOptions, StepMetadata,
};

// TODO(eaplatanios): Review this module.

/// Name of the parameter structure written by [`save`] and restored by [`load`](crate::loading::load).
pub const STATE_CHECKPOINTABLE_NAME: &str = "state";

/// Options for one save, including the metrics and custom metadata to record.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SaveOptions {
    /// Whether an existing checkpoint at the destination is replaced.
    overwrite: bool,

    /// Whether a [`training::Checkpointer`](crate::training::Checkpointer) saves regardless of its save decision
    /// policy.
    force: bool,

    /// Metrics to record in the [`StepMetadata`] of the checkpoint, if any.
    metrics: Option<BTreeMap<String, f64>>,

    /// Free-form custom metadata to record in the [`StepMetadata`] of the checkpoint.
    custom_metadata: serde_json::Value,
}

impl SaveOptions {
    /// Creates new [`SaveOptions`] that neither overwrite nor force and that record neither metrics nor custom
    /// metadata.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with the provided `overwrite` flag, which replaces an existing checkpoint at the
    /// destination when it is set.
    #[inline]
    pub fn with_overwrite(mut self, overwrite: bool) -> Self {
        self.overwrite = overwrite;
        self
    }

    /// Returns these options with the provided `force` flag, which makes a
    /// [`training::Checkpointer`](crate::training::Checkpointer) save regardless of its save decision policy when it is
    /// set. The saving functions of this module ignore it.
    #[inline]
    pub fn with_force(mut self, force: bool) -> Self {
        self.force = force;
        self
    }

    /// Returns these options with the provided metrics.
    #[inline]
    pub fn with_metrics(mut self, metrics: BTreeMap<String, f64>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Returns these options with the provided free-form custom metadata.
    #[inline]
    pub fn with_custom_metadata(mut self, custom_metadata: serde_json::Value) -> Self {
        self.custom_metadata = custom_metadata;
        self
    }

    /// Returns whether an existing checkpoint at the destination is replaced.
    #[inline]
    pub fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Returns whether a [`training::Checkpointer`](crate::training::Checkpointer) saves regardless of its save
    /// decision policy.
    #[inline]
    pub fn force(&self) -> bool {
        self.force
    }

    /// Returns the metrics to record, if any.
    #[inline]
    pub fn metrics(&self) -> Option<&BTreeMap<String, f64>> {
        self.metrics.as_ref()
    }

    /// Returns the free-form custom metadata to record.
    #[inline]
    pub fn custom_metadata(&self) -> &serde_json::Value {
        &self.custom_metadata
    }
}

/// Named values to save together, each bound to the [`CheckpointableSaver`] that writes it.
///
/// Names are validated when the checkpointables are saved. A name must be a single non-empty path component other than
/// `.` and `..`, must not be a reserved file name of checkpoints (i.e., [`STEP_METADATA_FILE_NAME`] and
/// [`COMMIT_SUCCESS_FILE`]), and must be unique within one save. Names are compared in lowercase so checkpoints can be
/// moved between file systems with different case sensitivity.
#[derive(Default)]
pub struct Checkpointables<'o> {
    /// Name of every checkpointable together with the checkpointable bound to its saver, in insertion order.
    entries: Vec<(String, Box<dyn 'o + BoundCheckpointable>)>,
}

impl<'o> Checkpointables<'o> {
    /// Creates new empty [`Checkpointables`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these checkpointables with `checkpointable` saved by `handler` under the name `name`.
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
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(name, _)| name.as_str())
    }

    /// Returns the name of the handler of every checkpointable, keyed by the name of the checkpointable, which is what
    /// the [`StepMetadata`] of the checkpoint records.
    fn handlers(&self) -> BTreeMap<String, String> {
        self.entries
            .iter()
            .map(|(name, checkpointable)| (name.clone(), checkpointable.handler_name()))
            .collect()
    }

    /// Validates the names of these checkpointables, as the [type documentation](Self) describes.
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
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_map().entries(self.handlers()).finish()
    }
}

/// Saves the parameter structure `state` at `path` as the single checkpointable [`STATE_CHECKPOINTABLE_NAME`]. The
/// [`Context::parameterized_handler`] of `context` writes the structure. See [`save_checkpointables`] for the
/// publication and overwrite rules.
///
/// # Errors
///
/// Returns the errors of [`save_checkpointables`].
pub fn save<P: Into<CheckpointPath>, L: LeafHandler, S: Parameterized<L::Leaf>>(
    path: P,
    state: &S,
    options: &SaveOptions,
    context: &Context<L>,
) -> Result<(), CheckpointError> {
    let handler = context.parameterized_handler();
    save_checkpointables(
        path,
        &Checkpointables::new().with(STATE_CHECKPOINTABLE_NAME, &handler, state),
        options,
        context,
    )
}

/// Starts [`save`] on a background thread and returns its [`AsyncResponse`]. The thread takes ownership of `state`,
/// `options`, and a clone of `context`.
///
/// # Errors
///
/// Returns [`CheckpointError::Io`] if the background thread cannot be started. Errors of the save itself are returned
/// by [`AsyncResponse::result`].
pub fn save_async<P: Into<CheckpointPath>, L, S>(
    path: P,
    state: S,
    options: SaveOptions,
    context: &Context<L>,
) -> Result<AsyncResponse<()>, CheckpointError>
where
    L: 'static + Clone + Send + LeafHandler,
    S: 'static + Send + Parameterized<L::Leaf>,
{
    let path = path.into();
    let context = context.clone();
    AsyncResponse::spawn("ryft-checkpoint-save", &path.to_string(), move || save(path, &state, &options, &context))
}

/// Saves `checkpointables` together at `path`. See the [module documentation](self) for the steps of a save.
///
/// Choose a named directory for each checkpoint and serialize independent saves to the same path. The destination
/// must be absent unless [`SaveOptions::overwrite`] is set. Overwriting removes the previous directory before writing
/// the replacement, so a failed save can leave no checkpoint at `path`. In [`Atomicity::Rename`] mode, the writer also
/// removes any stale temporary directory for the same path.
///
/// On a write failure the primary process attempts to remove the working directory. An error after publication (e.g.,
/// from a handler's finalization hook) leaves the new checkpoint in place. The primary process runs every finalization
/// hook in insertion order and returns the first error. When several processes participate, the primary process
/// prepares and finalizes the directory, and the processes synchronize between phases (see the
/// [`multiprocessing`](crate::multiprocessing) module).
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid name (see [`Checkpointables`]), a destination without a
/// directory name or ending in [`TEMPORARY_DIRECTORY_SUFFIX`] ignoring case, or [`Atomicity::Rename`] without atomic
/// rename support. Returns [`CheckpointError::ExistingCheckpoint`] if `path` exists and is not overwritten or the
/// temporary path collides with another entry. Also returns the errors of the handlers, [`CheckpointError::Io`] for
/// file system failures, and [`CheckpointError::Barrier`] for synchronization failures. [`CheckpointError::Recovery`]
/// reports a failed cleanup together with the original error.
pub fn save_checkpointables<P: Into<CheckpointPath>, L: LeafHandler>(
    path: P,
    checkpointables: &Checkpointables<'_>,
    options: &SaveOptions,
    context: &Context<L>,
) -> Result<(), CheckpointError> {
    checkpointables.validate()?;
    let directory = path.into();

    // Reserve case variants for new saves without treating existing directories with such names as stale.
    if checkpoint_name(&directory)?.to_ascii_lowercase().ends_with(TEMPORARY_DIRECTORY_SUFFIX) {
        return Err(CheckpointError::InvalidArgument {
            message: format!(
                "checkpoint path `{directory}` ends in the reserved suffix `{TEMPORARY_DIRECTORY_SUFFIX}`"
            ),
        });
    }

    let multiprocessing = context.multiprocessing_options();
    let primary = multiprocessing.is_primary();
    let atomicity = context.atomicity().unwrap_or_else(|| Atomicity::for_filesystem(directory.filesystem().as_ref()));
    if atomicity == Atomicity::Rename && !directory.filesystem().supports_atomic_rename() {
        return Err(CheckpointError::InvalidArgument {
            message: format!("the file system of `{directory}` does not support atomic renames"),
        });
    }

    let working = match atomicity {
        Atomicity::Rename => temporary_path(&directory),
        Atomicity::CommitFile => directory.clone(),
    };

    multiprocessing.synchronize(&format!("save_start:{directory}"))?;
    if primary {
        let exists = directory.exists()?;
        if exists && !options.overwrite() {
            return Err(CheckpointError::ExistingCheckpoint { path: directory.to_string() });
        }

        // A case-insensitive lookup may find an older checkpoint with a differently capitalized suffix. Only remove a
        // directory whose name matches exactly. The `.` also handles a bare relative destination.
        if atomicity == Atomicity::Rename && working.exists()? {
            let siblings = working.parent().unwrap().join(".").list()?;
            let name = working.file_name();
            if !working.is_directory()? || !siblings.iter().any(|sibling| Some(sibling.as_str()) == name) {
                return Err(CheckpointError::ExistingCheckpoint { path: working.to_string() });
            }
            working.remove()?;
        }

        if exists {
            remove_checkpoint(&directory)?;
        }

        working.create_directory()?;
        if let Err(error) = checkpointables.names().try_for_each(|name| working.join(name).create_directory()) {
            return Err(error.with_recovery(remove_checkpoint(&working)));
        }
    }

    // Every process calls the handlers in the same order, even if only the primary writes the data.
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

    // Only the primary publishes the checkpoint or cleans up an incomplete save.
    let published = written.and_then(|()| {
        let metadata = StepMetadata::new(checkpointables.handlers(), initialization_timestamp_nanoseconds)
            .with_metrics(options.metrics().cloned())
            .with_custom_metadata(options.custom_metadata().clone());

        match atomicity {
            Atomicity::Rename => {
                metadata.with_commit_timestamp_nanoseconds(timestamp_nanoseconds()).write(&working)?;
                working.rename(&directory)
            }
            Atomicity::CommitFile => {
                metadata.write(&working)?;
                working.join(COMMIT_SUCCESS_FILE).write(&[])
            }
        }
    });

    if let Err(error) = published {
        // A commit file may already be visible when synchronizing its contents fails. Remove the markers first.
        return Err(error.with_recovery(remove_checkpoint(&working)));
    }

    // Release peers before running the hooks. Publication is complete, so every handler gets its callback even when the
    // barrier or an earlier hook failed.
    let mut result = multiprocessing.synchronize(&format!("commit_complete:{directory}"));
    for (name, checkpointable) in &checkpointables.entries {
        result = result.and(checkpointable.finalize(&directory.join(name)));
    }
    result
}

/// Checkpointable of [`Checkpointables`] bound to its saver, with the types of both erased.
trait BoundCheckpointable {
    /// Returns the name of the handler, as
    /// [`CheckpointableHandler::name`](crate::handlers::CheckpointableHandler::name) does.
    fn handler_name(&self) -> String;

    /// Saves the checkpointable into `directory`, as [`CheckpointableSaver::save`] does.
    fn save(&self, directory: &CheckpointPath, multiprocessing: &MultiprocessingOptions)
    -> Result<(), CheckpointError>;

    /// Finalizes the checkpointable in `directory`, as
    /// [`CheckpointableHandler::finalize`](crate::handlers::CheckpointableHandler::finalize) does.
    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError>;
}

/// [`BoundCheckpointable`] of a checkpointable of type `T` and its saver of type `H`.
struct HandledCheckpointable<'o, H, T: ?Sized> {
    /// Saver of the checkpointable.
    handler: &'o H,

    /// Checkpointable to save.
    checkpointable: &'o T,
}

impl<H: CheckpointableSaver<T>, T: ?Sized> BoundCheckpointable for HandledCheckpointable<'_, H, T> {
    fn handler_name(&self) -> String {
        self.handler.name()
    }

    fn save(
        &self,
        directory: &CheckpointPath,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        self.handler.save(directory, self.checkpointable, multiprocessing)
    }

    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        self.handler.finalize(directory)
    }
}

/// Returns an error if `name` cannot name a checkpointable, as [`Checkpointables`] describes.
pub(crate) fn validate_checkpointable_name(name: &str) -> Result<(), CheckpointError> {
    if !is_child_name(name) {
        return Err(CheckpointError::InvalidArgument {
            message: format!("`{name}` is not a valid checkpointable name, which must be a single path component"),
        });
    }
    if name.eq_ignore_ascii_case(STEP_METADATA_FILE_NAME) || name.eq_ignore_ascii_case(COMMIT_SUCCESS_FILE) {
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
        .map(|duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, DataType};
    use serde_json::json;

    use crate::contexts::tests::test_context;
    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::paths::is_checkpoint_finalized;
    use crate::tests::RecordingFileSystem;
    use crate::{CheckpointableHandler, JsonHandler, LocalProcessBarrier, ProcessBarrier, load, load_checkpointable};

    use super::*;

    /// Returns `true` if `path` is a finalized checkpoint on the local file system.
    fn is_finalized(path: &Path) -> bool {
        is_checkpoint_finalized(&CheckpointPath::from(path)).unwrap()
    }

    /// Returns the local path of the temporary directory of the checkpoint `path`.
    fn temporary(path: &Path) -> std::path::PathBuf {
        temporary_path(&CheckpointPath::from(path)).path().to_path_buf()
    }

    /// Saves `value` as the JSON checkpointable `config` of the checkpoint at `path`.
    fn save_json<P: Into<CheckpointPath>>(
        path: P,
        value: &serde_json::Value,
        options: &SaveOptions,
        context: &Context,
    ) -> Result<(), CheckpointError> {
        save_checkpointables(
            path,
            &Checkpointables::new().with("config", &JsonHandler::default(), value),
            options,
            context,
        )
    }

    /// Loads the JSON checkpointable `config` of the checkpoint at `path`.
    fn load_json<P: Into<CheckpointPath>>(path: P) -> Result<serde_json::Value, CheckpointError> {
        load_checkpointable(path, "config", &JsonHandler::default(), ())
    }

    #[test]
    fn test_save_options_new() {
        let options = SaveOptions::new()
            .with_overwrite(true)
            .with_force(true)
            .with_metrics(BTreeMap::from([("loss".to_string(), 1.0)]))
            .with_custom_metadata(json!("note"));
        assert!(options.overwrite());
        assert!(options.force());
        assert_eq!(options.metrics(), Some(&BTreeMap::from([("loss".to_string(), 1.0)])));
        assert_eq!(options.custom_metadata(), &json!("note"));
        assert_eq!(
            SaveOptions::default(),
            SaveOptions { overwrite: false, force: false, metrics: None, custom_metadata: serde_json::Value::Null },
        );
    }

    #[test]
    fn test_checkpointables_with() {
        let handler = JsonHandler::default();
        let (first, second) = (json!(1), json!(2));
        let checkpointables = Checkpointables::new().with("first", &handler, &first).with("second", &handler, &second);
        assert_eq!(checkpointables.names().collect::<Vec<_>>(), vec!["first", "second"]);
        assert_eq!(format!("{checkpointables:?}"), r#"{"first": "JsonHandler", "second": "JsonHandler"}"#);
        assert_eq!(checkpointables.validate(), Ok(()));

        // Names must be unique single path components that are not reserved file names.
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
    fn test_save() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), vec![Array::scalar(3u8).unwrap()]);
        assert_eq!(save(&directory, &state, &SaveOptions::new(), &context), Ok(()));
        assert!(is_finalized(&directory));
        assert!(directory.join(STATE_CHECKPOINTABLE_NAME).is_dir());

        // The step metadata records the handler of the state.
        let metadata = StepMetadata::read(&CheckpointPath::from(directory.as_path())).unwrap();
        assert_eq!(
            metadata.checkpointable_handlers(),
            &BTreeMap::from([("state".to_string(), "ParameterizedHandler".to_string())]),
        );
        let abstract_state = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
        assert_eq!(load(&directory, abstract_state, &context), Ok(state));
    }

    #[test]
    fn test_save_async() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let state = vec![Array::scalar(3i64).unwrap()];
        let mut response = save_async(root.path().join("1"), state.clone(), SaveOptions::new(), &context).unwrap();
        assert_eq!(response.result(None), Ok(()));
        assert!(is_finalized(&root.path().join("1")));
        assert_eq!(load(root.path().join("1"), vec![ArrayType::scalar(DataType::I64)], &context), Ok(state.clone()));

        // Errors of the background save are returned by the response, and a dropped response waits for its save.
        let mut existing = save_async(root.path().join("1"), state.clone(), SaveOptions::new(), &context).unwrap();
        assert_eq!(
            existing.result(None),
            Err(CheckpointError::ExistingCheckpoint { path: root.path().join("1").display().to_string() }),
        );

        drop(save_async(root.path().join("2"), state, SaveOptions::new(), &context).unwrap());
        assert!(is_finalized(&root.path().join("2")));
    }

    #[test]
    fn test_save_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        let options = SaveOptions::new()
            .with_metrics(BTreeMap::from([("accuracy".to_string(), 0.75)]))
            .with_custom_metadata(json!({"epoch": 2}));

        let handler = JsonHandler::default();
        let config = json!([1, 2]);
        let state = vec![Array::scalar(1u8).unwrap()];
        let parameterized = context.parameterized_handler();
        let checkpointables =
            Checkpointables::new().with("config", &handler, &config).with("state", &parameterized, &state);

        assert_eq!(save_checkpointables(&directory, &checkpointables, &options, &context), Ok(()));
        assert!(is_finalized(&directory));
        assert!(!temporary(&directory).exists());
        assert!(!directory.join(COMMIT_SUCCESS_FILE).exists());

        assert_eq!(load_json(&directory), Ok(json!([1, 2])));
        assert_eq!(load(&directory, vec![ArrayType::scalar(DataType::U8)], &context), Ok(state.clone()));

        // The step metadata records the handler of every checkpointable, the options, and ordered timestamps.
        let metadata = StepMetadata::read(&CheckpointPath::from(directory.as_path())).unwrap();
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
        let name = STEP_METADATA_FILE_NAME;
        let invalid = Checkpointables::new().with(name, &handler, &config);
        let destination = root.path().join("2");
        assert_eq!(
            save_checkpointables(&destination, &invalid, &options, &context),
            Err(CheckpointError::InvalidArgument {
                message: format!("`{name}` is a reserved file name of checkpoints and cannot name a checkpointable"),
            }),
        );
        assert!(!destination.exists());

        // A parent directory has no checkpoint name from which to derive a temporary sibling.
        let parent = directory.join("..");
        assert_eq!(
            save_checkpointables(&parent, &checkpointables, &options, &context),
            Err(CheckpointError::InvalidArgument {
                message: format!("checkpoint path `{}` must end in a directory name", parent.display()),
            }),
        );

        for reserved in [temporary(&destination), root.path().join("2.RYFT-CHECKPOINT-TMP")] {
            assert_eq!(
                save_checkpointables(&reserved, &checkpointables, &options, &context),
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
    fn test_save_checkpointables_finalize() {
        /// Handler of numbers that records, for every call of its finalization hook, the directory that it was called
        /// with and whether the checkpoint was finalized by then, and whose hook fails for the number zero.
        #[derive(Default)]
        struct FinalizingHandler {
            finalized: Mutex<Vec<(CheckpointPath, bool)>>,
        }

        impl CheckpointableHandler for FinalizingHandler {
            fn name(&self) -> String {
                "FinalizingHandler".to_string()
            }

            fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
                let finalized = is_checkpoint_finalized(&directory.parent().unwrap())?;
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
            save_checkpointables(&directory, &checkpointables, &SaveOptions::new(), &test_context()),
            Err(CheckpointError::InvalidArgument { message: "cannot finalize 0".to_string() }),
        );
        assert_eq!(
            handler.finalized.lock().unwrap().as_slice(),
            &[(directory.join("zero"), true), (directory.join("next"), true)],
        );
    }

    #[test]
    fn test_save_checkpointables_commit_file() {
        // In commit file mode, the checkpoint is written in place, marked by the commit file, and records no commit
        // timestamp. Loading does not depend on the mode.
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context().with_atomicity(Atomicity::CommitFile);

        assert_eq!(save_json(&directory, &json!("committed"), &SaveOptions::new(), &context), Ok(()));
        assert!(is_finalized(&directory));
        assert!(directory.join(COMMIT_SUCCESS_FILE).is_file());
        assert!(!temporary(&directory).exists());
        assert_eq!(
            StepMetadata::read(&CheckpointPath::from(directory.as_path()))
                .unwrap()
                .commit_timestamp_nanoseconds(),
            None,
        );
        assert_eq!(load_json(&directory), Ok(json!("committed")));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_save_checkpointables_unsupported_rename() {
        let directory = test_object_store_root().join("1");
        let context = test_context().with_atomicity(Atomicity::Rename);
        assert_eq!(
            save_json(&directory, &json!(1), &SaveOptions::new(), &context),
            Err(CheckpointError::InvalidArgument {
                message: "the file system of `run/1` does not support atomic renames".to_string(),
            }),
        );
        assert_eq!(directory.exists(), Ok(false));
    }

    #[test]
    fn test_save_checkpointables_multiprocessing() {
        // Three threads play the role of processes that save one checkpoint together, in both atomicity modes. Only the
        // primary process writes, so exactly one set of files exists.
        for atomicity in [Atomicity::Rename, Atomicity::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let barrier: Arc<dyn ProcessBarrier> = Arc::new(LocalProcessBarrier::new(3));
            let threads = (0..3)
                .map(|process_index| {
                    let directory = root.path().join("1");
                    let multiprocessing = MultiprocessingOptions::new(process_index, 3)
                        .unwrap()
                        .with_barrier(barrier.clone())
                        .with_barrier_timeout(Some(Duration::from_secs(60)));
                    let context =
                        test_context().with_atomicity(atomicity).with_multiprocessing_options(multiprocessing);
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
            assert_eq!(directory.join(COMMIT_SUCCESS_FILE).exists(), Ok(atomicity == Atomicity::CommitFile));
        }
    }

    #[test]
    fn test_save_checkpointables_multiprocessing_timeout() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let multiprocessing = MultiprocessingOptions::new(0, 2)
            .unwrap()
            .with_barrier(Arc::new(LocalProcessBarrier::new(2)))
            .with_barrier_timeout(Some(Duration::from_millis(10)));
        let context = test_context().with_multiprocessing_options(multiprocessing);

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
    fn test_save_checkpointables_multiprocessing_without_barrier() {
        // Several processes that share a primary process need a barrier, which the first phase reports.
        let root = tempfile::tempdir().unwrap();
        let context = test_context().with_multiprocessing_options(MultiprocessingOptions::new(0, 2).unwrap());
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
    fn test_save_checkpointables_existing() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("1");
        let context = test_context();
        save_json(&directory, &json!(1), &SaveOptions::new(), &context).unwrap();

        // An existing checkpoint is kept unless the save overwrites it, in which case it is replaced.
        assert_eq!(
            save_json(&directory, &json!(2), &SaveOptions::new(), &context),
            Err(CheckpointError::ExistingCheckpoint { path: directory.display().to_string() }),
        );
        assert_eq!(load_json(&directory), Ok(json!(1)));
        assert_eq!(save_json(&directory, &json!(2), &SaveOptions::new().with_overwrite(true), &context), Ok(()));
        assert_eq!(load_json(&directory), Ok(json!(2)));

        // A previous writer could save a checkpoint with a case variant of the reserved suffix.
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

        // A stale temporary directory of an interrupted save is replaced.
        let stale = root.path().join(format!("2{TEMPORARY_DIRECTORY_SUFFIX}"));
        fs::create_dir(&stale).unwrap();
        fs::write(stale.join("stale"), "").unwrap();
        assert_eq!(save_json(root.path().join("2"), &json!(3), &SaveOptions::new(), &context), Ok(()));
        assert!(!stale.exists());
        assert!(!root.path().join("2").join("stale").exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_save_checkpointables_overwrite_symlink() {
        let root = tempfile::tempdir().unwrap();
        let (original, latest) = (root.path().join("1"), root.path().join("latest"));
        let context = test_context();
        save_json(&original, &json!(1), &SaveOptions::new(), &context).unwrap();
        symlink(&original, &latest).unwrap();

        save_json(&latest, &json!(2), &SaveOptions::new().with_overwrite(true), &context).unwrap();
        assert_eq!(load_json(&original), Ok(json!(1)));
        assert_eq!(load_json(&latest), Ok(json!(2)));
    }

    #[test]
    fn test_save_checkpointables_interrupted_overwrite() {
        let state = Array::scalar(7u8).unwrap();
        for atomicity in [Atomicity::Rename, Atomicity::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("1"));
            let path = CheckpointPath::new(filesystem, root.path().join("1"));
            let context = test_context().with_atomicity(atomicity);
            save(&path, &state, &SaveOptions::new(), &context).unwrap();

            // If removal stops after losing the arrays, discovery must already ignore the old checkpoint.
            assert_eq!(
                save(&path, &state, &SaveOptions::new().with_overwrite(true), &context),
                Err(CheckpointError::Io { path: path.to_string(), message: "interrupted removal".to_string() }),
            );
            assert_eq!(is_checkpoint_finalized(&path), Ok(false));
        }
    }

    #[test]
    fn test_save_checkpointables_failed_commit() {
        let root = tempfile::tempdir().unwrap();
        let filesystem =
            RecordingFileSystem::default().with_failing_write(COMMIT_SUCCESS_FILE).with_interrupted_removal("1");
        let path = CheckpointPath::new(Arc::new(filesystem), root.path().join("1"));
        let context = test_context().with_atomicity(Atomicity::CommitFile);

        // The marker was created before its write failed. Even a second error during rollback leaves it absent.
        assert_eq!(
            save(&path, &Array::scalar(7u8).unwrap(), &SaveOptions::new(), &context),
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
        assert_eq!(is_checkpoint_finalized(&path), Ok(false));
    }

    #[test]
    fn test_save_checkpointables_failure() {
        for atomicity in [Atomicity::Rename, Atomicity::CommitFile] {
            let root = tempfile::tempdir().unwrap();
            let context = test_context().with_atomicity(atomicity);
            let directory = root.path().join("1");
            save_json(&directory, &json!(1), &SaveOptions::new(), &context).unwrap();

            // Interrupt the replacement after the JSON handler has written its file.
            let filesystem = RecordingFileSystem::default().with_failing_write(JsonHandler::DEFAULT_FILENAME);
            let path = CheckpointPath::new(Arc::new(filesystem), &directory);
            let working = if atomicity == Atomicity::Rename { temporary_path(&path) } else { path.clone() };
            assert_eq!(
                save_json(&path, &json!(2), &SaveOptions::new().with_overwrite(true), &context),
                Err(CheckpointError::Io {
                    path: working.join("config/metadata").to_string(),
                    message: "full".to_string()
                }),
            );
            assert_eq!(CheckpointPath::from(root.path()).list(), Ok(Vec::new()));
        }
    }
}
