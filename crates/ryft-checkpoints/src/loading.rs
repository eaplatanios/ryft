//! Inspect a checkpoint and restore all or part of its state.
//!
//! Use [`Context::load`] to read the `state` entry with the context's [default handler](Context::handler).
//! Pass the same input to [`Context::load_async`] to start a background read and collect the result with
//! [`AsyncResponse::result`].
//!
//! For a model saved with [`ParameterizedHandler`](crate::ParameterizedHandler), [`Context::state_metadata`] lists
//! parameter paths, data types and shapes without reading the arrays. If you have only the checkpoint path, call
//! [`parameterized_metadata`] with the entry name. To restore the parameters, supply a structure of
//! [`ArrayType`](ryft_core::ArrayType) values to [`Context::load`].
//!
//! A checkpoint can also contain other named values. For example, [`checkpointables_metadata`] might list `state` and
//! `config` with their handler names. Use [`load_checkpointable`] with a [`JsonHandler`](crate::JsonHandler) to read
//! a JSON `config` without loading the model. Each entry can have its own input and result types, so you choose the
//! loader for each name.
//!
//! These functions recognize a [finalized checkpoint](CheckpointPath::is_checkpoint_finalized) in either
//! [publication mode](crate::PublicationMode), regardless of the current save settings. A missing path and a save
//! interrupted before publication both yield [`CheckpointError::UnfinalizedCheckpoint`].

use std::collections::BTreeMap;

use crate::paths::read_finalized_checkpoint_metadata;
use crate::saving::validate_checkpointable_name;
use crate::{
    AsyncResponse, CheckpointError, CheckpointMetadata, CheckpointPath, CheckpointableInspector, CheckpointableLoader,
    Context, ParameterizedMetadata, PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME,
};

impl<H> Context<H> {
    /// Restores the `state` entry ([`STATE_CHECKPOINTABLE_NAME`]) at `path`. The [default handler](Self::handler)
    /// determines both the `input` and the result. For example, pass `()` to [`JsonHandler`](crate::JsonHandler) to
    /// read a JSON value or a mutable reference to [`StatefulHandler`](crate::StatefulHandler) to update an object in
    /// place.
    ///
    /// For [`ParameterizedHandler`](crate::ParameterizedHandler), pass a structure with an
    /// [`ArrayType`](ryft_core::ArrayType) in place of each parameter. By default, all names,
    /// shapes and data types must match. To restore just the first element of a saved pair, enable
    /// [partial loading](crate::ParameterizedOptions::with_partial_load) and pass a one-element tuple.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`load_checkpointable`], including a missing or unfinished checkpoint, a missing `state`
    /// entry or a handler that cannot restore the requested value.
    #[inline]
    pub fn load<P: Into<CheckpointPath>, Input>(&self, path: P, input: Input) -> Result<H::Output, CheckpointError>
    where
        H: CheckpointableLoader<Input>,
    {
        load_checkpointable(path, STATE_CHECKPOINTABLE_NAME, self.handler(), input)
    }

    /// Runs [`Self::load`] on a worker thread. The worker owns `input` and a clone of this context. Keep the checkpoint
    /// at `path` intact until the read finishes. Use [`Self::load`] to restore into a borrowed object.
    ///
    /// Call [`AsyncResponse::result`] with `None` to wait for the restored state. A timeout leaves the load running.
    /// Dropping the response waits for the worker and discards the result.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the thread cannot start. The response reports errors from [`Self::load`],
    /// including a missing or unfinished checkpoint or an input that does not match the saved state.
    #[inline]
    pub fn load_async<P: Into<CheckpointPath>, Input>(
        &self,
        path: P,
        input: Input,
    ) -> Result<AsyncResponse<H::Output>, CheckpointError>
    where
        H: 'static + Clone + Send + CheckpointableLoader<Input>,
        Input: 'static + Send,
        H::Output: 'static + Send,
    {
        let path = path.into();
        let context = self.clone();
        AsyncResponse::spawn("ryft-checkpoint-load", &path.to_string(), move || context.load(path, input))
    }

    /// Inspects `state` at `path` with the [default handler](Self::handler). For example,
    /// [`ParameterizedHandler`](crate::ParameterizedHandler) returns [`ParameterizedMetadata`] describing the stored
    /// arrays. Use [`checkpointable_metadata`] to inspect a different entry or supply a different inspector.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`checkpointable_metadata`], including an unfinished checkpoint, a missing `state` entry
    /// or an error from the inspector.
    #[inline]
    pub fn state_metadata<P: Into<CheckpointPath>>(
        &self,
        path: P,
    ) -> Result<CheckpointMetadata<H::Metadata>, CheckpointError>
    where
        H: CheckpointableInspector,
    {
        checkpointable_metadata(path, STATE_CHECKPOINTABLE_NAME, self.handler())
    }
}

/// Restores only `name` from the finalized checkpoint at `path`.
///
/// Choose a [`CheckpointableLoader`] that can read the saved value. The checkpoint metadata must contain the exact
/// name, including case. You supply the loader even when the metadata names the original handler. The loader determines
/// both the result type and what to pass as `input`. For example, [`JsonHandler`](crate::JsonHandler) takes `()`
/// because the JSON file describes the value.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid [checkpointable name](crate::Checkpointables). A missing
/// path or an unfinished save yields [`CheckpointError::UnfinalizedCheckpoint`]. A finalized checkpoint that omits
/// `name` yields [`CheckpointError::MissingCheckpoint`]. Propagates file system errors and errors from
/// [`PersistedCheckpointMetadata::read`] and [`CheckpointableLoader::load`].
pub fn load_checkpointable<P: Into<CheckpointPath>, Input, H: CheckpointableLoader<Input>>(
    path: P,
    name: &str,
    handler: &H,
    input: Input,
) -> Result<H::Output, CheckpointError> {
    let path = path.into();
    require_checkpointable(&path, name)?;
    handler.load(&path.join(name), input)
}

/// Inspects the value named `name` in the finalized checkpoint at `path`. Supply a [`CheckpointableInspector`] that
/// understands the saved value. As with [`load_checkpointable`], you choose the handler even when the checkpoint
/// records the name of the original writer.
///
/// The returned [`CheckpointMetadata`] combines the inspector's result with the checkpoint path, timestamps, metrics
/// and custom metadata. Use [`checkpointables_metadata`] to list all entries and their handlers.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid [entry name](crate::Checkpointables),
/// [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint and
/// [`CheckpointError::MissingCheckpoint`] if the checkpoint omits `name`. Propagates file system errors and errors
/// from [`PersistedCheckpointMetadata::read`] and [`CheckpointableInspector::metadata`].
pub fn checkpointable_metadata<P: Into<CheckpointPath>, H: CheckpointableInspector>(
    path: P,
    name: &str,
    handler: &H,
) -> Result<CheckpointMetadata<H::Metadata>, CheckpointError> {
    inspect_checkpointable(path.into(), name, |directory| handler.metadata(directory))
}

/// Reads `name/_METADATA` for a parameterized structure in the finalized checkpoint at `path`. The result includes the
/// storage format and each parameter's path, shape and data type. You do not need a handler, the array format or a
/// device session.
///
/// For example, call `parameterized_metadata(&path, "state")` to inspect a model saved with [`Context::save`]. For a
/// model saved under a different name with [`Context::save_checkpointables`], pass that name instead.
///
/// # Errors
///
/// Checks the checkpoint and entry name as [`checkpointable_metadata`] does and propagates errors from
/// [`ParameterizedMetadata::read`].
pub fn parameterized_metadata<P: Into<CheckpointPath>>(
    path: P,
    name: &str,
) -> Result<CheckpointMetadata<ParameterizedMetadata>, CheckpointError> {
    inspect_checkpointable(path.into(), name, ParameterizedMetadata::read)
}

/// Lists the named values and their handlers in `_CHECKPOINT_METADATA` without opening any of the saved values.
///
/// The returned [`CheckpointMetadata`] maps saved names to handler names. Use a name with [`load_checkpointable`] to
/// restore a value or [`checkpointable_metadata`] to inspect it. A checkpoint can omit `state` entirely.
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint. Propagates file system
/// errors and errors from [`PersistedCheckpointMetadata::read`].
pub fn checkpointables_metadata<P: Into<CheckpointPath>>(
    path: P,
) -> Result<CheckpointMetadata<BTreeMap<String, String>>, CheckpointError> {
    let path = path.into();
    let persisted = read_finalized_checkpoint_metadata(&path)?;
    let handlers = persisted.checkpointable_handlers().clone();
    Ok(CheckpointMetadata::new(path, handlers, &persisted))
}

/// Checks the entry before reading its metadata and reuses the checkpoint record for the result.
fn inspect_checkpointable<M>(
    path: CheckpointPath,
    name: &str,
    inspect: impl FnOnce(&CheckpointPath) -> Result<M, CheckpointError>,
) -> Result<CheckpointMetadata<M>, CheckpointError> {
    let persisted = require_checkpointable(&path, name)?;
    let metadata = inspect(&path.join(name))?;
    Ok(CheckpointMetadata::new(path, metadata, &persisted))
}

/// Returns the metadata of the finalized checkpoint at `path` or [`CheckpointError::MissingCheckpoint`] if the
/// checkpoint omits `name`. Both loading and inspection check the saved names before opening an entry's directory.
fn require_checkpointable(path: &CheckpointPath, name: &str) -> Result<PersistedCheckpointMetadata, CheckpointError> {
    validate_checkpointable_name(name)?;
    let persisted = read_finalized_checkpoint_metadata(path)?;
    if !persisted.checkpointable_handlers().contains_key(name) {
        return Err(CheckpointError::MissingCheckpoint {
            message: format!("checkpoint `{path}` has no checkpointable named `{name}`"),
        });
    }
    Ok(persisted)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, ArrayType, DataType, ParameterPath};

    use crate::contexts::tests::test_context;
    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::paths::COMMIT_SUCCESS_FILE;
    use crate::{Checkpointables, JsonHandler, ParameterMetadata, ParameterizedOptions, SaveOptions};

    use super::*;

    #[test]
    fn test_context_load() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(3u8).unwrap());
        context.save(root.path().join("1"), &state, &SaveOptions::new()).unwrap();

        let structure = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::U8));
        assert_eq!(context.load(root.path().join("1"), structure.clone()), Ok(state.clone()));

        // A one-element tuple requests only the first parameter. Partial loading lets the saved scalar go unused.
        let first = (ArrayType::new_static(DataType::F32, [2]),);
        let options = ParameterizedOptions::new().with_partial_load(true);
        let partial = Context::new(context.handler().clone().with_options(options));
        assert_eq!(partial.load(root.path().join("1"), first), Ok((state.0,)));

        assert_eq!(
            partial.load(root.path().join("2"), structure),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );
    }

    #[test]
    fn test_context_load_async() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(3u8).unwrap());
        context.save(&path, &state, &SaveOptions::new()).unwrap();

        // The response owns the worker even after the caller releases its context and path.
        let structure = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::U8));
        let mut full = context.load_async(&path, structure).unwrap();
        let caller = thread::current().id();
        let options = ParameterizedOptions::new().with_partial_load(true).with_names(move |_| {
            assert_ne!(thread::current().id(), caller);
            "$.1".to_string()
        });
        let handler = context.handler().clone().with_options(options);
        let mut partial = context.with_handler(handler).load_async(path, ArrayType::scalar(DataType::U8)).unwrap();

        assert_eq!(partial.result(Some(Duration::from_secs(10))), Ok(state.1.clone()));
        assert_eq!(full.result(Some(Duration::from_secs(10))), Ok(state));
    }

    #[test]
    fn test_context_load_async_json() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(42), &SaveOptions::new()).unwrap();
        let mut load = context.load_async(path, ()).unwrap();
        assert_eq!(load.result(Some(Duration::from_secs(10))), Ok(json!(42)));
    }

    #[test]
    fn test_context_load_async_errors() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let path = root.path().join("1");
        let timeout = Some(Duration::from_secs(10));
        let mut missing = context.load_async(&path, ArrayType::scalar(DataType::U8)).unwrap();
        assert_eq!(
            missing.result(timeout),
            Err(CheckpointError::UnfinalizedCheckpoint { path: path.display().to_string() }),
        );

        context.save(&path, &Array::scalar(1u8).unwrap(), &SaveOptions::new()).unwrap();
        let mut mismatch = context.load_async(&path, ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(
            mismatch.result(timeout),
            Err(CheckpointError::InvalidArray {
                name: "$".to_string(),
                message: "parameter `$` must have type `f32[]` but the stored array has type `u8[]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_context_state_metadata() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let options = SaveOptions::new()
            .with_custom_metadata(json!("note"))
            .with_metrics(BTreeMap::from([("loss".to_string(), 0.5)]));
        context.save(root.path().join("1"), &vec![Array::scalar(3u8).unwrap()], &options).unwrap();

        let checkpoint = context.state_metadata(root.path().join("1")).unwrap();
        assert_eq!(checkpoint.path(), &CheckpointPath::from(root.path().join("1")));
        assert_eq!(
            checkpoint.metadata(),
            &ParameterizedMetadata::new(
                "test",
                vec![ParameterMetadata::new(ParameterPath::root().index(0), DataType::U8, [])],
            ),
        );
        assert_eq!(checkpoint.custom_metadata(), &json!("note"));
        assert_eq!(checkpoint.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert!(checkpoint.commit_timestamp_nanoseconds() >= Some(checkpoint.initialization_timestamp_nanoseconds()));

        assert_eq!(
            context.state_metadata(root.path().join("2")),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );

        // This checkpoint lists only `config`, so there is no `state` to inspect.
        let (handler, config) = (JsonHandler::default(), json!({"layers": 2}));
        let checkpointables = Checkpointables::new().with("config", &handler, &config);
        Context::without_handler()
            .save_checkpointables(root.path().join("3"), &checkpointables, &SaveOptions::new())
            .unwrap();

        assert_eq!(
            context.state_metadata(root.path().join("3")),
            Err(CheckpointError::MissingCheckpoint {
                message: format!(
                    "checkpoint `{}` has no checkpointable named `state`",
                    root.path().join("3").display(),
                ),
            }),
        );
    }

    #[test]
    fn test_load_checkpointable() {
        let root = tempfile::tempdir().unwrap();
        let handler = JsonHandler::default();

        // The value and `_CHECKPOINT_METADATA` are already on disk. Only the commit file makes this save readable.
        let unfinalized = root.path().join("1");
        fs::create_dir_all(unfinalized.join("config")).unwrap();
        fs::write(unfinalized.join("config").join("metadata"), "1").unwrap();
        fs::write(
            unfinalized.join(CHECKPOINT_METADATA_FILE_NAME),
            r#"{"checkpointable_handlers": {"config": "JsonHandler"}, "initialization_timestamp_nanoseconds": 0}"#,
        )
        .unwrap();

        assert_eq!(
            load_checkpointable(&unfinalized, "config", &handler, ()),
            Err(CheckpointError::UnfinalizedCheckpoint { path: unfinalized.display().to_string() }),
        );

        fs::write(unfinalized.join(COMMIT_SUCCESS_FILE), "").unwrap();
        assert_eq!(load_checkpointable(&unfinalized, "config", &handler, ()), Ok(json!(1)));

        // A missing entry is distinct from an invalid name that tries to select a file inside an entry.
        assert_eq!(
            load_checkpointable(&unfinalized, "state", &handler, ()),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{}` has no checkpointable named `state`", unfinalized.display()),
            }),
        );
        assert_eq!(
            load_checkpointable(&unfinalized, "config/metadata", &handler, ()),
            Err(CheckpointError::InvalidArgument {
                message: "`config/metadata` is not a valid checkpointable name, which must be a single path component"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpointable_metadata() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = test_context();
        let model = Array::scalar(1u8).unwrap();
        let entries = Checkpointables::new().with("model", context.handler(), &model);
        context.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

        let checkpoint = checkpointable_metadata(&path, "model", context.handler()).unwrap();
        assert_eq!(checkpoint.path(), &CheckpointPath::from(&path));
        assert_eq!(
            checkpoint.metadata().parameters(),
            &[ParameterMetadata::new(ParameterPath::root(), DataType::U8, [])],
        );
        assert_eq!(
            checkpointable_metadata(&path, "model/array", context.handler()),
            Err(CheckpointError::InvalidArgument {
                message: "`model/array` is not a valid checkpointable name, which must be a single path component"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_metadata() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("1");
        let context = test_context();
        let weights = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let entries = Checkpointables::new().with("weights", context.handler(), &weights);
        context.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

        let metadata = parameterized_metadata(&path, "weights").unwrap();
        assert_eq!(
            metadata.into_metadata(),
            ParameterizedMetadata::new("test", vec![ParameterMetadata::new(ParameterPath::root(), DataType::F32, [2])]),
        );
        assert_eq!(
            parameterized_metadata(&path, "state"),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{}` has no checkpointable named `state`", path.display()),
            }),
        );
    }

    #[test]
    fn test_checkpointables_metadata() {
        let root = tempfile::tempdir().unwrap();
        let handler = JsonHandler::default();
        let config = json!({"layers": 2});
        let checkpointables = Checkpointables::new().with("config", &handler, &config);
        Context::without_handler()
            .save_checkpointables(root.path().join("1"), &checkpointables, &SaveOptions::new())
            .unwrap();

        assert_eq!(
            checkpointables_metadata(root.path().join("1")).map(CheckpointMetadata::into_metadata),
            Ok(BTreeMap::from([("config".to_string(), "JsonHandler".to_string())])),
        );
    }
}
