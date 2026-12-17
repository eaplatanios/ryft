//! Inspect a checkpoint and restore all or part of its state.
//!
//! For a checkpoint written by [`save`](crate::save), use [`metadata()`] to see the parameter paths, data types and
//! shapes without reading the arrays. Pass [`load`] a parameterized structure of array types. The
//! [`ParameterizedHandler`](crate::ParameterizedHandler) from your [`Context`] replaces each [`ArrayType`] with the
//! corresponding parameter.
//!
//! A checkpoint can also contain other named values. For example, [`checkpointables_metadata`] might list `state` and
//! `config` with their handler names. Use [`load_checkpointable`] with a [`JsonHandler`](crate::JsonHandler) to read a
//! JSON `config` without loading the model.
//!
//! All four functions recognize a [finalized checkpoint](crate::paths::is_checkpoint_finalized) in either
//! [`Atomicity`](crate::Atomicity) mode, regardless of the current save settings. A missing path and a save interrupted
//! before publication both yield [`CheckpointError::UnfinalizedCheckpoint`].

use std::collections::BTreeMap;

use ryft_core::{ArrayType, Parameterized, ParameterizedFamily};

use crate::paths::read_step_metadata;
use crate::saving::validate_checkpointable_name;
use crate::{
    CheckpointError, CheckpointMetadata, CheckpointPath, CheckpointableLoader, Context, ParameterHandler,
    ParameterizedMetadata, STATE_CHECKPOINTABLE_NAME, StepMetadata,
};

// TODO(eaplatanios): Review this module.

/// Restores the `state` entry ([`STATE_CHECKPOINTABLE_NAME`]) written by [`save`](crate::save) at `path`. The result
/// preserves the containers in `structure` and replaces each [`ArrayType`] with the parameter that the context's
/// [`ParameterHandler`] restores at that path.
///
/// By default, [`Context::parameterized_handler`] requires all stored arrays to match the requested paths, data types
/// and shapes. Use [`ParameterizedOptions`](crate::ParameterizedOptions) to map names, convert data types or allow
/// extra stored arrays. For example, enabling [partial loading](crate::ParameterizedOptions::with_partial_load) lets
/// you restore just the first element of a saved pair by passing a one-element tuple. Every requested array must still
/// exist and its shape must match exactly.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArray`] for a missing or incompatible array and
/// [`CheckpointError::InvalidArgument`] for unrequested arrays when partial loading is disabled. Propagates other
/// errors from [`load_checkpointable`], including failures to read the checkpoint or restore parameters.
pub fn load<P: Into<CheckpointPath>, H: ParameterHandler, S: Parameterized<ArrayType>>(
    path: P,
    structure: S,
    context: &Context<H>,
) -> Result<S::To<H::Parameter>, CheckpointError>
where
    S::Family: ParameterizedFamily<H::Parameter>,
{
    load_checkpointable(path, STATE_CHECKPOINTABLE_NAME, &context.parameterized_handler(), structure)
}

/// Restores only `name` from the finalized checkpoint at `path`.
///
/// Choose a [`CheckpointableLoader`] that can read the saved value. The step metadata must contain the exact name,
/// including case. You supply the loader even when the metadata names the original handler. The loader determines both
/// the result type and what to pass as `input`. For example, [`JsonHandler`](crate::JsonHandler) takes `()` because the
/// JSON file describes the value.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid [checkpointable name](crate::Checkpointables). A missing
/// path or an unfinished save yields [`CheckpointError::UnfinalizedCheckpoint`]. A finalized checkpoint that omits
/// `name` yields [`CheckpointError::MissingCheckpoint`]. Propagates file system errors and errors from
/// [`StepMetadata::read`] and [`CheckpointableLoader::load`].
pub fn load_checkpointable<P: Into<CheckpointPath>, Input, H: CheckpointableLoader<Input>>(
    path: P,
    name: &str,
    handler: &H,
    input: Input,
) -> Result<H::Output, CheckpointError> {
    validate_checkpointable_name(name)?;
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    if !step_metadata.checkpointable_handlers().contains_key(name) {
        return Err(CheckpointError::MissingCheckpoint {
            message: format!("checkpoint `{path}` has no checkpointable named `{name}`"),
        });
    }
    handler.load(&path.join(name), input)
}

/// Reads the storage format and parameter descriptions for `state` ([`STATE_CHECKPOINTABLE_NAME`]) at `path` without
/// loading the arrays. The returned [`CheckpointMetadata`] includes the step's timestamps, metrics and custom metadata
/// alongside the [`ParameterizedMetadata`].
///
/// Use this function for checkpoints written by [`save`](crate::save) or for a parameterized structure saved as `state`
/// by [`save_checkpointables`](crate::save_checkpointables). To inspect a checkpoint without `state`, use
/// [`checkpointables_metadata`].
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint and
/// [`CheckpointError::MissingCheckpoint`] if the step has no `state` entry. Propagates file system errors and errors
/// from [`StepMetadata::read`] and [`ParameterizedMetadata::read`].
pub fn metadata<P: Into<CheckpointPath>>(
    path: P,
) -> Result<CheckpointMetadata<ParameterizedMetadata>, CheckpointError> {
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    let metadata = state_metadata(&path, &step_metadata)?;
    Ok(CheckpointMetadata::new(path, metadata, &step_metadata))
}

/// Lists the saved values and their handlers from step metadata alone.
///
/// The returned [`CheckpointMetadata`] contains a map from checkpointable names to handler names. Use the keys with
/// [`load_checkpointable`] to restore individual values. A checkpoint can omit `state` entirely.
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint. Propagates file system
/// errors and errors from [`StepMetadata::read`].
pub fn checkpointables_metadata<P: Into<CheckpointPath>>(
    path: P,
) -> Result<CheckpointMetadata<BTreeMap<String, String>>, CheckpointError> {
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    let handlers = step_metadata.checkpointable_handlers().clone();
    Ok(CheckpointMetadata::new(path, handlers, &step_metadata))
}

/// Reads the parameter metadata for `state` at `path` after checking that the supplied [`StepMetadata`] lists it.
///
/// # Errors
///
/// Returns [`CheckpointError::MissingCheckpoint`] if the step omits [`STATE_CHECKPOINTABLE_NAME`]. Otherwise propagates
/// errors from [`ParameterizedMetadata::read`].
pub(crate) fn state_metadata(
    path: &CheckpointPath,
    step_metadata: &StepMetadata,
) -> Result<ParameterizedMetadata, CheckpointError> {
    if !step_metadata.checkpointable_handlers().contains_key(STATE_CHECKPOINTABLE_NAME) {
        return Err(CheckpointError::MissingCheckpoint {
            message: format!("checkpoint `{path}` has no checkpointable named `{STATE_CHECKPOINTABLE_NAME}`"),
        });
    }
    ParameterizedMetadata::read(&path.join(STATE_CHECKPOINTABLE_NAME))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, DataType, ParameterPath};
    use serde_json::json;

    use crate::contexts::tests::test_context;
    use crate::metadata::STEP_METADATA_FILE_NAME;
    use crate::paths::COMMIT_SUCCESS_FILE;
    use crate::{
        Checkpointables, JsonHandler, ParameterMetadata, ParameterizedOptions, SaveOptions, save, save_checkpointables,
    };

    use super::*;

    #[test]
    fn test_load() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(3u8).unwrap());
        save(root.path().join("1"), &state, &SaveOptions::new(), &context).unwrap();

        let structure = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::U8));
        assert_eq!(load(root.path().join("1"), structure.clone(), &context), Ok(state.clone()));

        // A one-element tuple requests only the first parameter. Partial loading lets the saved scalar go unused.
        let first = (ArrayType::new_static(DataType::F32, [2]),);
        let partial = context.with_parameterized_options(ParameterizedOptions::new().with_partial_load(true));
        assert_eq!(load(root.path().join("1"), first, &partial), Ok((state.0,)));

        assert_eq!(
            load(root.path().join("2"), structure, &partial),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );
    }

    #[test]
    fn test_load_checkpointable() {
        let root = tempfile::tempdir().unwrap();
        let handler = JsonHandler::default();

        // The value and step metadata are already on disk. Only the commit file makes this in-place save readable.
        let unfinalized = root.path().join("1");
        fs::create_dir_all(unfinalized.join("config")).unwrap();
        fs::write(unfinalized.join("config").join("metadata"), "1").unwrap();
        fs::write(
            unfinalized.join(STEP_METADATA_FILE_NAME),
            r#"{"item_handlers": {"config": "JsonHandler"}, "init_timestamp_nsecs": 0}"#,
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
    fn test_metadata() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let options = SaveOptions::new()
            .with_custom_metadata(json!("note"))
            .with_metrics(BTreeMap::from([("loss".to_string(), 0.5)]));
        save(root.path().join("1"), &vec![Array::scalar(3u8).unwrap()], &options, &context).unwrap();

        let checkpoint = metadata(root.path().join("1")).unwrap();
        assert_eq!(checkpoint.path(), &CheckpointPath::from(root.path().join("1")));
        assert_eq!(
            checkpoint.metadata(),
            &ParameterizedMetadata::new("test", vec![ParameterMetadata::new(ParameterPath::root().index(0), "U8", [])]),
        );
        assert_eq!(checkpoint.custom_metadata(), &json!("note"));
        assert_eq!(checkpoint.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert!(checkpoint.commit_timestamp_nanoseconds() >= Some(checkpoint.initialization_timestamp_nanoseconds()));

        assert_eq!(
            metadata(root.path().join("2")),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );

        // A checkpoint containing only JSON has step metadata but no parameterized structure named `state`.
        let (handler, config) = (JsonHandler::default(), json!({"layers": 2}));
        let checkpointables = Checkpointables::new().with("config", &handler, &config);
        save_checkpointables(root.path().join("3"), &checkpointables, &SaveOptions::new(), &context).unwrap();

        assert_eq!(
            metadata(root.path().join("3")),
            Err(CheckpointError::MissingCheckpoint {
                message: format!(
                    "checkpoint `{}` has no checkpointable named `state`",
                    root.path().join("3").display()
                ),
            }),
        );
    }

    #[test]
    fn test_checkpointables_metadata() {
        let root = tempfile::tempdir().unwrap();
        let handler = JsonHandler::default();
        let config = json!({"layers": 2});
        let checkpointables = Checkpointables::new().with("config", &handler, &config);
        save_checkpointables(root.path().join("1"), &checkpointables, &SaveOptions::new(), &test_context()).unwrap();

        assert_eq!(
            checkpointables_metadata(root.path().join("1")).map(CheckpointMetadata::into_metadata),
            Ok(BTreeMap::from([("config".to_string(), "JsonHandler".to_string())])),
        );
    }
}
