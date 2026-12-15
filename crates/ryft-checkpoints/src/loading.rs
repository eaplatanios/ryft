//! Restoring named values and inspecting checkpoints.
//!
//! Loading accepts only finalized checkpoints (see [`is_checkpoint_finalized`]) in either [`Atomicity`] mode. [`load`]
//! restores the [`STATE_CHECKPOINTABLE_NAME`] checkpointable with the
//! [`ParameterizedHandler`](crate::handlers::ParameterizedHandler) of a [`Context`]. Supply an abstract state with an
//! [`ArrayType`] in place of each leaf to describe the result.
//!
//! Use [`load_checkpointable`] to read just one named value with a [`CheckpointableLoader`] that determines its output
//! type. [`metadata`] and [`checkpointables_metadata`] describe the checkpoint without reading the values.
//!
//! [`Atomicity`]: crate::Atomicity
//! [`is_checkpoint_finalized`]: crate::paths::is_checkpoint_finalized

use std::collections::BTreeMap;

use ryft_core::{ArrayType, Parameterized, ParameterizedFamily};

use crate::paths::read_step_metadata;
use crate::saving::validate_checkpointable_name;
use crate::{
    CheckpointError, CheckpointMetadata, CheckpointPath, CheckpointableLoader, Context, LeafHandler,
    ParameterizedMetadata, STATE_CHECKPOINTABLE_NAME, StepMetadata,
};

// TODO(eaplatanios): Review this module.

/// Restores the parameter structure that [`save`](crate::saving::save) wrote to `path` as
/// [`STATE_CHECKPOINTABLE_NAME`]. The result has the structure of `abstract_state`. The
/// [`Context::parameterized_handler`] applies the [`ParameterizedOptions`](crate::contexts::ParameterizedOptions) of
/// `context` to select arrays, map names, and convert data types.
///
/// # Errors
///
/// Returns the errors of [`load_checkpointable`].
pub fn load<P: Into<CheckpointPath>, L: LeafHandler, S: Parameterized<ArrayType>>(
    path: P,
    abstract_state: S,
    context: &Context<L>,
) -> Result<S::To<L::Leaf>, CheckpointError>
where
    S::Family: ParameterizedFamily<L::Leaf>,
{
    load_checkpointable(path, STATE_CHECKPOINTABLE_NAME, &context.parameterized_handler(), abstract_state)
}

/// Loads `name` from the finalized checkpoint at `path` using `handler`. The `abstract_checkpointable` describes the
/// value to restore.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] if `name` cannot name a checkpointable,
/// [`CheckpointError::UnfinalizedCheckpoint`] if `path` is not a finalized checkpoint (e.g., because it does not exist
/// or because its save was interrupted), [`CheckpointError::MissingCheckpoint`] if the checkpoint has no checkpointable
/// named `name`, the errors of [`StepMetadata::read`], and the errors of the handler.
pub fn load_checkpointable<P: Into<CheckpointPath>, A, H: CheckpointableLoader<A>>(
    path: P,
    name: &str,
    handler: &H,
    abstract_checkpointable: A,
) -> Result<H::Output, CheckpointError> {
    validate_checkpointable_name(name)?;
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    if !step_metadata.checkpointable_handlers().contains_key(name) {
        return Err(CheckpointError::MissingCheckpoint {
            message: format!("checkpoint `{path}` has no checkpointable named `{name}`"),
        });
    }
    handler.load(&path.join(name), abstract_checkpointable)
}

/// Reads the [`ParameterizedMetadata`] of the parameter structure that [`save`](crate::saving::save) wrote to `path`.
/// Use [`checkpointables_metadata`] for checkpoints that [`save_checkpointables`](crate::saving::save_checkpointables)
/// wrote without a [`STATE_CHECKPOINTABLE_NAME`] checkpointable.
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] if `path` is not a finalized checkpoint,
/// [`CheckpointError::MissingCheckpoint`] if it has no [`STATE_CHECKPOINTABLE_NAME`] checkpointable, the errors of
/// [`StepMetadata::read`], and the errors of [`ParameterizedMetadata::read`].
pub fn metadata<P: Into<CheckpointPath>>(
    path: P,
) -> Result<CheckpointMetadata<ParameterizedMetadata>, CheckpointError> {
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    let metadata = state_metadata(&path, &step_metadata)?;
    Ok(CheckpointMetadata::new(path, metadata, &step_metadata))
}

/// Reads the handler names recorded in the finalized checkpoint at `path`, keyed by checkpointable name.
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] if `path` is not a finalized checkpoint, and the errors of
/// [`StepMetadata::read`].
pub fn checkpointables_metadata<P: Into<CheckpointPath>>(
    path: P,
) -> Result<CheckpointMetadata<BTreeMap<String, String>>, CheckpointError> {
    let path = path.into();
    let step_metadata = read_step_metadata(&path)?;
    let handlers = step_metadata.checkpointable_handlers().clone();
    Ok(CheckpointMetadata::new(path, handlers, &step_metadata))
}

/// Reads the [`ParameterizedMetadata`] of the [`STATE_CHECKPOINTABLE_NAME`] checkpointable of the checkpoint at `path`,
/// whose step metadata is `step_metadata`.
///
/// # Errors
///
/// Returns [`CheckpointError::MissingCheckpoint`] if the checkpoint has no such checkpointable, and the errors of
/// [`ParameterizedMetadata::read`].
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
        Checkpointables, JsonHandler, LeafMetadata, ParameterizedOptions, SaveOptions, save, save_checkpointables,
    };

    use super::*;

    #[test]
    fn test_load() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(3u8).unwrap());
        save(root.path().join("1"), &state, &SaveOptions::new(), &context).unwrap();

        let abstract_state = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::U8));
        assert_eq!(load(root.path().join("1"), abstract_state.clone(), &context), Ok(state.clone()));

        // Loading forwards the partial-load option to the handler.
        let first = (ArrayType::new_static(DataType::F32, [2]),);
        let partial = context.with_parameterized_options(ParameterizedOptions::new().with_partial_load(true));
        assert_eq!(load(root.path().join("1"), first, &partial), Ok((state.0,)));

        assert_eq!(
            load(root.path().join("2"), abstract_state, &partial),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );
    }

    #[test]
    fn test_load_checkpointable() {
        let root = tempfile::tempdir().unwrap();
        let handler = JsonHandler::default();

        // A save in place becomes readable only after the commit file is written.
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

        // Names that the checkpoint does not record and names that cannot name a checkpointable are rejected.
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
            &ParameterizedMetadata::new("test", vec![LeafMetadata::new(ParameterPath::root().index(0), "U8", [])]),
        );
        assert_eq!(checkpoint.custom_metadata(), &json!("note"));
        assert_eq!(checkpoint.metrics(), Some(&BTreeMap::from([("loss".to_string(), 0.5)])));
        assert!(checkpoint.commit_timestamp_nanoseconds() >= Some(checkpoint.initialization_timestamp_nanoseconds()));

        assert_eq!(
            metadata(root.path().join("2")),
            Err(CheckpointError::UnfinalizedCheckpoint { path: root.path().join("2").display().to_string() }),
        );

        // A checkpoint without the `state` checkpointable has no parameterized metadata.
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
