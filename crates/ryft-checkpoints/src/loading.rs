//! Inspect a checkpoint and restore all or part of its state.
//!
//! Use [`Context::load`] to read the `state` entry with the context's [default handler](Context::handler).
//! Pass the same input to [`Context::load_async`] to start a background read and collect the result with
//! [`AsyncResponse::result`].
//!
//! For a model saved with [`ParameterizedHandler`], [`Context::state_metadata`] lists parameter paths, data types and
//! shapes without reading the arrays. If you have only the checkpoint path, call [`parameterized_metadata`] with the
//! entry name. To restore a model, supply a structure of [`ArrayType`] values to [`Context::load`]. If you do not have
//! the model definition, [`Context::load_parameters`] returns the arrays keyed by their original [`ParameterPath`].
//!
//! A checkpoint can also contain other named values. For example, [`checkpointables_metadata`] might list `state` and
//! `config` with their handler names. Pass [requests](CheckpointableLoads) to [`Context::load_checkpointables`] or
//! [`Context::load_checkpointables_async`]. You can request just the configuration or both entries. Ryft checks all
//! names against one checkpoint record before any loader runs. Use [`Context::inspect_checkpointables`] to inspect
//! several entries from the same checkpoint record without loading their values.
//!
//! Loads and inspections through a [`Context`] use its [limits](Context::with_memory_limits) and
//! [statistics reporter](Context::with_statistics_reporter). Standalone functions reuse the operation attached
//! to a [`CheckpointPath`]. An ordinary file path has default limits and no statistics reporter.
//!
//! These functions recognize a [finalized checkpoint](CheckpointPath::is_checkpoint_finalized) in either
//! [publication mode](crate::PublicationMode), regardless of the current save settings. A missing path and a save
//! interrupted before publication both yield [`CheckpointError::UnfinalizedCheckpoint`].

use std::collections::{BTreeMap, HashSet};

use ryft_core::{ArrayType, ParameterError, ParameterPath};

use crate::handlers::parameterized::resolve_array;
use crate::metadata::PARAMETERIZED_METADATA_FILE_NAME;
use crate::paths::read_finalized_checkpoint_metadata;
use crate::saving::validate_checkpointable_name;
use crate::{
    AsyncResponse, CheckpointError, CheckpointMetadata, CheckpointOperation, CheckpointPath, CheckpointableInspector,
    CheckpointableLoader, Context, ParameterHandler, ParameterizedHandler, ParameterizedMetadata,
    PersistedCheckpointMetadata, STATE_CHECKPOINTABLE_NAME,
};

/// A tuple of zero to twelve `(name, handler, input)` requests for [`Context::load_checkpointables`]. Each handler
/// implements [`CheckpointableLoader`] for its own input. The result tuple has the same order as the requests. To read
/// different parts of one entry, repeat its name with a different handler or input.
///
/// The empty tuple `()` checks that the checkpoint is finalized and its metadata is readable. It returns `()` without
/// loading any entries.
///
/// Synchronous requests can borrow their handlers and inputs. For a background read, move the handlers and inputs into
/// the tuple so the worker can outlive the caller. A loader that updates a borrowed object in place, such as
/// [`StatefulHandler`](crate::StatefulHandler), returns `()` in the corresponding position.
pub trait CheckpointableLoads: private::Loads<Self::Output> {
    /// Tuple of the values returned by the loaders.
    type Output;
}

/// A tuple of zero to twelve `(name, inspector)` pairs for [`Context::inspect_checkpointables`]. Each
/// [`CheckpointableInspector`] chooses the metadata type at its position in the result. Pass `()` to read only the
/// checkpoint's timestamps, metrics and custom metadata.
pub trait CheckpointableInspections: private::Inspections<Self::Output> {
    /// Tuple of the metadata returned by the inspectors, in request order.
    type Output;
}

/// Keeps the read protocol internal so every supported group checks its names before running any handler.
mod private {
    use crate::{CheckpointError, CheckpointMetadata, CheckpointPath};

    /// A group of requests that can restore `T` from one checkpoint.
    pub trait Loads<T> {
        /// Validates all names against the same checkpoint and calls each handler in order.
        fn load_entries(self, path: &CheckpointPath) -> Result<T, CheckpointError>;
    }

    /// A group of requests that can inspect the metadata of several entries.
    pub trait Inspections<T> {
        /// Reads each entry's metadata from the same published version of the checkpoint.
        fn inspect_entries(self, path: CheckpointPath) -> Result<CheckpointMetadata<T>, CheckpointError>;
    }
}

macro_rules! impl_checkpointable_loads_and_inspections {
    // Group each position with its name, handler and input types. Start with an empty prefix to include `()`.
    ($($index:tt: $name:ident $handler:ident $input:ident),* $(,)?) => {
        impl_checkpointable_loads_and_inspections!(@impl [] $(($index: $name $handler $input))*);
    };

    // Implement the current tuple before appending the next request to the prefix.
    (@impl [$($prefix:tt)*] $next:tt $($rest:tt)*) => {
        impl_checkpointable_loads_and_inspections!(@impl [$($prefix)*]);
        impl_checkpointable_loads_and_inspections!(@impl [$($prefix)* $next] $($rest)*);
    };

    // Load values or inspect metadata in request order after resolving the whole tuple against one generation.
    (@impl [$(($index:tt: $name:ident $handler:ident $input:ident))*]) => {
        impl<$($name: AsRef<str>, $handler: CheckpointableLoader<$input>, $input),*> CheckpointableLoads
            for ($(($name, $handler, $input),)*)
        {
            type Output = ($($handler::Output,)*);
        }

        impl<$($name: AsRef<str>, $handler: CheckpointableLoader<$input>, $input),*>
            private::Loads<($($handler::Output,)*)> for ($(($name, $handler, $input),)*)
        {
            fn load_entries(self, path: &CheckpointPath) -> Result<($($handler::Output,)*), CheckpointError> {
                path.context().validate_not_canceled()?;
                let names = [$(self.$index.0.as_ref(),)*];
                let (_, directory) = require_checkpointables(path, &names)?;
                directory.context().validate_not_canceled()?;
                Ok(($({
                    let value = self.$index.1.load(&directory.join(names[$index]), self.$index.2)?;
                    directory.context().validate_not_canceled()?;
                    value
                },)*))
            }
        }

        impl<$($name: AsRef<str>, $handler: CheckpointableInspector),*> CheckpointableInspections
            for ($(($name, $handler),)*)
        {
            type Output = ($($handler::Metadata,)*);
        }

        impl<$($name: AsRef<str>, $handler: CheckpointableInspector),*>
            private::Inspections<($($handler::Metadata,)*)> for ($(($name, $handler),)*)
        {
            fn inspect_entries(
                self,
                path: CheckpointPath,
            ) -> Result<CheckpointMetadata<($($handler::Metadata,)*)>, CheckpointError> {
                let names = [$(self.$index.0.as_ref(),)*];
                let (persisted, directory) = require_checkpointables(&path, &names)?;
                directory.context().validate_not_canceled()?;
                let metadata = ($(self.$index.1.metadata(&directory.join(names[$index]))?,)*);
                Ok(CheckpointMetadata::new(path, metadata, &persisted))
            }
        }
    };
}

impl_checkpointable_loads_and_inspections!(
    0: N0 H0 I0,
    1: N1 H1 I1,
    2: N2 H2 I2,
    3: N3 H3 I3,
    4: N4 H4 I4,
    5: N5 H5 I5,
    6: N6 H6 I6,
    7: N7 H7 I7,
    8: N8 H8 I8,
    9: N9 H9 I9,
    10: N10 H10 I10,
    11: N11 H11 I11,
);

impl<H> Context<H> {
    /// Restores the `state` entry ([`STATE_CHECKPOINTABLE_NAME`]) at `path`. The [default handler](Self::handler)
    /// determines both the `input` and the result. For example, pass `()` to [`JsonHandler`](crate::JsonHandler) to
    /// read a JSON value or a mutable reference to [`StatefulHandler`](crate::StatefulHandler) to update an object in
    /// place.
    ///
    /// For [`ParameterizedHandler`], pass a structure with an [`ArrayType`] in place of each parameter. By default,
    /// all names, shapes and data types must match. To restore just the first element of a saved pair, enable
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
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            load_checkpointable(
                path.into().with_context(operation_context),
                STATE_CHECKPOINTABLE_NAME,
                self.handler(),
                input,
            )
        })
    }

    /// Runs [`Self::load`] on a worker thread. The worker owns `input` and a clone of the handler. Keep the checkpoint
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
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            let path = path.into().with_context(operation_context);
            let handler = self.handler().clone();
            AsyncResponse::spawn("ryft-checkpoint-load", &path.to_string(), operation_context, move |_| {
                load_checkpointable(path, STATE_CHECKPOINTABLE_NAME, &handler, input)
            })
        })
    }

    /// Restores a tuple of [named values](CheckpointableLoads) from one finalized checkpoint. Supply a handler and
    /// input for each name, even for `state`. As with [`load_checkpointable`], the caller chooses the loader.
    ///
    /// Ryft checks every requested name before loading any value. Handlers then run in tuple order. If a handler fails,
    /// Ryft cannot undo changes to objects already restored in place. Put those requests last when possible.
    ///
    /// Pass `()` to check that the checkpoint is finalized and its metadata is readable without loading any entries:
    ///
    /// ```rust
    /// # use ryft_checkpoints::{Context, JsonHandler, SaveOptions};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("checkpoint");
    /// # Context::new(JsonHandler::default()).save(&path, &serde_json::json!(42), &SaveOptions::new())?;
    /// let context = Context::without_handler();
    /// context.load_checkpointables(&path, ())?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid name, [`CheckpointError::UnfinalizedCheckpoint`] for
    /// a missing or unfinished checkpoint and [`CheckpointError::MissingCheckpoint`] for a missing entry. Propagates
    /// errors from reading the checkpoint metadata and from the first loader that fails.
    #[inline]
    pub fn load_checkpointables<P: Into<CheckpointPath>, R: CheckpointableLoads>(
        &self,
        path: P,
        requests: R,
    ) -> Result<R::Output, CheckpointError> {
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            requests.load_entries(&path.into().with_context(operation_context))
        })
    }

    /// Runs [`Self::load_checkpointables`] on a worker thread that owns the [requests](CheckpointableLoads). Keep the
    /// checkpoint intact until the worker finishes. Call [`AsyncResponse::result`] to collect the tuple of restored
    /// values. See [`Self::save_checkpointables_async`] for a complete example.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the worker cannot start. The response reports errors from
    /// [`Self::load_checkpointables`].
    #[inline]
    pub fn load_checkpointables_async<P: Into<CheckpointPath>, R: 'static + Send + CheckpointableLoads>(
        &self,
        path: P,
        requests: R,
    ) -> Result<AsyncResponse<R::Output>, CheckpointError>
    where
        R::Output: 'static + Send,
    {
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            let path = path.into().with_context(operation_context);
            AsyncResponse::spawn("ryft-checkpoint-load", &path.to_string(), operation_context, move |_| {
                requests.load_entries(&path)
            })
        })
    }

    /// Inspects `state` at `path` with the [default handler](Self::handler). For example, [`ParameterizedHandler`]
    /// returns [`ParameterizedMetadata`] describing the stored arrays. Use [`Self::inspect_checkpointables`] to inspect
    /// a different entry or supply a different inspector.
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
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            checkpointable_metadata(
                path.into().with_context(operation_context),
                STATE_CHECKPOINTABLE_NAME,
                self.handler(),
            )
        })
    }

    /// Inspects a [tuple of named entries](CheckpointableInspections) using one checkpoint record. Each inspector
    /// receives the directory of its entry in the selected version, even if another writer publishes an edit during the
    /// inspection. The result reports the original checkpoint path and the metadata in request order.
    ///
    /// # Errors
    ///
    /// Checks all names as [`checkpointable_metadata`] does before calling any inspector. Propagates errors from
    /// reading the checkpoint record or the first inspector that fails.
    #[inline]
    pub fn inspect_checkpointables<P: Into<CheckpointPath>, R: CheckpointableInspections>(
        &self,
        path: P,
        requests: R,
    ) -> Result<CheckpointMetadata<R::Output>, CheckpointError> {
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            requests.inspect_entries(path.into().with_context(operation_context))
        })
    }
}

impl<H: ParameterHandler> Context<ParameterizedHandler<H>> {
    /// Restores every parameter of `name` without a model definition. For a checkpoint written by [`Self::save`], pass
    /// [`STATE_CHECKPOINTABLE_NAME`]. The result preserves the original [`ParameterPath`] keys, shapes and data types.
    /// An empty structure yields an empty map.
    ///
    /// The [parameter handler](ParameterizedHandler::parameter_handler) controls placement. Name mappings and
    /// conversions for a caller-supplied structure do not apply. Use [`Self::load`] to request different paths, shapes
    /// or data types.
    ///
    /// ```rust
    /// # #[cfg(feature = "safetensors")]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ryft_checkpoints::{Context, SaveOptions};
    /// use ryft_core::{Array, ParameterPath};
    ///
    /// # let directory = tempfile::tempdir()?;
    /// # let path = directory.path().join("step");
    /// let context = Context::default();
    /// let state = (Array::vector(vec![1.0f32, 2.0])?, Array::scalar(3.0f32)?);
    /// context.save(&path, &state, &SaveOptions::new())?;
    ///
    /// let parameters = context.load_parameters(&path, "state")?;
    /// assert_eq!(parameters[&ParameterPath::root().tuple_index(0)], state.0);
    /// assert_eq!(parameters[&ParameterPath::root().tuple_index(1)], state.1);
    /// # Ok(())
    /// # }
    /// # #[cfg(not(feature = "safetensors"))]
    /// # fn main() {}
    /// ```
    ///
    /// # Errors
    ///
    /// Propagates errors from [`parameterized_metadata`], opening the array format and loading each parameter. Rejects
    /// duplicate array names and discrepancies between the parameter descriptions and the stored arrays before loading
    /// any parameter.
    #[inline]
    pub fn load_parameters<P: Into<CheckpointPath>>(
        &self,
        path: P,
        name: &str,
    ) -> Result<BTreeMap<ParameterPath, H::Parameter>, CheckpointError> {
        self.measure(CheckpointOperation::Load, None, |operation_context| {
            self.load_parameters_at(path.into().with_context(operation_context), name)
        })
    }

    /// Loads the saved parameter paths using the operation context already attached to `path`.
    pub(crate) fn load_parameters_at(
        &self,
        path: CheckpointPath,
        name: &str,
    ) -> Result<BTreeMap<ParameterPath, H::Parameter>, CheckpointError> {
        let (_, directory) = require_checkpointables(&path, &[name])?;
        let directory = directory.join(name);
        let handler = self.handler();
        let metadata = handler.metadata(&directory)?;
        if metadata.format() != handler.format().name() {
            return Err(CheckpointError::InvalidArgument {
                message: format!(
                    "checkpointable `{}` uses format `{}`, but the handler uses `{}`",
                    name,
                    metadata.format(),
                    handler.format().name(),
                ),
            });
        }

        let checkpoint = handler.format().open(&directory)?;
        let mut parameters = Vec::with_capacity(metadata.parameters().len());
        let mut names = HashSet::with_capacity(metadata.parameters().len());
        for parameter in metadata.parameters() {
            let path = parameter.path();
            let name = path.to_string();
            let r#type = ArrayType::new_static(parameter.data_type(), parameter.shape());
            let descriptor = resolve_array(checkpoint.as_ref(), &name, path, &r#type, false, None)?;

            // Distinct paths can have the same display name, for example a sequence index and an integer map key.
            if !names.insert(descriptor.name()) {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![name] }.into());
            }

            parameters.push((path, descriptor));
        }

        if parameters.len() != checkpoint.arrays().len() {
            return Err(CheckpointError::InvalidFile {
                path: directory.join(PARAMETERIZED_METADATA_FILE_NAME).to_string(),
                message: "parameter metadata does not describe every stored array".to_string(),
            });
        }

        let mut values = BTreeMap::new();
        for (path, descriptor) in parameters {
            directory.context().validate_not_canceled()?;
            let value = handler.parameter_handler().load_parameter(
                path,
                checkpoint.as_ref(),
                descriptor.name(),
                descriptor.array_type(),
                None,
                directory.context(),
            )?;
            values.insert(path.clone(), value);
        }

        Ok(values)
    }
}

/// Restores only `name` from the finalized checkpoint at `path`.
///
/// Choose a [`CheckpointableLoader`] that can read the saved value. The checkpoint metadata must contain the exact
/// name, including case. You supply the loader even when the metadata names the original handler. The loader determines
/// both the result type and what to pass as `input`. For example, [`JsonHandler`](crate::JsonHandler) takes `()`
/// because the JSON file describes the value.
///
/// A plain path uses default memory limits and collects no statistics. To apply your context's settings,
/// pass `((name, handler, input),)` to [`Context::load_checkpointables`].
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid [checkpointable name](crate::Checkpointables). A missing
/// path or an unfinished save yields [`CheckpointError::UnfinalizedCheckpoint`]. A finalized checkpoint that omits
/// `name` yields [`CheckpointError::MissingCheckpoint`]. Propagates file system errors and errors from
/// [`PersistedCheckpointMetadata::read`] and [`CheckpointableLoader::load`].
#[inline]
pub fn load_checkpointable<P: Into<CheckpointPath>, Input, H: CheckpointableLoader<Input>>(
    path: P,
    name: &str,
    handler: &H,
    input: Input,
) -> Result<H::Output, CheckpointError> {
    let (value,) = private::Loads::load_entries(((name, handler, input),), &path.into())?;
    Ok(value)
}

/// Inspects the value named `name` in the finalized checkpoint at `path`. Supply a [`CheckpointableInspector`] that
/// understands the saved value. As with [`load_checkpointable`], you choose the handler even when the checkpoint
/// records the name of the original writer.
///
/// The returned [`CheckpointMetadata`] combines the inspector's result with the checkpoint path, timestamps, metrics
/// and custom metadata. Use [`checkpointables_metadata`] to list all entries and their handlers. A plain path uses
/// default memory limits and collects no statistics. To apply your context's settings, pass `((name, handler),)` to
/// [`Context::inspect_checkpointables`].
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid [entry name](crate::Checkpointables),
/// [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint and
/// [`CheckpointError::MissingCheckpoint`] if the checkpoint omits `name`. Propagates file system errors and errors
/// from [`PersistedCheckpointMetadata::read`] and [`CheckpointableInspector::metadata`].
#[inline]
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
/// model saved under a different name with [`Context::save_checkpointables`], pass that name instead. A plain path
/// collects no statistics. Use [`Context::state_metadata`] with a [`ParameterizedHandler`] to measure a `state` read.
///
/// # Errors
///
/// Checks the checkpoint and entry name as [`checkpointable_metadata`] does and propagates errors from
/// [`ParameterizedMetadata::read`].
#[inline]
pub fn parameterized_metadata<P: Into<CheckpointPath>>(
    path: P,
    name: &str,
) -> Result<CheckpointMetadata<ParameterizedMetadata>, CheckpointError> {
    inspect_checkpointable(path.into(), name, ParameterizedMetadata::read)
}

/// Lists the named values and their handlers in `_CHECKPOINT_METADATA` without opening any of the saved values.
///
/// The returned [`CheckpointMetadata`] maps saved names to handler names. Use a name with [`load_checkpointable`] to
/// restore a value or [`checkpointable_metadata`] to inspect it. A checkpoint can omit `state` entirely. A plain path
/// collects no statistics. [`Checkpointer::checkpointables_metadata`](crate::Checkpointer::checkpointables_metadata)
/// measures this read for a managed step.
///
/// # Errors
///
/// Returns [`CheckpointError::UnfinalizedCheckpoint`] for a missing or unfinished checkpoint. Propagates file system
/// errors and errors from [`PersistedCheckpointMetadata::read`].
#[inline]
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
    let (persisted, directory) = require_checkpointables(&path, &[name])?;
    let metadata = inspect(&directory.join(name))?;
    Ok(CheckpointMetadata::new(path, metadata, &persisted))
}

/// Checks every name and resolves the directory of the published entries once for the entire read. The returned
/// metadata and directory always describe the same version, even if another writer publishes an edit.
pub(crate) fn require_checkpointables(
    path: &CheckpointPath,
    names: &[&str],
) -> Result<(PersistedCheckpointMetadata, CheckpointPath), CheckpointError> {
    for name in names {
        validate_checkpointable_name(name)?;
    }

    let persisted = read_finalized_checkpoint_metadata(path)?;
    for &name in names {
        if !persisted.checkpointable_handlers().contains_key(name) {
            return Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{path}` has no checkpointable named `{name}`"),
            });
        }
    }

    let directory = persisted.entry_directory(path)?;

    Ok((persisted, directory))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};
    use std::time::Duration;
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{Array, DataType};

    use crate::contexts::tests::test_context;
    use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
    use crate::paths::COMMIT_SUCCESS_FILE_NAME;
    use crate::tests::RecordingFileSystem;
    use crate::{
        Cancellation, CheckpointableHandler, Checkpointables, JsonHandler, MemoryLimits, ParameterMetadata,
        ParameterizedOptions, SaveOptions, StatefulCheckpointable, StatefulHandler,
    };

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
    fn test_context_load_checkpointables() {
        struct Cursor(Vec<u8>);

        impl StatefulCheckpointable for Cursor {
            fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
                directory.join("cursor").write(&self.0)
            }

            fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
                self.0 = directory.join("cursor").read()?;
                Ok(())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = CheckpointPath::new(filesystem.clone(), root.path().join("step"));
        let context = Context::without_handler();
        let loader = StatefulHandler::per_process(context.multiprocessing_options());
        let json = JsonHandler::default();
        let mut cursor = Cursor(vec![42]);
        let config = json!({"batch_size": 16});
        context
            .save_checkpointables(
                &path,
                &Checkpointables::new().with("config", &json, &config).with("loader", &loader, &cursor),
                &SaveOptions::new(),
            )
            .unwrap();
        cursor.0.clear();

        // A missing or invalid second name must leave the first request's borrowed cursor untouched.
        let requests = (("loader", &loader, &mut cursor), ("missing", &json, ()));
        assert_eq!(
            context.load_checkpointables(&path, requests),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{path}` has no checkpointable named `missing`"),
            }),
        );
        let requests = (("loader", &loader, &mut cursor), ("..", &json, ()));
        assert_eq!(
            context.load_checkpointables(&path, requests),
            Err(CheckpointError::InvalidArgument {
                message: "`..` is not a valid checkpointable name, which must be a single path component".to_string(),
            }),
        );
        assert_eq!(cursor.0, Vec::<u8>::new());

        // A different process count must not restore the wrong shard.
        let other = StatefulHandler::PerProcess { process_index: 0, process_count: 2 };
        assert_eq!(
            context.load_checkpointables(&path, (("loader", other, &mut cursor),)),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("no state for process 0 of 2 in `{}`", path.join("loader")),
            }),
        );
        assert_eq!(cursor.0, Vec::<u8>::new());

        // The two payloads share one metadata read.
        let reads = filesystem.whole_read_count();
        let requests = (("loader", &loader, &mut cursor), ("config", &json, ()));
        assert_eq!(context.load_checkpointables(&path, requests), Ok(((), config)));
        assert_eq!(cursor.0, [42]);
        assert_eq!(filesystem.whole_read_count() - reads, 3);
    }

    #[test]
    fn test_context_load_checkpointables_empty() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = CheckpointPath::new(filesystem.clone(), root.path().join("step"));
        let context = Context::new(JsonHandler::default());
        assert_eq!(
            context.load_checkpointables(&path, ()),
            Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() }),
        );

        // Only the checkpoint metadata is needed, even when the checkpoint contains a payload.
        context.save(&path, &json!(42), &SaveOptions::new()).unwrap();
        let reads = filesystem.whole_read_count();
        assert_eq!(context.load_checkpointables(&path, ()), Ok(()));
        assert_eq!(filesystem.whole_read_count() - reads, 1);
    }

    #[test]
    fn test_context_load_checkpointables_twelve_requests() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("step");
        let context = Context::without_handler();
        let handler = JsonHandler::default();
        let values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map(|index| json!(index));
        let mut entries = Checkpointables::new();
        for (index, value) in values.iter().enumerate() {
            entries = entries.with(index.to_string(), &handler, value);
        }
        context.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

        // Request order differs from the lexicographic order of names in the metadata.
        let requests = (
            ("0", &handler, ()),
            ("1", &handler, ()),
            ("2", &handler, ()),
            ("3", &handler, ()),
            ("4", &handler, ()),
            ("5", &handler, ()),
            ("6", &handler, ()),
            ("7", &handler, ()),
            ("8", &handler, ()),
            ("9", &handler, ()),
            ("10", &handler, ()),
            ("11", &handler, ()),
        );
        let (a, b, c, d, e, f, g, h, i, j, k, l) = context.load_checkpointables(&path, requests).unwrap();
        assert_eq!([a, b, c, d, e, f, g, h, i, j, k, l], values);
    }

    #[test]
    fn test_context_load_checkpointables_during_edit() {
        struct PublishEdit;

        impl CheckpointableHandler for PublishEdit {
            fn name(&self) -> String {
                "PublishEdit".to_string()
            }
        }

        impl CheckpointableLoader<&CheckpointPath> for PublishEdit {
            type Output = ();

            fn load(&self, directory: &CheckpointPath, path: &CheckpointPath) -> Result<(), CheckpointError> {
                assert_eq!(directory, &path.join("state"));
                let editor = test_context();
                let mut edit = editor.begin_edit(path, path, "new")?;
                edit.save("state", editor.handler(), &Array::scalar(2u8).unwrap())?;
                edit.finalize()?;
                Ok(())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(root.path().join("step"));
        let context = test_context();
        let original = Array::scalar(1.0f32).unwrap();
        context.save(&path, &original, &SaveOptions::new()).unwrap();

        // Both loaders must see the original checkpoint. Only a new request should see the edit.
        let requests = (("state", PublishEdit, &path), ("state", context.handler(), ArrayType::scalar(DataType::F32)));
        assert_eq!(context.load_checkpointables(&path, requests), Ok(((), original)));
        let checkpoint = context.inspect_checkpointables(&path, (("state", context.handler()),)).unwrap();
        assert_eq!(checkpoint.path(), &path);
        assert_eq!(checkpoint.metadata().0.parameters()[0].data_type(), DataType::U8);
        assert_eq!(
            context.load_parameters(&path, "state"),
            Ok(BTreeMap::from([(ParameterPath::root(), Array::scalar(2u8).unwrap())])),
        );
    }

    #[test]
    fn test_context_load_checkpointables_async() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let model = Array::scalar(3u8).unwrap();
        let mut response = {
            let context = test_context();
            let json = JsonHandler::default();
            let config = json!(1);
            let entries =
                Checkpointables::new().with("model", context.handler(), &model).with("config", &json, &config);
            context.save_checkpointables(&path, &entries, &SaveOptions::new()).unwrap();

            let requests = (
                ("config".to_string(), json.clone(), ()),
                ("model", context.handler().clone(), ArrayType::scalar(DataType::U8)),
            );
            context.load_checkpointables_async(&path, requests).unwrap()
        };
        assert_eq!(response.result(Some(Duration::from_secs(10))), Ok((json!(1), model)));
    }

    #[test]
    fn test_context_load_checkpointables_async_empty() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("missing");
        let mut response = Context::without_handler().load_checkpointables_async(&path, ()).unwrap();
        assert_eq!(
            response.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::UnfinalizedCheckpoint { path: path.display().to_string() }),
        );
    }

    #[test]
    fn test_context_load_checkpointables_async_cancel() {
        struct Pause {
            started: SyncSender<()>,
            resume: Receiver<()>,
        }

        impl CheckpointableHandler for Pause {
            fn name(&self) -> String {
                "Pause".to_string()
            }
        }

        impl CheckpointableLoader<()> for Pause {
            type Output = ();

            fn load(&self, directory: &CheckpointPath, input: ()) -> Result<(), CheckpointError> {
                let _ = (directory, input);
                self.started.send(()).unwrap();
                self.resume.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let context = Context::new(JsonHandler::default());
        context.save(&path, &json!(42), &SaveOptions::new()).unwrap();

        // Cancel inside the first handler. Trying to run the second one would return an I/O error.
        let (started, waiting) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        let requests = (("state", Pause { started, resume }, ()), ("state", JsonHandler::new("missing").unwrap(), ()));
        let mut response = context.load_checkpointables_async(&path, requests).unwrap();
        waiting.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(response.cancel(), Cancellation::Requested);
        release.send(()).unwrap();
        assert_eq!(response.result(Some(Duration::from_secs(10))), Err(CheckpointError::Canceled));
    }

    #[test]
    fn test_context_state_metadata() {
        let root = tempfile::tempdir().unwrap();
        let context = test_context();
        let options = SaveOptions::new()
            .with_custom_metadata(json!("note"))
            .with_metrics(BTreeMap::from([("loss".to_string(), 0.5)]));
        let state = vec![Array::scalar(3u8).unwrap()];
        context.save(root.path().join("1"), &state, &options).unwrap();

        let checkpoint = context.state_metadata(root.path().join("1")).unwrap();
        assert_eq!(checkpoint.path(), &CheckpointPath::from(root.path().join("1")));
        assert_eq!(
            checkpoint.metadata(),
            &ParameterizedMetadata::new(
                "test",
                vec![ParameterMetadata::new(ParameterPath::root().index(0), DataType::U8, [])],
            )
            .with_structure(&state),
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
    fn test_context_inspect_checkpointables() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = CheckpointPath::new(filesystem.clone(), root.path().join("step"));
        let context = test_context();
        let handler = context.handler();
        let model = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let counter = Array::scalar(3u8).unwrap();
        let entries = Checkpointables::new().with("model", handler, &model).with("counter", handler, &counter);
        let options = SaveOptions::new().with_custom_metadata(json!("note"));
        context.save_checkpointables(&path, &entries, &options).unwrap();

        // Check all names before running the first inspector, then read each description once on success.
        let reads = filesystem.whole_read_count();
        assert_eq!(
            context.inspect_checkpointables(&path, (("model", handler), ("missing", handler))),
            Err(CheckpointError::MissingCheckpoint {
                message: format!("checkpoint `{path}` has no checkpointable named `missing`"),
            }),
        );
        assert_eq!(filesystem.whole_read_count() - reads, 1);
        let reads = filesystem.whole_read_count();
        let checkpoint = context.inspect_checkpointables(&path, (("counter", handler), ("model", handler))).unwrap();
        assert_eq!(checkpoint.path(), &path);
        assert_eq!(checkpoint.custom_metadata(), &json!("note"));
        let (counter, model) = checkpoint.into_metadata();
        assert_eq!(counter.parameters(), &[ParameterMetadata::new(ParameterPath::root(), DataType::U8, [])]);
        assert_eq!(model.parameters(), &[ParameterMetadata::new(ParameterPath::root(), DataType::F32, [2])]);
        assert_eq!(filesystem.whole_read_count() - reads, 3);
        assert_eq!(filesystem.take_reads(), Vec::new());

        let reads = filesystem.whole_read_count();
        let checkpoint = context.inspect_checkpointables(&path, ()).unwrap();
        assert_eq!(checkpoint.custom_metadata(), &json!("note"));
        assert_eq!(filesystem.whole_read_count() - reads, 1);
    }

    #[test]
    fn test_context_inspect_checkpointables_settings() {
        struct Inspector;

        impl CheckpointableHandler for Inspector {
            fn name(&self) -> String {
                "Inspector".to_string()
            }
        }

        impl CheckpointableInspector for Inspector {
            type Metadata = usize;

            fn metadata(&self, directory: &CheckpointPath) -> Result<usize, CheckpointError> {
                Ok(directory.context().memory_limits().read_bytes())
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("step");
        Context::new(JsonHandler::default()).save(&path, &json!(42), &SaveOptions::new()).unwrap();

        let (sender, reports) = channel();
        let context = Context::new(Inspector)
            .with_memory_limits(MemoryLimits::new().with_read_bytes(17))
            .with_statistics_reporter(move |report| sender.send((report.operation(), report.read_requests())).unwrap());

        assert_eq!(context.state_metadata(&path).unwrap().into_metadata(), 17);
        let metadata = context.inspect_checkpointables(&path, (("state", Inspector),)).unwrap();
        assert_eq!(metadata.into_metadata(), (17,));
        assert_eq!(checkpointable_metadata(&path, "state", &Inspector).unwrap().into_metadata(), usize::MAX);
        assert_eq!(
            reports.try_iter().collect::<Vec<_>>(),
            vec![(CheckpointOperation::Load, 1), (CheckpointOperation::Load, 1)],
        );
    }

    #[test]
    fn test_context_load_parameters() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("step");
        let context = test_context();
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), vec![Array::scalar(3u8).unwrap()]);
        context.save(&path, &state, &SaveOptions::new()).unwrap();
        let structure = (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::scalar(DataType::U8)]);
        let (weights, counters) = context.load(&path, structure).unwrap();

        // A name mapping for a typed load must not change the saved paths returned by a map load.
        let handler = context.handler().clone().with_options(ParameterizedOptions::new().with_prefix("$.other"));
        let context = context.with_handler(handler);
        assert_eq!(
            context.load_parameters(&path, "state"),
            Ok(BTreeMap::from([
                (ParameterPath::root().tuple_index(0), weights),
                (ParameterPath::root().tuple_index(1).index(0), counters[0].clone()),
            ])),
        );
    }

    #[test]
    fn test_context_load_parameters_empty() {
        let root = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(root.path().join("step"));
        let context = test_context();
        let empty = Vec::<Array>::new();
        context.save(&path, &empty, &SaveOptions::new()).unwrap();
        assert_eq!(context.load_parameters(&path, "state"), Ok(BTreeMap::new()));
    }

    #[test]
    fn test_context_load_parameters_inconsistent_metadata() {
        let root = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = CheckpointPath::new(filesystem.clone(), root.path().join("step"));
        let context = test_context();
        context.save(&path, &vec![Array::scalar(1u8).unwrap()], &SaveOptions::new()).unwrap();
        let directory = path.join("state");

        // An integer map key and an index both refer to the same stored array.
        let parameters = vec![
            ParameterMetadata::new(ParameterPath::root().index(0), DataType::U8, []),
            ParameterMetadata::new(ParameterPath::root().key(0), DataType::U8, []),
        ];
        ParameterizedMetadata::new("test", parameters).write(&directory).unwrap();
        assert_eq!(
            context.load_parameters(&path, "state"),
            Err(CheckpointError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$[0]".to_string()],
            })),
        );

        ParameterizedMetadata::new("test", vec![]).write(&directory).unwrap();
        assert_eq!(
            context.load_parameters(&path, "state"),
            Err(CheckpointError::InvalidFile {
                path: directory.join(PARAMETERIZED_METADATA_FILE_NAME).to_string(),
                message: "parameter metadata does not describe every stored array".to_string(),
            }),
        );

        let parameters = vec![ParameterMetadata::new(ParameterPath::root().index(0), DataType::F32, [])];
        ParameterizedMetadata::new("test", parameters).write(&directory).unwrap();
        assert_eq!(
            context.load_parameters(&path, "state"),
            Err(CheckpointError::InvalidArray {
                name: "$[0]".to_string(),
                message: "parameter `$[0]` must have type `f32[]` but the stored array has type `u8[]`".to_string(),
            }),
        );

        ParameterizedMetadata::new("other", vec![]).write(&directory).unwrap();
        assert_eq!(
            context.load_parameters(&path, "state"),
            Err(CheckpointError::InvalidArgument {
                message: "checkpointable `state` uses format `other`, but the handler uses `test`".to_string(),
            }),
        );
        assert_eq!(filesystem.take_reads(), Vec::new());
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

        fs::write(unfinalized.join(COMMIT_SUCCESS_FILE_NAME), "").unwrap();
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
