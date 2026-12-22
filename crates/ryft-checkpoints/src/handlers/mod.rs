//! Save several kinds of data together and restore each one independently.
//!
//! A training step might include model weights and a JSON configuration. Give each a name in
//! [`Checkpointables`](crate::Checkpointables) and pair it with a handler. [`ParameterizedHandler`] writes the weights
//! as named arrays in one directory. [`JsonHandler`] writes the configuration as a single file in another. The
//! [`saving`](crate::saving) module publishes both directories together and records each [`CheckpointableHandler`]'s
//! name in the checkpoint metadata.
//!
//! To read just the configuration, pass `(("config", JsonHandler::default(), ()),)` to
//! [`Context::load_checkpointables`](crate::Context::load_checkpointables). Add a second request to restore the
//! weights too. Either way, you choose the loader even though the metadata records the handler name.
//!
//! A handler can also implement [`CheckpointableInspector`] to describe a saved value without loading it. For example,
//! [`ParameterizedHandler`] reports the shape and data type of each parameter. [`JsonHandler`] stores the entire value
//! in one file and has no separate metadata.
//!
//! A checkpointable is any value paired with a handler that can save it. To update an existing object in place,
//! implement [`StatefulCheckpointable`] on the object and pair it with [`StatefulHandler`]. The object chooses which
//! state to write and how to read it back. The handler selects the directory. Use [`StatefulHandler::Replicated`]
//! for a synchronized counter or [`StatefulHandler::PerProcess`] for each data loader's position in its own shard.
//!
//! The compiler selects a [`CheckpointableSaver`] by the type of value to write and a [`CheckpointableLoader`] by the
//! type of input you supply on load. One handler can serve many types. For example, the same [`ParameterHandler`] and
//! [`ArrayFormat`](crate::ArrayFormat) can store both a model and its optimizer state when both implement
//! [`Parameterized`](ryft_core::Parameterized).

use ryft_core::FileSystemPath;

use crate::{CheckpointError, MultiprocessingOptions};

pub mod json;
pub mod parameterized;
pub mod stateful;

pub use json::JsonHandler;
pub use parameterized::{HostArrayHandler, ParameterHandler, ParameterizedHandler, ParameterizedOptions};
pub use stateful::{StatefulCheckpointable, StatefulHandler};

/// Identifies the handler that wrote a named value and provides a hook for work that needs its final path. Implement
/// [`CheckpointableSaver`] to write the value, [`CheckpointableLoader`] to restore it or [`CheckpointableInspector`] to
/// read its metadata. A handler can support any combination of these operations.
pub trait CheckpointableHandler {
    /// Returns the handler name stored in [`PersistedCheckpointMetadata`](crate::PersistedCheckpointMetadata).
    /// Several values in the same checkpoint can use the same handler.
    fn name(&self) -> String;

    /// Runs on the primary process once per named value after publication. At this point `directory` is the value's
    /// final directory, which can be inside a generation. An [edit](crate::Context::begin_edit) runs this hook only
    /// for entries the caller saved. The default implementation does nothing.
    ///
    /// # Errors
    ///
    /// An error leaves the checkpoint published. The primary still calls the remaining handlers and reports the first
    /// error.
    #[inline]
    fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        let _ = directory;
        Ok(())
    }
}

impl<H: ?Sized + CheckpointableHandler> CheckpointableHandler for &H {
    #[inline]
    fn name(&self) -> String {
        (*self).name()
    }

    #[inline]
    fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        (*self).finalize(directory)
    }
}

/// Writes a value of type `T` to its own directory in a checkpoint.
pub trait CheckpointableSaver<T: ?Sized>: CheckpointableHandler {
    /// Writes `checkpointable` into `directory`. The primary process creates the directory first on file systems
    /// with real directories. Publication can rename it, so avoid embedding its path in the saved data. Use
    /// [`CheckpointableHandler::finalize`] for work that needs the final path.
    ///
    /// Every participating process calls this function with the same directory and its own `multiprocessing`
    /// settings. Other processes may already be writing there. For a replicated value, let only the primary write.
    /// [`ParameterizedHandler`] can also coordinate distributed writes through [`ParameterHandler::save_shards`].
    /// See [`multiprocessing`](crate::multiprocessing) for the order of operations.
    ///
    /// Use [`FileSystemPath::context`] to check for cancellation between writes. Derive paths from `directory` so
    /// helper threads contribute to this save's statistics and respect its memory limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the handler cannot convert or write the value.
    fn save(
        &self,
        directory: &FileSystemPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError>;
}

impl<T: ?Sized, H: ?Sized + CheckpointableSaver<T>> CheckpointableSaver<T> for &H {
    #[inline]
    fn save(
        &self,
        directory: &FileSystemPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        (*self).save(directory, checkpointable, multiprocessing)
    }
}

/// Loads a named value from a checkpoint. Each handler determines what `Input` the caller supplies.
///
/// [`ParameterizedHandler`] takes a parameterized structure of array types. [`JsonHandler`] takes `()` because the
/// file describes the entire value. [`StatefulHandler`] takes a mutable reference to the object it will update.
pub trait CheckpointableLoader<Input>: CheckpointableHandler {
    /// Result of restoring the value, or `()` if the handler updates an existing object in place.
    type Output;

    /// Reads the value from its `directory` using the supplied `input`. Ordinary loads require a finalized checkpoint.
    /// A [session](crate::CheckpointSession::load) can also read its own completed writes before finalization. For a
    /// long read, use [`FileSystemPath::context`] to check for cancellation between chunks.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the handler cannot read the value or the stored data does not match `input`.
    fn load(&self, directory: &FileSystemPath, input: Input) -> Result<Self::Output, CheckpointError>;
}

impl<Input, H: ?Sized + CheckpointableLoader<Input>> CheckpointableLoader<Input> for &H {
    type Output = H::Output;

    #[inline]
    fn load(&self, directory: &FileSystemPath, input: Input) -> Result<Self::Output, CheckpointError> {
        (*self).load(directory, input)
    }
}

/// Describes a saved value without restoring it. Use [`Context::state_metadata`](crate::Context::state_metadata)
/// for `state`, [`checkpointable_metadata`](crate::checkpointable_metadata) for any named entry or
/// [`Context::inspect_checkpointables`](crate::Context::inspect_checkpointables) to inspect several entries together.
pub trait CheckpointableInspector: CheckpointableHandler {
    /// Details specific to this entry, such as the shapes and data types of a model's parameters.
    type Metadata;

    /// Reads the metadata of one value from its `directory` in a finalized checkpoint. Ryft supplies the checkpoint
    /// path, timestamps, metrics and custom metadata separately.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the metadata cannot be read or decoded.
    fn metadata(&self, directory: &FileSystemPath) -> Result<Self::Metadata, CheckpointError>;
}

impl<H: ?Sized + CheckpointableInspector> CheckpointableInspector for &H {
    type Metadata = H::Metadata;

    #[inline]
    fn metadata(&self, directory: &FileSystemPath) -> Result<Self::Metadata, CheckpointError> {
        (*self).metadata(directory)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_checkpointable_handler_finalize_borrowed() {
        struct Handler;

        impl CheckpointableHandler for Handler {
            fn name(&self) -> String {
                "Handler".to_string()
            }

            fn finalize(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
                Ok(directory.join("ready").write(b"done")?)
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::from(directory.path());
        let handler = &&Handler;
        assert_eq!(handler.name(), "Handler");
        assert_eq!(handler.finalize(&path), Ok(()));
        assert_eq!(path.join("ready").read(), Ok(b"done".to_vec()));
    }

    #[test]
    fn test_checkpointable_saver_save_borrowed() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::from(directory.path());
        let handler: &dyn CheckpointableSaver<str> = &&JsonHandler::default();
        assert_eq!(handler.save(&path, "value", &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(path.join(JsonHandler::DEFAULT_FILENAME).read(), Ok(br#""value""#.to_vec()));
    }
}
