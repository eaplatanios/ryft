//! Save several kinds of data together and restore each one independently.
//!
//! A training step might include model weights and a JSON configuration. Give each a name in
//! [`Checkpointables`](crate::Checkpointables) and pair it with a handler. [`ParameterizedHandler`] writes the weights
//! as named arrays in one directory. [`JsonHandler`] writes the configuration as a single file in another. The
//! [`saving`](crate::saving) module publishes both directories together and records each [`CheckpointableHandler`]'s
//! name in the checkpoint metadata.
//!
//! To read just the configuration, pass its name, a JSON handler and `()` to
//! [`load_checkpointable`](crate::load_checkpointable). You supply the loader even though the metadata records the
//! handler name.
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

use crate::{CheckpointError, CheckpointPath, MultiprocessingOptions};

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
    /// final directory. The default implementation does nothing.
    ///
    /// # Errors
    ///
    /// An error leaves the checkpoint published. The primary still calls the remaining handlers and reports the first
    /// error.
    #[inline]
    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        let _ = directory;
        Ok(())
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
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the handler cannot convert or write the value.
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError>;
}

/// Loads a named value from a checkpoint. Each handler determines what `Input` the caller supplies.
///
/// [`ParameterizedHandler`] takes a parameterized structure of array types. [`JsonHandler`] takes `()` because the
/// file describes the entire value. [`StatefulHandler`] takes a mutable reference to the object it will update.
pub trait CheckpointableLoader<Input>: CheckpointableHandler {
    /// Result of restoring the value, or `()` if the handler updates an existing object in place.
    type Output;

    /// Reads the value from its `directory` in a finalized checkpoint using the supplied `input`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the handler cannot read the value or the stored data does not match `input`.
    fn load(&self, directory: &CheckpointPath, input: Input) -> Result<Self::Output, CheckpointError>;
}

/// Describes a saved value without restoring it. The same inspector can serve the `state` entry through
/// [`Context::state_metadata`](crate::Context::state_metadata) or any named entry through
/// [`checkpointable_metadata`](crate::checkpointable_metadata).
pub trait CheckpointableInspector: CheckpointableHandler {
    /// Details specific to this entry, such as the shapes and data types of a model's parameters.
    type Metadata;

    /// Reads the metadata of one value from its `directory` in a finalized checkpoint. Ryft supplies the checkpoint
    /// path, timestamps, metrics and custom metadata separately.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the metadata cannot be read or decoded.
    fn metadata(&self, directory: &CheckpointPath) -> Result<Self::Metadata, CheckpointError>;
}
