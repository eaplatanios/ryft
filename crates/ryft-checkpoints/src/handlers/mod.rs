//! Handlers for saving and loading the named values in a checkpoint.
//!
//! A handler reads and writes one kind of value in its own directory. The [`saving`](crate::saving) and
//! [`loading`](crate::loading) modules manage temporary directories, finalization, and step metadata. Three traits
//! define the handler contract.
//!
//!   - [`CheckpointableHandler`] identifies a handler by name, which the step metadata records for every
//!     checkpointable, and gives it a hook that runs once the checkpoint directory has its final name.
//!   - [`CheckpointableSaver`] saves checkpointables of one type.
//!   - [`CheckpointableLoader`] loads checkpointables given an abstract checkpointable of one type.
//!
//! The caller binds each value to its handler in [`Checkpointables`](crate::saving::Checkpointables). The value and its
//! abstract description are type parameters of the saver and loader traits, so the compiler selects the implementation.
//! A single handler can support several types. For example, [`ParameterizedHandler`] saves different [`Parameterized`]
//! structures using the same conversion for their leaves.
//!
//!   | Handler                  | Stored as                                 |
//!   |--------------------------|-------------------------------------------|
//!   | [`ParameterizedHandler`] | Arrays of an [`ArrayFormat`] and metadata |
//!   | [`JsonHandler`]          | One pretty-printed JSON file              |
//!   | [`StatefulHandler`]      | Whatever the checkpointable writes        |
//!
//! [`Parameterized`]: ryft_core::Parameterized
//! [`ArrayFormat`]: crate::formats::ArrayFormat

use crate::{CheckpointError, CheckpointPath, MultiprocessingOptions};

pub mod json;
pub mod parameterized;
pub mod stateful;

pub use json::JsonHandler;
pub use parameterized::{ArrayLeafHandler, LeafHandler, ParameterizedHandler};
pub use stateful::StatefulHandler;

// TODO(eaplatanios): Review this module.

/// Common contract of all checkpointable handlers, which identifies a handler and lets it act once a checkpoint was
/// finalized. Saving and loading are provided by [`CheckpointableSaver`] and [`CheckpointableLoader`].
pub trait CheckpointableHandler {
    /// Returns the name that identifies this kind of handler in the step metadata.
    fn name(&self) -> String;

    /// Called by the primary process once per checkpointable after publication, with its final `directory`. The default
    /// implementation does nothing.
    ///
    /// # Errors
    ///
    /// A failure leaves the checkpoint finalized. Saving calls the remaining handlers and returns the first error.
    fn finalize(&self, directory: &CheckpointPath) -> Result<(), CheckpointError> {
        let _ = directory;
        Ok(())
    }
}

/// [`CheckpointableHandler`] that saves checkpointables of type `T`.
pub trait CheckpointableSaver<T: ?Sized>: CheckpointableHandler {
    /// Saves `checkpointable` into `directory`. The primary process creates it beforehand on file systems with real
    /// directories. Other processes may already be writing to it. Finalization can rename the directory, so the
    /// implementation must not record its path.
    ///
    /// Every process that saves the checkpoint calls this function with the same directory and its own
    /// `multiprocessing` options. The handlers of this crate assume that every process holds the whole checkpointable,
    /// so they write only in the primary process (i.e., when [`MultiprocessingOptions::is_primary`] holds). Refer to
    /// the [`multiprocessing`](crate::multiprocessing) module for the phases of a save across processes.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `checkpointable` cannot be converted or written.
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError>;
}

/// [`CheckpointableHandler`] that loads checkpointables given an abstract checkpointable of type `A`, which describes
/// what to load (e.g., the structure and leaf types of a model, or `()` for a self-describing value).
pub trait CheckpointableLoader<A>: CheckpointableHandler {
    /// Type of the loaded checkpointable.
    type Output;

    /// Loads a checkpointable from `directory`, its directory in a finalized checkpoint, as described by
    /// `abstract_checkpointable`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the stored checkpointable cannot be read or does not match
    /// `abstract_checkpointable`.
    fn load(&self, directory: &CheckpointPath, abstract_checkpointable: A) -> Result<Self::Output, CheckpointError>;
}

/// Object that writes its own state to a directory and reads it back. [`StatefulHandler`] lets types that own their
/// storage format (e.g., a data loader) participate in checkpointing without a separate handler implementation.
pub trait StatefulCheckpointable {
    /// Saves this object into `directory` under the same conditions as [`CheckpointableSaver::save`].
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if this object cannot be written.
    fn save(&self, directory: &CheckpointPath) -> Result<(), CheckpointError>;

    /// Replaces the state of this object with the one that [`Self::save`] saved into `directory`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the stored state cannot be read.
    fn load(&mut self, directory: &CheckpointPath) -> Result<(), CheckpointError>;
}
