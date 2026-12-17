//! Diagnose a failed checkpoint operation.
//!
//! Inspect [`CheckpointError`] to distinguish a missing named value from an unfinished checkpoint, a request that does
//! not match the stored arrays, or a failure in storage or synchronization.

use std::path::Path;

use ryft_core::{ParameterError, ProgramError};
use thiserror::Error;

use crate::CodecError;

// TODO(eaplatanios): Review this module.

/// A failure while saving, loading, validating, importing or deleting a checkpoint, including failures in a background
/// thread or at a process barrier.
///
/// A save can fail after publication, for example in
/// [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize). Use
/// [`CheckpointPath::is_checkpoint_finalized`](crate::CheckpointPath::is_checkpoint_finalized) to check whether readers
/// can see the checkpoint. If cleanup or reloading also fails, [`Self::Recovery`] retains both errors.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CheckpointError {
    #[error("failed to access checkpoint file `{path}`: {message}")]
    Io { path: String, message: String },

    #[error("{source} (recovery also failed: {recovery})")]
    Recovery {
        #[source]
        source: Box<Self>,
        recovery: Box<Self>,
    },

    #[error("invalid checkpoint header: {message}")]
    InvalidHeader { message: String },

    #[error("invalid checkpoint array `{name}`: {message}")]
    InvalidArray { name: String, message: String },

    #[error("unknown checkpoint array `{name}`")]
    UnknownArray { name: String },

    #[error("checkpoint does not match its manifest: {message}")]
    ManifestMismatch { message: String },

    #[error("invalid checkpoint manifest: {message}")]
    InvalidManifest { message: String },

    #[error("failed to import checkpoint: {message}")]
    Import { message: String },

    #[error("invalid checkpoint file `{path}`: {message}")]
    InvalidFile { path: String, message: String },

    #[error("invalid checkpoint argument: {message}")]
    InvalidArgument { message: String },

    #[error("checkpoint `{path}` already exists")]
    ExistingCheckpoint { path: String },

    #[error("`{path}` is not a finalized checkpoint")]
    UnfinalizedCheckpoint { path: String },

    #[error("missing checkpoint: {message}")]
    MissingCheckpoint { message: String },

    #[error("background checkpoint operation panicked: {message}")]
    Panic { message: String },

    #[error("checkpoint operation timed out: {message}")]
    Timeout { message: String },

    #[error("checkpoint barrier `{key}` failed: {message}")]
    Barrier { key: String, message: String },

    #[error("failed to convert checkpoint parameter `{path}`: {message}")]
    ParameterConversion { path: String, message: String },

    #[error(transparent)]
    Codec(#[from] CodecError),

    #[error(transparent)]
    Parameter(#[from] ParameterError),

    #[error(transparent)]
    Program(#[from] ProgramError),
}

impl CheckpointError {
    /// Creates a [`CheckpointError::Io`] with the affected path so callers can identify the file.
    pub(crate) fn from_io_error(path: &Path, error: std::io::Error) -> Self {
        Self::Io { path: path.display().to_string(), message: error.to_string() }
    }

    /// Keeps the original error if recovery succeeded. Otherwise pairs it with the second error in [`Self::Recovery`].
    pub(crate) fn with_recovery(self, recovery: Result<(), Self>) -> Self {
        match recovery {
            Ok(()) => self,
            Err(error) => Self::Recovery { source: Box::new(self), recovery: Box::new(error) },
        }
    }
}
