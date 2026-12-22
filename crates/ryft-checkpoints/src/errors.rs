//! Diagnose a failed checkpoint operation.
//!
//! Inspect [`CheckpointError`] to distinguish a missing named value from an unfinished checkpoint, a request that does
//! not match the stored arrays, or a failure in storage or synchronization.

use std::any::Any;
use std::fmt::Display;
use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

use ryft_core::{FileSystemError, ParameterError, ProgramError};

use crate::CodecError;

/// A failure while saving, loading, validating, importing or deleting a checkpoint, including failures in a background
/// thread or at a process barrier.
///
/// A save can fail after publication, for example in
/// [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize). Use
/// [`CheckpointDirectory::is_checkpoint_finalized`](crate::CheckpointDirectory::is_checkpoint_finalized) to check
/// whether readers can see the checkpoint. If cleanup or reloading also fails, [`Self::Recovery`] retains both errors.
///
/// [`Self::FileSystem`] wraps a failure to access storage. Conditions that can also occur elsewhere, such as
/// [`Self::Canceled`] and [`Self::InvalidArgument`], keep their own variant even if a transfer reported them.
///
/// Extensions can preserve a typed cause with [`Self::custom`]. Two [`Self::Custom`] errors compare equal only when
/// they share the same payload, as they do after cloning.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CheckpointError {
    #[error(transparent)]
    FileSystem(FileSystemError),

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

    #[error("checkpoint worker panicked: {message}")]
    WorkerPanicked { message: String },

    #[error("checkpoint operation was canceled")]
    Canceled,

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

    #[error(transparent)]
    Custom(CustomCheckpointError),
}

impl CheckpointError {
    /// Wraps an extension error in [`Self::Custom`], preserving its type and message. Use [`Self::downcast_custom`]
    /// to inspect the original error in the process that produced it.
    #[inline]
    pub fn custom(error: impl 'static + std::error::Error + Send + Sync) -> Self {
        Self::Custom(CustomCheckpointError(Arc::new(error)))
    }

    /// Returns the original error if this is a [`Self::Custom`] error with a payload of type `T`.
    /// Returns [`None`] for other payload types and other variants.
    #[inline]
    pub fn downcast_custom<T: 'static + std::error::Error>(&self) -> Option<&T> {
        let Self::Custom(CustomCheckpointError(error)) = self else { return None };
        error.as_ref().downcast_ref::<T>()
    }

    /// Converts an I/O error using the affected file's path for diagnostics.
    pub(crate) fn from_io_error(path: &Path, error: std::io::Error) -> Self {
        Self::from_stream_error(path.display(), error)
    }

    /// Recovers a checkpoint or file system error carried through [`std::io::Read`] or [`std::io::Write`]. For other
    /// errors [`FileSystemError::Io`] identifies the source or destination.
    pub(crate) fn from_stream_error(path: impl Display, error: std::io::Error) -> Self {
        error.downcast::<Self>().unwrap_or_else(|error| FileSystemError::from_io_error(path, error).into())
    }

    /// Converts a worker's panic payload to [`Self::WorkerPanicked`]. The message comes from the `String` or `&str`
    /// payload. For other payloads, the message is `"unknown panic payload"`.
    pub(crate) fn from_worker_panic(payload: Box<dyn Any + Send>) -> Self {
        let message = match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(payload) => payload.downcast_ref::<&str>().copied().unwrap_or("unknown panic payload").to_string(),
        };
        Self::WorkerPanicked { message }
    }

    /// Keeps the original error if recovery succeeded. Otherwise pairs it with the second error in [`Self::Recovery`].
    pub(crate) fn with_recovery(self, recovery: Result<(), Self>) -> Self {
        match recovery {
            Ok(()) => self,
            Err(error) => Self::Recovery { source: Box::new(self), recovery: Box::new(error) },
        }
    }
}

impl From<FileSystemError> for CheckpointError {
    /// Converts conditions that both types describe, such as [`Self::Canceled`], to the variant with the same name. A
    /// caller can then match one variant regardless of which part of the operation failed. Wraps all other errors in
    /// [`Self::FileSystem`].
    fn from(error: FileSystemError) -> Self {
        match error {
            FileSystemError::Io { .. }
            | FileSystemError::Allocation { .. }
            | FileSystemError::Conflict { .. }
            | FileSystemError::Unsupported { .. } => Self::FileSystem(error),
            FileSystemError::Recovery { source, recovery } => {
                Self::from(*source).with_recovery(Err(Self::from(*recovery)))
            }
            FileSystemError::InvalidFile { path, message } => Self::InvalidFile { path, message },
            FileSystemError::InvalidArgument { message } => Self::InvalidArgument { message },
            FileSystemError::WorkerPanicked { message } => Self::WorkerPanicked { message },
            FileSystemError::Canceled => Self::Canceled,
        }
    }
}

/// The shared cause of a [`CheckpointError::Custom`] error. Construct one with [`CheckpointError::custom`] and
/// inspect it with [`CheckpointError::downcast_custom`]. Clones share the same cause even if the original error
/// implements neither [`Clone`] nor [`PartialEq`].
#[derive(Clone, Debug, Error)]
#[error("{0}")]
pub struct CustomCheckpointError(#[source] Arc<dyn std::error::Error + Send + Sync>);

impl PartialEq for CustomCheckpointError {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_checkpoint_error_custom() {
        /// An application error without `Clone` or `PartialEq`.
        #[derive(Debug, Error)]
        #[error("invalid cursor at batch `{0}`")]
        struct InvalidCursor(u64);

        let error = CheckpointError::custom(InvalidCursor(42));
        assert_eq!(error.to_string(), "invalid cursor at batch `42`");
        assert_eq!(error.source().unwrap().to_string(), "invalid cursor at batch `42`");
        assert_eq!(error.downcast_custom::<InvalidCursor>().unwrap().0, 42);
        assert_eq!(error, error.clone());
        assert_ne!(error, CheckpointError::custom(InvalidCursor(42)));
    }

    #[test]
    fn test_checkpoint_error_downcast_custom() {
        let error = CheckpointError::custom(io::Error::from(io::ErrorKind::InvalidData));
        let recovered = CheckpointError::from_stream_error("weights", io::Error::other(error.clone()));
        assert_eq!(recovered, error);
        assert_eq!(recovered.downcast_custom::<io::Error>().unwrap().kind(), io::ErrorKind::InvalidData);
        assert!(recovered.downcast_custom::<ParameterError>().is_none());
        assert!(CheckpointError::Canceled.downcast_custom::<io::Error>().is_none());
    }

    #[test]
    fn test_checkpoint_error_from_io_error() {
        let error = CheckpointError::from_io_error(Path::new("weights.safetensors"), io::Error::other("read failed"));
        assert_eq!(
            error,
            CheckpointError::FileSystem(FileSystemError::Io {
                path: "weights.safetensors".to_string(),
                message: "read failed".to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpoint_error_from_stream_error() {
        let error = io::Error::other(CheckpointError::Canceled);
        assert_eq!(CheckpointError::from_stream_error("weights", error), CheckpointError::Canceled);
        let error = io::Error::other(FileSystemError::Canceled);
        assert_eq!(CheckpointError::from_stream_error("weights", error), CheckpointError::Canceled);
        assert_eq!(
            CheckpointError::from_stream_error("weights", io::Error::other("write failed")),
            CheckpointError::FileSystem(FileSystemError::Io {
                path: "weights".to_string(),
                message: "write failed".to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpoint_error_from_file_system_error() {
        let error = FileSystemError::Conflict { path: "state".to_string() };
        assert_eq!(CheckpointError::from(error.clone()), CheckpointError::FileSystem(error.clone()));
        assert_eq!(CheckpointError::from(error.clone()).to_string(), error.to_string());
        assert_eq!(CheckpointError::from(FileSystemError::Canceled), CheckpointError::Canceled);

        // Cleanup errors keep both causes, each with its own variant.
        let recovery = FileSystemError::Recovery {
            source: Box::new(FileSystemError::Canceled),
            recovery: Box::new(error.clone()),
        };
        assert_eq!(
            CheckpointError::from(recovery),
            CheckpointError::Recovery {
                source: Box::new(CheckpointError::Canceled),
                recovery: Box::new(CheckpointError::FileSystem(error)),
            },
        );
    }

    #[test]
    fn test_checkpoint_error_from_worker_panic() {
        let error = CheckpointError::from_worker_panic(Box::new("borrowed"));
        assert_eq!(error, CheckpointError::WorkerPanicked { message: "borrowed".to_string() });
        assert_eq!(error.to_string(), "checkpoint worker panicked: borrowed");
        assert_eq!(
            CheckpointError::from_worker_panic(Box::new("owned".to_string())),
            CheckpointError::WorkerPanicked { message: "owned".to_string() },
        );
        assert_eq!(
            CheckpointError::from_worker_panic(Box::new(42)),
            CheckpointError::WorkerPanicked { message: "unknown panic payload".to_string() },
        );
    }

    #[test]
    fn test_checkpoint_error_with_recovery() {
        let source = CheckpointError::FileSystem(FileSystemError::Io {
            path: "state".to_string(),
            message: "write failed".to_string(),
        });
        assert_eq!(source.clone().with_recovery(Ok(())), source);

        let recovery = CheckpointError::FileSystem(FileSystemError::Io {
            path: "state".to_string(),
            message: "cleanup failed".to_string(),
        });
        let error = source.clone().with_recovery(Err(recovery.clone()));
        assert_eq!(error.source().unwrap().to_string(), source.to_string());
        assert_eq!(error, CheckpointError::Recovery { source: Box::new(source), recovery: Box::new(recovery) });
    }
}
