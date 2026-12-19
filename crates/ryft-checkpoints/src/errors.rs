//! Diagnose a failed checkpoint operation.
//!
//! Inspect [`CheckpointError`] to distinguish a missing named value from an unfinished checkpoint, a request that does
//! not match the stored arrays, or a failure in storage or synchronization.

use std::any::Any;
use std::collections::TryReserveError;
use std::fmt::Display;
use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

use ryft_core::{ParameterError, ProgramError};

use crate::CodecError;

/// A failure while saving, loading, validating, importing or deleting a checkpoint, including failures in a background
/// thread or at a process barrier.
///
/// A save can fail after publication, for example in
/// [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize).
/// Use [`CheckpointPath::is_checkpoint_finalized`](crate::CheckpointPath::is_checkpoint_finalized) to check whether
/// readers can see the checkpoint. If cleanup or reloading also fails, [`Self::Recovery`] retains both errors.
///
/// Extensions can preserve a typed cause with [`Self::custom`]. Two [`Self::Custom`] errors compare equal only when
/// they share the same payload, as they do after cloning.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CheckpointError {
    #[error("failed to access checkpoint file `{path}`: {message}")]
    Io { path: String, message: String },

    #[error("cannot allocate {bytes} bytes to read `{path}`: {source}")]
    Allocation { path: String, bytes: usize, source: TryReserveError },

    #[error("checkpoint file `{path}` changed before the conditional write")]
    Conflict { path: String },

    #[error("unsupported checkpoint operation at `{path}`: {message}")]
    Unsupported { path: String, message: String },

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

    /// Recovers a checkpoint error such as [`Self::Canceled`] carried through [`std::io::Read`] or [`std::io::Write`].
    /// For other errors [`Self::Io`] identifies the source or destination.
    pub(crate) fn from_stream_error(path: impl Display, error: std::io::Error) -> Self {
        error
            .downcast::<Self>()
            .unwrap_or_else(|error| Self::Io { path: path.to_string(), message: error.to_string() })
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
            CheckpointError::Io { path: "weights.safetensors".to_string(), message: "read failed".to_string() },
        );
    }

    #[test]
    fn test_checkpoint_error_from_stream_error() {
        let error = io::Error::other(CheckpointError::Canceled);
        assert_eq!(CheckpointError::from_stream_error("weights", error), CheckpointError::Canceled);
        assert_eq!(
            CheckpointError::from_stream_error("weights", io::Error::other("write failed")),
            CheckpointError::Io { path: "weights".to_string(), message: "write failed".to_string() },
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
        let source = CheckpointError::Io { path: "state".to_string(), message: "write failed".to_string() };
        assert_eq!(source.clone().with_recovery(Ok(())), source);

        let recovery = CheckpointError::Io { path: "state".to_string(), message: "cleanup failed".to_string() };
        let error = source.clone().with_recovery(Err(recovery.clone()));
        assert_eq!(error.source().unwrap().to_string(), source.to_string());
        assert_eq!(error, CheckpointError::Recovery { source: Box::new(source), recovery: Box::new(recovery) });
    }
}
