//! Errors from datasets, adapters, and loaders. [`DatasetError`] preserves the cause and identifies the example, shard,
//! or row that failed when the caller has that information.

use std::any::Any;
use std::error::Error as StandardError;
use std::sync::Arc;

use thiserror::Error;

use ryft_core::FileSystemError;

/// A failure while opening a dataset, reading its examples or running a caller's function on them.
///
/// [`Self::Example`] adds the index of an example to the failure that it caused. [`Self::Row`] adds the position
/// of a row in a batch, and its source is a [`Self::Example`] if one of the examples in the row could not be loaded.
/// [`Self::Shard`] and [`Self::StreamRow`] do the same for a [`StreamLoader`](crate::StreamLoader), whose examples
/// have no index. A panic in a caller's function on a worker thread becomes [`Self::WorkerPanicked`].
///
/// Datasets and functions defined outside this crate can preserve a typed cause with [`Self::custom`]. Two
/// [`Self::Custom`] errors compare equal only when they share the same payload, as they do after cloning.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum DatasetError {
    #[error(transparent)]
    FileSystem(#[from] FileSystemError),

    #[error("invalid dataset argument: {message}")]
    InvalidArgument { message: String },

    #[error("failed to process example {index}: {source}")]
    Example {
        index: usize,

        #[source]
        source: Box<Self>,
    },

    #[error("failed to prepare row {row} at step {step} of epoch {epoch}: {source}")]
    Row {
        epoch: u64,

        step: usize,

        row: usize,

        #[source]
        source: Box<Self>,
    },

    #[error("failed to read shard {shard}: {source}")]
    Shard {
        shard: usize,

        #[source]
        source: Box<Self>,
    },

    #[error("failed to prepare row {row} at step {step}: {source}")]
    StreamRow {
        step: u64,

        row: usize,

        #[source]
        source: Box<Self>,
    },

    #[error("dataset worker panicked: {message}")]
    WorkerPanicked { message: String },

    #[error(transparent)]
    Custom(CustomDatasetError),
}

impl DatasetError {
    /// Wraps an error from outside this crate in [`Self::Custom`], preserving its type and message. Use
    /// [`Self::downcast_custom`] to inspect the original error.
    pub fn custom(error: impl 'static + StandardError + Send + Sync) -> Self {
        Self::Custom(CustomDatasetError(Arc::new(error)))
    }

    /// Returns the original error if this is a [`Self::Custom`] error with a payload of type `T`. Returns [`None`] for
    /// other payload types and other variants.
    pub fn downcast_custom<T: 'static + StandardError>(&self) -> Option<&T> {
        let Self::Custom(CustomDatasetError(error)) = self else { return None };
        error.as_ref().downcast_ref::<T>()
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
}

/// The shared cause of a [`DatasetError::Custom`] error. Construct one with [`DatasetError::custom`] and inspect it
/// with [`DatasetError::downcast_custom`]. Clones share the same cause even if the original error implements neither
/// [`Clone`] nor [`PartialEq`].
#[derive(Clone, Debug, Error)]
#[error("{0}")]
pub struct CustomDatasetError(#[source] Arc<dyn StandardError + Send + Sync>);

impl PartialEq for CustomDatasetError {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_dataset_error_custom() {
        /// An application error without `Clone` or `PartialEq`.
        #[derive(Debug, Error)]
        #[error("unknown role `{0}`")]
        struct UnknownRole(&'static str);

        let error = DatasetError::custom(UnknownRole("narrator"));
        assert_eq!(error.to_string(), "unknown role `narrator`");
        assert_eq!(format!("{error:?}"), r#"Custom(CustomDatasetError(UnknownRole("narrator")))"#);
        assert_eq!(error.source().unwrap().to_string(), "unknown role `narrator`");
        assert_eq!(error.downcast_custom::<UnknownRole>().unwrap().0, "narrator");
        assert_eq!(error, error.clone());
        assert_ne!(error, DatasetError::custom(UnknownRole("narrator")));

        let error = DatasetError::Example { index: 3, source: Box::new(error) };
        assert_eq!(error.to_string(), "failed to process example 3: unknown role `narrator`");
        assert_eq!(error.source().unwrap().to_string(), "unknown role `narrator`");

        let error = DatasetError::Row { epoch: 2, step: 5, row: 1, source: Box::new(error) };
        assert_eq!(
            error.to_string(),
            "failed to prepare row 1 at step 5 of epoch 2: failed to process example 3: unknown role `narrator`",
        );
    }

    #[test]
    fn test_dataset_error_downcast_custom() {
        let error = DatasetError::custom(io::Error::from(io::ErrorKind::InvalidData));
        assert_eq!(error.downcast_custom::<io::Error>().unwrap().kind(), io::ErrorKind::InvalidData);
        assert!(error.downcast_custom::<FileSystemError>().is_none());
        assert!(DatasetError::from(FileSystemError::Canceled).downcast_custom::<FileSystemError>().is_none());
    }

    #[test]
    fn test_dataset_error_from_worker_panic() {
        assert_eq!(
            DatasetError::from_worker_panic(Box::new("static message")),
            DatasetError::WorkerPanicked { message: "static message".to_string() },
        );
        assert_eq!(
            DatasetError::from_worker_panic(Box::new("owned message".to_string())),
            DatasetError::WorkerPanicked { message: "owned message".to_string() },
        );
        assert_eq!(
            DatasetError::from_worker_panic(Box::new(42)),
            DatasetError::WorkerPanicked { message: "unknown panic payload".to_string() },
        );
    }
}
