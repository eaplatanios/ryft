//! Share memory limits, cancellation and measurements between all the transfers of one operation.
//!
//! A library starts each operation (e.g., saving a checkpoint) with its own [`TransferContext`] and attaches it to the
//! operation's paths with [`FileSystemPath::with_context`](crate::filesystems::FileSystemPath::with_context). Paths
//! derived from them share the context, including on helper threads. Paths created outside an operation have a context
//! without limits or an observer.
//!
//! [`TransferContext::cancel`] and [`TransferContext::begin_commit`] race for the outcome of an operation. The first
//! call decides whether transfers stop or the operation can no longer be canceled. This lets a library reject a late
//! cancellation request once it starts to publish its result.
//!
//! A [`TransferObserver`] receives the requests and bytes of each transfer, along with the memory reserved for
//! temporary buffers. A library can store its own state in the observer and recover it from the context of a path.

use std::any::Any;
use std::fmt::Debug;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::filesystems::FileSystemError;
use crate::filesystems::memory::MemoryLimits;

/// Receives the transfers and memory reservations of one operation.
///
/// Any thread working on the operation can call these functions. Return promptly, since each call runs as part of the
/// transfer that it describes. A panic unwinds through that transfer.
///
/// A [`TransferContext`] can outlive its operation, for example when a caller keeps a path. An observer that reports
/// its totals at the end should hold them through a [`Weak`](std::sync::Weak) reference, so that a retained path does
/// not delay the report. To recover the concrete type of an observer, convert it to [`dyn Any`](Any) and downcast it.
pub trait TransferObserver: Any + Debug + Send + Sync {
    /// Records a completed attempt to read from `path`. Adjacent ranges read together count as one of its `requests`.
    /// After a failure, `bytes` is zero.
    fn record_read(&self, path: &Path, requests: u64, bytes: u64);

    /// Records an attempt to replace the contents of `path` or to open a writer for it. The attempt can still fail.
    fn record_write_started(&self, path: &Path);

    /// Records that `path` holds the complete contents of one write. The total of a streamed write includes bytes
    /// that it wrote more than once after a seek.
    fn record_write_finished(&self, path: &Path, bytes: u64);

    /// Records that a temporary buffer of `bytes` bytes is in use.
    fn record_memory_reserved(&self, bytes: usize);

    /// Records the release of a buffer that [`Self::record_memory_reserved`] reported. Another operation cannot
    /// reuse the buffer's share of [`MemoryLimits`] before this function returns.
    fn record_memory_released(&self, bytes: usize);
}

/// The memory limits, cancellation decision and [`TransferObserver`] shared by the transfers of one operation.
///
/// Clones belong to the same operation. Convert [`MemoryLimits`] to start an operation with those limits. Contexts
/// created from clones of the same limits share their memory but can be canceled independently.
#[derive(Clone, Debug, Default)]
pub struct TransferContext {
    /// Shared by all clones, including those with a different observer.
    state: Arc<TransferContextState>,

    /// Receives the transfers made through this clone, if any.
    observer: Option<Arc<dyn TransferObserver>>,
}

impl TransferContext {
    /// Reports transfers to `observer` in place of any earlier one. The returned context still belongs to the same
    /// operation, so both contexts share their memory limits and cancellation.
    pub fn with_observer(mut self, observer: Arc<dyn TransferObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Returns the limits shared with other operations.
    #[inline]
    pub fn memory_limits(&self) -> &MemoryLimits {
        &self.state.memory_limits
    }

    /// Returns the observer set by [`Self::with_observer`], if any.
    #[inline]
    pub fn observer(&self) -> Option<&Arc<dyn TransferObserver>> {
        self.observer.as_ref()
    }

    /// Checks whether the operation was canceled. Call this between chunks of a long transfer.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Canceled`] if cancellation won. Propagate this error so that the operation can clean
    /// up after itself.
    #[inline]
    pub fn validate_not_canceled(&self) -> Result<(), FileSystemError> {
        if self.state.canceled.get() == Some(&true) {
            return Err(FileSystemError::Canceled);
        }
        Ok(())
    }

    /// Requests cancellation. Returns `true` if this request or an earlier one won, and `false` if
    /// [`Self::begin_commit`] came first. A transfer already in progress can still finish its current chunk.
    pub fn cancel(&self) -> bool {
        *self.state.canceled.get_or_init(|| true)
    }

    /// Closes cancellation. Call this right before the result of the operation becomes visible to others, so that a
    /// later request cannot interrupt it halfway.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Canceled`] if a cancellation request came first.
    pub fn begin_commit(&self) -> Result<(), FileSystemError> {
        self.state.canceled.get_or_init(|| false);
        self.validate_not_canceled()
    }
}

impl From<MemoryLimits> for TransferContext {
    fn from(memory_limits: MemoryLimits) -> Self {
        Self { state: Arc::new(TransferContextState { memory_limits, canceled: OnceLock::new() }), observer: None }
    }
}

/// State shared by the caller and all helpers of one operation.
#[derive(Debug, Default)]
struct TransferContextState {
    /// Limits that can also apply to other operations.
    memory_limits: MemoryLimits,

    /// Outcome of the first request to cancel or commit. Holds `true` if cancellation won.
    canceled: OnceLock<bool>,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::filesystems::tests::RecordingObserver;

    use super::*;

    #[test]
    fn test_transfer_context_with_observer() {
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(8));
        assert!(context.observer().is_none());

        let observed = context.clone().with_observer(Arc::new(RecordingObserver::default()));
        assert!(context.observer().is_none());
        let observer: &dyn Any = observed.observer().unwrap().as_ref();
        assert!(observer.is::<RecordingObserver>());

        // Replacing the observer must not detach the paths that use it from the operation.
        assert_eq!(observed.memory_limits().read_bytes(), 8);
        assert!(context.cancel());
        assert_eq!(observed.validate_not_canceled(), Err(FileSystemError::Canceled));
    }

    #[test]
    fn test_transfer_context_cancel() {
        let limits = MemoryLimits::new();
        let first = TransferContext::from(limits.clone());
        let second = TransferContext::from(limits);
        assert_eq!(first.validate_not_canceled(), Ok(()));
        assert!(first.cancel());
        assert!(first.cancel());
        assert_eq!(first.validate_not_canceled(), Err(FileSystemError::Canceled));
        assert_eq!(first.begin_commit(), Err(FileSystemError::Canceled));

        // Sharing memory limits does not share the cancellation decision.
        assert_eq!(second.validate_not_canceled(), Ok(()));
    }

    #[test]
    fn test_transfer_context_begin_commit() {
        let context = TransferContext::default();
        assert_eq!(context.begin_commit(), Ok(()));
        assert!(!context.cancel());
        assert_eq!(context.validate_not_canceled(), Ok(()));
        assert_eq!(context.begin_commit(), Ok(()));
    }
}
