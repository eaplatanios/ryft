//! Waiting for operations that run on background threads.
//!
//! [`save_async`](crate::saving::save_async) returns an [`AsyncResponse`] so training can continue while the checkpoint
//! is written. The background thread owns the state and converts each leaf to a host array before writing it. The state
//! must therefore be [`Send`] and `'static`. Host arrays share their storage when cloned.
//!
//! Call [`AsyncResponse::result`] to wait for completion, optionally with a timeout.

use std::any::Any;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use crate::CheckpointError;

// TODO(eaplatanios): Review this module.

/// Result of a background operation. Dropping the response waits for the thread to finish so that the process can exit
/// without cutting a save short. Call [`Self::result`] before dropping the response to observe any error.
#[derive(Debug)]
pub struct AsyncResponse<T> {
    /// Completion signal for timed waits. The thread itself returns the result when joined.
    completion: Receiver<()>,

    /// Background thread of the operation, until its result is returned.
    thread: Option<JoinHandle<Result<T, CheckpointError>>>,
}

impl<T: 'static + Send> AsyncResponse<T> {
    /// Starts `operation` on a new background thread named `name` and returns its response.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] with `path` if the thread cannot be started.
    pub(crate) fn spawn<F: 'static + Send + FnOnce() -> Result<T, CheckpointError>>(
        name: &str,
        path: &str,
        operation: F,
    ) -> Result<Self, CheckpointError> {
        let (sender, completion) = sync_channel(1);
        let thread = Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let result = operation();

                // Dropping the response joins this thread before dropping the receiver. The single signal fits even
                // when nobody is waiting for it.
                sender.send(()).unwrap();
                result
            })
            .map_err(|error| CheckpointError::Io { path: path.to_string(), message: error.to_string() })?;
        Ok(Self { completion, thread: Some(thread) })
    }
}

impl<T> AsyncResponse<T> {
    /// Waits for the operation and returns its result once. If `timeout` expires first, the operation continues and the
    /// caller can wait again. After the result has been returned, further calls return
    /// [`CheckpointError::InvalidArgument`].
    ///
    /// # Errors
    ///
    /// Returns the error of the operation, [`CheckpointError::Panic`] if its thread panicked,
    /// [`CheckpointError::Timeout`] if it did not finish within `timeout`, and [`CheckpointError::InvalidArgument`] if
    /// its result was already returned.
    pub fn result(&mut self, timeout: Option<Duration>) -> Result<T, CheckpointError> {
        if self.thread.is_none() {
            return Err(CheckpointError::InvalidArgument {
                message: "the result of this asynchronous operation was already returned".to_string(),
            });
        }

        if let Some(timeout) = timeout
            && self.completion.recv_timeout(timeout) == Err(RecvTimeoutError::Timeout)
        {
            return Err(CheckpointError::Timeout {
                message: format!("the asynchronous operation did not finish within {timeout:?}"),
            });
        }

        // A panic disconnects the channel. Joining the thread recovers the original panic message in that case.
        self.thread
            .take()
            .unwrap()
            .join()
            .map_err(|payload| CheckpointError::Panic { message: panic_message(payload) })?
    }
}

impl<T> Drop for AsyncResponse<T> {
    fn drop(&mut self) {
        // Joining keeps the operation from being cut short when the process exits. Its result has no caller to go to.
        if let Some(thread) = self.thread.take() {
            thread.join().ok();
        }
    }
}

/// Returns the message of the panic whose payload is `payload`.
pub(crate) fn panic_message(payload: Box<dyn Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| message.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic payload".to_string())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_async_response_result() {
        let mut response = AsyncResponse::spawn("test", "path", || Ok(3)).unwrap();
        assert_eq!(response.result(None), Ok(3));
        assert_eq!(
            response.result(None),
            Err(CheckpointError::InvalidArgument {
                message: "the result of this asynchronous operation was already returned".to_string(),
            }),
        );

        // Errors and panics of the operation are returned once.
        let mut failing = AsyncResponse::<()>::spawn("test", "path", || {
            Err(CheckpointError::InvalidArgument { message: "failed".to_string() })
        })
        .unwrap();
        assert_eq!(failing.result(None), Err(CheckpointError::InvalidArgument { message: "failed".to_string() }));

        let mut panicking = AsyncResponse::<()>::spawn("test", "path", || panic!("broken")).unwrap();
        assert_eq!(
            panicking.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::Panic { message: "broken".to_string() }),
        );
    }

    #[test]
    fn test_async_response_result_timeout() {
        let (release, wait) = sync_channel(1);
        let mut response = AsyncResponse::spawn("test", "path", move || {
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok("done")
        })
        .unwrap();

        // A timeout leaves the result available for a later call.
        let result = response.result(Some(Duration::from_millis(10)));
        release.send(()).unwrap();
        assert_eq!(
            result,
            Err(CheckpointError::Timeout {
                message: "the asynchronous operation did not finish within 10ms".to_string(),
            }),
        );
        assert_eq!(response.result(Some(Duration::from_secs(10))), Ok("done"));
    }
}
