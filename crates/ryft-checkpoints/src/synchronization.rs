//! Collect the result of a background save or load.
//!
//! [`Context::save_async`](crate::Context::save_async) moves the state to a worker thread so training can resume while
//! the worker writes the checkpoint. The worker handles any conversion to host arrays. Cloning a host array to keep a
//! copy for training shares the underlying storage.
//!
//! [`Context::load_async`](crate::Context::load_async) and
//! [`Checkpointer::load_async`](crate::training::Checkpointer::load_async) move the requested structure to a worker and
//! return the restored state through an [`AsyncResponse`]. Values that cross the thread boundary must be [`Send`] and
//! `'static`.
//!
//! Keep the response while you work. Call [`AsyncResponse::result`] when you need the outcome. A timed wait lets you
//! check back later. Dropping the response waits for the worker and discards the outcome.

use std::any::Any;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use crate::CheckpointError;

// TODO(eaplatanios): Review this module.

/// Owns the thread running a background operation until [`Self::result`] collects its result.
///
/// Dropping the response joins the thread even after a timed wait expires. Call `result(None)` to collect the restored
/// state or catch any read or write errors before exiting.
#[derive(Debug)]
pub struct AsyncResponse<T> {
    /// Signals completion to timed waits. Joining the thread retrieves the result.
    completion: Receiver<()>,

    /// Worker handle, taken once when the caller collects the result or drops the response.
    thread: Option<JoinHandle<Result<T, CheckpointError>>>,
}

impl<T: 'static + Send> AsyncResponse<T> {
    /// Starts `operation` on a worker thread named `name` and returns the handle used to wait for its result.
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

                // Drop joins the worker before freeing the receiver, so the send must succeed even if nobody calls
                // `result`. The channel has room for this one signal to keep drop from deadlocking.
                sender.send(()).unwrap();
                result
            })
            .map_err(|error| CheckpointError::Io { path: path.to_string(), message: error.to_string() })?;
        Ok(Self { completion, thread: Some(thread) })
    }
}

impl<T> AsyncResponse<T> {
    /// Waits for the worker and returns its result once.
    ///
    /// Use `None` to wait until the worker exits. With `Some(duration)`, the limit applies to waiting for the
    /// completion signal. If that wait expires, the worker continues and you can call `result` again. Once the signal
    /// arrives, this function joins the thread without a further timeout.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Timeout`] if the wait expires. Joining the worker returns the operation's error or
    /// [`CheckpointError::Panic`] if the worker panicked. Joining consumes the result even on failure. Further calls
    /// return [`CheckpointError::InvalidArgument`].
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

        // A panic disconnects the channel before the signal. Join on disconnection too so the panic message survives.
        self.thread
            .take()
            .unwrap()
            .join()
            .map_err(|payload| CheckpointError::Panic { message: panic_message(payload) })?
    }
}

impl<T> Drop for AsyncResponse<T> {
    fn drop(&mut self) {
        // Detaching here could cut the operation short at process exit. Only an explicit wait can report the outcome.
        if let Some(thread) = self.thread.take() {
            thread.join().ok();
        }
    }
}

/// Extracts a string panic message. Other payloads produce `"unknown panic payload"`.
pub(crate) fn panic_message(payload: Box<dyn Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(ToString::to_string)
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic payload".to_string())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_async_response_result() {
        let consumed = Err(CheckpointError::InvalidArgument {
            message: "the result of this asynchronous operation was already returned".to_string(),
        });
        let mut response = AsyncResponse::spawn("test", "path", || Ok(3)).unwrap();
        assert_eq!(response.result(None), Ok(3));
        assert_eq!(response.result(None), consumed);

        // Collecting an error or a panic consumes the result too.
        let mut failing = AsyncResponse::<i32>::spawn("test", "path", || {
            Err(CheckpointError::Io { path: "path".to_string(), message: "failed".to_string() })
        })
        .unwrap();
        assert_eq!(
            failing.result(None),
            Err(CheckpointError::Io { path: "path".to_string(), message: "failed".to_string() }),
        );
        assert_eq!(failing.result(None), consumed);

        let mut panicking = AsyncResponse::<i32>::spawn("test", "path", || panic!("broken")).unwrap();
        assert_eq!(
            panicking.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::Panic { message: "broken".to_string() }),
        );
        assert_eq!(panicking.result(None), consumed);
    }

    #[test]
    fn test_async_response_result_timeout() {
        let (release, wait) = sync_channel(1);
        let mut response = AsyncResponse::spawn("test", "path", move || {
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok("done")
        })
        .unwrap();

        // Hold the worker at the channel until the first wait expires, then collect the same worker's result.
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

    #[test]
    fn test_panic_message() {
        assert_eq!(panic_message(Box::new("borrowed")), "borrowed");
        assert_eq!(panic_message(Box::new("owned".to_string())), "owned");
        assert_eq!(panic_message(Box::new(42)), "unknown panic payload");
    }
}
