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
//!
//! With [`Checkpointer::save_async`](crate::training::Checkpointer::save_async), the checkpointer owns the worker.
//! Call [`wait`](crate::training::Checkpointer::wait) to collect the result and update the history, or
//! [`check_for_errors`](crate::training::Checkpointer::check_for_errors) to poll.

use std::fmt::Display;
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use crate::CheckpointError;

/// Owns the thread running a background operation until [`Self::result`] collects its result.
///
/// Dropping the response joins the thread even after a timed wait expires. Call `result(None)` to collect the restored
/// state or catch any read or write errors before exiting.
#[derive(Debug)]
pub struct AsyncResponse<T> {
    /// Drop the worker first so it can signal completion while the receiver is still alive.
    worker: Worker<T>,

    /// Signals completion to timed waits. Joining the thread retrieves the result.
    completion: Receiver<()>,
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
        // Buffer the one signal so the worker can finish even if the caller never waits on the channel.
        let (sender, completion) = sync_channel(1);
        let worker = Worker::spawn(name, path, move || {
            let result = operation();

            sender.send(()).unwrap();

            result
        })?;
        Ok(Self { worker, completion })
    }
}

impl<T> AsyncResponse<T> {
    /// Waits for the worker and returns its result once.
    ///
    /// Use `None` to wait until the worker exits. With `Some(duration)`, the limit applies to waiting for the
    /// completion signal. If that wait expires, the worker continues, and you can call `result` again. Once the signal
    /// arrives, this function joins the thread without a further timeout.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Timeout`] if the wait expires. If the worker returns an error, this method passes it
    /// through unchanged. If the worker panics, this method returns [`CheckpointError::WorkerPanicked`]. Joining the
    /// worker consumes the result even on failure. Further calls return [`CheckpointError::InvalidArgument`].
    pub fn result(&mut self, timeout: Option<Duration>) -> Result<T, CheckpointError> {
        if let Some(timeout) = timeout
            && !self.worker.is_finished()
            && self.completion.recv_timeout(timeout) == Err(RecvTimeoutError::Timeout)
        {
            return Err(CheckpointError::Timeout {
                message: format!("the asynchronous operation did not finish within {timeout:?}"),
            });
        }

        // A panic disconnects the channel before the signal. Join on disconnection too so the panic message survives.
        self.worker.join()
    }
}

/// Joins a background operation on drop. Keeping the timeout channel in [`AsyncResponse`] lets
/// [`Checkpointer`](crate::training::Checkpointer) stay [`Sync`] when its handler is [`Send`] and [`Sync`].
#[derive(Debug)]
pub(crate) struct Worker<T> {
    /// Taken once when the caller joins the worker or drops it.
    thread: Option<JoinHandle<Result<T, CheckpointError>>>,
}

impl<T> Worker<T> {
    /// Runs `operation` on a new thread named `name`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] with `path` if the thread cannot be started.
    pub(crate) fn spawn<F: 'static + Send + FnOnce() -> Result<T, CheckpointError>>(
        name: &str,
        path: impl Display,
        operation: F,
    ) -> Result<Self, CheckpointError>
    where
        T: 'static + Send,
    {
        let thread = Builder::new()
            .name(name.to_string())
            .spawn(operation)
            .map_err(|error| CheckpointError::Io { path: path.to_string(), message: error.to_string() })?;
        Ok(Self { thread: Some(thread) })
    }

    /// Returns whether the operation has finished, even if its result has already been collected.
    #[inline]
    pub(crate) fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Waits for the worker to finish and returns the operation's result once.
    ///
    /// # Errors
    ///
    /// A worker panic becomes [`CheckpointError::WorkerPanicked`]. Other errors pass through unchanged. Joining the
    /// same worker twice returns [`CheckpointError::InvalidArgument`].
    pub(crate) fn join(&mut self) -> Result<T, CheckpointError> {
        let thread = self.thread.take().ok_or_else(|| CheckpointError::InvalidArgument {
            message: "the result of this asynchronous operation was already returned".to_string(),
        })?;
        thread.join().map_err(CheckpointError::from_worker_panic).flatten()
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        // Detaching here could cut the operation short at process exit. Only an explicit wait can report the outcome.
        if let Some(thread) = self.thread.take() {
            thread.join().ok();
        }
    }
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
        assert_eq!(response.result(Some(Duration::ZERO)), consumed);

        // A panic disconnects the completion channel, but a timed wait must still report the panic.
        let mut panicking = AsyncResponse::<i32>::spawn("test", "path", || panic!("broken")).unwrap();
        assert_eq!(
            panicking.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::WorkerPanicked { message: "broken".to_string() }),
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
    fn test_worker_is_finished() {
        let (release, wait) = sync_channel(1);
        let mut worker = Worker::spawn("test", "path", move || {
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(())
        })
        .unwrap();

        assert!(!worker.is_finished());
        release.send(()).unwrap();
        assert_eq!(worker.join(), Ok(()));
        assert!(worker.is_finished());
    }

    #[test]
    fn test_worker_join() {
        let error = CheckpointError::Io { path: "path".to_string(), message: "failed".to_string() };
        let failure = error.clone();
        let mut worker = Worker::<()>::spawn("test", "path", move || Err(failure)).unwrap();
        assert_eq!(worker.join(), Err(error));
        assert_eq!(
            worker.join(),
            Err(CheckpointError::InvalidArgument {
                message: "the result of this asynchronous operation was already returned".to_string(),
            }),
        );
    }
}
