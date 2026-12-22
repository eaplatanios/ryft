//! Cancel a background save or load and collect its result.
//!
//! [`Context::save_async`](crate::Context::save_async) moves the state to a worker thread so you can continue computing
//! while the worker writes the checkpoint. The worker handles any conversion to host arrays. If you clone a host array
//! to keep a copy for the next step, both copies share the underlying storage.
//!
//! [`Context::load_async`](crate::Context::load_async) and
//! [`Checkpointer::load_async`](crate::Checkpointer::load_async) move the loader's input to a worker and return its
//! output through an [`AsyncResponse`]. Values that cross the thread boundary must be [`Send`] and `'static`.
//!
//! Keep the response while you work. Call [`AsyncResponse::cancel`] if you no longer need the checkpoint or restored
//! state. In either case, call [`AsyncResponse::result`] to learn the outcome. A timed wait lets you check back later.
//! Dropping the response waits for the worker and discards the outcome.
//!
//! With [`Checkpointer::save_async`](crate::Checkpointer::save_async), the checkpointer owns the worker. Call
//! [`cancel`](crate::Checkpointer::cancel) with the pending step to request cancellation. Use
//! [`wait`](crate::Checkpointer::wait) to collect the result and update the history, or
//! [`check_for_errors`](crate::Checkpointer::check_for_errors) to poll.

use std::fmt::Display;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::thread::{Builder, JoinHandle};
use std::time::Duration;

use ryft_core::{FileSystemError, TransferContext};

use crate::contexts::CheckpointTransferContext;
use crate::{CheckpointError, MultiprocessingOptions};

/// Whether a cancellation request reached the worker in time. Call [`AsyncResponse::result`] or
/// [`Checkpointer::wait`](crate::Checkpointer::wait) to collect the final outcome.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Cancellation {
    /// The worker received this request or an earlier one. It can still be finishing a transfer or cleaning up.
    Requested,

    /// The worker has finished or passed its last cancellation point. The operation can still fail.
    TooLate,
}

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
    /// Starts `run` on a worker thread named `name` and returns the handle used to wait for its result.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] with `path` if the thread cannot be started.
    pub(crate) fn spawn<F: 'static + Send + FnOnce(&TransferContext) -> Result<T, CheckpointError>>(
        name: &str,
        path: &str,
        context: &TransferContext,
        run: F,
    ) -> Result<Self, CheckpointError> {
        // Buffer the one signal so the worker can finish even if the caller never waits on the channel.
        let (sender, completion) = sync_channel(1);
        let worker = Worker::spawn_with_completion(name, path, context, run, Some(sender))?;
        Ok(Self { worker, completion })
    }
}

impl<T> AsyncResponse<T> {
    /// Asks the worker to stop and returns immediately. A pending transfer or a custom handler can delay cancellation
    /// until it returns. A canceled save skips publication, and a canceled load discards the restored value. Changes
    /// a handler has already made to external state can persist. If [overwriting](crate::SaveOptions::with_overwrite)
    /// removed a previous checkpoint, cancellation cannot restore it.
    ///
    /// Call [`Self::result`] even after [`Cancellation::Requested`] to wait for cleanup. It reports
    /// [`CheckpointError::Canceled`] on successful cancellation and preserves any operation or cleanup error.
    #[inline]
    pub fn cancel(&self) -> Cancellation {
        self.worker.cancel()
    }

    /// Waits for the worker and returns its result once.
    ///
    /// Use `None` to wait until the worker exits. With `Some(duration)`, the limit applies to waiting for the
    /// completion signal. If that wait expires, the worker continues, and you can call `result` again. Once the signal
    /// arrives, this function joins the thread without a further timeout.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Timeout`] if the wait expires. If the worker returns an error, this function passes
    /// it through unchanged. If the worker panics, this function returns [`CheckpointError::WorkerPanicked`]. Joining
    /// the worker consumes the result even on failure. Further calls return [`CheckpointError::InvalidArgument`].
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
/// [`Checkpointer`](crate::Checkpointer) stay [`Sync`] when its handler is [`Send`] and [`Sync`].
#[derive(Debug)]
pub(crate) struct Worker<T> {
    /// Taken once when the caller joins the worker or drops it.
    thread: Option<JoinHandle<Result<T, CheckpointError>>>,

    /// Shares the cancellation decision with the worker and its helper threads.
    context: TransferContext,
}

impl<T: 'static + Send> Worker<T> {
    /// Starts `run` on a new thread named `name`, sharing `context` with the caller.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] with `path` if the thread cannot be started.
    pub(crate) fn spawn<F: 'static + Send + FnOnce(&TransferContext) -> Result<T, CheckpointError>>(
        name: &str,
        path: impl Display,
        context: &TransferContext,
        run: F,
    ) -> Result<Self, CheckpointError> {
        Self::spawn_with_completion(name, path, context, run, None)
    }

    /// Waits until all writers have a worker before entering the first collective. If preparation or spawning fails,
    /// dropping the sender releases the other workers so they can exit without waiting for the missing writer.
    pub(crate) fn spawn_coordinated<F>(
        name: &str,
        path: impl Display,
        context: &TransferContext,
        processes: &MultiprocessingOptions,
        run: Result<F, CheckpointError>,
    ) -> Result<Self, CheckpointError>
    where
        F: 'static + Send + FnOnce(&TransferContext) -> Result<T, CheckpointError>,
    {
        if !processes.is_shared() {
            return Self::spawn(name, path, context, run?);
        }

        // Declare the worker first so unwinding drops the sender before joining the worker.
        let worker;
        let (start, ready) = sync_channel(1);
        worker = run.and_then(|run| {
            Self::spawn(name, path, context, move |operation| {
                ready.recv().map_err(|_| CheckpointError::Canceled)?;
                run(operation)
            })
        });

        let status = worker.as_ref().map(|_| ()).map_err(Clone::clone);
        processes.agree(name, status, context.recorder())?;
        start.send(()).unwrap();
        worker
    }

    /// Starts the operation and optionally signals timed waiters after the worker finishes reporting the outcome.
    fn spawn_with_completion<F: 'static + Send + FnOnce(&TransferContext) -> Result<T, CheckpointError>>(
        name: &str,
        path: impl Display,
        context: &TransferContext,
        run: F,
        completion: Option<SyncSender<()>>,
    ) -> Result<Self, CheckpointError> {
        let worker_context = context.clone();
        let run = context.recorder().background(move || {
            let result = run(&worker_context)?;

            // Saves close cancellation before publication. Loads can discard their output until this point.
            worker_context.begin_commit()?;
            Ok(result)
        });

        let thread = Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let result = run();
                if let Some(sender) = completion {
                    sender.send(()).unwrap();
                }
                result
            })
            .map_err(|error| {
                CheckpointError::FileSystem(FileSystemError::Io { path: path.to_string(), message: error.to_string() })
            })?;

        Ok(Self { thread: Some(thread), context: context.clone() })
    }
}

impl<T> Worker<T> {
    /// Returns whether the operation has finished, even if its result has already been collected.
    pub(crate) fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Requests cancellation unless the worker has finished or passed its last cancellation point.
    pub(crate) fn cancel(&self) -> Cancellation {
        if self.is_finished() {
            return Cancellation::TooLate;
        }
        if self.context.cancel() { Cancellation::Requested } else { Cancellation::TooLate }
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
            drop(thread.join());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_async_response_cancel() {
        let context = TransferContext::default();
        let independent_context = TransferContext::default();
        let (release, wait) = sync_channel(1);
        let mut response = AsyncResponse::spawn("test", "path", &context, move |_| {
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok("restored")
        })
        .unwrap();

        // A timeout leaves the worker running. An uninterruptible loader can finish, but its output is discarded.
        assert_eq!(
            response.result(Some(Duration::ZERO)),
            Err(CheckpointError::Timeout {
                message: "the asynchronous operation did not finish within 0ns".to_string(),
            }),
        );
        assert_eq!(response.cancel(), Cancellation::Requested);
        assert_eq!(response.cancel(), Cancellation::Requested);
        assert_eq!(context.validate_not_canceled(), Err(FileSystemError::Canceled));
        assert_eq!(independent_context.validate_not_canceled(), Ok(()));
        release.send(()).unwrap();
        assert_eq!(response.result(None), Err(CheckpointError::Canceled));
        assert_eq!(response.cancel(), Cancellation::TooLate);
    }

    #[test]
    fn test_async_response_result() {
        let consumed = Err(CheckpointError::InvalidArgument {
            message: "the result of this asynchronous operation was already returned".to_string(),
        });
        let mut response = AsyncResponse::spawn("test", "path", &TransferContext::default(), |_| Ok(3)).unwrap();
        assert_eq!(response.result(None), Ok(3));
        assert_eq!(response.result(Some(Duration::ZERO)), consumed);

        // A panic disconnects the completion channel, but a timed wait must still report the panic.
        let mut panicking =
            AsyncResponse::<i32>::spawn("test", "path", &TransferContext::default(), |_| panic!("broken")).unwrap();
        assert_eq!(
            panicking.result(Some(Duration::from_secs(10))),
            Err(CheckpointError::WorkerPanicked { message: "broken".to_string() }),
        );
        assert_eq!(panicking.result(None), consumed);
    }

    #[test]
    fn test_async_response_result_timeout() {
        let (release, wait) = sync_channel(1);
        let mut response = AsyncResponse::spawn("test", "path", &TransferContext::default(), move |_| {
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
        let mut worker = Worker::spawn("test", "path", &TransferContext::default(), move |_| {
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
    fn test_worker_cancel() {
        let (release, wait) = sync_channel(1);
        let failure = CheckpointError::FileSystem(FileSystemError::Io {
            path: "path".to_string(),
            message: "cleanup failed".to_string(),
        });
        let cleanup = failure.clone();
        let mut worker = Worker::spawn("test", "path", &TransferContext::default(), move |context| {
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(context.validate_not_canceled(), Err(FileSystemError::Canceled));
            context.begin_commit().map_err(|error| CheckpointError::from(error).with_recovery(Err(cleanup)))
        })
        .unwrap();

        assert_eq!(worker.cancel(), Cancellation::Requested);
        release.send(()).unwrap();
        assert_eq!(worker.join(), Err(CheckpointError::Canceled.with_recovery(Err(failure))));
    }

    #[test]
    fn test_worker_cancel_after_commit() {
        let (committed, ready) = sync_channel(1);
        let (release, wait) = sync_channel(1);
        let mut worker = Worker::spawn("test", "path", &TransferContext::default(), move |context| {
            context.begin_commit()?;
            committed.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(context.validate_not_canceled()?)
        })
        .unwrap();

        ready.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(worker.cancel(), Cancellation::TooLate);
        release.send(()).unwrap();
        assert_eq!(worker.join(), Ok(()));
    }

    #[test]
    fn test_worker_cancel_helper_thread() {
        let (ready, started) = sync_channel(1);
        let (release, wait) = sync_channel(1);
        let mut worker = Worker::spawn("test", "path", &TransferContext::default(), move |context| {
            let context = context.clone();
            let helper = thread::spawn(move || {
                ready.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(10)).unwrap();
                context.validate_not_canceled()
            });
            assert_eq!(helper.join().unwrap(), Err(FileSystemError::Canceled));
            Ok(())
        })
        .unwrap();

        started.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(worker.cancel(), Cancellation::Requested);
        release.send(()).unwrap();
        assert_eq!(worker.join(), Err(CheckpointError::Canceled));
    }

    #[test]
    fn test_worker_join() {
        let error = CheckpointError::FileSystem(FileSystemError::Io {
            path: "path".to_string(),
            message: "failed".to_string(),
        });
        let failure = error.clone();
        let mut worker =
            Worker::<()>::spawn("test", "path", &TransferContext::default(), move |_| Err(failure)).unwrap();
        assert_eq!(worker.join(), Err(error));
        assert_eq!(
            worker.join(),
            Err(CheckpointError::InvalidArgument {
                message: "the result of this asynchronous operation was already returned".to_string(),
            }),
        );
    }
}
