//! Drive the asynchronous clients of remote file systems from synchronous calls.

use std::io::Error as IoError;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::thread;

use tokio::runtime::{Builder, Handle, Runtime};

use crate::filesystems::FileSystemError;

/// Private single-threaded runtime of a remote file system. Clones share the same runtime.
#[derive(Clone)]
pub(super) struct BlockingRuntime {
    /// The last owner takes the runtime out in order to shut it down.
    runtime: Option<Arc<Runtime>>,
}

impl BlockingRuntime {
    /// Creates a runtime with timers and network access.
    pub(super) fn new() -> Result<Self, IoError> {
        Ok(Self { runtime: Some(Arc::new(Builder::new_current_thread().enable_all().build()?)) })
    }

    /// Runs `future` to completion. If the caller already has a Tokio runtime, a scoped thread drives this one so
    /// the two runtimes never nest on one thread. A panic becomes [`FileSystemError::WorkerPanicked`].
    pub(super) fn block_on<T: Send>(
        &self,
        future: impl Future<Output = Result<T, FileSystemError>> + Send,
    ) -> Result<T, FileSystemError> {
        let runtime = self.runtime.as_ref().unwrap();
        let result = if Handle::try_current().is_ok() {
            thread::scope(|scope| scope.spawn(|| runtime.block_on(future)).join())
        } else {
            // As on a worker thread, drop the failed future and report the panic. A read may have filled part of
            // the caller's buffer, just as it can on any other storage failure.
            catch_unwind(AssertUnwindSafe(|| runtime.block_on(future)))
        };
        result.map_err(FileSystemError::from_worker_panic).flatten()
    }
}

impl Drop for BlockingRuntime {
    fn drop(&mut self) {
        // `Arc::into_inner` gives exactly one owner the runtime even if writers finish concurrently.
        // Blocking shutdown would panic if that owner dropped inside a Tokio future.
        if let Some(runtime) = Arc::into_inner(self.runtime.take().unwrap()) {
            runtime.shutdown_background();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use pretty_assertions::assert_eq;
    use tokio::task::spawn_blocking;

    use super::*;

    #[test]
    fn test_blocking_runtime_block_on() {
        let runtime = BlockingRuntime::new().unwrap();
        let caller = thread::current().id();
        assert_eq!(runtime.block_on(async { Ok(thread::current().id()) }), Ok(caller));
        assert_eq!(runtime.block_on(async { Err::<(), _>(FileSystemError::Canceled) }), Err(FileSystemError::Canceled));

        // A panic does not prevent later calls.
        let error = FileSystemError::WorkerPanicked { message: "request failed".to_string() };
        assert_eq!(runtime.block_on::<()>(async { panic!("request failed") }), Err(error));
        assert_eq!(runtime.block_on(async { Ok(1) }), Ok(1));
    }

    #[test]
    fn test_blocking_runtime_block_on_nested() {
        let runtime = BlockingRuntime::new().unwrap();
        let caller = thread::current().id();
        Builder::new_current_thread().build().unwrap().block_on(async {
            // Another thread drives the future, which can still borrow from the caller.
            let mut worker = None;
            let future = async {
                worker = Some(thread::current().id());
                Ok(())
            };
            assert_eq!(runtime.block_on(future), Ok(()));
            assert!(worker.is_some_and(|worker| worker != caller));

            let error = FileSystemError::WorkerPanicked { message: "request failed".to_string() };
            assert_eq!(runtime.block_on::<()>(async { panic!("request failed") }), Err(error));
        });
    }

    #[test]
    fn test_blocking_runtime_drop() {
        let runtime = BlockingRuntime::new().unwrap();
        let clone = runtime.clone();

        // The remaining clone must still be able to drive a future.
        drop(runtime);
        assert_eq!(clone.block_on(async { Ok(1) }), Ok(1));

        // The last owner can shut the runtime down inside another one, even while a blocking task is running.
        let (sender, receiver) = channel::<()>();
        let spawn = async {
            spawn_blocking(move || receiver.recv());
            Ok(())
        };
        assert_eq!(clone.block_on(spawn), Ok(()));
        Builder::new_current_thread().build().unwrap().block_on(async {
            // Shutdown cannot wait for the blocking task, which still needs the sender to disconnect.
            drop(clone);
        });

        // Let the blocking task finish after shutdown.
        drop(sender);
    }
}
