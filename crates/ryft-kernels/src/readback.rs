//! Adapts a single-use transfer event to a kernel submission. The backend owns the host destination while the copy is
//! pending. After completion the caller can recover the buffer and use it again.

use std::sync::{Arc, Mutex, OnceLock, PoisonError, TryLockError, Weak};

use ryft_core::{Execution, ReferenceCompletion, ReferenceCompletionBackend};

/// The destination of a queued transfer from a kernel output to host memory.
///
/// Use [`Self::pending`] in [`KernelSubmission::then`](crate::KernelSubmission::then) or
/// [`KernelPageSubmission::then`](crate::KernelPageSubmission::then) when the transport hands back the destination by
/// consuming an event. Recover the buffer after awaiting the submission. If the caller discards the readback, keeping
/// its completion status alive does not retain a completed destination.
///
/// # Example
///
/// ```rust
/// # use std::sync::Arc;
/// # use ryft_kernels::KernelReadback;
/// # struct Event(Vec<u8>);
/// # impl Event {
/// #     fn ready(&self) -> bool { true }
/// #     fn wait(self) -> Result<Vec<u8>, Arc<str>> { Ok(self.0) }
/// # }
/// # let event = Event(vec![1, 2, 3]);
/// let copy = KernelReadback::pending(event, Event::ready, Event::wait, |reason| reason);
/// let buffer = copy.r#await()?.into_buffer().unwrap();
/// assert_eq!(buffer, [1, 2, 3]);
/// # Ok::<_, Arc<str>>(())
/// ```
pub struct KernelReadback<B> {
    /// Written once by the successful transfer and taken only by the owner of this handle.
    buffer: Arc<Mutex<Option<B>>>,
}

impl<B: 'static + Send> KernelReadback<B> {
    /// Returns an execution for an already submitted transfer without waiting for it.
    ///
    /// # Parameters
    ///
    ///   - `event`: Owns the destination. The transport must protect it until the last write completes, even if the
    ///     execution is dropped.
    ///   - `is_ready`: Checks without blocking. Return `true` only when `wait` can immediately collect the buffer or
    ///     a terminal error. Return `false` if readiness cannot be established.
    ///   - `wait`: Consumes the event exactly once on completion, including when a poll first observes readiness.
    ///     It must drain the transfer on failure as well as on success.
    ///   - `error`: Converts a terminal transfer failure into the submission's error type.
    pub fn pending<T: 'static + Send, E>(
        event: T,
        is_ready: fn(&T) -> bool,
        wait: fn(T) -> Result<B, Arc<str>>,
        error: fn(Arc<str>) -> E,
    ) -> Execution<Self, E> {
        let buffer = Arc::new(Mutex::new(None));
        let completion = CopyCompletion {
            event: Mutex::new(Some(event)),
            is_ready,
            wait,
            terminal: OnceLock::new(),
            buffer: Arc::downgrade(&buffer),
        };
        Execution::pending(Ok(Self { buffer }), ReferenceCompletion::new(completion), error)
    }

    /// Recovers the original destination after a successful wait. Returns [`None`] if the handle was extracted
    /// from a pending or failed execution before a successful transfer was observed.
    #[inline]
    pub fn into_buffer(self) -> Option<B> {
        self.buffer.lock().expect("readback buffer mutex poisoned").take()
    }
}

/// Only one observer can consume the event. All observers see the same terminal status.
/// The event itself only needs to be movable between threads.
struct CopyCompletion<T, B> {
    event: Mutex<Option<T>>,
    is_ready: fn(&T) -> bool,
    wait: fn(T) -> Result<B, Arc<str>>,
    terminal: OnceLock<Result<(), Arc<str>>>,
    buffer: Weak<Mutex<Option<B>>>,
}

impl<T, B> CopyCompletion<T, B> {
    /// Wait without holding either mutex. Publish the destination before making success observable.
    fn finish(&self, event: T) -> Result<(), Arc<str>> {
        let _guard = CopyWait(&self.terminal);
        let result = (self.wait)(event).map(|buffer| {
            // Only a live caller can recover the destination. Never release it before the transport has drained.
            if let Some(destination) = self.buffer.upgrade() {
                *destination.lock().expect("readback buffer mutex poisoned") = Some(buffer);
            }
        });
        self.terminal.set(result.clone()).unwrap();
        result
    }
}

impl<T: 'static + Send, B: 'static + Send> ReferenceCompletionBackend for CopyCompletion<T, B> {
    fn r#await(&self) -> Result<(), Arc<str>> {
        // A panicking readiness check only borrowed the event. A drain must still consume it.
        let event = self.event.lock().unwrap_or_else(PoisonError::into_inner).take();
        match event {
            Some(event) => self.finish(event),
            None => self.terminal.wait().clone(),
        }
    }

    fn is_ready(&self) -> Result<bool, Arc<str>> {
        if let Some(result) = self.terminal.get() {
            return result.clone().map(|()| true);
        }

        let mut pending = match self.event.try_lock() {
            Ok(pending) => pending,
            Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => return Ok(false),
        };

        if !pending.as_ref().is_some_and(self.is_ready) {
            return Ok(false);
        }

        let event = pending.take().unwrap();

        drop(pending);

        self.finish(event).map(|()| true)
    }
}

/// Once an observer takes the event there is no second chance to wait on it. Wake other observers even if the backend
/// unwinds, including a submission draining itself during that same unwind.
struct CopyWait<'o>(&'o OnceLock<Result<(), Arc<str>>>);

impl Drop for CopyWait<'_> {
    fn drop(&mut self) {
        self.0.get_or_init(|| Err(Arc::from("kernel readback wait panicked")));
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use pretty_assertions::assert_eq;

    use super::KernelReadback;

    #[test]
    fn test_kernel_readback_pending() {
        let ready = Arc::new(AtomicBool::new(false));
        let bytes = vec![4, 7, 9];
        let destination = bytes.as_ptr();
        let copy = KernelReadback::pending(
            (Arc::clone(&ready), bytes),
            |(ready, _)| ready.load(Ordering::Acquire),
            |(ready, buffer)| {
                assert!(ready.load(Ordering::Acquire));
                Ok(buffer)
            },
            |reason| reason,
        );
        assert_eq!(copy.is_ready(), Ok(false));
        ready.store(true, Ordering::Release);
        assert_eq!(copy.is_ready(), Ok(true));
        assert_eq!(copy.is_ready(), Ok(true));
        let bytes = copy.r#await().unwrap().into_buffer().unwrap();
        assert_eq!(bytes.as_ptr(), destination);
        assert_eq!(bytes, [4, 7, 9]);
    }

    #[test]
    fn test_kernel_readback_pending_dropped_destination() {
        // The transfer must retain the destination while pending. After a caller discards its output, retaining
        // the terminal status for later error checks must not silently hold the destination too.
        let bytes = Arc::new([3u8, 5]);
        let held = Arc::downgrade(&bytes);
        let copy = KernelReadback::pending(bytes, |_| true, Ok, |reason| reason).and_then(|_| Ok(()));
        assert!(held.upgrade().is_some());
        assert_eq!(copy.is_ready(), Ok(true));
        assert_eq!(held.upgrade(), None);
        assert_eq!(copy.r#await(), Ok(()));
    }

    #[test]
    fn test_kernel_readback_pending_failure() {
        for poll in [false, true] {
            let copy = KernelReadback::<Vec<u8>>::pending((), |_| true, |()| Err(Arc::from("failed")), |reason| reason);
            if poll {
                assert_eq!(copy.is_ready(), Err(Arc::from("failed")));
                assert_eq!(copy.is_ready(), Err(Arc::from("failed")));
            }
            assert_eq!(copy.r#await().err(), Some(Arc::from("failed")));
        }
    }

    #[test]
    fn test_kernel_readback_pending_poll_panic() {
        let copy = KernelReadback::pending(vec![7], |_| panic!("poll failed"), Ok, |reason| reason);
        assert!(catch_unwind(AssertUnwindSafe(|| copy.is_ready())).is_err());
        assert_eq!(copy.is_ready(), Ok(false));
        assert_eq!(copy.r#await().unwrap().into_buffer(), Some(vec![7]));
    }

    #[test]
    fn test_kernel_readback_pending_wait_panic() {
        let copy = KernelReadback::<Vec<u8>>::pending((), |_| true, |()| panic!("wait failed"), |reason| reason);
        assert!(catch_unwind(AssertUnwindSafe(|| copy.is_ready())).is_err());
        assert_eq!(copy.is_ready(), Err(Arc::from("kernel readback wait panicked")));
        assert_eq!(copy.r#await().err(), Some(Arc::from("kernel readback wait panicked")));
    }

    #[test]
    fn test_kernel_readback_into_buffer() {
        let copy = KernelReadback::pending(vec![5, 2], |_| false, Ok, |reason| reason);
        assert_eq!(copy.r#await().unwrap().into_buffer(), Some(vec![5, 2]));
    }

    #[test]
    fn test_kernel_readback_into_buffer_before_completion() {
        let copy = KernelReadback::pending(vec![5, 2], |_| false, Ok, |reason| reason);
        assert_eq!(copy.into_output().unwrap().into_buffer(), None);
    }
}
