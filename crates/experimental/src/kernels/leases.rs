//! Page ownership for the single-host cache experiment. One admission thread tracks a generation for each
//! physical KV page. A reservation is reversible until submission. Only observing successful completion and
//! accepting the replacements makes a written generation available for later invocations.

use std::cell::RefCell;

use ryft_core::Execution;

/// A page can have several readers or one writer. A failed or discarded write loses the replacement handles.
#[derive(Clone, Default)]
struct Page {
    /// Last committed write to the page.
    generation: u64,

    /// Outstanding reads, including concurrent uses of a shared prefix.
    readers: usize,

    /// An invocation owns the replacement for this page.
    writing: bool,

    /// No further use is allowed until the pool is discarded.
    quarantined: bool,
}

/// Host-side ledger for a fixed pair of key and value buffers.
pub(super) struct Pages(RefCell<Vec<Page>>);

impl Pages {
    /// Creates an idle pool with every page at generation zero.
    pub(super) fn new(count: usize) -> Self {
        Self(RefCell::new(vec![Page::default(); count]))
    }

    /// Returns the committed generation to include in a later reservation.
    pub(super) fn generation(&self, page: usize) -> u64 {
        self.0.borrow()[page].generation
    }

    /// Validate the complete access set before changing any page. A write also grants read access to its page.
    pub(super) fn reserve(&self, reads: &[(usize, u64)], writes: &[(usize, u64)]) -> Result<Lease<'_>, &'static str> {
        let mut pages = self.0.borrow_mut();
        let mut access = Vec::with_capacity(reads.len() + writes.len());
        for (requests, writing) in [(reads, false), (writes, true)] {
            for &(index, generation) in requests {
                let page = pages.get(index).ok_or("unknown page")?;
                if page.quarantined {
                    return Err("page is quarantined");
                }
                if page.generation != generation {
                    return Err("stale page generation");
                }
                if page.writing || (writing && page.readers != 0) {
                    return Err("page in use");
                }
                if writing && page.generation == u64::MAX {
                    return Err("page generation exhausted");
                }
                if access.iter().any(|&(other, _)| other == index) {
                    return Err("duplicate page");
                }
                access.push((index, writing));
            }
        }
        for &(index, writing) in &access {
            if writing {
                pages[index].writing = true;
            } else {
                pages[index].readers += 1;
            }
        }
        Ok(Lease { pages: self, access, state: State::Reserved })
    }
}

/// Only a known successful invocation can publish its new state.
#[derive(Clone, Copy)]
enum State {
    Reserved,
    Submitted,
    Committed,
    Cancelled,
}

/// A validated, exclusive write set and any additional read-only pages.
pub(super) struct Lease<'o> {
    /// The single admission owner outlives the submitted call.
    pages: &'o Pages,

    /// Physical page numbers and their write permissions.
    access: Vec<(usize, bool)>,

    /// Determines which generations can be used after the reservation ends.
    state: State,
}

impl<'o> Lease<'o> {
    /// Mark the pages as submitted before calling the backend. An unwind during submission leaves the
    /// affected pages quarantined because it cannot establish that the device is idle.
    pub(super) fn submit<T, E>(mut self, submit: impl FnOnce() -> Execution<T, E>) -> Pending<'o, T, E> {
        self.state = State::Submitted;
        Pending { execution: Some(submit()), lease: self }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut pages = self.pages.0.borrow_mut();
        for &(index, writing) in &self.access {
            let page = &mut pages[index];
            if writing {
                page.writing = false;
            } else {
                page.readers -= 1;
            }
            match self.state {
                State::Submitted => page.quarantined = true,
                State::Cancelled if writing => page.quarantined = true,
                State::Committed if writing => page.generation += 1,
                _ => (),
            }
        }
    }
}

/// The execution owns its result buffers and joined completion until the reservation is retired.
pub(super) struct Pending<'o, T, E> {
    /// Present until one of wait, cancellation or drop takes ownership.
    execution: Option<Execution<T, E>>,

    /// Held through the terminal event, even when the caller abandons the result.
    lease: Lease<'o>,
}

impl<T, E> Pending<'_, T, E> {
    /// Delivers the replacement buffers only after successful completion.
    pub(super) fn wait(mut self) -> Result<T, E> {
        let output = self.execution.take().unwrap().r#await()?;
        self.lease.state = State::Committed;
        Ok(output)
    }

    /// Suppresses publication and drains this bounded invocation before releasing its read set.
    pub(super) fn cancel(mut self) -> Result<(), E> {
        self.execution.take().unwrap().r#await()?;
        self.lease.state = State::Cancelled;
        Ok(())
    }
}

impl<T, E> Drop for Pending<'_, T, E> {
    fn drop(&mut self) {
        if let Some(execution) = self.execution.take()
            && execution.r#await().is_ok()
        {
            self.lease.state = State::Cancelled;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use pretty_assertions::assert_eq;
    use ryft_core::{Execution, ReferenceCompletion, ReferenceCompletionBackend};

    use super::Pages;

    /// Records actual waits, including those performed while dropping a submitted call.
    struct Delayed(Arc<AtomicBool>);

    impl ReferenceCompletionBackend for Delayed {
        fn r#await(&self) -> Result<(), Arc<str>> {
            self.0.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn test_pages_reserve() {
        let pages = Pages::new(4);
        let one = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
        let two = pages.reserve(&[(0, 0)], &[(2, 0)]).unwrap();
        assert_eq!(pages.reserve(&[], &[(0, 0)]).err(), Some("page in use"));
        assert_eq!(pages.reserve(&[(1, 0)], &[]).err(), Some("page in use"));
        assert_eq!(pages.reserve(&[], &[(3, 0), (2, 0)]).err(), Some("page in use"));
        assert_eq!(pages.reserve(&[], &[(3, 0), (3, 0)]).err(), Some("duplicate page"));
        assert_eq!(pages.reserve(&[(3, 0)], &[(3, 0)]).err(), Some("duplicate page"));
        assert_eq!(pages.reserve(&[], &[(4, 0)]).err(), Some("unknown page"));
        drop(pages.reserve(&[], &[(3, 0)]).unwrap());
        drop(one);
        assert_eq!(pages.reserve(&[], &[(0, 0)]).err(), Some("page in use"));
        drop(two);
        drop(pages.reserve(&[], &[(0, 0)]).unwrap());
        assert_eq!(pages.generation(1), 0);
    }

    #[test]
    fn test_pending_wait() {
        let pages = Pages::new(2);
        let lease = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
        let waited = Arc::new(AtomicBool::new(false));
        let pending = lease.submit(|| {
            Execution::pending(Ok(7), ReferenceCompletion::new(Delayed(Arc::clone(&waited))), |error| error)
        });
        assert_eq!(pages.generation(1), 0);
        assert_eq!(pages.reserve(&[], &[(1, 0)]).err(), Some("page in use"));
        assert!(!waited.load(Ordering::SeqCst));
        assert_eq!(pending.wait(), Ok(7));
        assert!(waited.load(Ordering::SeqCst));
        assert_eq!(pages.generation(0), 0);
        assert_eq!(pages.generation(1), 1);
        assert_eq!(pages.reserve(&[(1, 0)], &[]).err(), Some("stale page generation"));
        drop(pages.reserve(&[], &[(0, 0), (1, 1)]).unwrap());
    }

    #[test]
    fn test_pending_cancel() {
        for cancel in [false, true] {
            let pages = Pages::new(2);
            let lease = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
            let waited = Arc::new(AtomicBool::new(false));
            let pending = lease.submit(|| {
                Execution::pending(Ok(()), ReferenceCompletion::new(Delayed(Arc::clone(&waited))), |error| error)
            });
            if cancel {
                assert_eq!(pending.cancel(), Ok(()));
            } else {
                drop(pending);
            }
            assert!(waited.load(Ordering::SeqCst));
            drop(pages.reserve(&[], &[(0, 0)]).unwrap());
            assert_eq!(pages.reserve(&[(1, 0)], &[]).err(), Some("page is quarantined"));
        }
    }

    #[test]
    fn test_pending_late_failure() {
        for action in ["wait", "cancel", "drop"] {
            let pages = Pages::new(2);
            let lease = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
            let failure = ReferenceCompletion::ready(Err("late failure".into()));
            let pending = lease.submit(|| Execution::pending(Ok(42), failure, |error| error));
            match action {
                "wait" => assert_eq!(pending.wait(), Err("late failure".into())),
                "cancel" => assert_eq!(pending.cancel(), Err("late failure".into())),
                _ => drop(pending),
            }
            for page in 0..2 {
                assert_eq!(pages.generation(page), 0);
                assert_eq!(pages.reserve(&[(page, 0)], &[]).err(), Some("page is quarantined"));
            }
        }
    }

    #[test]
    fn test_pending_failed_output() {
        let pages = Pages::new(2);
        let lease = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
        let waited = Arc::new(AtomicBool::new(false));
        let pending = lease.submit(|| {
            let completion = ReferenceCompletion::new(Delayed(Arc::clone(&waited)));
            Execution::pending(Err::<(), _>("invalid output".into()), completion, |error| error)
        });
        assert!(!waited.load(Ordering::SeqCst));
        assert_eq!(pending.wait(), Err("invalid output".into()));
        assert!(waited.load(Ordering::SeqCst));
        assert_eq!(pages.reserve(&[(0, 0)], &[]).err(), Some("page is quarantined"));
        assert_eq!(pages.reserve(&[], &[(1, 0)]).err(), Some("page is quarantined"));
    }

    #[test]
    fn test_lease_submit_unwind() {
        let pages = Pages::new(2);
        let lease = pages.reserve(&[(0, 0)], &[(1, 0)]).unwrap();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                lease.submit::<(), ()>(|| panic!("abandoned submission"));
            }))
            .is_err()
        );
        assert_eq!(pages.reserve(&[], &[(0, 0)]).err(), Some("page is quarantined"));
        assert_eq!(pages.reserve(&[(1, 0)], &[]).err(), Some("page is quarantined"));
    }
}
