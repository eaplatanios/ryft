//! Independently versioned pages for warmed kernel submissions.
//!
//! A page groups arrays that must change together (e.g., keys and values for one block of tokens). Keep shared prefixes
//! read-only. Request a replacement for each tail, pass the old tail as an immutable input and write the entire new
//! tail into private outputs. No other pages enter the call. The kernel must preserve unwritten elements in those
//! outputs.
//!
//! A submission pins its read set and reserves its write set until completion. After a successful wait, the caller can
//! inspect the results and commit all replacements together. Dropping the update rejects the speculative work. Neither
//! rejection nor cancellation requires copying the old state back. For independent requests ready at the same time,
//! [submit them together](KernelPagePool::submit_group) and decide whether to publish each request after one
//! [shared wait](KernelPageSubmission::await_group). Use [`KernelPageUpdate::commit_group`] to publish every accepted
//! request in one transaction. A failed check on any replacement then leaves all of the original pages intact.
//!
//! A synchronous executor can also [reserve pages](KernelPagePool::reserve) directly and use the
//! [bindings](KernelPageUpdate::bindings) in request order. Keep every reservation until the last use of the page
//! completes, even if its request has been canceled.
//!
//! The pool coordinates access to its own slots. As with [ordinary submissions](KernelSelection::submit), the backend
//! and caller must ensure device compatibility and storage isolation. Never donate, mutate, or otherwise invalidate a
//! published array or a snapshot of it. Prefer cheap, shared array handles.
//!
//! # Example
//!
//! A host invocation shares one prefix and computes a private tail. A device implementation can return a pending
//! [`Execution`] from the same callback.
//!
//! ```rust
//! # use std::time::Duration;
//! #
//! # use ryft_core::{Add, Array, ArrayType, DataType, Execution};
//! # use ryft_kernels::{KernelCatalog, KernelContract, KernelEnvironment, KernelNumerics};
//! # use ryft_kernels::{KernelPageAccess, KernelPagePool, KernelRequest, KernelVariant};
//! #
//! # fn example() -> Result<(), Box<dyn std::error::Error>> {
//! # let scalar = ArrayType::scalar(DataType::I32);
//! # let contract = KernelContract::new(
//! #     "sum", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact, vec![scalar.clone(); 2], vec![scalar],
//! #     vec![],
//! # )?;
//! # let mut catalog = KernelCatalog::new(1);
//! # let variant = KernelVariant::new("add", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO)?;
//! # catalog.publish(&contract, variant, ())?;
//! let pool = KernelPagePool::new(vec![[Array::scalar(2i32)?], [Array::scalar(3i32)?]])?;
//! let accesses = [
//!     KernelPageAccess::Read { page: 0, generation: 0 },
//!     KernelPageAccess::Replace { page: 1, generation: 0 },
//! ];
//!
//! let selection = catalog.select(&contract, KernelRequest::new(1, 1))?;
//! let pending = pool.submit(selection, &accesses, [], |_, inputs| {
//!     Execution::ready(inputs[0].add(&inputs[1]))
//! })?;
//!
//! let (tail, update) = pending.r#await()?;
//! update.commit(vec![[tail]])?;
//!
//! let (generation, page) = pool.page(1)?;
//! assert_eq!(generation, 1);
//! assert_eq!(page[0], Array::scalar(5i32)?);
//! # Ok(())
//! # }
//! # example().unwrap();
//! ```

use std::sync::{Arc, Mutex};

use thiserror::Error;

use ryft_core::{ArrayType, Execution, Typed};

use crate::contracts::{KernelContractError, KernelSelection, KernelSubmission};

/// Errors reserving pages, binding a kernel or publishing private replacements.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KernelPageError {
    #[error("a kernel page must contain at least one array")]
    Empty,

    #[error("a kernel page submission requires at least one request")]
    EmptyGroup,

    #[error("page {page} is outside a pool of {count} pages")]
    Index { page: usize, count: usize },

    #[error("page {page} has generation {actual} but the request expected {expected}")]
    Generation { page: usize, expected: u64, actual: u64 },

    #[error("page {page} has a conflicting reservation")]
    Conflict { page: usize },

    #[error("page {page} cannot advance beyond the last generation")]
    Exhausted { page: usize },

    #[error(transparent)]
    Contract(#[from] KernelContractError),

    #[error("request {lane} reserves pages from a different pool")]
    MixedPools { lane: usize },

    #[error("expected {expected} replacement pages but received {actual}")]
    ReplacementCount { expected: usize, actual: usize },

    #[error("array {index} of page {page} has type `{actual}` but its replacement requires `{expected}`")]
    ReplacementType { page: usize, index: usize, expected: ArrayType, actual: ArrayType },
}

/// One page access in kernel input order. Generations belong to individual slots and are independent of the
/// generation of the selected program.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KernelPageAccess {
    /// Bind the current arrays. Multiple readers can share a page, including within one call.
    Read { page: usize, generation: u64 },

    /// Bind the current arrays and reserve the right to replace them after completion. No other access to this page can
    /// be outstanding, including in the same call.
    Replace { page: usize, generation: u64 },
}

/// A set of independently owned pages, each containing `N` ordered arrays. A short lock protects reservations and
/// atomic publication. Upload, dispatch, completion and result validation run outside it.
#[derive(Debug)]
pub struct KernelPagePool<V, const N: usize = 1> {
    /// The slot index is stable for the entire lifetime of the pool.
    slots: Mutex<Vec<Slot<V, N>>>,
}

/// Published state and outstanding accesses to a single slot.
#[derive(Debug)]
struct Slot<V, const N: usize> {
    /// Current immutable contents, retained by any outstanding snapshots.
    arrays: Arc<[V; N]>,

    /// Advances once per successful replacement.
    generation: u64,

    /// Number of active read bindings, including repeated reads by a single call.
    readers: usize,

    /// True while a call owns the exclusive right to publish a new version.
    writer: bool,
}

impl<V, const N: usize> KernelPagePool<V, N> {
    /// Takes ownership of the initial pages, all at generation zero.
    ///
    /// # Errors
    ///
    /// Returns [`KernelPageError::Empty`] if `N` is zero.
    pub fn new(pages: Vec<[V; N]>) -> Result<Self, KernelPageError> {
        if N == 0 {
            return Err(KernelPageError::Empty);
        }

        let slots = pages
            .into_iter()
            .map(|arrays| Slot { arrays: Arc::new(arrays), generation: 0, readers: 0, writer: false })
            .collect();

        Ok(Self { slots: Mutex::new(slots) })
    }

    /// Returns the fixed number of page slots, including those with outstanding reservations.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.lock().unwrap().len()
    }

    /// Returns whether this pool has no page slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the last published generation and an immutable snapshot. The owner can keep reading this snapshot even
    /// after a later publication. Use the generation to bind that exact version.
    ///
    /// # Errors
    ///
    /// Returns [`KernelPageError::Index`] for an unknown page.
    pub fn page(&self, page: usize) -> Result<(u64, Arc<[V; N]>), KernelPageError> {
        let slots = self.slots.lock().unwrap();
        let slot = slots.get(page).ok_or(KernelPageError::Index { page, count: slots.len() })?;
        Ok((slot.generation, Arc::clone(&slot.arrays)))
    }

    /// Reserves the exact page generations of all requests together. Each request gets its own update, with
    /// [bindings](KernelPageUpdate::bindings) in access order. Requests can share read-only pages. Each page to be
    /// replaced requires a single exclusive binding. An empty access list reserves nothing for that request.
    ///
    /// Use this when the caller controls completion. Finish every access before committing or dropping its update. For
    /// asynchronous kernel calls, [`Self::submit_group`] keeps the reservations until the work has drained.
    ///
    /// # Errors
    ///
    /// Returns [`KernelPageError::EmptyGroup`] for zero requests. An unknown page, generation mismatch, exhausted
    /// writer generation or conflicting access rejects the entire group and releases all acquired reservations.
    pub fn reserve<const LANES: usize>(
        &self,
        accesses: [&[KernelPageAccess]; LANES],
    ) -> Result<[KernelPageUpdate<'_, V, N>; LANES], KernelPageError> {
        if LANES == 0 {
            return Err(KernelPageError::EmptyGroup);
        }

        let mut updates =
            accesses.map(|lane| KernelPageUpdate { pool: self, bindings: Vec::with_capacity(lane.len()) });

        // Drop this lock before the updates on early return so each can release its partial reservations.
        let mut slots = self.slots.lock().unwrap();
        let count = slots.len();

        for (update, lane) in updates.iter_mut().zip(accesses) {
            for &access in lane {
                let (page, expected) = match access {
                    KernelPageAccess::Read { page, generation } | KernelPageAccess::Replace { page, generation } => {
                        (page, generation)
                    }
                };

                let slot = slots.get_mut(page).ok_or(KernelPageError::Index { page, count })?;
                if slot.generation != expected {
                    return Err(KernelPageError::Generation { page, expected, actual: slot.generation });
                }

                match access {
                    KernelPageAccess::Read { .. } if !slot.writer => slot.readers += 1,
                    KernelPageAccess::Replace { .. } if !slot.writer && slot.readers == 0 => {
                        if expected == u64::MAX {
                            return Err(KernelPageError::Exhausted { page });
                        }

                        slot.writer = true;
                    }
                    _ => return Err(KernelPageError::Conflict { page }),
                }

                update.bindings.push((access, Arc::clone(&slot.arrays)));
            }
        }

        Ok(updates)
    }
}

impl<V: Clone + Typed<Type = ArrayType>, const N: usize> KernelPagePool<V, N> {
    /// Reserves the pages for one request and submits it once. The program receives the `N` immutable arrays of each
    /// page in access order, followed by `inputs`.
    ///
    /// # Parameters
    ///
    ///   - `selection`: Program selected for this request.
    ///   - `accesses`: Ordered page accesses with their expected generations.
    ///   - `inputs`: Additional inputs in program order. Pass an existing vector or an array such as
    ///     `[packet, weights]` to avoid allocating a separate vector for these inputs. Use `[]` for none.
    ///   - `submit`: Callback obeying the [submission contract](KernelSelection::submit), including completion on
    ///     failure.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelPageError`] for unknown or stale pages, conflicting accesses, exhausted page generations or a
    /// mismatch in input count, types or placement. These checks run before calling `submit` and release all
    /// reservations on failure.
    #[inline]
    pub fn submit<P, T, E>(
        &self,
        selection: KernelSelection<'_, P>,
        accesses: &[KernelPageAccess],
        inputs: impl IntoIterator<Item = V, IntoIter: ExactSizeIterator>,
        submit: impl FnOnce(&P, Vec<V>) -> Execution<T, E>,
    ) -> Result<KernelPageSubmission<'_, V, N, P, T, E>, KernelPageError> {
        self.submit_group(selection, [accesses], inputs, submit)
    }

    /// Reserves independent requests for one invocation. The program receives the page arrays in request order and then
    /// the shared inputs once. The caller must select a program that preserves the independence of the requests and
    /// matches this input order. Readers may share a prefix. Each writer needs exclusive access across the whole
    /// group and all other pending submissions.
    ///
    /// [Wait for the group](KernelPageSubmission::await_group) before publishing any replacement. A request cancelled
    /// after submission still participates in the invocation. Drop just its update after the wait.
    ///
    /// # Parameters
    ///
    ///   - `selection`: Program selected for the complete group at a single generation.
    ///   - `accesses`: One ordered list of page accesses per request.
    ///   - `inputs`: Trailing inputs shared by the group (e.g., a single packed buffer and resident weights).
    ///   - `submit`: Callback obeying the [submission contract](KernelSelection::submit).
    ///
    /// # Errors
    ///
    /// Returns [`KernelPageError::EmptyGroup`] for zero requests. Any reservation or signature error rejects the entire
    /// group before invoking the callback and releases every reservation.
    pub fn submit_group<P, T, E, const LANES: usize>(
        &self,
        selection: KernelSelection<'_, P>,
        accesses: [&[KernelPageAccess]; LANES],
        inputs: impl IntoIterator<Item = V, IntoIter: ExactSizeIterator>,
        submit: impl FnOnce(&P, Vec<V>) -> Execution<T, E>,
    ) -> Result<KernelPageSubmission<'_, V, N, P, T, E, LANES>, KernelPageError> {
        let inputs = inputs.into_iter();
        let updates = self.reserve(accesses)?;
        let pages = accesses.iter().map(|lane| lane.len()).sum::<usize>();
        let mut program_inputs = Vec::with_capacity(pages * N + inputs.len());

        for update in &updates {
            for (_, page) in &update.bindings {
                program_inputs.extend_from_slice(page.as_ref());
            }
        }
        program_inputs.extend(inputs);

        let submission = selection.submit(program_inputs, submit)?;
        Ok(KernelPageSubmission { submission, updates })
    }
}

/// Outstanding work and its reserved pages. Dropping this handle waits and rejects all results. Use [`Self::discard`]
/// to observe errors on cancellation.
#[must_use = "await or discard the page submission"]
pub struct KernelPageSubmission<'o, V, const N: usize, P, T, E, const LANES: usize = 1> {
    /// Keeps the selected program alive through completion. This field must drop first so that all submitted work
    /// finishes before `updates` releases the page reservations.
    submission: KernelSubmission<P, T, E>,

    /// Holds the read and write reservations until a successful wait transfers them to the caller for publication or
    /// rollback. Failure or cancellation releases them without publishing any replacements.
    updates: [KernelPageUpdate<'o, V, N>; LANES],
}

impl<'o, V, const N: usize, P, T, E, const LANES: usize> KernelPageSubmission<'o, V, N, P, T, E, LANES> {
    /// Returns the selected program generation. A caller that retires a program can use this generation to decide
    /// whether to accept its results. Page versions advance independently.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.submission.generation()
    }

    /// Checks completion without releasing the reservations or publishing the outputs.
    ///
    /// # Errors
    ///
    /// Reports any asynchronous failure observed by the backend.
    #[inline]
    pub fn is_ready(&self) -> Result<bool, E> {
        self.submission.is_ready()
    }

    /// Enqueues dependent work on the pending results as in [`KernelSubmission::then`]. Keep the replacement handles in
    /// the returned execution if they should be published. All readers and writers stay reserved until the entire chain
    /// drains. A failed readback rejects the update.
    #[inline]
    pub fn then<U>(self, submit: impl FnOnce(T) -> Execution<U, E>) -> KernelPageSubmission<'o, V, N, P, U, E, LANES> {
        KernelPageSubmission { submission: self.submission.then(submit), updates: self.updates }
    }

    /// Waits for all work and returns one independent update per request, in the order supplied to
    /// [`KernelPagePool::submit_group`]. Commit each accepted request independently or use
    /// [`KernelPageUpdate::commit_group`] to publish all accepted requests together.
    ///
    /// # Errors
    ///
    /// A submission or completion failure rejects the entire group and releases every reservation.
    #[inline]
    pub fn await_group(self) -> Result<(T, [KernelPageUpdate<'o, V, N>; LANES]), E> {
        Ok((self.submission.r#await()?, self.updates))
    }

    /// Waits for completion and rejects all results, leaving every generation unchanged.
    ///
    /// # Errors
    ///
    /// Reports the same failures as [`Self::await_group`].
    #[inline]
    pub fn discard(self) -> Result<(), E> {
        self.submission.discard()
    }
}

impl<'o, V, const N: usize, P, T, E> KernelPageSubmission<'o, V, N, P, T, E> {
    /// Waits for completion. Only a successful invocation can publish replacements.
    ///
    /// # Errors
    ///
    /// Returns any submission or completion failure and releases the reservations.
    #[inline]
    pub fn r#await(self) -> Result<(T, KernelPageUpdate<'o, V, N>), E> {
        let (output, [update]) = self.await_group()?;
        Ok((output, update))
    }
}

/// One request's reservations and the exclusive right to publish its private replacements after completion. Dropping
/// this handle releases both readers and writers without publishing anything.
#[must_use = "commit the replacements or drop the update to reject them"]
#[derive(Debug)]
pub struct KernelPageUpdate<'o, V, const N: usize> {
    /// Pool that owns the reserved slots.
    pool: &'o KernelPagePool<V, N>,

    /// Each binding holds one reservation on its page. Commit checks replacement types against these arrays and keeps
    /// them alive until after releasing the pool lock.
    bindings: Vec<(KernelPageAccess, Arc<[V; N]>)>,
}

impl<V, const N: usize> KernelPageUpdate<'_, V, N> {
    /// Returns the reserved accesses and their immutable arrays in request order. A cloned snapshot retains the arrays
    /// after the update ends. Only the update holds the reservation against a conflicting access.
    #[inline]
    pub fn bindings(&self) -> &[(KernelPageAccess, Arc<[V; N]>)] {
        &self.bindings
    }

    /// Releases each reservation once. The caller retains all snapshots until the lock has been dropped.
    fn release(slots: &mut [Slot<V, N>], bindings: &[(KernelPageAccess, Arc<[V; N]>)]) {
        for (access, _) in bindings {
            match *access {
                KernelPageAccess::Read { page, .. } => slots[page].readers -= 1,
                KernelPageAccess::Replace { page, .. } => slots[page].writer = false,
            }
        }
    }
}

impl<V: Typed<Type = ArrayType>, const N: usize> KernelPageUpdate<'_, V, N> {
    /// Publishes all replacements atomically, advancing each written generation once. Supply one page per
    /// [`KernelPageAccess::Replace`] in request order, skipping read-only pages. The caller must establish that these
    /// are the correct private outputs of the completed invocation.
    ///
    /// # Errors
    ///
    /// Rejects a wrong count or any change in array type, including placement or layout. No page changes on failure.
    #[inline]
    pub fn commit(self, replacements: Vec<[V; N]>) -> Result<(), KernelPageError> {
        Self::commit_group([self], [Some(replacements)])
    }

    /// Publishes the accepted requests together and releases the entire group's reservations. For example, after
    /// [`KernelPageSubmission::await_group`], pass `[Some(vec![[tail]]), None]` to replace the first request's single
    /// page and discard the second request. No discarded page advances its generation.
    ///
    /// # Parameters
    ///
    ///   - `updates`: Completed requests with reservations in the same pool.
    ///   - `replacements`: For each request, `None` to discard its work or `Some` with one private page per
    ///     [`KernelPageAccess::Replace`] in access order. As with [`Self::commit`], the caller must ensure each page
    ///     contains the correct result of the completed invocation.
    ///
    /// # Errors
    ///
    /// Rejects zero requests, reservations from different pools, wrong replacement counts and changes to array types.
    /// An error releases every reservation without publishing any replacement.
    pub fn commit_group<const LANES: usize>(
        mut updates: [Self; LANES],
        replacements: [Option<Vec<[V; N]>>; LANES],
    ) -> Result<(), KernelPageError> {
        let pool = updates.first().ok_or(KernelPageError::EmptyGroup)?.pool;

        for (lane, update) in updates.iter().enumerate().skip(1) {
            if !std::ptr::eq(pool, update.pool) {
                return Err(KernelPageError::MixedPools { lane });
            }
        }

        let mut ready = Vec::new();
        for (update, replacements) in updates.iter().zip(replacements) {
            let Some(replacements) = replacements else { continue };
            let writes = update.bindings.iter().filter_map(|(access, arrays)| match access {
                KernelPageAccess::Replace { page, .. } => Some((*page, arrays)),
                KernelPageAccess::Read { .. } => None,
            });

            let expected = writes.clone().count();
            if expected != replacements.len() {
                return Err(KernelPageError::ReplacementCount { expected, actual: replacements.len() });
            }

            ready.reserve(expected);

            for ((page, previous), replacement) in writes.zip(replacements) {
                for (index, (old, new)) in previous.iter().zip(&replacement).enumerate() {
                    let expected = old.r#type();
                    let actual = new.r#type();
                    if expected != actual {
                        return Err(KernelPageError::ReplacementType {
                            page,
                            index,
                            expected: expected.into_owned(),
                            actual: actual.into_owned(),
                        });
                    }
                }

                ready.push((page, Arc::new(replacement)));
            }
        }

        // The exclusive reservations keep the generations checked at admission current until publication. Move the
        // bindings out of the updates so Drop cannot release them twice. Declare the lock last so that destruction of
        // the old arrays, including backend callbacks, always happens outside the lock.
        let bindings = updates.each_mut().map(|update| std::mem::take(&mut update.bindings));

        let mut slots = pool.slots.lock().unwrap();
        for (page, arrays) in ready {
            slots[page].arrays = arrays;
            slots[page].generation += 1;
        }

        for lane in &bindings {
            Self::release(&mut slots, lane);
        }

        Ok(())
    }
}

impl<V, const N: usize> Drop for KernelPageUpdate<'_, V, N> {
    fn drop(&mut self) {
        if !self.bindings.is_empty() {
            Self::release(&mut self.pool.slots.lock().unwrap(), &self.bindings);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, DataType, ReferenceCompletion, ReferenceCompletionBackend};

    use crate::contracts::{
        KernelCatalog, KernelContract, KernelEnvironment, KernelNumerics, KernelRequest, KernelVariant,
    };

    use super::KernelPageAccess::{Read, Replace};
    use super::*;

    const PREFIX: KernelPageAccess = Read { page: 0, generation: 0 };
    const FIRST: KernelPageAccess = Replace { page: 1, generation: 0 };
    const SECOND: KernelPageAccess = Replace { page: 2, generation: 0 };

    /// Observes both reservations from inside the backend wait, including when the caller drops the submission.
    struct Delayed {
        pool: Arc<KernelPagePool<Array>>,
        waited: AtomicBool,
        result: Result<(), Arc<str>>,
    }

    impl ReferenceCompletionBackend for Delayed {
        fn r#await(&self) -> Result<(), Arc<str>> {
            if !self.waited.load(Ordering::SeqCst) {
                let prefix = Replace { page: 0, generation: 0 };
                assert_eq!(self.pool.reserve([&[prefix]]).unwrap_err(), KernelPageError::Conflict { page: 0 });
                assert_eq!(self.pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });
                self.waited.store(true, Ordering::SeqCst);
            }
            self.result.clone()
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            if self.waited.load(Ordering::SeqCst) { self.result.clone().map(|()| true) } else { Ok(false) }
        }
    }

    /// One shared prefix and two independent tails, each initially holding its one-based page number.
    fn pages() -> Arc<KernelPagePool<Array>> {
        let pages = (1i32..=3).map(|value| [Array::scalar(value).unwrap()]).collect();
        Arc::new(KernelPagePool::new(pages).unwrap())
    }

    /// Uses a program generation independent of the page generations.
    fn catalog(inputs: usize, outputs: usize) -> (KernelCatalog<()>, KernelContract) {
        let scalar = ArrayType::new_static(DataType::I32, []);
        let contract = KernelContract::new(
            "step",
            1,
            KernelEnvironment::Interpreter,
            KernelNumerics::Exact,
            vec![scalar.clone(); inputs],
            vec![scalar; outputs],
            vec![],
        )
        .unwrap();

        let variant = KernelVariant::new("step", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO).unwrap();
        let mut catalog = KernelCatalog::new(7);
        catalog.publish(&contract, variant, ()).unwrap();
        (catalog, contract)
    }

    /// Submits a private replacement and keeps a completion handle to observe the wait independently.
    fn delayed(
        pool: &Arc<KernelPagePool<Array>>,
        result: Result<(), Arc<str>>,
    ) -> (KernelPageSubmission<'_, Array, 1, (), Array, Arc<str>>, ReferenceCompletion) {
        let (catalog, contract) = catalog(2, 1);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let completion =
            ReferenceCompletion::new(Delayed { pool: Arc::clone(pool), waited: AtomicBool::new(false), result });
        let submission = pool
            .submit(selection, &[PREFIX, FIRST], [], |_, _| {
                Execution::pending(Ok(Array::scalar(9i32).unwrap()), completion.clone(), |error| error)
            })
            .unwrap();
        (submission, completion)
    }

    #[test]
    fn test_kernel_page_pool_new() {
        assert_eq!(KernelPagePool::<Array, 0>::new(vec![[]]).unwrap_err(), KernelPageError::Empty);

        let pool = KernelPagePool::<Array>::new(vec![]).unwrap();
        assert_eq!(pool.page(0), Err(KernelPageError::Index { page: 0, count: 0 }));
    }

    #[test]
    fn test_kernel_page_pool_len() {
        let pool = pages();
        assert_eq!(pool.len(), 3);
        let _updates = pool.reserve([&[PREFIX, FIRST, SECOND]]).unwrap();
        assert_eq!(pool.len(), 3);
    }

    #[test]
    fn test_kernel_page_pool_is_empty() {
        assert!(KernelPagePool::<Array>::new(vec![]).unwrap().is_empty());
        assert!(!pages().is_empty());
    }

    #[test]
    fn test_kernel_page_pool_page() {
        let arrays = [1i32, 2].map(|value| Array::scalar(value).unwrap());
        let pool = KernelPagePool::new(vec![arrays.clone()]).unwrap();
        assert_eq!(pool.page(0), Ok((0, Arc::new(arrays))));
        assert_eq!(pool.page(1), Err(KernelPageError::Index { page: 1, count: 1 }));
    }

    #[test]
    fn test_kernel_page_pool_reserve() {
        let pool = pages();
        assert_eq!(pool.reserve([]).unwrap_err(), KernelPageError::EmptyGroup);

        let prefix = Replace { page: 0, generation: 0 };
        let [first, second, empty] = pool.reserve([&[PREFIX, FIRST, PREFIX], &[PREFIX, SECOND], &[]]).unwrap();
        assert!(empty.bindings().is_empty());
        assert_eq!(pool.reserve([&[prefix]]).unwrap_err(), KernelPageError::Conflict { page: 0 });
        assert_eq!(pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });

        drop(first);
        drop(pool.reserve([&[FIRST]]).unwrap());
        assert_eq!(pool.reserve([&[prefix]]).unwrap_err(), KernelPageError::Conflict { page: 0 });
        drop(second);
        drop(pool.reserve([&[prefix, FIRST, SECOND]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_reserve_partial_reservations() {
        let pool = KernelPagePool::new(vec![[0], [1]]).unwrap();
        let read = Read { page: 1, generation: 0 };
        let conflict = KernelPageError::Conflict { page: 1 };
        assert_eq!(pool.reserve([&[FIRST, FIRST]]).unwrap_err(), conflict);
        assert_eq!(pool.reserve([&[read, FIRST]]).unwrap_err(), conflict);
        assert_eq!(pool.reserve([&[FIRST, read]]).unwrap_err(), conflict);
        assert_eq!(pool.reserve([&[PREFIX, FIRST, SECOND]]).unwrap_err(), KernelPageError::Index { page: 2, count: 2 });
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_reserve_generation_exhaustion() {
        let pool = pages();
        pool.slots.lock().unwrap()[1].generation = u64::MAX - 1;
        let [update] = pool.reserve([&[Replace { page: 1, generation: u64::MAX - 1 }]]).unwrap();
        assert_eq!(update.commit(vec![[Array::scalar(3i32).unwrap()]]), Ok(()));

        let last = Replace { page: 1, generation: u64::MAX };
        assert_eq!(pool.reserve([&[PREFIX, last]]).unwrap_err(), KernelPageError::Exhausted { page: 1 });

        drop(
            pool.reserve([&[Replace { page: 0, generation: 0 }, Read { page: 1, generation: u64::MAX }]])
                .unwrap(),
        );
    }

    #[test]
    fn test_kernel_page_pool_submit() {
        let [prefix, tail, extra] = [1i32, 2, 3].map(|value| Array::scalar(value).unwrap());
        let pool = KernelPagePool::new(vec![[prefix.clone()], [tail.clone()]]).unwrap();
        let (catalog, contract) = catalog(4, 1);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let pending = pool
            .submit(selection, &[PREFIX, FIRST, PREFIX], vec![extra.clone()], |_, inputs| {
                assert_eq!(inputs, [prefix.clone(), tail, prefix, extra]);
                Execution::ready(Ok::<_, ()>(Array::scalar(4i32).unwrap()))
            })
            .unwrap();

        let (output, update) = pending.r#await().unwrap();
        drop(update);
        assert_eq!(output, Array::scalar(4i32).unwrap());
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_submit_invalid_signature() {
        let pool = pages();
        let (catalog, contract) = catalog(2, 1);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let result = pool.submit::<_, (), ()>(selection, &[FIRST], [], |_, _| panic!("missing input"));
        let count = KernelContractError::InputCount { expected: 2, actual: 1 };
        assert_eq!(result.err(), Some(KernelPageError::Contract(count)));

        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let other = Array::scalar(1u32).unwrap();
        let expected = contract.input_types()[1].clone();
        let actual = other.r#type().into_owned();
        let result = pool.submit::<_, (), ()>(selection, &[FIRST], [other], |_, _| panic!("wrong type"));
        let error = KernelContractError::InputType { index: 1, expected, actual };
        assert_eq!(result.err(), Some(KernelPageError::Contract(error)));

        drop(pool.reserve([&[FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_submit_concurrent_writers() {
        let pool = pages();
        let (first, completion) = delayed(&pool, Ok(()));
        let (catalog, contract) = catalog(2, 1);
        thread::scope(|scope| {
            scope.spawn(|| {
                let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
                let second = pool
                    .submit(selection, &[PREFIX, SECOND], [], |_, _| {
                        Execution::ready(Ok::<_, ()>(Array::scalar(5i32).unwrap()))
                    })
                    .unwrap();
                let (output, update) = second.r#await().unwrap();

                assert_eq!(pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });
                assert_eq!(update.commit(vec![[output]]), Ok(()));
            });
        });
        assert_eq!(completion.is_ready(), Ok(false));

        let prefix = Replace { page: 0, generation: 0 };
        assert_eq!(pool.reserve([&[prefix]]).unwrap_err(), KernelPageError::Conflict { page: 0 });
        assert_eq!(pool.page(2), Ok((1, Arc::new([Array::scalar(5i32).unwrap()]))));

        let (output, update) = first.r#await().unwrap();
        assert_eq!(update.commit(vec![[output]]), Ok(()));
        assert_eq!(pool.page(1), Ok((1, Arc::new([Array::scalar(9i32).unwrap()]))));
        drop(pool.reserve([&[prefix]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_submit_array_inputs() {
        let pool = pages();
        let (catalog, contract) = catalog(4, 1);
        let request = KernelRequest::new(7, 1);
        let packet = Array::scalar(7i32).unwrap();
        let weight = Array::scalar(9i32).unwrap();
        let pending = pool
            .submit(
                catalog.select(&contract, request).unwrap(),
                &[PREFIX, FIRST],
                [packet.clone(), weight.clone()],
                |_, inputs| {
                    let expected = [1i32, 2, 7, 9].map(|value| Array::scalar(value).unwrap());
                    assert_eq!(inputs, expected);
                    Execution::ready(Ok::<_, ()>(Array::scalar(4i32).unwrap()))
                },
            )
            .unwrap();

        // The prefix may be shared, but another request cannot replace the same tail even with the same signature.
        let conflict = pool.submit::<_, (), ()>(
            catalog.select(&contract, request).unwrap(),
            &[PREFIX, FIRST],
            [packet.clone(), weight.clone()],
            |_, _| panic!("conflicting writer"),
        );
        assert_eq!(conflict.err(), Some(KernelPageError::Conflict { page: 1 }));

        let (value, update) = pending.r#await().unwrap();
        assert_eq!(update.commit(vec![[value]]), Ok(()));

        let stale = pool.submit::<_, (), ()>(
            catalog.select(&contract, request).unwrap(),
            &[PREFIX, FIRST],
            [packet, weight],
            |_, _| panic!("stale generation"),
        );
        assert_eq!(stale.err(), Some(KernelPageError::Generation { page: 1, expected: 0, actual: 1 }));

        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, Replace { page: 1, generation: 1 }]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_submit_group() {
        let [prefix, first, second] = [1i32, 3, 5].map(|value| [value, value + 1].map(|v| Array::scalar(v).unwrap()));
        let pool = KernelPagePool::new(vec![prefix.clone(), first.clone(), second.clone()]).unwrap();
        let (catalog, contract) = catalog(10, 4);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let shared = [7i32, 8].map(|value| Array::scalar(value).unwrap());
        let pending = pool
            .submit_group(selection, [&[PREFIX, SECOND], &[PREFIX, FIRST]], shared.clone(), |_, inputs| {
                assert_eq!(inputs, [prefix.clone(), second, prefix, first, shared].concat());
                Execution::ready(Ok::<_, ()>(()))
            })
            .unwrap();

        assert_eq!(pending.generation(), 7);
        assert_eq!(pending.discard(), Ok(()));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST, SECOND]]).unwrap());
    }

    #[test]
    fn test_kernel_page_pool_submit_group_rejection() {
        let pool = pages();
        let (catalog, contract) = catalog(4, 2);
        let request = KernelRequest::new(7, 1);
        let selection = catalog.select(&contract, request).unwrap();
        let empty = pool.submit_group::<_, (), (), 0>(selection, [], [], |_, _| panic!("empty group"));
        assert_eq!(empty.err(), Some(KernelPageError::EmptyGroup));

        // A later conflict, stale binding or signature error must roll back the first request too.
        let selection = catalog.select(&contract, request).unwrap();
        let conflict =
            pool.submit_group::<_, (), (), 2>(selection, [&[PREFIX, FIRST], &[PREFIX, FIRST]], [], |_, _| {
                panic!("conflicting writers")
            });

        assert_eq!(conflict.err(), Some(KernelPageError::Conflict { page: 1 }));
        let selection = catalog.select(&contract, request).unwrap();
        let future = Replace { page: 2, generation: 1 };
        let stale = pool.submit_group::<_, (), (), 2>(selection, [&[PREFIX, FIRST], &[PREFIX, future]], [], |_, _| {
            panic!("stale generation")
        });
        assert_eq!(stale.err(), Some(KernelPageError::Generation { page: 2, expected: 1, actual: 0 }));

        let selection = catalog.select(&contract, request).unwrap();
        let missing = pool
            .submit_group::<_, (), (), 2>(selection, [&[PREFIX, FIRST], &[SECOND]], [], |_, _| panic!("missing input"));
        let count = KernelContractError::InputCount { expected: 4, actual: 3 };
        assert_eq!(missing.err(), Some(KernelPageError::Contract(count)));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST, SECOND]]).unwrap());
    }

    #[test]
    fn test_kernel_page_submission_generation() {
        let pool = pages();
        let (pending, _) = delayed(&pool, Ok(()));
        assert_eq!(pending.generation(), 7);
        assert_eq!(pool.page(1).unwrap().0, 0);
    }

    #[test]
    fn test_kernel_page_submission_is_ready() {
        let pool = pages();
        let (pending, completion) = delayed(&pool, Ok(()));
        assert_eq!(pending.is_ready(), Ok(false));

        completion.r#await().unwrap();
        assert_eq!(pending.is_ready(), Ok(true));
        assert_eq!(pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });
    }

    #[test]
    fn test_kernel_page_submission_then() {
        let pool = pages();
        let (pending, producer) = delayed(&pool, Ok(()));
        let readback = ReferenceCompletion::new(Delayed {
            pool: Arc::clone(&pool),
            waited: AtomicBool::new(false),
            result: Ok(()),
        });
        let pending = pending.then(|output| {
            assert_eq!(producer.is_ready(), Ok(false));
            Execution::pending(Ok(vec![[output]]), readback.clone(), |error| error)
        });
        assert_eq!(pending.generation(), 7);

        producer.r#await().unwrap();
        assert_eq!(pending.is_ready(), Ok(false));

        readback.r#await().unwrap();
        assert_eq!(pending.is_ready(), Ok(true));

        let (outputs, update) = pending.r#await().unwrap();
        assert_eq!(pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });
        assert_eq!(update.commit(outputs), Ok(()));
        assert_eq!(pool.page(1), Ok((1, Arc::new([Array::scalar(9i32).unwrap()]))));
    }

    #[test]
    fn test_kernel_page_submission_then_failed_producer() {
        let pool = pages();
        let previous = pool.page(1).unwrap();
        for discard in [true, false] {
            let (pending, producer) = delayed(&pool, Err("kernel failed".into()));
            let readback = ReferenceCompletion::new(Delayed {
                pool: Arc::clone(&pool),
                waited: AtomicBool::new(false),
                result: Err("copy failed".into()),
            });
            let pending = pending.then(|output| Execution::pending(Ok(output), readback.clone(), |error| error));
            if discard {
                // Learning of the producer failure cannot release the reservations while the copy is pending.
                assert_eq!(producer.r#await(), Err("kernel failed".into()));
                assert_eq!(pending.is_ready(), Ok(false));
                assert_eq!(pending.discard(), Err("kernel failed".into()));
            } else {
                drop(pending);
            }

            assert_eq!(producer.is_ready(), Err("kernel failed".into()));
            assert_eq!(readback.is_ready(), Err("copy failed".into()));
            assert_eq!(pool.page(1), Ok(previous.clone()));
            drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
        }
    }

    #[test]
    fn test_kernel_page_submission_then_failed_readback() {
        let pool = pages();
        let (pending, producer) = delayed(&pool, Ok(()));
        let pending = pending.then(|output| {
            let completion = ReferenceCompletion::ready(Err("copy failed".into()));
            Execution::pending(Ok(output), completion, |error| error)
        });

        assert_eq!(pending.is_ready(), Ok(false));
        producer.r#await().unwrap();
        assert_eq!(pending.is_ready(), Err("copy failed".into()));
        assert_eq!(pending.r#await().unwrap_err(), Arc::<str>::from("copy failed"));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_submission_then_callback_panic() {
        let pool = pages();
        let (pending, producer) = delayed(&pool, Ok(()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pending.then::<()>(|_| panic!("failed before enqueue"))
        }));

        assert!(result.is_err());
        assert_eq!(producer.is_ready(), Ok(true));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_submission_await_group() {
        let pool = pages();
        let (catalog, contract) = catalog(4, 2);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let pending = pool
            .submit_group(selection, [&[PREFIX, FIRST], &[PREFIX, SECOND]], [], |_, _| {
                Execution::ready(Ok::<_, ()>([4i32, 5].map(|value| [Array::scalar(value).unwrap()])))
            })
            .unwrap();

        let ([_, output], [cancelled, accepted]) = pending.await_group().unwrap();
        drop(cancelled);
        drop(pool.reserve([&[FIRST]]).unwrap());
        let prefix = Replace { page: 0, generation: 0 };
        assert_eq!(pool.reserve([&[prefix]]).unwrap_err(), KernelPageError::Conflict { page: 0 });
        assert_eq!(pool.reserve([&[SECOND]]).unwrap_err(), KernelPageError::Conflict { page: 2 });
        assert_eq!(accepted.commit(vec![output]), Ok(()));
        assert_eq!(pool.page(1), Ok((0, Arc::new([Array::scalar(2i32).unwrap()]))));
        assert_eq!(pool.page(2), Ok((1, Arc::new([Array::scalar(5i32).unwrap()]))));
        drop(pool.reserve([&[prefix]]).unwrap());
    }

    #[test]
    fn test_kernel_page_submission_await_group_failed_readback() {
        let pool = pages();
        let (catalog, contract) = catalog(3, 2);
        for implicit in [false, true] {
            let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();

            // The delayed readback observes the prefix in one request and the first tail in another.
            let completion = ReferenceCompletion::new(Delayed {
                pool: pool.clone(),
                waited: AtomicBool::new(false),
                result: Err("copy failed".into()),
            });
            let pending = pool
                .submit_group(selection, [&[PREFIX, SECOND], &[FIRST]], [], |_, _| Execution::ready(Ok(())))
                .unwrap()
                .then(|()| Execution::pending(Ok(()), completion.clone(), |error| error));

            assert_eq!(pending.is_ready(), Ok(false));
            if implicit {
                drop(pending);
            } else {
                assert_eq!(pending.await_group().unwrap_err(), Arc::<str>::from("copy failed"));
            }
            assert_eq!(completion.is_ready(), Err("copy failed".into()));

            drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST, SECOND]]).unwrap());
        }
    }

    #[test]
    fn test_kernel_page_submission_await() {
        let pool = pages();
        let previous = pool.page(1).unwrap();
        let (pending, completion) = delayed(&pool, Ok(()));
        assert_eq!(completion.is_ready(), Ok(false));

        let (output, update) = pending.r#await().unwrap();
        assert_eq!(completion.is_ready(), Ok(true));
        assert_eq!(pool.page(1), Ok(previous.clone()));
        assert_eq!(pool.reserve([&[FIRST]]).unwrap_err(), KernelPageError::Conflict { page: 1 });
        assert_eq!(update.commit(vec![[output]]), Ok(()));
        assert_eq!(pool.page(1), Ok((1, Arc::new([Array::scalar(9i32).unwrap()]))));
        assert_eq!(previous, (0, Arc::new([Array::scalar(2i32).unwrap()])));
    }

    #[test]
    fn test_kernel_page_submission_await_failures() {
        let pool = pages();
        let (catalog, contract) = catalog(2, 1);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let pending = pool
            .submit(selection, &[PREFIX, FIRST], [], |_, _| Execution::<(), _>::ready(Err("not submitted")))
            .unwrap();
        assert_eq!(pending.r#await().unwrap_err(), "not submitted");

        let (pending, completion) = delayed(&pool, Err("device failed".into()));
        assert_eq!(pending.r#await().unwrap_err(), Arc::<str>::from("device failed"));
        assert_eq!(completion.is_ready(), Err("device failed".into()));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_submission_discard() {
        let pool = pages();
        let previous = pool.page(1).unwrap();
        let (pending, completion) = delayed(&pool, Ok(()));
        assert_eq!(pending.discard(), Ok(()));
        assert_eq!(completion.is_ready(), Ok(true));

        let (pending, _) = delayed(&pool, Err("discard failed".into()));
        assert_eq!(pending.discard(), Err("discard failed".into()));

        let (pending, completion) = delayed(&pool, Ok(()));
        drop(pending);
        assert_eq!(completion.is_ready(), Ok(true));
        assert_eq!(pool.page(1), Ok(previous));
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_bindings() {
        let pool = pages();
        let (_, original) = pool.page(2).unwrap();
        let [update] = pool.reserve([&[SECOND, PREFIX, PREFIX]]).unwrap();
        let [(access, tail), (first, prefix), (second, shared)] = update.bindings() else { panic!() };

        assert_eq!((*access, *first, *second), (SECOND, PREFIX, PREFIX));
        assert!(Arc::ptr_eq(&original, tail));
        assert!(Arc::ptr_eq(prefix, shared));

        let previous = Arc::clone(tail);
        assert_eq!(update.commit(vec![[Array::scalar(7i32).unwrap()]]), Ok(()));
        assert_eq!(previous[0], Array::scalar(3i32).unwrap());
        assert!(!Arc::ptr_eq(&previous, &pool.page(2).unwrap().1));
    }

    #[test]
    fn test_kernel_page_update_commit() {
        let [prefix, first, second, other, left, right] =
            [0i32, 2, 4, 6, 8, 10].map(|value| [Array::scalar(value).unwrap(), Array::scalar(value + 1).unwrap()]);
        let pool = KernelPagePool::new(vec![prefix.clone(), first.clone(), second.clone(), other.clone()]).unwrap();
        let (catalog, contract) = catalog(6, 4);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let pending = pool
            .submit(selection, &[SECOND, PREFIX, FIRST], [], |_, inputs| {
                assert_eq!(inputs, [second, prefix.clone(), first].concat());
                Execution::ready(Ok::<_, ()>(vec![right.clone(), left.clone()]))
            })
            .unwrap();

        let (outputs, update) = pending.r#await().unwrap();
        assert_eq!(update.commit(outputs), Ok(()));
        assert_eq!(pool.page(0), Ok((0, Arc::new(prefix))));
        assert_eq!(pool.page(1), Ok((1, Arc::new(left))));
        assert_eq!(pool.page(2), Ok((1, Arc::new(right))));
        assert_eq!(pool.page(3), Ok((0, Arc::new(other))));

        let stale = KernelPageError::Generation { page: 1, expected: 0, actual: 1 };
        assert_eq!(pool.reserve([&[PREFIX, FIRST]]).unwrap_err(), stale);
        drop(pool.reserve([&[Replace { page: 0, generation: 0 }]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_atomicity() {
        let [first, second, replacement] =
            [0i32, 2, 4].map(|value| [Array::scalar(value).unwrap(), Array::scalar(value + 1).unwrap()]);
        let pool = KernelPagePool::new(vec![first.clone(), second.clone()]).unwrap();
        let accesses = [Replace { page: 0, generation: 0 }, FIRST];
        let [update] = pool.reserve([&accesses]).unwrap();

        assert_eq!(
            update.commit(vec![replacement.clone()]),
            Err(KernelPageError::ReplacementCount { expected: 2, actual: 1 }),
        );

        let [update] = pool.reserve([&accesses]).unwrap();
        let invalid = [Array::scalar(6i32).unwrap(), Array::scalar(7u32).unwrap()];
        let expected = second[1].r#type().into_owned();
        let actual = invalid[1].r#type().into_owned();

        assert_eq!(
            update.commit(vec![replacement, invalid]),
            Err(KernelPageError::ReplacementType { page: 1, index: 1, expected, actual }),
        );
        assert_eq!(pool.page(0), Ok((0, Arc::new(first))));
        assert_eq!(pool.page(1), Ok((0, Arc::new(second))));

        drop(pool.reserve([&accesses]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group() {
        let pool = pages();
        let prefix = Replace { page: 0, generation: 0 };
        let (catalog, contract) = catalog(4, 2);
        let selection = catalog.select(&contract, KernelRequest::new(7, 1)).unwrap();
        let pending = pool
            .submit_group(selection, [&[PREFIX, SECOND], &[PREFIX, FIRST]], [], |_, _| {
                Execution::ready(Ok::<_, ()>([7i32, 8].map(|value| Some(vec![[Array::scalar(value).unwrap()]]))))
            })
            .unwrap();

        let (replacements, updates) = pending.await_group().unwrap();
        assert_eq!(KernelPageUpdate::commit_group(updates, replacements), Ok(()));
        assert_eq!(pool.page(1), Ok((1, Arc::new([Array::scalar(8i32).unwrap()]))));
        assert_eq!(pool.page(2), Ok((1, Arc::new([Array::scalar(7i32).unwrap()]))));

        let first = Replace { page: 1, generation: 1 };
        assert_eq!(
            pool.reserve([&[prefix, first], &[SECOND]]).unwrap_err(),
            KernelPageError::Generation { page: 2, expected: 0, actual: 1 },
        );

        drop(pool.reserve([&[prefix, first, Replace { page: 2, generation: 1 }]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group_cancellation() {
        let pool = pages();
        let (_, tail) = pool.page(1).unwrap();
        let updates = pool.reserve([&[PREFIX, FIRST], &[], &[PREFIX, SECOND]]).unwrap();
        let replacements = [None, None, Some(vec![[Array::scalar(9i32).unwrap()]])];
        assert_eq!(KernelPageUpdate::commit_group(updates, replacements), Ok(()));

        let (generation, current) = pool.page(1).unwrap();
        assert_eq!(generation, 0);
        assert!(Arc::ptr_eq(&current, &tail));
        assert_eq!(pool.page(2), Ok((1, Arc::new([Array::scalar(9i32).unwrap()]))));

        let prefix = Replace { page: 0, generation: 0 };
        let second = Replace { page: 2, generation: 1 };
        let updates = pool.reserve([&[prefix, FIRST], &[second]]).unwrap();
        assert_eq!(KernelPageUpdate::commit_group(updates, [None, None]), Ok(()));
        drop(pool.reserve([&[prefix, FIRST, second]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group_mixed_pools() {
        assert_eq!(KernelPageUpdate::<Array, 1>::commit_group([], []), Err(KernelPageError::EmptyGroup));

        let left = pages();
        let right = pages();
        let [first] = left.reserve([&[FIRST]]).unwrap();
        let [second] = right.reserve([&[FIRST]]).unwrap();
        let replacements = [7i32, 8].map(|value| Some(vec![[Array::scalar(value).unwrap()]]));
        let error = KernelPageUpdate::commit_group([first, second], replacements).unwrap_err();

        assert_eq!(error, KernelPageError::MixedPools { lane: 1 });
        assert_eq!(error.to_string(), "request 1 reserves pages from a different pool");
        drop(left.reserve([&[FIRST]]).unwrap());
        drop(right.reserve([&[FIRST]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group_atomicity() {
        let pool = pages();
        let first = pool.page(1).unwrap();
        let second = pool.page(2).unwrap();
        let valid = Some(vec![[Array::scalar(7i32).unwrap()]]);
        let updates = pool.reserve([&[PREFIX, FIRST], &[PREFIX, SECOND]]).unwrap();

        assert_eq!(
            KernelPageUpdate::commit_group(updates, [valid.clone(), Some(vec![])]),
            Err(KernelPageError::ReplacementCount { expected: 1, actual: 0 }),
        );

        let updates = pool.reserve([&[PREFIX, FIRST], &[PREFIX, SECOND]]).unwrap();
        let invalid = Array::scalar(9u32).unwrap();
        let expected = second.1[0].r#type().into_owned();
        let actual = invalid.r#type().into_owned();

        assert_eq!(
            KernelPageUpdate::commit_group(updates, [valid, Some(vec![[invalid]])]),
            Err(KernelPageError::ReplacementType { page: 2, index: 0, expected, actual }),
        );
        assert_eq!(pool.page(1), Ok(first));
        assert_eq!(pool.page(2), Ok(second));

        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST, SECOND]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group_validation_panic() {
        /// Simulates an executor failing during result validation.
        struct Checked(bool);

        impl Typed for Checked {
            type Type = ArrayType;

            fn r#type(&self) -> Cow<'_, ArrayType> {
                assert!(self.0);
                Cow::Owned(ArrayType::scalar(DataType::I32))
            }
        }

        let pool = KernelPagePool::new(vec![[Checked(true)], [Checked(true)], [Checked(true)]]).unwrap();
        let updates = pool.reserve([&[PREFIX, FIRST], &[PREFIX, SECOND]]).unwrap();
        let result = std::panic::catch_unwind(|| {
            KernelPageUpdate::commit_group(updates, [Some(vec![[Checked(true)]]), Some(vec![[Checked(false)]])])
        });
        assert!(result.is_err());

        drop(pool.reserve([&[Replace { page: 0, generation: 0 }, FIRST, SECOND]]).unwrap());
    }

    #[test]
    fn test_kernel_page_update_commit_group_drops_after_unlock() {
        /// The last handle to each old page observes both new generations and no outstanding reservations.
        struct Observed {
            pool: Weak<KernelPagePool<Observed>>,
            drops: Arc<AtomicUsize>,
        }

        impl Typed for Observed {
            type Type = ArrayType;

            fn r#type(&self) -> Cow<'_, ArrayType> {
                Cow::Owned(ArrayType::scalar(DataType::I32))
            }
        }

        impl Drop for Observed {
            fn drop(&mut self) {
                if let Some(pool) = self.pool.upgrade()
                    && let Ok(slots) = pool.slots.try_lock()
                    && slots.iter().all(|slot| !slot.writer && slot.readers == 0 && slot.generation == 1)
                {
                    self.drops.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new_cyclic(|pool| {
            let pages = (0..2).map(|_| [Observed { pool: pool.clone(), drops: drops.clone() }]).collect();
            KernelPagePool::new(pages).unwrap()
        });
        let updates = pool.reserve([&[Replace { page: 0, generation: 0 }], &[FIRST]]).unwrap();
        let replacements = [(); 2].map(|()| Some(vec![[Observed { pool: Weak::new(), drops: drops.clone() }]]));

        assert_eq!(KernelPageUpdate::commit_group(updates, replacements), Ok(()));
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }
}
