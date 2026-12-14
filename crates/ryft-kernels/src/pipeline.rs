//! Bounded submission of independent requests with reusable host input buffers.
//!
//! Create one [`KernelPipeline`] per input batch signature. Use a request key that identifies a chain of dependent
//! steps. Once the request arrives, the generated batch binder can pack its inputs and enqueue the kernel and a
//! [readback](crate::KernelReadback) without waiting for other keys. The backend orders operations within one
//! submission. Actual overlap between requests depends on the backend and workload.
//!
//! Collect results by key with [`KernelPipeline::try_complete`] or [`KernelPipeline::complete`]. A completed page
//! submission returns the [`KernelPageUpdate`] alongside the output. Commit or reject it before submitting a dependent
//! step. Use the same [`KernelPagePool`](crate::pages::KernelPagePool) for requests that share pages. Different keys
//! alone cannot guarantee independent memory accesses.
//!
//! For short kernels, the device can finish a call while the host is still submitting the next one. Use
//! [`KernelPipeline::dispatcher`] to move independent upload, launch and readback callbacks to scoped workers. The
//! binder still packs the host inputs on the calling thread. Measure the effect on the intended backend. Concurrent
//! dispatch can also increase contention or the time a single request spends in service.
//!
//! # Example
//!
//! These two requests use the same verified program. The interpreter completes synchronously. A device callback can
//! instead enqueue an upload, pass pending arrays into the selected call and chain a readback.
//!
//! ```rust
//! # use std::time::Duration;
//! # use ryft_core::{Array, ArrayType, DataType, Execution, ProgramError};
//! # use ryft_kernels::{KernelCatalog, KernelNumerics, KernelPipeline, KernelProfile, KernelProfileTarget};
//! # use ryft_kernels::{KernelRequest, KernelVariant};
//! # use ryft_macros::kernel;
//! # type Error = Box<dyn std::error::Error>;
//! # #[kernel(crate = "ryft_kernels", batch(input))]
//! # fn square(
//! #     #[input(data_type = I32, rank = 0)] input: &Array,
//! #     #[output(data_type = I32, shape = [])] result: &mut Array,
//! # ) {
//! #     result.store(input.load() * input.load());
//! # }
//! # fn example() -> Result<(), Error> {
//! # let scalar = ArrayType::scalar(DataType::I32);
//! let (definition, binder) = square::specialize(&scalar)?;
//! # let profile = KernelProfile::from_kernel(
//! #     &definition.verify()?, KernelProfileTarget::Interpreter, KernelNumerics::Exact, vec![scalar],
//! # )?;
//! # let mut catalog = KernelCatalog::new(1);
//! # let variant = KernelVariant::new("square", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO)?;
//! # catalog.publish(&profile, variant, definition)?;
//! std::thread::scope(|scope| -> Result<(), Error> {
//!     let mut pipeline = KernelPipeline::new(binder.batch(), 2)?;
//!     let workers = pipeline.dispatcher(scope, 2)?;
//!     let binder = &binder;
//!     for key in [3i32, 5] {
//!         let selected = catalog.select(&profile, KernelRequest::new(1, 1))?;
//!         let input = Array::scalar(key)?;
//!         let accepted = binder.try_dispatch(&mut pipeline, &workers, key, &input, move |packet| {
//!             let input = binder.unpack(&Array::vector(packet.to_vec())?)?;
//!             selected.submit(vec![input], |program, inputs| Execution::ready(program.interpret(inputs, 1)))
//!                 .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
//!         })?;
//!         assert!(accepted);
//!     }
//!     while let Some((key, result)) = pipeline.complete() {
//!         assert_eq!(result?, vec![Array::scalar(key * key)?]);
//!     }
//!     Ok(())
//! })
//! # }
//! # example().unwrap();
//! ```

use std::cell::OnceCell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use ryft_core::{Array, ProgramError};

use crate::inputs::{KernelInputBatch, KernelInputBuffers};
use crate::pages::{KernelPageSubmission, KernelPageUpdate};
use crate::profiles::KernelSubmission;

/// A single outstanding request in a [`KernelPipeline`]. Both ordinary and paged kernel submissions cover the producer
/// and all dependent work, including transfers queued with [`KernelSubmission::then`].
pub trait KernelPending {
    /// Completed result, including the publication rights of a paged submission.
    type Output;

    /// Failure reported by the submission.
    type Error;

    /// Checks completion without waiting. Return `Ok(false)` until the entire submission is terminal.
    ///
    /// # Errors
    ///
    /// A terminal failure also signals readiness. After either terminal outcome [`Self::await`] must return without
    /// blocking and report the definitive result, including any earlier error.
    fn is_ready(&self) -> Result<bool, Self::Error>;

    /// Drains all work, retaining the resources it requires through completion.
    ///
    /// # Errors
    ///
    /// Returns the submission failure once the whole request has drained.
    fn r#await(self) -> Result<Self::Output, Self::Error>;
}

impl<P, T, E> KernelPending for KernelSubmission<P, T, E> {
    type Output = T;
    type Error = E;

    #[inline]
    fn is_ready(&self) -> Result<bool, E> {
        self.is_ready()
    }

    #[inline]
    fn r#await(self) -> Result<T, E> {
        self.r#await()
    }
}

impl<'o, V, const N: usize, P, T, E> KernelPending for KernelPageSubmission<'o, V, N, P, T, E> {
    type Output = (T, KernelPageUpdate<'o, V, N>);
    type Error = E;

    #[inline]
    fn is_ready(&self) -> Result<bool, E> {
        self.is_ready()
    }

    #[inline]
    fn r#await(self) -> Result<Self::Output, E> {
        self.r#await()
    }
}

/// A fixed number of upload slots and outstanding submissions. Keys must be unique among outstanding requests.
/// A key becomes available when its result is collected or cancelled. A packet becomes writable independently,
/// once the transport releases all its handles.
///
/// Dropping the pipeline waits for outstanding work and discards results and errors. Call [`Self::complete`]
/// until it returns [`None`] to observe every outcome.
pub struct KernelPipeline<K, S: KernelPending> {
    /// The logical limit is independent of the allocator's queue capacity.
    capacity: usize,

    /// Staging storage shared with asynchronous uploads.
    buffers: KernelInputBuffers,

    /// Submission order breaks ties between ready requests.
    pending: VecDeque<(K, S)>,
}

impl<K: Eq, S: KernelPending> KernelPipeline<K, S> {
    /// Allocates `capacity` reusable packets for `batch`.
    ///
    /// # Errors
    ///
    /// Rejects invalid capacity or packet sizes as in [`KernelInputBuffers::new`] and an unrepresentable queue.
    pub fn new(batch: &KernelInputBatch, capacity: usize) -> Result<Self, ProgramError> {
        let buffers = KernelInputBuffers::new(batch, capacity)?;
        let mut pending = VecDeque::new();
        pending.try_reserve_exact(capacity).map_err(|_| ProgramError::InvalidArgument {
            message: "cannot allocate the requested kernel pipeline capacity".to_string(),
        })?;
        Ok(Self { capacity, buffers, pending })
    }

    /// Returns the maximum number of outstanding submissions.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Counts submissions whose outcomes have yet to be collected, including ready results.
    #[inline]
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Returns whether all outcomes have been collected or cancelled. A transport can still retain a packet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Admits one request without waiting for capacity. A generated batch binder supplies inputs in the order specified
    /// by `batch(...)`. The callback runs only after a packet has been filled. Give the transport ownership of that
    /// packet until its last read. Return a submission covering all enqueued work.
    ///
    /// Returns `Ok(false)` before validation if the pipeline is full or the key is outstanding. Otherwise, validates
    /// the batch and inputs and returns `Ok(false)` if the transport still retains all packets. In these cases `submit`
    /// never runs. Keep retryable resources outside the closure until it runs. Collect a completion or wait for the
    /// transport to release a packet before retrying.
    ///
    /// # Errors
    ///
    /// Once the key and queue slot are available, propagates [`KernelInputBatch::try_pack`] and callback failures
    /// without occupying a queue position. The callback must drain any work it submits before returning an error.
    #[inline]
    pub fn try_submit<E: From<ProgramError>>(
        &mut self,
        batch: &KernelInputBatch,
        key: K,
        inputs: &[&Array],
        submit: impl FnOnce(Arc<[u8]>) -> Result<S, E>,
    ) -> Result<bool, E> {
        self.try_enqueue(batch, key, inputs, |packet| submit(packet).map(Some))
    }

    /// Collects the oldest ready request without waiting, even if an earlier submission is pending. Returns [`None`]
    /// when no result is available. Failures retain the key of the failed request.
    #[inline]
    pub fn try_complete(&mut self) -> Option<(K, Result<S::Output, S::Error>)> {
        let index = self.pending.iter().position(|(_, request)| !matches!(request.is_ready(), Ok(false)))?;
        let (key, request) = self.pending.remove(index).unwrap();
        Some((key, request.r#await()))
    }

    /// Collects a ready request as in [`Self::try_complete`]. If none is ready, waits for the oldest submission.
    /// Returns [`None`] only when the pipeline is empty. A failed request leaves other submissions intact.
    #[inline]
    pub fn complete(&mut self) -> Option<(K, Result<S::Output, S::Error>)> {
        self.try_complete()
            .or_else(|| self.pending.pop_front().map(|(key, request)| (key, request.r#await())))
    }

    /// Drains only the named submission and discards the output and any publication rights. Returns [`None`]
    /// if the key is absent.
    ///
    /// # Errors
    ///
    /// Returns the drained submission's failure, if any.
    pub fn cancel(&mut self, key: &K) -> Option<Result<(), S::Error>> {
        let index = self.pending.iter().position(|(other, _)| other == key)?;
        let (_key, request) = self.pending.remove(index).unwrap();
        Some(request.r#await().map(drop))
    }

    /// Checks key and capacity before packing. Only a successful handoff consumes a queue entry.
    fn try_enqueue<E: From<ProgramError>>(
        &mut self,
        batch: &KernelInputBatch,
        key: K,
        inputs: &[&Array],
        enqueue: impl FnOnce(Arc<[u8]>) -> Result<Option<S>, E>,
    ) -> Result<bool, E> {
        if self.len() == self.capacity || self.pending.iter().any(|(other, _)| *other == key) {
            return Ok(false);
        }
        let Some(packet) = batch.try_pack(&mut self.buffers, inputs)? else {
            return Ok(false);
        };
        let Some(submission) = enqueue(packet)? else { return Ok(false) };
        self.pending.push_back((key, submission));
        Ok(true)
    }
}

impl<K: Eq, S: KernelPending> KernelPipeline<K, KernelDispatch<S>>
where
    S::Error: From<ProgramError>,
{
    /// Starts a reusable set of scoped host workers to enqueue independent kernels. The waiting queue holds up to
    /// [`Self::capacity`] callbacks even if fewer threads execute them. Use zero workers for inline dispatch with the
    /// same completion contract.
    ///
    /// The workers stop when the dispatcher is dropped and the queue drains. The enclosing [`thread::scope`] joins them
    /// and propagates worker panics. Create the pipeline and dispatcher inside that scope. Place borrowed resources
    /// such as a shared page pool outside it.
    ///
    /// # Errors
    ///
    /// Returns an error if the worker count exceeds the pipeline capacity or a thread cannot be started.
    pub fn dispatcher<'t>(
        &self,
        scope: &'t thread::Scope<'t, '_>,
        workers: usize,
    ) -> Result<KernelDispatcher<'t>, ProgramError> {
        if workers == 0 {
            return Ok(KernelDispatcher { jobs: None });
        }

        if workers > self.capacity {
            return Err(ProgramError::InvalidArgument {
                message: "kernel worker count exceeds pipeline capacity".to_string(),
            });
        }

        let (jobs, receiver) = mpsc::sync_channel::<Job<'t>>(self.capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        for _ in 0..workers {
            let receiver = Arc::clone(&receiver);
            thread::Builder::new()
                .spawn_scoped(scope, move || {
                    loop {
                        // Release the receiver before running the callback so concurrent submissions can progress.
                        let next = receiver.lock().expect("kernel dispatch queue poisoned").recv();
                        let Ok(job) = next else { break };
                        job();
                    }
                })
                .map_err(|error| ProgramError::InvalidArgument {
                    message: format!("could not start a kernel dispatch worker ({error})"),
                })?;
        }

        Ok(KernelDispatcher { jobs: Some(jobs) })
    }

    /// Packs the inputs on this thread and hands the packet to a [`KernelDispatcher`]. As with [`Self::try_submit`],
    /// an unavailable slot or outstanding key returns `Ok(false)` without invoking the callback. A shared dispatcher
    /// can also have a full waiting queue. Rejection drops the closure and its captures. Reserve retryable resources
    /// inside the callback.
    ///
    /// Callbacks can start in any order. Bind the intended program generation and use independent inputs or explicit
    /// reservations. A callback must drain any work it has enqueued before returning an error. Both callback and device
    /// failures are delivered by key, including when using zero workers.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid inputs or a disconnected dispatcher. No work was accepted in either case.
    pub fn try_dispatch<'t>(
        &mut self,
        dispatcher: &KernelDispatcher<'t>,
        batch: &KernelInputBatch,
        key: K,
        inputs: &[&Array],
        submit: impl 't + Send + FnOnce(Arc<[u8]>) -> Result<S, S::Error>,
    ) -> Result<bool, ProgramError>
    where
        S: 't + Send,
        S::Error: 't + Send,
    {
        self.try_enqueue(batch, key, inputs, |packet| {
            let Some(jobs) = &dispatcher.jobs else {
                return Ok(Some(KernelDispatch { receiver: None, result: OnceCell::from(submit(packet)) }));
            };
            let (sender, receiver) = mpsc::channel();
            let job = Box::new(move || drop(sender.send(submit(packet))));
            match jobs.try_send(job) {
                Ok(()) => Ok(Some(KernelDispatch { receiver: Some(receiver), result: OnceCell::new() })),
                Err(mpsc::TrySendError::Full(_)) => Ok(None),
                Err(mpsc::TrySendError::Disconnected(_)) => Err(dispatch_failure()),
            }
        })
    }
}

impl<K, S: KernelPending> Drop for KernelPipeline<K, S> {
    fn drop(&mut self) {
        // Keep even the key alive through completion. It can own request-specific resources.
        for (_key, request) in self.pending.drain(..) {
            drop(request.r#await());
        }
    }
}

/// Scoped host workers for [`KernelPipeline::try_dispatch`]. Each worker returns to the queue as soon as it obtains the
/// pending device submission. The pipeline owns completion, cancellation and final drain.
pub struct KernelDispatcher<'t> {
    /// No channel is needed for inline dispatch.
    jobs: Option<mpsc::SyncSender<Job<'t>>>,
}

/// A pipeline entry that covers host dispatch and the resulting device submission. The pipeline drains both stages even
/// on cancellation. A queued cancellation still runs the callback and discards its results.
pub struct KernelDispatch<S: KernelPending> {
    /// Absent for inline dispatch and after collection.
    receiver: Option<mpsc::Receiver<Result<S, S::Error>>>,

    /// Polling must keep the submission until its final wait, including when the callback failed.
    result: OnceCell<Result<S, S::Error>>,
}

impl<S: KernelPending> KernelDispatch<S> {
    /// Collects a submission once, waiting for the worker only if polling has not obtained it already.
    fn take(&mut self) -> Option<Result<S, S::Error>> {
        let receiver = self.receiver.take();
        self.result.take().or_else(|| receiver?.recv().ok())
    }
}

impl<S: KernelPending> KernelPending for KernelDispatch<S>
where
    S::Error: From<ProgramError>,
{
    type Output = S::Output;
    type Error = S::Error;

    fn is_ready(&self) -> Result<bool, Self::Error> {
        if self.result.get().is_none() {
            match self.receiver.as_ref().unwrap().try_recv() {
                Ok(result) => {
                    assert!(self.result.set(result).is_ok());
                }
                Err(mpsc::TryRecvError::Empty) => return Ok(false),
                Err(mpsc::TryRecvError::Disconnected) => return Err(dispatch_failure().into()),
            }
        }
        match self.result.get().unwrap() {
            Ok(submission) => submission.is_ready(),
            Err(_) => {
                // The callback error belongs to the final wait and need not be cloneable.
                Ok(true)
            }
        }
    }

    fn r#await(mut self) -> Result<Self::Output, Self::Error> {
        self.take().ok_or_else(dispatch_failure)??.r#await()
    }
}

impl<S: KernelPending> Drop for KernelDispatch<S> {
    fn drop(&mut self) {
        if let Some(Ok(submission)) = self.take() {
            drop(submission.r#await());
        }
    }
}

/// One host callback that can borrow resources for the duration of the thread scope.
type Job<'t> = Box<dyn 't + Send + FnOnce()>;

/// A worker exited without receiving a callback or returning its submission.
fn dispatch_failure() -> ProgramError {
    ProgramError::InvalidArgument { message: "kernel dispatch worker disconnected".to_string() }
}

#[cfg(test)]
mod tests {
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, Execution, ReferenceCompletion, ReferenceCompletionBackend};

    use crate::pages::{KernelPageAccess, KernelPagePool};
    use crate::profiles::{
        KernelCatalog, KernelNumerics, KernelProfile, KernelProfileTarget, KernelRequest, KernelVariant,
    };

    use super::*;

    type Submission = KernelSubmission<(), u8, Arc<str>>;
    type Pipeline = KernelPipeline<usize, Submission>;

    /// A pending backend completes on the first wait. An optional owner must survive that wait.
    #[derive(Default)]
    struct Delayed {
        waited: AtomicBool,
        owner: Option<Weak<u8>>,
    }

    impl ReferenceCompletionBackend for Delayed {
        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(self.waited.load(Ordering::SeqCst))
        }

        fn r#await(&self) -> Result<(), Arc<str>> {
            if let Some(owner) = &self.owner
                && !self.waited.load(Ordering::SeqCst)
            {
                assert!(owner.upgrade().is_some());
            }
            self.waited.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    /// The packet contains a single byte so that each result identifies the input that reached the backend.
    fn batch() -> (KernelInputBatch, Array) {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8)]).unwrap();
        (batch, Array::scalar(7u8).unwrap())
    }

    /// Selects the same scalar signature with or without additional page inputs.
    fn catalog(inputs: usize) -> (KernelCatalog<()>, KernelProfile) {
        let scalar = ArrayType::scalar(DataType::U8);
        let profile = KernelProfile::new(
            "step",
            KernelProfileTarget::Interpreter,
            KernelNumerics::Exact,
            vec![scalar.clone(); inputs],
            vec![scalar],
        )
        .unwrap();
        let variant = KernelVariant::new("step", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO).unwrap();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&profile, variant, ()).unwrap();
        (catalog, profile)
    }

    /// Returns a real submission whose lifetime is independent of the catalog.
    fn submit(packet: Arc<[u8]>, completion: ReferenceCompletion) -> Result<Submission, ProgramError> {
        let (catalog, profile) = catalog(1);
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let input = Array::scalar(packet[0])?;
        Ok(selection
            .submit(vec![input], |_, _| Execution::pending(Ok(packet[0]), completion, |error| error))
            .unwrap())
    }

    /// Synchronously finishes reading the packet.
    fn ready(packet: Arc<[u8]>) -> Result<Submission, ProgramError> {
        submit(packet, ReferenceCompletion::ready(Ok(())))
    }

    type Dispatched = KernelPipeline<usize, KernelDispatch<KernelSubmission<(), u8, ProgramError>>>;

    /// The host stage returns the selected submission without waiting for the delayed completion.
    fn dispatch(
        packet: Arc<[u8]>,
        completion: ReferenceCompletion,
    ) -> Result<KernelSubmission<(), u8, ProgramError>, ProgramError> {
        let (catalog, profile) = catalog(1);
        let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
        let input = Array::scalar(packet[0])?;
        Ok(selection
            .submit(vec![input], |_, _| {
                Execution::pending(Ok(packet[0]), completion, |error| ProgramError::MalformedProgram(error.to_string()))
            })
            .unwrap())
    }

    #[test]
    fn test_kernel_pipeline_new() {
        let (batch, _) = batch();
        assert!(matches!(
            Pipeline::new(&batch, 0),
            Err(ProgramError::InvalidArgument { message })
                if message == "kernel input buffer capacity must be positive",
        ));
        assert!(matches!(
            Pipeline::new(&batch, usize::MAX),
            Err(ProgramError::InvalidArgument { message })
                if message == "kernel input buffer capacity exceeds the host allocation limit",
        ));
    }

    #[test]
    fn test_kernel_pipeline_capacity() {
        let (batch, _) = batch();
        assert_eq!(Pipeline::new(&batch, 3).unwrap().capacity(), 3);
    }

    #[test]
    fn test_kernel_pipeline_len() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 2).unwrap();
        assert_eq!(pipeline.len(), 0);
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
        assert_eq!(pipeline.len(), 1);
        assert_eq!(pipeline.try_complete(), Some((1, Ok(7))));
        assert_eq!(pipeline.len(), 0);
    }

    #[test]
    fn test_kernel_pipeline_is_empty() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 1).unwrap();
        assert!(pipeline.is_empty());
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
        assert!(!pipeline.is_empty());
        assert_eq!(pipeline.cancel(&1), Some(Ok(())));
        assert!(pipeline.is_empty());
    }

    #[test]
    fn test_kernel_pipeline_try_submit() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 2).unwrap();
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
        // Invalid inputs distinguish queue admission from packing, even when the backend already finished.
        assert_eq!(pipeline.try_submit::<ProgramError>(&batch, 1, &[], |_| panic!("duplicate key")), Ok(false));
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], ready), Ok(true));
        assert_eq!(pipeline.try_submit::<ProgramError>(&batch, 3, &[], |_| panic!("full queue")), Ok(false));
        assert_eq!(pipeline.complete(), Some((1, Ok(7))));
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
        assert_eq!(pipeline.complete(), Some((2, Ok(7))));
        assert_eq!(pipeline.complete(), Some((1, Ok(7))));
    }

    #[test]
    fn test_kernel_pipeline_try_submit_failures() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 1).unwrap();
        assert_eq!(
            pipeline.try_submit::<ProgramError>(&batch, 1, &[], |_| panic!("missing input")),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );
        let error = ProgramError::InvalidArgument { message: "upload failed".into() };
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |_| Err(error.clone())), Err(error));
        assert!(pipeline.is_empty());
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
    }

    #[test]
    fn test_kernel_pipeline_try_submit_retained_packet() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 1).unwrap();
        let mut retained = None;
        let accepted = pipeline.try_submit(&batch, 1, &[&input], |packet| {
            retained = Some(Arc::clone(&packet));
            ready(packet)
        });
        assert_eq!(accepted, Ok(true));
        assert_eq!(pipeline.complete(), Some((1, Ok(7))));
        let next = Array::scalar(9u8).unwrap();
        assert_eq!(
            pipeline.try_submit::<ProgramError>(&batch, 1, &[], |_| panic!("missing input")),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );
        assert_eq!(
            pipeline.try_submit::<ProgramError>(&batch, 1, &[&next], |_| panic!("packet still in use")),
            Ok(false),
        );
        let retained = retained.unwrap();
        assert_eq!(&*retained, &[7]);
        let address = retained.as_ptr();
        drop(retained);
        let accepted = pipeline.try_submit(&batch, 1, &[&next], |packet| {
            assert_eq!(packet.as_ptr(), address);
            ready(packet)
        });
        assert_eq!(accepted, Ok(true));
        assert_eq!(pipeline.complete(), Some((1, Ok(9))));
    }

    #[test]
    fn test_kernel_pipeline_try_complete() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 3).unwrap();
        let first = ReferenceCompletion::new(Delayed::default());
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |packet| submit(packet, first.clone())), Ok(true));
        assert_eq!(pipeline.try_complete(), None);
        let failure = ReferenceCompletion::ready(Err("device failed".into()));
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], |packet| submit(packet, failure)), Ok(true));
        let next = Array::scalar(8u8).unwrap();
        assert_eq!(pipeline.try_submit(&batch, 3, &[&next], ready), Ok(true));
        assert_eq!(pipeline.try_complete(), Some((2, Err("device failed".into()))));
        assert_eq!(pipeline.try_complete(), Some((3, Ok(8))));
        assert_eq!(first.is_ready(), Ok(false));
        first.r#await().unwrap();
        assert_eq!(pipeline.try_complete(), Some((1, Ok(7))));
        assert_eq!(pipeline.try_complete(), None);
    }

    #[test]
    fn test_kernel_pipeline_complete() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 3).unwrap();
        let [first, second] = [(); 2].map(|()| ReferenceCompletion::new(Delayed::default()));
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |packet| submit(packet, first.clone())), Ok(true));
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], |packet| submit(packet, second.clone())), Ok(true));
        assert_eq!(pipeline.try_submit(&batch, 3, &[&input], ready), Ok(true));
        assert_eq!(pipeline.complete(), Some((3, Ok(7))));
        assert_eq!(first.is_ready(), Ok(false));
        assert_eq!(pipeline.complete(), Some((1, Ok(7))));
        assert_eq!(first.is_ready(), Ok(true));
        assert_eq!(second.is_ready(), Ok(false));
        assert_eq!(pipeline.complete(), Some((2, Ok(7))));
        assert_eq!(pipeline.complete(), None);
    }

    #[test]
    fn test_kernel_pipeline_cancel() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 2).unwrap();
        let pending = ReferenceCompletion::new(Delayed::default());
        let failed = ReferenceCompletion::ready(Err("copy failed".into()));
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |packet| submit(packet, pending.clone())), Ok(true));
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], |packet| submit(packet, failed)), Ok(true));
        assert_eq!(pipeline.cancel(&2), Some(Err("copy failed".into())));
        assert_eq!(pipeline.cancel(&2), None);
        assert_eq!(pending.is_ready(), Ok(false));
        assert_eq!(pipeline.cancel(&1), Some(Ok(())));
        assert_eq!(pending.is_ready(), Ok(true));
        assert_eq!(pipeline.complete(), None);
    }

    #[test]
    fn test_kernel_pipeline_drop() {
        let (batch, input) = batch();
        let mut pipeline = KernelPipeline::new(&batch, 2).unwrap();
        let failed = ReferenceCompletion::ready(Err("first failed".into()));
        assert_eq!(pipeline.try_submit(&batch, Arc::new(1u8), &[&input], |packet| submit(packet, failed)), Ok(true));
        let key = Arc::new(2u8);
        let owner = Arc::downgrade(&key);
        let pending = ReferenceCompletion::new(Delayed { waited: AtomicBool::new(false), owner: Some(owner.clone()) });
        let accepted = pipeline.try_submit(&batch, key, &[&input], |packet| submit(packet, pending.clone()));
        assert_eq!(accepted, Ok(true));
        assert_eq!(pending.is_ready(), Ok(false));
        drop(pipeline);
        assert_eq!(pending.is_ready(), Ok(true));
        assert!(owner.upgrade().is_none());
    }

    #[test]
    fn test_kernel_pipeline_page_reservations() {
        let (batch, input) = batch();
        let pool = KernelPagePool::new((1u8..=3).map(|value| [Array::scalar(value).unwrap()]).collect()).unwrap();
        let (catalog, profile) = catalog(3);
        let write = |page, packet: Arc<[u8]>, completion| {
            let selection = catalog.select(&profile, KernelRequest::new(1, 1)).unwrap();
            let accesses =
                [KernelPageAccess::Read { page: 0, generation: 0 }, KernelPageAccess::Replace { page, generation: 0 }];
            pool.submit(selection, &accesses, vec![Array::scalar(packet[0])?], |_, mut inputs| {
                Execution::pending(Ok(inputs.pop().unwrap()), completion, |error| error)
            })
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
        };
        let mut pipeline = KernelPipeline::new(&batch, 2).unwrap();
        let first = ReferenceCompletion::new(Delayed::default());
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |packet| write(1, packet, first.clone())), Ok(true));
        let second = ReferenceCompletion::ready(Ok(()));
        assert_eq!(
            pipeline.try_submit(&batch, 2, &[&input], |packet| write(1, packet, second.clone())),
            Err(ProgramError::InvalidArgument { message: "page 1 has a conflicting reservation".into() }),
        );
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], |packet| write(2, packet, second)), Ok(true));
        let (key, output) = pipeline.try_complete().unwrap();
        assert_eq!(key, 2);
        let (replacement, update) = output.unwrap();
        assert_eq!(update.commit(vec![[replacement]]), Ok(()));
        assert_eq!(first.is_ready(), Ok(false));
        assert_eq!(pipeline.cancel(&1), Some(Ok(())));
        assert_eq!(first.is_ready(), Ok(true));
        // Cancellation releases both the key and its tail at the original generation.
        let retry = ReferenceCompletion::ready(Ok(()));
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], |packet| write(1, packet, retry)), Ok(true));
        drop(pipeline);
        assert_eq!(pool.page(0), Ok((0, Arc::new([Array::scalar(1u8).unwrap()]))));
        assert_eq!(pool.page(1), Ok((0, Arc::new([Array::scalar(2u8).unwrap()]))));
        assert_eq!(pool.page(2), Ok((1, Arc::new([input]))));
    }

    #[test]
    fn test_kernel_pipeline_dispatcher() {
        let (batch, input) = batch();
        let error = ProgramError::MalformedProgram("upload failed".into());
        thread::scope(|scope| {
            let mut pipeline = Dispatched::new(&batch, 1).unwrap();
            assert!(matches!(pipeline.dispatcher(scope, 2), Err(ProgramError::InvalidArgument { message })
                if message == "kernel worker count exceeds pipeline capacity"));
            let inline = pipeline.dispatcher(scope, 0).unwrap();
            let caller = thread::current().id();
            let enqueue = move |packet| {
                assert_eq!(thread::current().id(), caller);
                dispatch(packet, ReferenceCompletion::ready(Ok(())))
            };
            assert_eq!(pipeline.try_dispatch(&inline, &batch, 1, &[&input], enqueue), Ok(true));
            assert_eq!(pipeline.try_complete(), Some((1, Ok(7))));
            assert_eq!(pipeline.try_dispatch(&inline, &batch, 2, &[&input], |_| Err(error.clone())), Ok(true));
            assert_eq!(pipeline.try_complete(), Some((2, Err(error.clone()))));
        });
    }

    #[test]
    fn test_kernel_pipeline_try_dispatch() {
        let (batch, input) = batch();
        let other = Array::scalar(9u8).unwrap();
        let timeout = Duration::from_secs(10);
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        thread::scope(|scope| {
            let mut pipeline = Dispatched::new(&batch, 2).unwrap();
            let workers = pipeline.dispatcher(scope, 2).unwrap();
            let first = move |packet| {
                started.send(()).unwrap();
                held.recv_timeout(timeout).unwrap();
                dispatch(packet, ReferenceCompletion::ready(Ok(())))
            };
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 1, &[&input], first), Ok(true));
            running.recv_timeout(timeout).unwrap();
            assert_eq!(pipeline.try_complete(), None);
            let second = |packet| dispatch(packet, ReferenceCompletion::ready(Ok(())));
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 2, &[&other], second), Ok(true));
            // The receiver lock must be released before entering a callback. Otherwise the second
            // submission cannot pass the first, even with two workers.
            let start = std::time::Instant::now();
            let finished = loop {
                if let Some(result) = pipeline.try_complete() {
                    break result;
                }
                assert!(start.elapsed() < timeout);
                thread::yield_now();
            };
            assert_eq!(finished, (2, Ok(9)));
            release.send(()).unwrap();
            assert_eq!(pipeline.complete(), Some((1, Ok(7))));
        });
    }

    #[test]
    fn test_kernel_pipeline_try_dispatch_backpressure() {
        let (batch, input) = batch();
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        thread::scope(|scope| {
            let mut pipeline = Dispatched::new(&batch, 3).unwrap();
            let mut other = Dispatched::new(&batch, 2).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let first = move |packet| {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(10)).unwrap();
                dispatch(packet, ReferenceCompletion::ready(Ok(())))
            };
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 0, &[&input], first), Ok(true));
            running.recv_timeout(Duration::from_secs(10)).unwrap();
            let enqueue = |packet| dispatch(packet, ReferenceCompletion::ready(Ok(())));
            for key in 1..3 {
                assert_eq!(pipeline.try_dispatch(&workers, &batch, key, &[&input], enqueue), Ok(true));
            }
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 3, &[], |_| panic!()), Ok(false));
            assert_eq!(other.try_dispatch(&workers, &batch, 3, &[&input], enqueue), Ok(true));
            assert_eq!(other.try_dispatch(&workers, &batch, 4, &[&input], |_| panic!()), Ok(false));
            assert_eq!(other.len(), 1);
            release.send(()).unwrap();
            assert_eq!(other.complete(), Some((3, Ok(7))));
            assert_eq!(other.try_dispatch(&workers, &batch, 4, &[&input], enqueue), Ok(true));
            drop(workers);
            assert_eq!(other.complete(), Some((4, Ok(7))));
            for key in 0..3 {
                assert_eq!(pipeline.cancel(&key), Some(Ok(())));
            }
        });
    }

    #[test]
    fn test_kernel_pipeline_try_dispatch_drain() {
        let (batch, input) = batch();
        let pending = ReferenceCompletion::new(Delayed::default());
        let cancelled = ReferenceCompletion::new(Delayed::default());
        thread::scope(|scope| {
            let mut pipeline = Dispatched::new(&batch, 3).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let enqueue = |packet| dispatch(packet, pending.clone());
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 1, &[&input], enqueue), Ok(true));
            let failed = |packet| dispatch(packet, ReferenceCompletion::ready(Err("copy failed".into())));
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 2, &[&input], failed), Ok(true));
            let last = |packet| dispatch(packet, cancelled.clone());
            assert_eq!(pipeline.try_dispatch(&workers, &batch, 3, &[&input], last), Ok(true));
            // With one worker, draining the last key also establishes the return of the two earlier callbacks.
            assert_eq!(pipeline.cancel(&3), Some(Ok(())));
            assert_eq!(cancelled.is_ready(), Ok(true));
            assert_eq!(pipeline.try_complete(), Some((2, Err(ProgramError::MalformedProgram("copy failed".into())))));
            assert_eq!(pipeline.try_complete(), None);
            assert_eq!(pending.is_ready(), Ok(false));
            drop(pipeline);
            assert_eq!(pending.is_ready(), Ok(true));
        });
    }

    #[test]
    fn test_kernel_pipeline_try_dispatch_worker_panic() {
        let (batch, input) = batch();
        let (sender, receiver) = mpsc::channel();
        let result = std::panic::catch_unwind(|| {
            thread::scope(|scope| {
                let mut pipeline = Dispatched::new(&batch, 1).unwrap();
                let workers = pipeline.dispatcher(scope, 1).unwrap();
                let accepted = pipeline.try_dispatch(&workers, &batch, 1, &[&input], |_| panic!("worker failed"));
                assert_eq!(accepted, Ok(true));
                sender.send(pipeline.complete()).unwrap();
            });
        });
        assert!(result.is_err());
        assert_eq!(receiver.try_recv(), Ok(Some((1, Err(dispatch_failure())))));
    }
}
