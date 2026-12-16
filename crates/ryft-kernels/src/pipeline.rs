//! Bounded submission of independent requests with resident inputs or reusable host input buffers.
//!
//! When inputs are already on the device, use [`KernelPipeline::resident`] and [`KernelPipeline::try_submit_resident`].
//! Submit independent calls up to the capacity, collect one result and refill the free slot. Drain the remaining
//! results with [`KernelPipeline::complete`]. Increasing the capacity can improve throughput at the cost of latency.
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
//! For repeated dispatch, [prepare](KernelPipeline::prepared) the pipeline to allocate a result channel for each slot
//! once. Validate each arrived request with the batch binder's `prepare_inputs`, then use
//! [`KernelPipeline::try_prepare`] and [`KernelPacket::try_dispatch`] to separate packing from handoff. Keep the
//! borrowed inputs for another attempt if the queue is full.
//!
//! # Example
//!
//! These two requests use the same verified program. The interpreter completes synchronously. A device callback can
//! instead enqueue an upload, pass pending arrays into the selected call and chain a readback.
//!
//! ```rust
//! # use std::time::Duration;
//! #
//! # use ryft_core::{Array, ArrayType, DataType, Execution, ProgramError};
//! # use ryft_kernels::{KernelCatalog, KernelContract, KernelEnvironment, KernelNumerics, KernelPipeline};
//! # use ryft_kernels::{KernelRequest, KernelVariant};
//! # use ryft_macros::kernel;
//! #
//! # type Error = Box<dyn std::error::Error>;
//! #
//! # #[kernel(crate = "ryft_kernels", batch(input))]
//! # fn square(
//! #     #[input(data_type = I32, rank = 0)] input: &Array,
//! #     #[output(data_type = I32, shape = [])] result: &mut Array,
//! # ) {
//! #     result.store(input.load() * input.load());
//! # }
//! #
//! # fn example() -> Result<(), Error> {
//! # let scalar = ArrayType::scalar(DataType::I32);
//! let (definition, binder) = square::specialize(&scalar)?;
//! # let contract = KernelContract::from_kernel(
//! #     &definition.verify()?, 1, KernelEnvironment::Interpreter, KernelNumerics::Exact, vec![scalar],
//! # )?;
//! # let mut catalog = KernelCatalog::new(1);
//! # let variant = KernelVariant::new("square", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO)?;
//! # catalog.publish(&contract, variant, definition)?;
//! std::thread::scope(|scope| -> Result<(), Error> {
//!     let mut pipeline = KernelPipeline::new(binder.batch(), 2)?;
//!     let workers = pipeline.dispatcher(scope, 2)?;
//!     let binder = &binder;
//!     for key in [3i32, 5] {
//!         let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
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
use std::time::{Duration, Instant};

use ryft_core::{Array, Execution, ProgramError};

use crate::contracts::KernelSubmission;
use crate::inputs::{KernelInputBatch, KernelInputBuffers, KernelPreparedInputs};
use crate::pages::{KernelPageSubmission, KernelPageUpdate};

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
    /// A terminal failure also signals readiness. After either terminal outcome [`Self::r#await`](<Self::await>) must
    /// return without blocking and report the definitive result, including any earlier error.
    fn is_ready(&self) -> Result<bool, Self::Error>;

    /// Drains all work, retaining the resources it requires through completion.
    ///
    /// # Errors
    ///
    /// Returns the submission failure once the whole request has drained.
    fn r#await(self) -> Result<Self::Output, Self::Error>;

    /// Drains this submission without publishing the result. The default discards the returned output and any
    /// publication rights it owns. Backends that publish into resident storage during [`Self::r#await`](<Self::await>)
    /// must override this method to keep those writes inaccessible.
    ///
    /// # Errors
    ///
    /// Returns execution failures after draining the submission.
    fn cancel(self) -> Result<(), Self::Error>
    where
        Self: Sized,
    {
        self.r#await().map(drop)
    }

    /// Waits for this submission, polling for up to `budget` before blocking. Between unsuccessful polls the calling
    /// thread yields to other runnable threads. On an idle core it can still use the entire core during that interval.
    /// Use this for short calls where waking the caller adds measurable latency.
    ///
    /// The budget limits polling only. A scheduler delay or a single poll can exceed it. A zero budget calls
    /// [`Self::r#await`](<Self::await>) directly. Every path drains the submission, including after a poll fails.
    ///
    /// # Errors
    ///
    /// Returns the same result and errors as [`Self::r#await`](<Self::await>), including output reconstruction failures.
    #[inline]
    fn await_with_polling(self, budget: Duration) -> Result<Self::Output, Self::Error>
    where
        Self: Sized,
    {
        poll_for(budget, || (!matches!(self.is_ready(), Ok(false))).then_some(()));
        self.r#await()
    }
}

impl<T, E> KernelPending for Execution<T, E> {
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

/// A fixed limit on outstanding submissions, optionally with upload slots. Each outstanding request has a unique
/// key that becomes available when its result is collected or cancelled. A packet becomes writable independently,
/// once the transport releases all its handles.
///
/// Dropping the pipeline waits for outstanding work and discards results and errors. Call [`Self::complete`] until it
/// returns [`None`] to observe every outcome.
pub struct KernelPipeline<K, S: KernelPending> {
    /// The logical limit is independent of the allocator's queue capacity.
    capacity: usize,

    /// Staging storage shared with asynchronous uploads, absent for a resident pipeline.
    buffers: Option<KernelInputBuffers>,

    /// Submission order breaks ties between ready requests.
    pending: VecDeque<(K, Request<S>)>,

    /// A prepared pipeline owns a fixed set of return channels independent of the lifetime of the upload slots.
    slots: Vec<DispatchSlot<S>>,
}

impl<K: Eq, S: KernelPending> KernelPipeline<K, S> {
    /// Allocates `capacity` reusable packets for `batch`.
    ///
    /// # Errors
    ///
    /// Rejects invalid capacity or packet sizes as in [`KernelInputBuffers::new`] and an unrepresentable queue.
    pub fn new(batch: &KernelInputBatch, capacity: usize) -> Result<Self, ProgramError> {
        let buffers = KernelInputBuffers::new(batch, capacity)?;
        let mut pipeline = Self::resident(capacity)?;
        pipeline.buffers = Some(buffers);
        Ok(pipeline)
    }

    /// Reserves space for `capacity` outstanding submissions without allocating host input packets. Use
    /// [`Self::try_submit_resident`] to admit calls. Operations that require packing return an error.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for zero capacity or if the queue allocation fails.
    pub fn resident(capacity: usize) -> Result<Self, ProgramError> {
        if capacity == 0 {
            return Err(ProgramError::InvalidArgument {
                message: "kernel pipeline capacity must be positive".to_string(),
            });
        }

        let mut pending = VecDeque::new();
        pending.try_reserve_exact(capacity).map_err(|_| ProgramError::InvalidArgument {
            message: "cannot allocate the requested kernel pipeline capacity".to_string(),
        })?;

        Ok(Self { capacity, buffers: None, pending, slots: Vec::new() })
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
    /// Once the key and queue slot are available, rejects a pipeline without upload buffers and propagates
    /// [`KernelInputBatch::try_pack`] and callback failures without occupying a queue position. The callback must
    /// drain any work it submits before returning an error.
    #[inline]
    pub fn try_submit<E: From<ProgramError>>(
        &mut self,
        batch: &KernelInputBatch,
        key: K,
        inputs: &[&Array],
        submit: impl FnOnce(Arc<[u8]>) -> Result<S, E>,
    ) -> Result<bool, E> {
        if !self.available(&key) {
            return Ok(false);
        }
        let Some(packet) = batch.try_pack(self.upload_buffers()?, inputs)? else { return Ok(false) };
        self.pending.push_back((key, Request::Submitted(submit(packet)?)));
        Ok(true)
    }

    /// Admits a call with inputs already on the device. Returns `false` without calling `submit` if the queue is
    /// full or `key` is already outstanding. Otherwise, calls `submit` once and queues its outcome, including any
    /// immediate execution failure. The submission must cover all work enqueued for this request.
    ///
    /// Pipelines created with [`Self::new`] can mix resident and uploaded requests. Both share the same limit and keys.
    #[inline]
    pub fn try_submit_resident(&mut self, key: K, submit: impl FnOnce() -> S) -> bool {
        if !self.available(&key) {
            return false;
        }
        self.pending.push_back((key, Request::Submitted(submit())));
        true
    }

    /// Collects the oldest ready request without waiting, even if an earlier submission is pending. Returns [`None`]
    /// when no result is available. Failures retain the key of the failed request.
    #[inline]
    pub fn try_complete(&mut self) -> Option<(K, Result<S::Output, S::Error>)> {
        let index = self.pending.iter_mut().position(|(_, request)| request.ready(&mut self.slots))?;
        let (key, request) = self.pending.remove(index).unwrap();
        Some((key, request.submission(&mut self.slots).r#await()))
    }

    /// Collects a ready request as in [`Self::try_complete`]. If none is ready, waits for the oldest submission.
    /// Returns [`None`] only when the pipeline is empty. A failed request leaves other submissions intact.
    #[inline]
    pub fn complete(&mut self) -> Option<(K, Result<S::Output, S::Error>)> {
        self.try_complete().or_else(|| {
            self.pending.pop_front().map(|(key, request)| (key, request.submission(&mut self.slots).r#await()))
        })
    }

    /// Collects the first ready request, polling the queue for up to `budget` before falling back to
    /// [`Self::complete`]. A later request can finish during that interval while the oldest is still pending. Returns
    /// immediately for an empty queue. A zero budget calls [`Self::complete`] directly.
    ///
    /// As with [`KernelPending::await_with_polling`], the budget limits active polling, which can occupy a CPU core.
    /// The subsequent blocking wait has no timeout. Each poll checks at most the queue capacity.
    #[inline]
    pub fn complete_with_polling(&mut self, budget: Duration) -> Option<(K, Result<S::Output, S::Error>)> {
        if self.is_empty() {
            return None;
        }
        poll_for(budget, || self.try_complete()).or_else(|| self.complete())
    }

    /// Drains only the named submission and discards the output and any publication rights. Returns [`None`] if the key
    /// is absent.
    ///
    /// # Errors
    ///
    /// Returns the drained submission's failure, if any.
    pub fn cancel(&mut self, key: &K) -> Option<Result<(), S::Error>> {
        let index = self.pending.iter().position(|(other, _)| other == key)?;
        let (_key, request) = self.pending.remove(index).unwrap();
        Some(request.submission(&mut self.slots).cancel())
    }

    /// Checks key and capacity before packing. Only a successful handoff consumes a queue entry.
    fn available(&self, key: &K) -> bool {
        self.len() < self.capacity && !self.pending.iter().any(|(other, _)| other == key)
    }

    /// Rejects a packing request on a pipeline created without host storage.
    fn upload_buffers(&mut self) -> Result<&mut KernelInputBuffers, ProgramError> {
        self.buffers.as_mut().ok_or_else(|| ProgramError::InvalidArgument {
            message: "a resident kernel pipeline has no upload buffers".to_string(),
        })
    }
}

impl<K: Eq, S: KernelPending> KernelPipeline<K, KernelDispatch<S>>
where
    S::Error: From<ProgramError>,
{
    /// Allocates the upload buffers and one reusable worker result channel per outstanding request. The pipeline can
    /// reuse a channel once it collects the callback's result. The transport can retain its upload buffer independently
    /// until its last read.
    ///
    /// This constructor also works with inline dispatch, which skips the channels. Like [`Self::new`], it allocates no
    /// device resources. A worker dispatch still boxes its callback and a backend can allocate its own state.
    ///
    /// # Errors
    ///
    /// Rejects invalid capacity or packet sizes as in [`Self::new`] and an unrepresentable set of return slots.
    pub fn prepared(batch: &KernelInputBatch, capacity: usize) -> Result<Self, ProgramError> {
        let mut pipeline = Self::new(batch, capacity)?;
        pipeline.slots.try_reserve_exact(capacity).map_err(|_| ProgramError::InvalidArgument {
            message: "cannot allocate the requested kernel dispatch slots".to_string(),
        })?;
        pipeline.slots.resize_with(capacity, DispatchSlot::new);
        Ok(pipeline)
    }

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

    /// Checks queue capacity and key availability, then validates and packs the inputs. Returns `Ok(None)` when the
    /// key, queue or upload storage is busy. Dropping a packet before dispatch releases it without starting work.
    ///
    /// # Errors
    ///
    /// After the key and queue slot are available, rejects a pipeline without upload buffers and propagates
    /// [`KernelInputBatch::try_pack`] errors.
    pub fn try_pack(
        &mut self,
        batch: &KernelInputBatch,
        key: K,
        inputs: &[&Array],
    ) -> Result<Option<KernelPacket<'_, K, S>>, ProgramError> {
        if !self.available(&key) {
            return Ok(None);
        }
        Ok(batch
            .try_pack(self.upload_buffers()?, inputs)?
            .map(|bytes| KernelPacket { pipeline: self, key, bytes }))
    }

    /// Packs validated inputs into an independent transport slot. Each attempt checks the key and queue capacity.
    /// Returns `Ok(None)` if either is unavailable or all packets are retained by the transport.
    ///
    /// # Errors
    ///
    /// Once the key and queue slot are available, returns a [`ProgramError`] for missing upload buffers or if the
    /// prepared signature differs from this pipeline's batch.
    pub fn try_prepare<const N: usize>(
        &mut self,
        key: K,
        inputs: &KernelPreparedInputs<'_, N>,
    ) -> Result<Option<KernelPacket<'_, K, S>>, ProgramError> {
        if !self.available(&key) {
            return Ok(None);
        }
        Ok(inputs.try_pack(self.upload_buffers()?)?.map(|bytes| KernelPacket { pipeline: self, key, bytes }))
    }

    /// Packs the inputs on this thread and hands the packet to a [`KernelDispatcher`]. As with [`Self::try_submit`], an
    /// unavailable slot or outstanding key returns `Ok(false)` without invoking the callback. A shared dispatcher can
    /// also have a full waiting queue. Rejection drops the closure and its captures. Reserve retryable resources inside
    /// the callback.
    ///
    /// Callbacks can start in any order. Bind the intended program generation and use independent inputs or explicit
    /// reservations. A callback must drain any work it has enqueued before returning an error. Both callback and device
    /// failures are delivered by key, including when using zero workers.
    ///
    /// # Errors
    ///
    /// Returns an error for missing upload buffers, invalid inputs or a disconnected dispatcher. No work was accepted.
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
        let Some(packet) = self.try_pack(batch, key, inputs)? else { return Ok(false) };
        packet.try_dispatch(dispatcher, submit)
    }
}

impl<K, S: KernelPending> Drop for KernelPipeline<K, S> {
    fn drop(&mut self) {
        // Keep even the key alive through completion. It can own request-specific resources.
        for (_key, request) in self.pending.drain(..) {
            drop(request.submission(&mut self.slots).cancel());
        }
    }
}

/// An admitted packet that has not yet been handed to a worker. It borrows the pipeline exclusively until handoff or
/// drop, so the key and queue position remain available without reserving any device work or pages.
#[must_use = "dispatch the packet or drop it to abandon this attempt"]
pub struct KernelPacket<'o, K, S: KernelPending>
where
    S::Error: From<ProgramError>,
{
    /// Owns the queue position and a separate handle to the packet allocation.
    pipeline: &'o mut KernelPipeline<K, KernelDispatch<S>>,

    /// Unique among outstanding requests.
    key: K,

    /// Contents are independent of the borrowed inputs used to fill the packet.
    bytes: Arc<[u8]>,
}

impl<K, S: KernelPending> KernelPacket<'_, K, S>
where
    S::Error: From<ProgramError>,
{
    /// Hands off a packed request to the dispatcher. Returns `Ok(false)` for a full worker queue without running the
    /// callback. The callback must drain on failure and keep the bytes alive until the last transport read. Both
    /// callback and submission failures are collected by key as in [`KernelPipeline::try_dispatch`].
    ///
    /// # Errors
    ///
    /// Reports a disconnected dispatcher before the request is accepted.
    pub fn try_dispatch<'t>(
        self,
        dispatcher: &KernelDispatcher<'t>,
        submit: impl 't + Send + FnOnce(Arc<[u8]>) -> Result<S, S::Error>,
    ) -> Result<bool, ProgramError>
    where
        S: 't + Send,
        S::Error: 't + Send,
    {
        let Self { pipeline, key, bytes } = self;
        let request = match &dispatcher.jobs {
            None => Request::Submitted(KernelDispatch { receiver: None, result: OnceCell::from(submit(bytes)) }),
            Some(jobs) if pipeline.slots.is_empty() => {
                let (sender, receiver) = mpsc::channel();
                let job = Box::new(move || drop(sender.send(submit(bytes))));

                match jobs.try_send(job) {
                    Ok(()) => Request::Submitted(KernelDispatch { receiver: Some(receiver), result: OnceCell::new() }),
                    Err(mpsc::TrySendError::Full(_)) => return Ok(false),
                    Err(mpsc::TrySendError::Disconnected(_)) => return Err(dispatch_failure()),
                }
            }
            Some(jobs) => {
                // Every busy slot belongs to a pending request. Admission guarantees at least one free slot.
                let index = pipeline.slots.iter().position(|slot| !slot.busy).unwrap();
                let slot = &mut pipeline.slots[index];
                let reply = Reply(Some(slot.sender.clone()));
                let job = Box::new(move || reply.send(submit(bytes)));

                if let Err(rejected) = jobs.try_send(job) {
                    let full = matches!(rejected, mpsc::TrySendError::Full(_));

                    // Drop the unaccepted job and consume its reply marker even if a captured destructor unwinds.
                    let _rejection = RejectedReply(slot.receiver());
                    drop(rejected);

                    return if full { Ok(false) } else { Err(dispatch_failure()) };
                }

                slot.busy = true;
                Request::Worker(index)
            }
        };

        pipeline.pending.push_back((key, request));

        Ok(true)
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
    /// Absent for inline dispatch, a prepared reply and after collection. An absent receiver with no result indicates
    /// that a prepared worker disconnected.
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
            match self.receiver.as_ref().ok_or_else(dispatch_failure)?.try_recv() {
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

    fn cancel(mut self) -> Result<(), Self::Error> {
        self.take().ok_or_else(dispatch_failure)??.cancel()
    }
}

impl<S: KernelPending> Drop for KernelDispatch<S> {
    fn drop(&mut self) {
        if let Some(Ok(submission)) = self.take() {
            drop(submission.cancel());
        }
    }
}

/// One bounded return channel. The pipeline retains both ends across requests. Each accepted callback returns exactly
/// one submission or disconnect marker before this slot can be reused.
struct DispatchSlot<S> {
    /// The worker receives a clone for the duration of one callback.
    sender: mpsc::SyncSender<S>,

    /// A receiver alone would prevent sharing ordinary pipelines across threads. Exclusive pipeline access lets the
    /// collector borrow it without locking.
    receiver: Mutex<mpsc::Receiver<S>>,

    /// Exactly one queued request holds the slot index until it collects the reply.
    busy: bool,
}

impl<S> DispatchSlot<S> {
    /// The worker may finish before the caller polls or waits.
    fn new() -> Self {
        let (sender, receiver) = mpsc::sync_channel(1);
        Self { sender, receiver: Mutex::new(receiver), busy: false }
    }

    /// Only the owning pipeline can collect a reply. No lock is ever acquired so the mutex cannot be poisoned.
    fn receiver(&mut self) -> &mut mpsc::Receiver<S> {
        self.receiver.get_mut().unwrap()
    }
}

/// A prepared worker returns a submission through a reusable slot. A collected submission owns all subsequent device
/// work independently of that slot.
enum Request<S> {
    Submitted(S),
    Worker(usize),
}

impl<S: KernelPending> Request<S> {
    /// Transfers a completed callback into the queue before polling its submission.
    fn ready(&mut self, slots: &mut [DispatchSlot<S>]) -> bool {
        if let Self::Worker(index) = self {
            let slot = &mut slots[*index];
            let Ok(submission) = slot.receiver().try_recv() else { return false };
            slot.busy = false;
            *self = Self::Submitted(submission);
        }
        let Self::Submitted(submission) = self else { unreachable!() };
        !matches!(submission.is_ready(), Ok(false))
    }

    /// Completes the host stage before the caller awaits or cancels the device submission.
    fn submission(self, slots: &mut [DispatchSlot<S>]) -> S {
        match self {
            Self::Submitted(submission) => submission,
            Self::Worker(index) => {
                let slot = &mut slots[index];
                let submission = slot.receiver().recv().unwrap();
                slot.busy = false;
                submission
            }
        }
    }
}

/// Delivers a disconnect marker if a worker unwinds or its queue drops a job without invoking it. A reusable channel
/// retains a sender across jobs, so disconnection alone cannot wake a blocked collector.
struct Reply<S: KernelPending>(Option<mpsc::SyncSender<KernelDispatch<S>>>);

impl<S: KernelPending> Reply<S> {
    /// The receiver outlives the job. If the pipeline itself is unwinding, dropping an unsent submission drains it.
    fn send(mut self, result: Result<S, S::Error>) {
        let sender = self.0.take().unwrap();
        drop(sender.send(KernelDispatch { receiver: None, result: OnceCell::from(result) }));
    }
}

impl<S: KernelPending> Drop for Reply<S> {
    fn drop(&mut self) {
        if let Some(sender) = self.0.take() {
            drop(sender.send(KernelDispatch { receiver: None, result: OnceCell::new() }));
        }
    }
}

/// A rejected job drops its reply guard synchronously. Discard its disconnect marker before the slot can be reused.
struct RejectedReply<'o, S>(&'o mpsc::Receiver<S>);

impl<S> Drop for RejectedReply<'_, S> {
    fn drop(&mut self) {
        drop(self.0.try_recv().unwrap());
    }
}

/// One host callback that can borrow resources for the duration of the thread scope.
type Job<'t> = Box<dyn 't + Send + FnOnce()>;

/// A worker exited without receiving a callback or returning its submission.
fn dispatch_failure() -> ProgramError {
    ProgramError::InvalidArgument { message: "kernel dispatch worker disconnected".to_string() }
}

/// Yield between checks so a completion callback sharing the caller's CPU can make progress.
fn poll_for<T>(budget: Duration, mut poll: impl FnMut() -> Option<T>) -> Option<T> {
    if budget.is_zero() {
        return None;
    }

    let start = Instant::now();
    loop {
        if let Some(value) = poll() {
            return Some(value);
        }

        if start.elapsed() >= budget {
            return None;
        }

        thread::yield_now();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, Ordering};

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, ReferenceCompletion, ReferenceCompletionBackend, TypeError};

    use crate::contracts::{
        KernelCatalog, KernelContract, KernelEnvironment, KernelNumerics, KernelRequest, KernelVariant,
    };
    use crate::pages::{KernelPageAccess, KernelPagePool};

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

    /// Counts readiness checks before the final wait, independent of scheduler timing.
    #[derive(Default)]
    struct Counted {
        polls: Cell<usize>,
        ready_after: usize,
    }

    impl KernelPending for Counted {
        type Output = usize;
        type Error = ProgramError;

        fn is_ready(&self) -> Result<bool, ProgramError> {
            self.polls.set(self.polls.get() + 1);
            Ok(self.polls.get() >= self.ready_after)
        }

        fn r#await(self) -> Result<usize, ProgramError> {
            Ok(self.polls.get())
        }
    }

    /// The packet contains a single byte so that each result identifies the input that reached the backend.
    fn batch() -> (KernelInputBatch, Array) {
        let batch = KernelInputBatch::new(vec![ArrayType::scalar(DataType::U8)]).unwrap();
        (batch, Array::scalar(7u8).unwrap())
    }

    /// Selects the same scalar signature with or without additional page inputs.
    fn catalog(inputs: usize) -> (KernelCatalog<()>, KernelContract) {
        let scalar = ArrayType::scalar(DataType::U8);
        let contract = KernelContract::new(
            "step",
            1,
            KernelEnvironment::Interpreter,
            KernelNumerics::Exact,
            vec![scalar.clone(); inputs],
            vec![scalar],
            vec![],
        )
        .unwrap();

        let variant = KernelVariant::new("step", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO).unwrap();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant, ()).unwrap();
        (catalog, contract)
    }

    /// Returns a real submission whose lifetime is independent of the catalog.
    fn submit(packet: Arc<[u8]>, completion: ReferenceCompletion) -> Result<Submission, ProgramError> {
        let (catalog, contract) = catalog(1);
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let input = Array::scalar(packet[0])?;
        selection
            .submit(vec![input], |_, _| Execution::pending(Ok(packet[0]), completion, |error| error))
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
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
        let (catalog, contract) = catalog(1);
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let input = Array::scalar(packet[0])?;
        selection
            .submit(vec![input], |_, _| {
                Execution::pending(Ok(packet[0]), completion, |error| ProgramError::MalformedProgram(error.to_string()))
            })
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
    }

    #[test]
    fn test_kernel_pending_await_with_polling() {
        let budget = Duration::from_secs(1);
        assert_eq!(Counted::default().await_with_polling(Duration::ZERO), Ok(0));
        let pending = Counted { ready_after: 3, ..Counted::default() };
        assert_eq!(pending.await_with_polling(budget), Ok(3));

        let delayed = ReferenceCompletion::new(Delayed::default());
        let execution = Execution::pending(Ok(7), delayed.clone(), |error| error);
        assert_eq!(execution.await_with_polling(Duration::from_micros(5)), Ok(7));
        assert_eq!(delayed.is_ready(), Ok(true));

        let error = Err::<u8, Arc<str>>("reconstruction failed".into());
        assert_eq!(Execution::ready(error.clone()).await_with_polling(budget), error);

        let failure = ReferenceCompletion::ready(Err("device failed".into()));
        let execution = Execution::pending(error, failure, |error| error);
        assert_eq!(execution.await_with_polling(budget), Err("device failed".into()));
    }

    #[test]
    fn test_kernel_pending_await_with_polling_drains_chain() {
        let failure = ReferenceCompletion::ready(Err("producer failed".into()));
        let delayed = ReferenceCompletion::new(Delayed::default());
        let submission = submit(Arc::from([7]), failure)
            .unwrap()
            .then(|value| Execution::pending(Ok(value), delayed.clone(), |error| error));
        assert_eq!(submission.await_with_polling(Duration::from_micros(5)), Err("producer failed".into()));
        assert_eq!(delayed.is_ready(), Ok(true));
    }

    #[test]
    fn test_kernel_pipeline_new() {
        let (batch, _) = batch();
        let _: &dyn Sync = &Pipeline::new(&batch, 1).unwrap();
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
    fn test_kernel_pipeline_resident() {
        assert!(matches!(
            Pipeline::resident(0),
            Err(ProgramError::InvalidArgument { message }) if message == "kernel pipeline capacity must be positive",
        ));
        let mut pipeline = Pipeline::resident(2).unwrap();
        assert_eq!(pipeline.capacity(), 2);
        let (batch, input) = batch();
        assert_eq!(
            pipeline.try_submit(&batch, 1, &[&input], ready),
            Err(ProgramError::InvalidArgument {
                message: "a resident kernel pipeline has no upload buffers".to_string(),
            }),
        );
        assert!(pipeline.is_empty());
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
    fn test_kernel_pipeline_try_submit_resident() {
        let mut pipeline = KernelPipeline::resident(2).unwrap();
        let delayed = ReferenceCompletion::new(Delayed::default());
        let pending = || Execution::pending(Ok(1), delayed.clone(), |error| error);
        assert!(pipeline.try_submit_resident(1, pending));
        assert!(!pipeline.try_submit_resident(1, || panic!("duplicate key")));
        assert!(pipeline.try_submit_resident(2, || Execution::ready(Err("failed".into()))));
        assert!(!pipeline.try_submit_resident(3, || panic!("full queue")));
        assert_eq!(pipeline.complete(), Some((2, Err("failed".into()))));
        assert_eq!(delayed.is_ready(), Ok(false));
        assert!(pipeline.try_submit_resident(2, || Execution::ready(Ok(2))));
        assert_eq!(pipeline.cancel(&2), Some(Ok(())));
        drop(pipeline);
        assert_eq!(delayed.is_ready(), Ok(true));
    }

    #[test]
    fn test_kernel_pipeline_try_submit_resident_with_uploads() {
        let (batch, input) = batch();
        let mut pipeline = Pipeline::new(&batch, 1).unwrap();
        assert!(pipeline.try_submit_resident(1, || ready(Arc::from([5])).unwrap()));
        assert_eq!(pipeline.try_submit(&batch, 2, &[&input], ready), Ok(false));
        assert_eq!(pipeline.complete(), Some((1, Ok(5))));
        assert_eq!(pipeline.try_submit(&batch, 1, &[&input], ready), Ok(true));
        assert!(!pipeline.try_submit_resident(1, || panic!("outstanding upload")));
        assert_eq!(pipeline.complete(), Some((1, Ok(7))));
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
    fn test_kernel_pipeline_complete_with_polling() {
        let (batch, input) = batch();
        let mut pipeline = KernelPipeline::new(&batch, 2).unwrap();
        let budget = Duration::from_secs(1);
        assert_eq!(pipeline.complete_with_polling(budget), None);

        for (key, ready_after) in [(1, usize::MAX), (2, 2)] {
            let submit = |_| Ok::<_, ProgramError>(Counted { ready_after, ..Counted::default() });
            assert_eq!(pipeline.try_submit(&batch, key, &[&input], submit), Ok(true));
        }
        assert_eq!(pipeline.complete_with_polling(budget), Some((2, Ok(2))));

        // Two scans for the second request and one ordinary scan before waiting for the first.
        assert_eq!(pipeline.complete_with_polling(Duration::ZERO), Some((1, Ok(3))));
        assert!(pipeline.is_empty());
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
    fn test_kernel_pipeline_cancel_resident_output() {
        /// Awaiting publishes resident writes immediately. Discarding the returned unit cannot undo publication.
        struct Resident(Arc<AtomicBool>);

        impl KernelPending for Resident {
            type Output = ();
            type Error = ProgramError;

            fn is_ready(&self) -> Result<bool, Self::Error> {
                Ok(true)
            }

            fn r#await(self) -> Result<(), Self::Error> {
                // Ordinary completion leaves the cancellation flag unset.
                Ok(())
            }

            fn cancel(self) -> Result<(), Self::Error> {
                self.0.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        let (batch, input) = batch();
        for count in [0, 1] {
            thread::scope(|scope| {
                let mut pipeline = KernelPipeline::prepared(&batch, 2).unwrap();
                let workers = pipeline.dispatcher(scope, count).unwrap();
                let drained = [Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false))];
                for (key, flag) in drained.iter().enumerate() {
                    let flag = Arc::clone(flag);
                    let submit = move |_| Ok(Resident(flag));
                    assert_eq!(pipeline.try_dispatch(&workers, &batch, key, &[&input], submit), Ok(true));
                }
                assert_eq!(pipeline.cancel(&0), Some(Ok(())));
                assert!(drained[0].load(Ordering::SeqCst));
                assert!(!drained[1].load(Ordering::SeqCst));
                drop(pipeline);
                assert!(drained[1].load(Ordering::SeqCst));
            });
        }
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
        let (catalog, contract) = catalog(3);
        let write = |page, packet: Arc<[u8]>, completion| {
            let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
            let accesses =
                [KernelPageAccess::Read { page: 0, generation: 0 }, KernelPageAccess::Replace { page, generation: 0 }];
            pool.submit(selection, &accesses, [Array::scalar(packet[0])?], |_, mut inputs| {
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
    fn test_kernel_pipeline_prepared() {
        let (batch, input) = batch();
        assert!(matches!(
            Dispatched::prepared(&batch, 0),
            Err(ProgramError::InvalidArgument { message })
                if message == "kernel input buffer capacity must be positive",
        ));

        thread::scope(|scope| {
            let mut pipeline = Dispatched::prepared(&batch, 1).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let slots = pipeline.slots.as_ptr();
            assert_eq!(pipeline.slots.len(), 1);

            let enqueue = |packet| dispatch(packet, ReferenceCompletion::ready(Ok(())));
            for key in 0..8 {
                assert_eq!(pipeline.try_dispatch(&workers, &batch, key, &[&input], enqueue), Ok(true));
                assert!(pipeline.slots[0].busy);
                assert_eq!(pipeline.complete(), Some((key, Ok(7))));
                assert!(!pipeline.slots[0].busy);
                assert_eq!(pipeline.slots[0].receiver().try_recv().err(), Some(mpsc::TryRecvError::Empty));
                assert_eq!(pipeline.slots.as_ptr(), slots);
            }
        });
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
    fn test_kernel_pipeline_try_pack() {
        let (batch, input) = batch();
        let mut pipeline = Dispatched::new(&batch, 2).unwrap();
        assert_eq!(
            pipeline.try_pack(&batch, 3, &[]).err(),
            Some(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );

        drop(pipeline.try_pack(&batch, 3, &[&input]).unwrap().unwrap());
        assert!(pipeline.is_empty());

        thread::scope(|scope| {
            let inline = pipeline.dispatcher(scope, 0).unwrap();
            let packet = pipeline.try_pack(&batch, 3, &[&input]).unwrap().unwrap();
            let enqueue = |packet| dispatch(packet, ReferenceCompletion::ready(Ok(())));
            assert_eq!(packet.try_dispatch(&inline, enqueue), Ok(true));
            assert!(pipeline.try_pack(&batch, 3, &[]).unwrap().is_none());
            assert_eq!(pipeline.complete(), Some((3, Ok(7))));
        });
    }

    #[test]
    fn test_kernel_pipeline_try_prepare() {
        let (batch, input) = batch();
        let prepared = batch.prepare_inputs([&input]).unwrap();
        let wrong = KernelInputBatch::new(vec![ArrayType::scalar(DataType::I8)]).unwrap();
        let mut incompatible = Dispatched::prepared(&wrong, 1).unwrap();

        assert_eq!(
            incompatible.try_prepare(3, &prepared).err(),
            Some(ProgramError::Type(TypeError::invalid("kernel input buffers belong to a different input batch"))),
        );

        thread::scope(|scope| {
            let mut pipeline = Dispatched::prepared(&batch, 1).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let (sender, retained) = mpsc::channel();
            let packet = pipeline.try_prepare(3, &prepared).unwrap().unwrap();
            let enqueue = move |packet: Arc<[u8]>| {
                sender.send(Arc::clone(&packet)).unwrap();
                dispatch(packet, ReferenceCompletion::ready(Ok(())))
            };

            assert_eq!(packet.try_dispatch(&workers, enqueue), Ok(true));
            assert!(pipeline.try_prepare(4, &prepared).unwrap().is_none());
            assert_eq!(pipeline.complete(), Some((3, Ok(7))));

            // The result channel is reusable, but a transport may still own the upload bytes.
            let held = retained.recv_timeout(Duration::from_secs(5)).unwrap();
            let address = held.as_ptr();
            assert!(pipeline.try_prepare(3, &prepared).unwrap().is_none());

            drop(held);
            let packet = pipeline.try_prepare(3, &prepared).unwrap().unwrap();
            assert_eq!(packet.bytes.as_ptr(), address);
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

            // The receiver lock must be released before entering a callback. Otherwise the second submission cannot
            // pass the first, even with two workers.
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
        let result = catch_unwind(|| {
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

    #[test]
    fn test_kernel_packet_try_dispatch() {
        let (batch, input) = batch();
        let prepared = batch.prepare_inputs([&input]).unwrap();
        let pending = ReferenceCompletion::new(Delayed::default());
        let cancelled = ReferenceCompletion::new(Delayed::default());
        let failure = ProgramError::MalformedProgram("upload failed".into());
        thread::scope(|scope| {
            let mut pipeline = Dispatched::prepared(&batch, 3).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let packet = pipeline.try_prepare(1, &prepared).unwrap().unwrap();
            assert_eq!(packet.try_dispatch(&workers, |bytes| dispatch(bytes, pending.clone())), Ok(true));
            assert!(pipeline.try_prepare(1, &prepared).unwrap().is_none());

            let packet = pipeline.try_prepare(2, &prepared).unwrap().unwrap();
            assert_eq!(packet.try_dispatch(&workers, |_| Err(failure.clone())), Ok(true));

            let packet = pipeline.try_prepare(3, &prepared).unwrap().unwrap();
            assert_eq!(packet.try_dispatch(&workers, |bytes| dispatch(bytes, cancelled.clone())), Ok(true));
            assert_eq!(pipeline.cancel(&3), Some(Ok(())));
            assert_eq!(cancelled.is_ready(), Ok(true));
            assert_eq!(pipeline.try_complete(), Some((2, Err(failure.clone()))));
            assert_eq!(pipeline.try_complete(), None);

            // Release the completed callback slots before the device drains. Neither key can observe a stale reply.
            assert!(pipeline.slots.iter().all(|slot| !slot.busy));

            let packet = pipeline.try_prepare(2, &prepared).unwrap().unwrap();
            let enqueue = |bytes| dispatch(bytes, ReferenceCompletion::ready(Err("copy failed".into())));
            assert_eq!(packet.try_dispatch(&workers, enqueue), Ok(true));
            assert_eq!(pipeline.cancel(&2), Some(Err(ProgramError::MalformedProgram("copy failed".into()))));
            assert_eq!(pending.is_ready(), Ok(false));

            drop(pipeline);
            assert_eq!(pending.is_ready(), Ok(true));
        });
    }

    #[test]
    fn test_kernel_packet_try_dispatch_full_queue() {
        /// Simulates a captured resource whose cleanup unwinds during a rejected handoff.
        struct FailingDrop;

        impl Drop for FailingDrop {
            fn drop(&mut self) {
                panic!("capture cleanup failed");
            }
        }

        let (batch, input) = batch();
        let prepared = batch.prepare_inputs([&input]).unwrap();
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        thread::scope(|scope| {
            let mut first = Dispatched::prepared(&batch, 1).unwrap();
            let mut other = Dispatched::prepared(&batch, 2).unwrap();
            let workers = first.dispatcher(scope, 1).unwrap();
            let packet = first.try_prepare(0, &prepared).unwrap().unwrap();
            let blocked = move |bytes| {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(10)).unwrap();
                dispatch(bytes, ReferenceCompletion::ready(Ok(())))
            };

            assert_eq!(packet.try_dispatch(&workers, blocked), Ok(true));
            running.recv_timeout(Duration::from_secs(10)).unwrap();
            let enqueue = |bytes| dispatch(bytes, ReferenceCompletion::ready(Ok(())));
            let packet = other.try_prepare(1, &prepared).unwrap().unwrap();
            assert_eq!(packet.try_dispatch(&workers, enqueue), Ok(true));

            let rejected = other.try_prepare(2, &prepared).unwrap().unwrap();
            assert_eq!(rejected.try_dispatch(&workers, |_| panic!("queue full")), Ok(false));
            assert_eq!(other.len(), 1);
            assert_eq!(other.slots[1].receiver().try_recv().err(), Some(mpsc::TryRecvError::Empty));

            let rejected = other.try_prepare(2, &prepared).unwrap().unwrap();
            let capture = FailingDrop;
            let failed = catch_unwind(AssertUnwindSafe(|| {
                rejected.try_dispatch(&workers, move |bytes| {
                    drop(capture);
                    enqueue(bytes)
                })
            }));

            assert!(failed.is_err());
            assert_eq!(other.slots[1].receiver().try_recv().err(), Some(mpsc::TryRecvError::Empty));

            release.send(()).unwrap();
            assert_eq!(first.complete(), Some((0, Ok(7))));
            assert_eq!(other.complete(), Some((1, Ok(7))));

            let retry = other.try_prepare(2, &prepared).unwrap().unwrap();
            assert_eq!(retry.try_dispatch(&workers, enqueue), Ok(true));
            drop(workers);
            assert_eq!(other.complete(), Some((2, Ok(7))));
        });
    }

    #[test]
    fn test_kernel_packet_try_dispatch_drop() {
        let (batch, input) = batch();
        let key = Arc::new(4u8);
        let owner = Arc::downgrade(&key);
        let pending = ReferenceCompletion::new(Delayed { waited: AtomicBool::new(false), owner: Some(owner.clone()) });
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        thread::scope(|scope| {
            let mut pipeline = KernelPipeline::prepared(&batch, 1).unwrap();
            let workers = pipeline.dispatcher(scope, 1).unwrap();
            let completion = pending.clone();
            let enqueue = move |bytes| {
                started.send(()).unwrap();
                held.recv_timeout(Duration::from_secs(10)).unwrap();
                dispatch(bytes, completion)
            };

            assert_eq!(pipeline.try_dispatch(&workers, &batch, key, &[&input], enqueue), Ok(true));
            running.recv_timeout(Duration::from_secs(10)).unwrap();
            drop(workers);
            let drain = scope.spawn(move || drop(pipeline));
            assert!(!drain.is_finished());
            assert!(owner.upgrade().is_some());
            assert_eq!(pending.is_ready(), Ok(false));

            release.send(()).unwrap();
            drain.join().unwrap();
            assert_eq!(pending.is_ready(), Ok(true));
            assert!(owner.upgrade().is_none());
        });
    }

    #[test]
    fn test_kernel_packet_try_dispatch_worker_panic() {
        let (batch, input) = batch();
        let (started, running) = mpsc::channel();
        let (release, held) = mpsc::channel();
        let (sender, receiver) = mpsc::channel();
        let result = catch_unwind(|| {
            thread::scope(|scope| {
                let mut pipeline = Dispatched::prepared(&batch, 2).unwrap();
                let workers = pipeline.dispatcher(scope, 1).unwrap();
                let blocked = move |_| {
                    started.send(()).unwrap();
                    held.recv_timeout(Duration::from_secs(10)).unwrap();
                    panic!("worker failed");
                };

                assert_eq!(pipeline.try_dispatch(&workers, &batch, 1, &[&input], blocked), Ok(true));
                running.recv_timeout(Duration::from_secs(10)).unwrap();
                let skipped = |_| panic!("worker already terminated");
                assert_eq!(pipeline.try_dispatch(&workers, &batch, 2, &[&input], skipped), Ok(true));
                release.send(()).unwrap();

                // Dropping the last receiver also disconnects the queued request. Both keys must drain.
                let active = pipeline.cancel(&1);
                let queued = pipeline.cancel(&2);
                let retry = pipeline.try_dispatch(&workers, &batch, 3, &[&input], skipped);
                sender.send((active, queued, retry, pipeline.is_empty())).unwrap();
            });
        });
        assert!(result.is_err());

        let failed = Some(Err(dispatch_failure()));
        assert_eq!(receiver.try_recv(), Ok((failed.clone(), failed, Err(dispatch_failure()), true)));
    }
}
