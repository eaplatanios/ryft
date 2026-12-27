//! Single-process communication between CUDA devices.
//!
//! With the `cutile` feature, `CudaPeerKernel` gathers an immutable input on two to eight NVLink devices. With hardware
//! multicast, the group can also sum an input or replicate disjoint output shards to every device. Direct bindings
//! read inputs on the previous rank and write exclusive outputs on the next rank. All ranks must finish before any
//! can consume a result. This path uses only the CUDA driver.
//!
//! ## All-Gather and Matrix Product
//!
//! [`CudaAllGatherMatmul`] combines a `BF16` all-gather with a matrix product on each GPU.
//!
//! [`CudaAllGatherMatmul::new`] fixes the rank order. [`CudaAllGatherMatmul::upload`] supplies both ranks' inputs
//! before communication starts. Each rank contributes one square left shard and keeps its own square right shard. Both
//! ranks receive the left shards stacked in rank order and multiply the result by their local right shard using `F32`
//! accumulation. All matrices are row-major.
//!
//! [`CudaAllGatherMatmul::submit`] enqueues a [grouped collective][groups] and two products per rank. Await the
//! resulting [`CudaCollectiveSubmission`] before downloading either result. Cancellation drains the same work without
//! publishing the results.
//!
//! This path requires 64-bit Linux, two devices with bidirectional peer access and compute capability 8.0 or newer,
//! CUDA 13, NCCL 2.10.3 or newer in the 2.x series and cuBLAS 13. NCCL manages peer access. No device address enters a
//! kernel definition or artifact.
//!
//! Run outside external NCCL groups and CUDA stream capture. The provider retains both primary contexts. Do not reset
//! either device during the session.
//!
//! The polling timeout starts after enqueue and cannot interrupt a blocking call into a vendor library. If completion
//! is unknown, discard the session. Both ranks retain their resources until the process exits.
//!
//! ```no_run
//! use ryft_core::bf16;
//! use ryft_cuda::Error;
//! use ryft_cuda::collectives::{CudaAllGatherMatmul, CudaCollectiveSchedule};
//! use ryft_kernels::KernelPending;
//!
//! # fn example(left: [&[bf16]; 2], right: [&[bf16]; 2]) -> Result<(), Error> {
//! let mut product = CudaAllGatherMatmul::new([0, 1], 128)?;
//! let inputs = product.upload(left, right)?;
//!
//! product.submit(inputs, CudaCollectiveSchedule::Overlapped)?.r#await()?;
//! let (gathered, output) = product.download(inputs, 0)?;
//!
//! product.shutdown()
//! # }
//! ```
//!
//! [groups]: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html

use std::cell::OnceCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ryft_core::bf16;
use ryft_kernels::KernelPending;

use crate::Error;

pub mod ffi;
pub mod native;

#[cfg(feature = "cutile")]
pub mod peers;

#[cfg(feature = "cutile")]
pub use peers::CudaPeerKernel;

#[cfg(feature = "cutile")]
pub(crate) mod storage;

/// Order of communication and the computation that consumes each shard on a rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaCollectiveSchedule {
    /// Wait for every shard before starting computation.
    Serial,

    /// Process the local shard during the all-gather, then wait for the remaining shards.
    Overlapped,
}

/// Identifies one successful upload to one provider. Rebuilding a provider always requires a fresh upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CudaCollectiveGeneration(
    /// Process-wide sequence number that distinguishes uploads even across providers.
    u64,
);

impl CudaCollectiveGeneration {
    /// Allocates a process-wide identity without wrapping into a previously issued generation.
    fn new() -> Result<Self, Error> {
        static NEXT: AtomicU64 = AtomicU64::new(0);

        NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
            .map(Self)
            .map_err(|_| Error::unavailable("CUDA collective generation space exhausted"))
    }
}

/// Reusable device storage, streams, events and communication handles for two local CUDA ranks.
///
/// The provider is bound to the creating thread. For a shard of shape `[width, width]`, the input and output buffers
/// occupy `16 * width * width` bytes on each GPU, in addition to the CUDA, NCCL and cuBLAS workspaces.
///
/// Only one submission can be active at a time. Call [`Self::shutdown`] explicitly to observe release errors.
pub struct CudaAllGatherMatmul {
    /// Number of rows and columns in each square input shard.
    width: usize,

    /// Owns both devices' resources in the rank order established by [`Self::new`].
    ranks: Box<dyn Ranks>,

    /// Tracks which inputs can be submitted and which results can be downloaded on both ranks.
    state: State,
}

impl CudaAllGatherMatmul {
    /// Creates one rank per device in the order given by `devices`. Each input shard has shape `[width, width]`.
    ///
    /// # Errors
    ///
    /// Requires distinct visible device ordinals, peer access in both directions and a width in `1..=8192`. Returns any
    /// failure loading the libraries, allocating storage or initializing communication.
    pub fn new(devices: [i32; 2], width: usize) -> Result<Self, Error> {
        if devices[0] == devices[1] || devices.iter().any(|&device| device < 0) {
            return Err(Error::invalid_argument("expected two distinct non-negative CUDA device ordinals"));
        }
        if !(1..=8192).contains(&width) {
            return Err(Error::invalid_argument("CUDA collective shard width must be in 1..=8192"));
        }

        let ranks = Box::new(native::DevicePair::new(devices, width)?);
        Ok(Self { width, ranks, state: State::Empty })
    }

    /// Copies the `left` and `right` shards into device storage in rank order. The returned generation can be submitted
    /// repeatedly until the next upload replaces it.
    ///
    /// # Errors
    ///
    /// Rejects an incomplete set of shards before replacing any input. A transfer error invalidates the session.
    pub fn upload(&mut self, left: [&[bf16]; 2], right: [&[bf16]; 2]) -> Result<CudaCollectiveGeneration, Error> {
        self.state.validate_idle()?;
        if left.into_iter().chain(right).any(|shard| shard.len() != self.width * self.width) {
            return Err(Error::invalid_argument("every CUDA collective input must contain one complete square shard"));
        }

        self.state.upload(|| self.ranks.upload(left, right))
    }

    /// Enqueues the same `schedule` on both ranks for the uploaded `generation`. Starting a new submission revokes
    /// access to the previous results until [`KernelPending::r#await`](<KernelPending::await>) publishes the new ones.
    ///
    /// # Errors
    ///
    /// Rejects stale or foreign inputs before issuing work. After [`Error::Submission`] neither rank can be reused.
    pub fn submit(
        &mut self,
        generation: CudaCollectiveGeneration,
        schedule: CudaCollectiveSchedule,
    ) -> Result<CudaCollectiveSubmission<'_>, Error> {
        self.state.submit(generation, || {
            self.ranks.submit(schedule)?;
            Ok(self.ranks.as_ref())
        })
    }

    /// Copies the gathered left operand and the product for `rank` to the host. Both matrices use row-major storage and
    /// have shape `[2 * width, width]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `rank` is outside `0..=1`, the results for `generation` are unavailable or a copy fails.
    pub fn download(
        &mut self,
        generation: CudaCollectiveGeneration,
        rank: usize,
    ) -> Result<(Vec<bf16>, Vec<f32>), Error> {
        self.state.validate_readback(generation, rank, 2)?;
        self.ranks.download(rank)
    }

    /// Releases both ranks after their last use.
    ///
    /// # Errors
    ///
    /// Reports teardown failures. When completion is unknown, retains both ranks until process teardown to prevent
    /// freeing memory that the devices may still access.
    pub fn shutdown(mut self) -> Result<(), Error> {
        self.state.close(|| self.ranks.release())
    }
}

impl Drop for CudaAllGatherMatmul {
    fn drop(&mut self) {
        if let Err(error) = self.state.close(|| self.ranks.release()) {
            error.record_cleanup_error();
        }
    }
}

/// Borrows the provider exclusively. [`KernelPending::r#await`](<KernelPending::await>) publishes all ranks' results
/// together. Dropping the handle or calling [`KernelPending::cancel`] drains all ranks and discards the results.
///
/// If a poll still reports outstanding work 30 seconds after enqueue, the submission fails and the provider retains all
/// ranks until process exit.
#[must_use = "await the submission to publish the collective outputs"]
pub struct CudaCollectiveSubmission<'a> {
    /// Exclusive access to the provider's state prevents another upload or submission while this handle is live.
    state: &'a mut State,

    /// Polls every device because any rank can still be using a peer's storage.
    ranks: &'a dyn Completion,

    /// Input generation to restore on cancellation or associate with the results on a successful wait.
    generation: CudaCollectiveGeneration,

    /// Start of the polling timeout, recorded after all ranks have enqueued their work.
    started: Instant,

    /// Caches the first completion or error from [`KernelPending::is_ready`]. A pending poll leaves this empty.
    result: OnceCell<Result<(), Error>>,
}

impl CudaCollectiveSubmission<'_> {
    /// Drains all ranks, then publishes all results together or restores access to just the uploaded inputs.
    fn finish(&mut self, publish: bool) -> Result<(), Error> {
        *self.state = State::Quarantined;
        while !self.is_ready()? {
            std::thread::yield_now();
        }

        *self.state = if publish { State::Published(self.generation) } else { State::Uploaded(self.generation) };
        Ok(())
    }
}

impl KernelPending for CudaCollectiveSubmission<'_> {
    type Output = ();
    type Error = Error;

    fn is_ready(&self) -> Result<bool, Error> {
        if let Some(result) = self.result.get() {
            return result.clone().map(|()| true);
        }

        // Preserve the first terminal result so awaiting or canceling never polls a failed submission again.
        let result = match self.ranks.is_ready() {
            Ok(false) if self.started.elapsed() < Duration::from_secs(30) => return Ok(false),
            Ok(false) => Err(Error::unavailable("CUDA collective did not complete within 30 seconds")),
            Ok(true) => Ok(()),
            Err(error) => Err(error),
        };
        self.result.get_or_init(|| result.map_err(Error::submission)).clone().map(|()| true)
    }

    #[inline]
    fn r#await(mut self) -> Result<(), Error> {
        self.finish(true)
    }

    #[inline]
    fn cancel(mut self) -> Result<(), Error> {
        self.finish(false)
    }
}

impl Drop for CudaCollectiveSubmission<'_> {
    fn drop(&mut self) {
        if *self.state == State::InFlight
            && let Err(error) = self.finish(false)
        {
            error.record_cleanup_error();
        }
    }
}

/// Tracks inputs and results for all ranks. Only a drained session can release its native resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// All ranks are initialized and waiting for their first upload.
    Empty,

    /// All ranks can use these inputs, but no results are available for download.
    Uploaded(CudaCollectiveGeneration),

    /// All ranks' results are available for download until the next submission or upload begins.
    Published(CudaCollectiveGeneration),

    /// All ranks have enqueued work. Forgetting the submission leaves the session in this state indefinitely.
    InFlight,

    /// Blocks reuse and release during an upload, enqueue or wait. A failure leaves all ranks in this state.
    Quarantined,

    /// Shutdown has started. Even if release fails, dropping the provider must never attempt it again.
    Closed,
}

impl State {
    /// Rejects reuse after a forgotten submission or a terminal failure.
    fn validate_idle(self) -> Result<(), Error> {
        if matches!(self, Self::InFlight | Self::Quarantined) {
            return Err(Error::unavailable("CUDA collective completion is unknown"));
        }
        Ok(())
    }

    /// Makes the generation available only after all ranks finish uploading. A partial transfer can leave the ranks
    /// with inputs from different generations, so a failed transfer prevents reuse.
    fn upload(&mut self, transfer: impl FnOnce() -> Result<(), Error>) -> Result<CudaCollectiveGeneration, Error> {
        let generation = CudaCollectiveGeneration::new()?;
        *self = Self::Quarantined;
        transfer()?;
        *self = Self::Uploaded(generation);
        Ok(generation)
    }

    /// Revokes prior results before submitting any rank. A partial submission may leave work in flight.
    fn submit<'a>(
        &'a mut self,
        generation: CudaCollectiveGeneration,
        issue: impl FnOnce() -> Result<&'a dyn Completion, Error>,
    ) -> Result<CudaCollectiveSubmission<'a>, Error> {
        self.validate_idle()?;
        if !matches!(*self, Self::Uploaded(current) | Self::Published(current) if current == generation) {
            return Err(Error::invalid_argument("CUDA collective inputs do not match the current upload"));
        }

        *self = Self::Quarantined;
        let ranks = issue().map_err(Error::submission)?;
        *self = Self::InFlight;
        Ok(CudaCollectiveSubmission {
            state: self,
            ranks,
            generation,
            started: Instant::now(),
            result: OnceCell::new(),
        })
    }

    /// Permits readback only after a successful wait on the latest submission.
    fn validate_readback(self, generation: CudaCollectiveGeneration, rank: usize, ranks: usize) -> Result<(), Error> {
        if rank >= ranks {
            return Err(Error::invalid_argument(if ranks == 2 {
                "CUDA collective rank must be zero or one".to_owned()
            } else {
                format!("CUDA collective rank {rank} is outside 0..{ranks}")
            }));
        }
        if self != Self::Published(generation) {
            return Err(Error::invalid_argument("CUDA collective outputs have not been published for these inputs"));
        }
        Ok(())
    }

    /// Marks the session closed before releasing any rank so that dropping it cannot repeat a failed shutdown.
    fn close(&mut self, release: impl FnOnce() -> Result<(), Error>) -> Result<(), Error> {
        let previous = std::mem::replace(self, Self::Closed);
        if previous == Self::Closed {
            return Ok(());
        }

        previous.validate_idle()?;
        release()
    }
}

/// Completion evidence covers every access from all devices, including remote reads.
trait Completion {
    /// Polls all ranks, returning an error if any rank failed.
    fn is_ready(&self) -> Result<bool, Error>;
}

/// Both ranks share one sequence of commands. The provider never hands out rank-local submission rights.
trait Ranks: Completion {
    /// Copies both ranks' complete shards and finishes the transfers before returning.
    fn upload(&mut self, left: [&[bf16]; 2], right: [&[bf16]; 2]) -> Result<(), Error>;

    /// Issues one collective followed by the products on both devices.
    fn submit(&mut self, schedule: CudaCollectiveSchedule) -> Result<(), Error>;

    /// Copies a published result into host storage.
    fn download(&mut self, rank: usize) -> Result<(Vec<bf16>, Vec<f32>), Error>;

    /// Reclaims both ranks after definitive completion. Dropping this object alone must leave resources intact.
    fn release(&mut self) -> Result<(), Error>;
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use pretty_assertions::assert_eq;

    use super::*;

    /// Deterministic two-rank control. Rank zero finishes immediately. Rank one progresses at the next poll.
    #[derive(Default)]
    struct Control {
        /// Number of uploads that reached the ranks, including failed transfers.
        uploads: Cell<usize>,

        /// Number of successful enqueues, counting each rank separately.
        issued: Cell<usize>,

        /// Number of completion queries since the last successful enqueue on both ranks.
        polls: Cell<usize>,

        /// Number of teardown attempts, including any that failed.
        releases: Cell<usize>,

        /// Operation that should fail, or `None` to let all operations succeed.
        failure: Cell<Option<Failure>>,
    }

    /// Points where the test provider can fail after changing device state.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Failure {
        /// The second transfer fails after the first rank has replaced its inputs.
        Upload,

        /// The first rank accepts work before the second rank rejects it.
        SecondRank,

        /// A completion query fails while the peer may still be using the buffers.
        Poll,

        /// Teardown fails after the provider has committed to closing both ranks.
        Release,
    }

    impl Completion for Rc<Control> {
        fn is_ready(&self) -> Result<bool, Error> {
            self.polls.set(self.polls.get() + 1);
            if self.failure.get() == Some(Failure::Poll) {
                return Err(Error::internal("unknown peer completion"));
            }
            Ok(self.polls.get() >= 2)
        }
    }

    impl Ranks for Rc<Control> {
        fn upload(&mut self, left: [&[bf16]; 2], right: [&[bf16]; 2]) -> Result<(), Error> {
            assert!(left.iter().chain(&right).all(|shard| shard.len() == 1));
            self.uploads.set(self.uploads.get() + 1);
            if self.failure.get() == Some(Failure::Upload) {
                return Err(Error::internal("second upload failed"));
            }
            Ok(())
        }

        fn submit(&mut self, schedule: CudaCollectiveSchedule) -> Result<(), Error> {
            assert_eq!(schedule, CudaCollectiveSchedule::Overlapped);
            self.issued.set(self.issued.get() + 1);
            if self.failure.get() == Some(Failure::SecondRank) {
                return Err(Error::internal("second rank failed"));
            }
            self.issued.set(self.issued.get() + 1);
            self.polls.set(0);
            Ok(())
        }

        fn download(&mut self, rank: usize) -> Result<(Vec<bf16>, Vec<f32>), Error> {
            assert_eq!(self.polls.get(), 2);
            Ok((vec![bf16::ONE; 2], vec![rank as f32; 2]))
        }

        fn release(&mut self) -> Result<(), Error> {
            self.releases.set(self.releases.get() + 1);
            if self.failure.get() == Some(Failure::Release) {
                return Err(Error::internal("release failed"));
            }
            Ok(())
        }
    }

    const INPUTS: [&[bf16]; 2] = [&[bf16::ONE]; 2];
    const SCHEDULE: CudaCollectiveSchedule = CudaCollectiveSchedule::Overlapped;

    /// Returns a fresh session and an observer of calls reaching the two ranks.
    fn session() -> (CudaAllGatherMatmul, Rc<Control>) {
        let control = Rc::new(Control::default());
        let ranks = Box::new(Rc::clone(&control));
        (CudaAllGatherMatmul { width: 1, ranks, state: State::Empty }, control)
    }

    #[test]
    fn test_cuda_all_gather_matmul_new() {
        for devices in [[0, 0], [-1, 1], [0, -1]] {
            assert!(matches!(CudaAllGatherMatmul::new(devices, 1), Err(Error::InvalidArgument { message, .. })
                if message == "expected two distinct non-negative CUDA device ordinals"));
        }

        for width in [0, 8193, usize::MAX] {
            assert!(matches!(CudaAllGatherMatmul::new([0, 1], width), Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective shard width must be in 1..=8192"));
        }
    }

    #[test]
    fn test_cuda_all_gather_matmul_upload() {
        let (mut provider, control) = session();
        let first = provider.upload(INPUTS, INPUTS).unwrap();

        for (left, right) in [([INPUTS[0], &[][..]], INPUTS), (INPUTS, [&[bf16::ONE; 2][..], INPUTS[1]])] {
            assert!(matches!(provider.upload(left, right), Err(Error::InvalidArgument { message, .. })
                if message == "every CUDA collective input must contain one complete square shard"));
        }
        assert_eq!(control.uploads.get(), 1);
        assert_eq!(provider.submit(first, SCHEDULE).unwrap().r#await(), Ok(()));

        control.failure.set(Some(Failure::Upload));
        assert!(matches!(provider.upload(INPUTS, INPUTS), Err(Error::Internal { message, .. })
            if message == "second upload failed"));
        assert!(matches!(provider.submit(first, SCHEDULE), Err(Error::Unavailable { message, .. })
            if message == "CUDA collective completion is unknown"));
        assert!(provider.shutdown().is_err());
        assert_eq!(control.releases.get(), 0);
    }

    #[test]
    fn test_cuda_all_gather_matmul_submit() {
        let (mut provider, control) = session();
        let (mut other, _) = session();
        let foreign = other.upload(INPUTS, INPUTS).unwrap();
        let old = provider.upload(INPUTS, INPUTS).unwrap();
        let current = provider.upload(INPUTS, INPUTS).unwrap();

        for generation in [foreign, old] {
            assert!(matches!(provider.submit(generation, SCHEDULE), Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective inputs do not match the current upload"));
        }
        assert_eq!(control.issued.get(), 0);

        // Work on the first rank can outlive an enqueue failure on the second.
        control.failure.set(Some(Failure::SecondRank));
        assert!(matches!(provider.submit(current, SCHEDULE), Err(Error::Submission { cause })
            if matches!(*cause, Error::Internal { ref message, .. } if message == "second rank failed")));
        assert_eq!(control.issued.get(), 1);
        assert!(matches!(provider.upload(INPUTS, INPUTS), Err(Error::Unavailable { message, .. })
            if message == "CUDA collective completion is unknown"));
        assert!(provider.shutdown().is_err());
        assert_eq!(control.releases.get(), 0);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires two visible CUDA GPUs, NCCL and cuBLAS"]
    fn test_cuda_all_gather_matmul_submit_gpu() {
        const WIDTH: usize = 128;

        /// Generates distinct row-major shards for the two ranks. All inputs and partial products are exact integers.
        fn shards(seed: usize) -> [Vec<bf16>; 2] {
            [0, 1].map(|rank| {
                (0..WIDTH * WIDTH)
                    .map(|index| {
                        let value = (index * 73 + index / 251 * 17 + rank * 59 + seed * 37) % 251;
                        bf16::from_f32(value as f32 - 125.0)
                    })
                    .collect()
            })
        }

        /// Checks both gathered shards in rank order and every product against an independent integer dot product.
        fn check_products(
            collective: &mut CudaAllGatherMatmul,
            generation: CudaCollectiveGeneration,
            left: &[Vec<bf16>; 2],
            right: &[Vec<bf16>; 2],
        ) {
            let expected = left.concat();
            for (rank, weights) in right.iter().enumerate() {
                let (gathered, product) = collective.download(generation, rank).unwrap();
                assert_eq!(gathered, expected);
                assert_eq!(product.len(), expected.len());

                for (row, values) in expected.as_chunks::<WIDTH>().0.iter().enumerate() {
                    for column in 0..WIDTH {
                        let dot = (0..WIDTH)
                            .map(|k| values[k].to_f32() as i32 * weights[k * WIDTH + column].to_f32() as i32)
                            .sum::<i32>();
                        assert_eq!(
                            product[row * WIDTH + column],
                            dot as f32,
                            "rank {rank}, row {row}, column {column}"
                        );
                    }
                }
            }
        }

        let mut collective = CudaAllGatherMatmul::new([0, 1], WIDTH).unwrap();
        let left = shards(0);
        let right = shards(1);
        let first = collective.upload(left.each_ref().map(Vec::as_slice), right.each_ref().map(Vec::as_slice)).unwrap();

        // Both schedules must produce the same rank-ordered output from a single upload.
        for schedule in [CudaCollectiveSchedule::Serial, CudaCollectiveSchedule::Overlapped] {
            assert_eq!(collective.submit(first, schedule).unwrap().r#await(), Ok(()));
            check_products(&mut collective, first, &left, &right);
        }

        // Cancellation must revoke readback even when an earlier submission published this generation.
        assert_eq!(collective.submit(first, CudaCollectiveSchedule::Overlapped).unwrap().cancel(), Ok(()));
        assert!(matches!(
            collective.download(first, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective outputs have not been published for these inputs",
        ));

        // Replacing the inputs must invalidate both submission and readback of the old generation.
        let next_left = shards(2);
        let next_right = shards(3);
        let second = collective
            .upload(next_left.each_ref().map(Vec::as_slice), next_right.each_ref().map(Vec::as_slice))
            .unwrap();
        assert!(matches!(
            collective.submit(first, CudaCollectiveSchedule::Serial),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective inputs do not match the current upload",
        ));

        assert_eq!(collective.submit(second, CudaCollectiveSchedule::Overlapped).unwrap().r#await(), Ok(()));
        assert!(matches!(
            collective.download(first, 1),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective outputs have not been published for these inputs",
        ));
        check_products(&mut collective, second, &next_left, &next_right);

        assert_eq!(collective.shutdown(), Ok(()));

        // Reversing the device order must preserve rank order in the output and reject the previous provider's inputs.
        let mut replacement = CudaAllGatherMatmul::new([1, 0], WIDTH).unwrap();
        let current =
            replacement.upload(left.each_ref().map(Vec::as_slice), right.each_ref().map(Vec::as_slice)).unwrap();
        assert!(matches!(
            replacement.submit(first, CudaCollectiveSchedule::Serial),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective inputs do not match the current upload",
        ));

        assert_eq!(replacement.submit(current, CudaCollectiveSchedule::Serial).unwrap().r#await(), Ok(()));
        assert!(matches!(
            replacement.download(first, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective outputs have not been published for these inputs",
        ));
        check_products(&mut replacement, current, &left, &right);

        assert_eq!(replacement.shutdown(), Ok(()));
    }

    #[test]
    fn test_cuda_all_gather_matmul_download() {
        let (mut provider, _) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();
        assert!(matches!(provider.download(generation, 1), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA collective outputs have not been published for these inputs"));

        assert_eq!(provider.submit(generation, SCHEDULE).unwrap().r#await(), Ok(()));
        assert_eq!(provider.download(generation, 1), Ok((vec![bf16::ONE; 2], vec![1f32; 2])));
        assert!(matches!(provider.download(generation, 2), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA collective rank must be zero or one"));
    }

    #[test]
    fn test_cuda_all_gather_matmul_shutdown() {
        let (provider, control) = session();
        control.failure.set(Some(Failure::Release));
        assert!(matches!(provider.shutdown(), Err(Error::Internal { message, .. }) if message == "release failed"));
        assert_eq!(control.releases.get(), 1);
    }

    #[test]
    fn test_cuda_all_gather_matmul_shutdown_forgotten_submission() {
        let (mut provider, control) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();
        std::mem::forget(provider.submit(generation, SCHEDULE).unwrap());

        assert!(matches!(provider.submit(generation, SCHEDULE), Err(Error::Unavailable { message, .. })
            if message == "CUDA collective completion is unknown"));
        assert!(matches!(provider.shutdown(), Err(Error::Unavailable { message, .. })
            if message == "CUDA collective completion is unknown"));
        assert_eq!(control.releases.get(), 0);
    }

    #[test]
    fn test_cuda_collective_submission_is_ready() {
        let (mut provider, control) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();
        let pending = provider.submit(generation, SCHEDULE).unwrap();

        assert_eq!(pending.is_ready(), Ok(false));
        assert_eq!(pending.is_ready(), Ok(true));
        assert_eq!(pending.r#await(), Ok(()));
        assert_eq!(control.polls.get(), 2);

        assert_eq!(provider.shutdown(), Ok(()));
        assert_eq!(control.releases.get(), 1);
    }

    #[test]
    fn test_cuda_collective_submission_await_after_failure() {
        let (mut provider, control) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();
        let pending = provider.submit(generation, SCHEDULE).unwrap();

        control.failure.set(Some(Failure::Poll));
        let error = pending.is_ready().unwrap_err();
        assert!(matches!(&error, Error::Submission { cause }
            if matches!(cause.as_ref(), Error::Internal { message, .. } if message == "unknown peer completion")));

        // Await must preserve the error already observed by the caller, even if a second poll would succeed.
        control.failure.set(None);
        assert_eq!(pending.r#await(), Err(error));
        assert_eq!(control.polls.get(), 1);
        assert!(provider.shutdown().is_err());
        assert_eq!(control.releases.get(), 0);
    }

    #[test]
    fn test_cuda_collective_submission_await_timeout() {
        let (mut provider, control) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();
        let mut pending = provider.submit(generation, SCHEDULE).unwrap();

        // Advance past the polling deadline without sleeping.
        pending.started -= Duration::from_secs(31);
        assert!(matches!(pending.r#await(), Err(Error::Submission { cause })
            if matches!(*cause, Error::Unavailable { ref message, .. }
                if message == "CUDA collective did not complete within 30 seconds")));
        assert!(provider.shutdown().is_err());
        assert_eq!(control.releases.get(), 0);
    }

    #[test]
    fn test_cuda_collective_submission_cancel() {
        let (mut provider, control) = session();
        let generation = provider.upload(INPUTS, INPUTS).unwrap();

        // Both cancellation and drop must revoke access to the previous results for this generation.
        for cancel in [true, false] {
            assert_eq!(provider.submit(generation, SCHEDULE).unwrap().r#await(), Ok(()));
            let pending = provider.submit(generation, SCHEDULE).unwrap();
            if cancel {
                assert_eq!(pending.cancel(), Ok(()));
            } else {
                drop(pending);
            }

            assert_eq!(control.polls.get(), 2);
            assert!(matches!(provider.download(generation, 0), Err(Error::InvalidArgument { message, .. })
                if message == "CUDA collective outputs have not been published for these inputs"));
        }

        drop(provider);
        assert_eq!(control.releases.get(), 1);
    }
}
