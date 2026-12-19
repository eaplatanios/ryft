//! Bound the temporary host buffers used by checkpoint workers.
//!
//! Give a [`Context`](crate::Context) a [`MemoryLimits`] value to share its limits across operations, including
//! background saves and loads. Use clones of the same value to share a budget between contexts. Creating a new value
//! or changing a limit with a builder starts a separate pool.
//!
//! The limits cover array payloads that Ryft stages, converts or transfers, including buffered multipart writes. They
//! exclude the caller's arrays, restored outputs, metadata, device memory and allocations inside storage or runtime
//! libraries. Custom handlers and formats are responsible for bounding their own allocations.
//!
//! A device transfer consumes the transfer budget and the corresponding read or write budget. Copying staged tiles
//! into the final checkpoint uses both read and write space. To avoid two multipart writers waiting for each other's
//! buffers, a finite write limit lets one worker at a time hold write space until it releases its last buffer. Managed
//! XLA saves can retain host tiles across the handoff to the worker. These tiles use up to half the finite write budget
//! across all saves and leave transfer space free between copies. A format or device that needs an entire element, part
//! or array at once can fail if the limit is too small.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use crate::statistics::StatisticsReservation;
use crate::{CheckpointError, CheckpointOperationContext};

// Each array of limits or charges uses the same order so a transfer can charge two budgets atomically.
const READ: usize = 0;
const WRITE: usize = 1;
const TRANSFER: usize = 2;

/// Shared limits in bytes for temporary host buffers. All three limits default to [`usize::MAX`].
///
/// Use [`Context::with_memory_limits`](crate::Context::with_memory_limits) to apply these limits. Workers can split a
/// large array into smaller transfers. A zero limit allows only operations that require no space in that budget.
///
/// Workers waiting for the same finite budget take turns in request order. When converting or transferring arrays,
/// each reader leaves room for the [decoder](crate::ArrayCheckpoint::read_scratch_bytes) alongside its own buffers.
/// A writer holding only its exclusive write space can wait for readers to release read or transfer space.
/// Other nested requests must fit immediately so two workers cannot each hold the space the other needs.
#[derive(Clone)]
pub struct MemoryLimits {
    /// Maximum bytes for reads, writes and transfers in that order.
    limits: [usize; 3],

    /// Whether device transfers adjust their chunk sizes to account for competing workers.
    adaptive_transfers: bool,

    /// Shared by all contexts using these limits.
    pool: Arc<Pool>,
}

impl MemoryLimits {
    /// Creates an unlimited pool.
    #[inline]
    pub fn new() -> Self {
        Self { limits: [usize::MAX; 3], adaptive_transfers: false, pool: Arc::default() }
    }

    /// Limits temporary buffers used for reading arrays, including conversion and uploads to a device.
    #[inline]
    pub fn with_read_bytes(self, bytes: usize) -> Self {
        Self { limits: [bytes, self.write_bytes(), self.transfer_bytes()], pool: Arc::default(), ..self }
    }

    /// Limits temporary buffers used for writing arrays, including downloads and multipart uploads to storage.
    /// A finite limit admits one writer at a time so it has space for both its output and the next input chunk.
    #[inline]
    pub fn with_write_bytes(self, bytes: usize) -> Self {
        Self { limits: [self.read_bytes(), bytes, self.transfer_bytes()], pool: Arc::default(), ..self }
    }

    /// Limits temporary host buffers for both directions of device transfer together.
    #[inline]
    pub fn with_transfer_bytes(self, bytes: usize) -> Self {
        Self { limits: [self.read_bytes(), self.write_bytes(), bytes], pool: Arc::default(), ..self }
    }

    /// Lets competing device transfers share a finite [transfer limit](Self::with_transfer_bytes) by using smaller
    /// chunks. After contention, the next chunk size targets the peak simultaneous transfer bytes divided among the
    /// competing workers. Uncontended transfers bring the target back toward the cap. The target never exceeds
    /// the configured limits, and a chunk can always hold one element when the limits permit it.
    ///
    /// The pool tracks reservations even without a statistics reporter. Whole buffers that cannot be split still
    /// use the fixed limits. Leave this disabled for reproducible chunk sizing.
    #[inline]
    pub fn with_adaptive_transfers(self, adaptive_transfers: bool) -> Self {
        Self { adaptive_transfers, pool: Arc::default(), ..self }
    }

    /// Returns the shared limit for temporary read buffers.
    #[inline]
    pub fn read_bytes(&self) -> usize {
        self.limits[READ]
    }

    /// Returns the shared limit for temporary write buffers.
    #[inline]
    pub fn write_bytes(&self) -> usize {
        self.limits[WRITE]
    }

    /// Returns the shared limit for transfers between host and device.
    #[inline]
    pub fn transfer_bytes(&self) -> usize {
        self.limits[TRANSFER]
    }

    /// Returns whether device transfers can adjust their chunk sizes when workers compete for transfer space.
    #[inline]
    pub fn adaptive_transfers(&self) -> bool {
        self.adaptive_transfers
    }
}

impl Default for MemoryLimits {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for MemoryLimits {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let [read, write, transfer] = self.limits.map(|limit| (limit != usize::MAX).then_some(limit));
        formatter
            .debug_struct("MemoryLimits")
            .field("read_bytes", &read)
            .field("write_bytes", &write)
            .field("transfer_bytes", &transfer)
            .field("adaptive_transfers", &self.adaptive_transfers)
            .finish()
    }
}

/// The budgets charged for one buffer. A transfer charges two budgets atomically but allocates the bytes only once.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Budget {
    /// Read from storage.
    Read,

    /// Write to storage.
    Write,

    /// Host tiles that follow a save from its caller to its worker.
    #[cfg(any(feature = "xla", test))]
    Retained,

    /// Copy staged tiles from temporary storage to the final format.
    Staging,

    /// Read from storage and upload to a device.
    #[cfg(any(feature = "xla", test))]
    Upload,

    /// Download from a device and write to storage.
    #[cfg(any(feature = "xla", test))]
    Download,
}

impl Budget {
    /// Returns the capacity available for working buffers after accounting for retained tiles.
    pub(crate) fn capacity(self, context: &CheckpointOperationContext) -> usize {
        let limits = context.memory_limits();
        let mut used = [0; 3];
        if limits.write_bytes() != usize::MAX && self.indices().contains(&WRITE) {
            let usage = limits.pool.usage.lock().expect("the checkpoint memory pool was poisoned");
            used[WRITE] = usage.retained;
        }
        self.available(limits, used)
    }

    /// Returns the largest buffer this worker can reserve alongside its buffers and the pool's retained tiles.
    /// Ordinary reservations on other threads can delay acquisition without reducing this limit.
    pub(crate) fn limit(self, context: &CheckpointOperationContext) -> usize {
        if self.available(context.memory_limits(), [0; 3]) == usize::MAX {
            return usize::MAX;
        }

        let limits = context.memory_limits();
        let usage = limits.pool.usage.lock().expect("the checkpoint memory pool was poisoned");
        self.available(limits, usage.committed(thread::current().id()))
    }

    /// Chooses a chunk size for a splittable transfer. Always leave room for at least one element when possible,
    /// including its conversion buffers. The caller still reserves the actual chunk size against the hard limits.
    #[cfg(any(feature = "xla", test))]
    pub(crate) fn transfer_limit(self, context: &CheckpointOperationContext, minimum: usize) -> usize {
        let limits = context.memory_limits();
        if !limits.adaptive_transfers() || limits.transfer_bytes() == usize::MAX {
            return self.limit(context);
        }

        let usage = limits.pool.usage.lock().expect("the checkpoint memory pool was poisoned");
        let limit = self.available(limits, usage.committed(thread::current().id()));
        if usage.transfer_workers > 1 {
            limit.min((usage.transfer_peak / usage.transfer_workers).max(minimum))
        } else {
            limit
        }
    }

    /// Reserves all the temporary bytes for a unit of work before allocating any of them. Keep the returned guard
    /// alive while the buffers are in use. Dropping it returns the bytes to the pool and wakes waiting workers.
    /// Waiters periodically poll for cancellation because a worker holding memory can still be blocked on I/O.
    pub(crate) fn reserve(
        self,
        context: &CheckpointOperationContext,
        bytes: usize,
    ) -> Result<Reservation, CheckpointError> {
        self.reserve_with_read_scratch(context, bytes, 0)
    }

    /// Keeps `scratch` bytes available for the format to reserve while decoding. Another reader must leave room
    /// for the buffer and the decoder together. Only live buffers contribute to the operation's statistics.
    pub(crate) fn reserve_with_read_scratch(
        self,
        context: &CheckpointOperationContext,
        bytes: usize,
        scratch: usize,
    ) -> Result<Reservation, CheckpointError> {
        Ok(self.acquire(context, bytes, scratch, true)?.unwrap())
    }

    /// Returns [`None`] if optional scratch would exceed a limit or delay an earlier request.
    pub(crate) fn try_reserve(
        self,
        context: &CheckpointOperationContext,
        bytes: usize,
    ) -> Result<Option<Reservation>, CheckpointError> {
        self.acquire(context, bytes, 0, false)
    }

    /// Reserves a buffer immediately or, for required buffers, queues the request behind earlier competitors.
    fn acquire(
        self,
        context: &CheckpointOperationContext,
        bytes: usize,
        scratch: usize,
        wait: bool,
    ) -> Result<Option<Reservation>, CheckpointError> {
        context.validate_not_canceled()?;
        let allocation = if bytes == 0 || self.available(context.memory_limits(), [0; 3]) == usize::MAX {
            None
        } else {
            let limits = context.memory_limits();
            let owner = thread::current().id();
            let pool = &limits.pool;
            let mut usage = pool.usage.lock().expect("the checkpoint memory pool was poisoned");
            let held = usage.held(owner);
            let reading = self.indices().contains(&READ) && limits.read_bytes() != usize::MAX;
            let scratch = if reading { scratch } else { 0 };
            let available = self.available(limits, usage.committed(owner));

            // Leave at least half the pool for transfers and writers across all saves.
            #[cfg(any(feature = "xla", test))]
            let available = if matches!(self, Self::Retained) {
                available.min(limits.write_bytes() / 2 - usage.retained)
            } else {
                available
            };

            if bytes > available {
                if !wait {
                    return Ok(None);
                }

                return Err(CheckpointError::InvalidArgument {
                    message: format!("the checkpoint buffer needs {bytes} bytes but its limit allows {available}"),
                });
            }

            if scratch > limits.read_bytes().saturating_sub(held[READ]).saturating_sub(bytes) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "a {bytes}-byte checkpoint buffer and {scratch} bytes of decoder scratch exceed the read limit",
                    ),
                });
            }

            // Keep a writer's share until its last buffer leaves. Otherwise, two multipart writers can each hold a
            // partial upload while waiting for the remaining space to allocate their next input chunk.
            let writing = self.indices().contains(&WRITE) && limits.write_bytes() != usize::MAX;

            #[cfg(any(feature = "xla", test))]
            let adaptive = self.indices().contains(&TRANSFER)
                && limits.adaptive_transfers()
                && limits.transfer_bytes() != usize::MAX;

            let nested = held != [0; 3];
            let mut queued = false;
            while bytes > self.available(limits, usage.total)
                || (reading && bytes + scratch > limits.read_bytes() - usage.read_charge(owner))
                || (writing && usage.total[WRITE] > held[WRITE] + usage.retained)
                || ((!nested || !wait) && usage.has_predecessor(limits, owner, self))
            {
                if !wait {
                    return Ok(None);
                }

                // A multipart writer can wait for an independent read or upload. Only one worker owns finite write
                // space, and no reader can wait for it while holding the bytes this writer needs. Never wait while
                // holding read or transfer space, which several workers can share.
                let exclusive_writer = writing && held[WRITE] != 0 && held[READ] == 0 && held[TRANSFER] == 0;
                if nested && !exclusive_writer {
                    return Err(CheckpointError::InvalidArgument {
                        message: "cannot wait for more space while holding a checkpoint buffer".to_string(),
                    });
                }

                if !queued {
                    usage.waiters.push((owner, self));
                    queued = true;

                    #[cfg(any(feature = "xla", test))]
                    if adaptive {
                        let active = usage.owners.values().filter(|used| used.bytes[TRANSFER] != 0).count();
                        if active != 0 {
                            let waiting =
                                usage.waiters.iter().filter(|(_, budget)| budget.indices().contains(&TRANSFER)).count();
                            usage.transfer_workers = active + waiting;
                        }
                    }
                }

                (usage, _) = pool
                    .released
                    .wait_timeout(usage, Duration::from_millis(20))
                    .expect("the checkpoint memory pool was poisoned");

                if let Err(error) = context.validate_not_canceled() {
                    usage.waiters.retain(|&(worker, _)| worker != owner);
                    pool.released.notify_all();
                    return Err(error);
                }
            }

            if queued {
                usage.waiters.retain(|&(worker, _)| worker != owner);
                pool.released.notify_all();
            }

            for &index in self.indices() {
                usage.total[index] += bytes;

                #[cfg(any(feature = "xla", test))]
                if matches!(self, Self::Retained) {
                    usage.retained += bytes;
                    continue;
                }

                usage.owners.entry(owner).or_default().bytes[index] += bytes;
            }

            let floor = (scratch != 0).then(|| held[READ] + bytes + scratch);
            if let Some(floor) = floor {
                usage.owners.get_mut(&owner).unwrap().read_floors.push(floor);
            }

            #[cfg(any(feature = "xla", test))]
            if adaptive {
                usage.transfer_peak = usage.transfer_peak.max(usage.total[TRANSFER]);
                if !queued && usage.total[TRANSFER] == bytes {
                    // A lone worker gets a larger share next time. Halve the previous demand so a brief lull does not
                    // immediately undo the sizing learned from a large group of competing transfers.
                    usage.transfer_workers = usage.transfer_workers.div_ceil(2);
                }
            }

            Some(Allocation { pool: pool.clone(), owner, budget: self, floor })
        };

        Ok(Some(Reservation { allocation, statistics: context.recorder().reserve(bytes) }))
    }

    /// Returns the applicable indices into [`MemoryLimits`].
    fn indices(self) -> &'static [usize] {
        match self {
            Self::Read => &[READ],
            Self::Write => &[WRITE],
            #[cfg(any(feature = "xla", test))]
            Self::Retained => &[WRITE],
            Self::Staging => &[READ, WRITE],
            #[cfg(any(feature = "xla", test))]
            Self::Upload => &[READ, TRANSFER],
            #[cfg(any(feature = "xla", test))]
            Self::Download => &[WRITE, TRANSFER],
        }
    }

    /// Returns the tightest remaining limit among the budgets this buffer needs.
    fn available(self, limits: &MemoryLimits, used: [usize; 3]) -> usize {
        self.indices().iter().map(|&index| limits.limits[index] - used[index]).min().unwrap()
    }
}

/// Keeps the reservation live until the associated buffer is released, even on an error or panic.
#[derive(Debug)]
pub(crate) struct Reservation {
    /// Charge to the shared pool when at least one limit applies.
    allocation: Option<Allocation>,

    /// Counts the payload once in this operation's peak usage, even when no limits were set.
    statistics: StatisticsReservation,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let Some(Allocation { pool, owner, budget, floor }) = &self.allocation else { return };

        // Another worker can reuse this space as soon as the pool unlocks. Retire the old charge first so the
        // operation's peak cannot include both buffers.
        let bytes = self.statistics.release();
        let mut usage = pool.usage.lock().expect("the checkpoint memory pool was poisoned");

        for &index in budget.indices() {
            usage.total[index] -= bytes;

            #[cfg(any(feature = "xla", test))]
            if matches!(budget, Budget::Retained) {
                usage.retained -= bytes;
                continue;
            }

            usage.owners.get_mut(owner).unwrap().bytes[index] -= bytes;
        }

        if let Some(floor) = floor {
            let floors = &mut usage.owners.get_mut(owner).unwrap().read_floors;
            floors.swap_remove(floors.iter().position(|value| value == floor).unwrap());
        }

        if usage.held(*owner) == [0; 3] {
            usage.owners.remove(owner);
        }

        pool.released.notify_all();
    }
}

/// Identifies the charges to release when a buffer leaves a finite pool.
#[derive(Debug)]
struct Allocation {
    /// Pool shared by all workers using the same limits.
    pool: Arc<Pool>,

    /// Worker that acquired the buffer, even if another worker releases it.
    owner: ThreadId,

    /// Budgets charged for the buffer.
    budget: Budget,

    /// Minimum read space promised to the worker while decoding.
    floor: Option<usize>,
}

/// Synchronizes workers sharing one set of limits.
#[derive(Debug, Default)]
struct Pool {
    /// Charges tracked for active buffers.
    usage: Mutex<Usage>,

    /// Wakes waiting workers whenever another buffer is released.
    released: Condvar,
}

/// Charges under the pool lock. Worker totals also track nested buffers such as multipart output and its input.
#[derive(Debug, Default)]
struct Usage {
    /// Combined read, write and transfer bytes.
    total: [usize; 3],

    /// Part of the write total held across worker handoffs, independent of the active streaming writer.
    retained: usize,

    /// Contributions of workers currently holding buffers.
    owners: HashMap<ThreadId, WorkerUsage>,

    /// Pending reservations in arrival order. Each thread waits on at most one synchronous reservation.
    waiters: Vec<(ThreadId, Budget)>,

    /// Largest simultaneous transfer reservation seen by this pool.
    #[cfg(any(feature = "xla", test))]
    transfer_peak: usize,

    /// Number of workers that shared or waited for transfer space at the most recent contention.
    #[cfg(any(feature = "xla", test))]
    transfer_workers: usize,
}

impl Usage {
    /// Includes staged tiles when sizing working buffers on either side of a handoff.
    fn committed(&self, owner: ThreadId) -> [usize; 3] {
        let mut held = self.held(owner);
        held[WRITE] += self.retained;
        held
    }

    /// Returns the charge for this worker, including any enclosing operation on the same pool.
    fn held(&self, owner: ThreadId) -> [usize; 3] {
        self.owners.get(&owner).map(|usage| usage.bytes).unwrap_or_default()
    }

    /// Counts each other worker's read buffers or its promised space, whichever is larger. The owner can reuse
    /// its own space for each decoded chunk without charging it twice.
    fn read_charge(&self, owner: ThreadId) -> usize {
        self.owners
            .iter()
            .map(|(&worker, usage)| {
                if worker == owner {
                    usage.bytes[READ]
                } else {
                    usage.read_floors.iter().copied().fold(usage.bytes[READ], usize::max)
                }
            })
            .sum()
    }

    /// An earlier request for an overlapping finite budget takes precedence even if a smaller request fits now.
    fn has_predecessor(&self, limits: &MemoryLimits, owner: ThreadId, budget: Budget) -> bool {
        self.waiters.iter().take_while(|(worker, _)| *worker != owner).any(|(_, earlier)| {
            earlier
                .indices()
                .iter()
                .any(|index| limits.limits[*index] != usize::MAX && budget.indices().contains(index))
        })
    }
}

/// Buffers owned by one worker in a shared memory pool.
#[derive(Debug, Default)]
struct WorkerUsage {
    /// Live read, write and transfer buffers.
    bytes: [usize; 3],

    /// Minimum read bytes this worker needs until each enclosing reservation completes.
    read_floors: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use std::panic::catch_unwind;
    use std::sync::mpsc::channel;
    use std::time::Instant;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{Array, ArrayType, DataType};

    use crate::formats::tests::TestFormat;
    use crate::{
        AsyncResponse, Cancellation, CheckpointOperation, Context, HostArrayHandler, ParameterizedHandler,
        ParameterizedOptions, SaveOptions,
    };

    use super::*;

    /// Lets the caller arrange an exact queue order before releasing a held reservation.
    fn wait_for_requests(limits: &MemoryLimits, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while limits.pool.usage.lock().unwrap().waiters.len() < count {
            assert!(Instant::now() < deadline, "expected {count} waiting workers");
            thread::yield_now();
        }
    }

    #[test]
    fn test_memory_limits_new() {
        let limits = MemoryLimits::new();
        assert_eq!(limits.read_bytes(), usize::MAX);
        assert_eq!(limits.write_bytes(), usize::MAX);
        assert_eq!(limits.transfer_bytes(), usize::MAX);
        assert!(!limits.adaptive_transfers());
    }

    #[test]
    fn test_memory_limits_with_read_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        assert_eq!(limits.read_bytes(), 8);
        let context = CheckpointOperationContext::from(limits);

        // Keep six bytes in use while checking how much space another read can claim.
        let buffer = Budget::Read.reserve(&context, 6).unwrap();
        assert_eq!(Budget::Read.limit(&context), 2);
        assert_eq!(Budget::Write.limit(&context), usize::MAX);
        assert!(matches!(
            Budget::Read.reserve(&context, 3),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the checkpoint buffer needs 3 bytes but its limit allows 2",
        ));

        // Release the buffer before checking that the full read budget is available again.
        drop(buffer);
        assert_eq!(Budget::Read.limit(&context), 8);
    }

    #[test]
    fn test_memory_limits_with_write_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(6);
        assert_eq!(limits.write_bytes(), 6);
        let context = CheckpointOperationContext::from(limits);

        // Keep the writer's current part in memory while staging the next chunk.
        let _part = Budget::Write.reserve(&context, 2).unwrap();

        // Staging uses both budgets. Hold both reservations while checking the remaining capacity.
        let _staged = Budget::Staging.reserve(&context, 4).unwrap();
        assert_eq!(Budget::Write.limit(&context), 0);
        assert_eq!(Budget::Read.limit(&context), 4);
        assert_eq!(Budget::Staging.limit(&context), 0);
    }

    #[test]
    fn test_memory_limits_with_transfer_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(16).with_transfer_bytes(8);
        assert_eq!(limits.transfer_bytes(), 8);

        let context = CheckpointOperationContext::from(limits);

        // An upload holds space in both the read and transfer budgets until the device has the data.
        let _upload = Budget::Upload.reserve(&context, 6).unwrap();
        assert_eq!(Budget::Read.limit(&context), 10);
        assert_eq!(Budget::Download.transfer_limit(&context, 4), 2);

        // A concurrent download uses the last two bytes of the shared transfer budget.
        let _download = Budget::Download.reserve(&context, 2).unwrap();
        assert_eq!(Budget::Upload.limit(&context), 0);
    }

    #[test]
    fn test_memory_limits_with_adaptive_transfers() {
        let limits = MemoryLimits::new().with_adaptive_transfers(true).with_read_bytes(12).with_transfer_bytes(16);
        let context = CheckpointOperationContext::from(limits.clone());
        assert_eq!(Budget::Upload.transfer_limit(&context, 1), 12);

        thread::scope(|scope| {
            // Keep one upload live until a second worker requests the same space.
            let first = Budget::Upload.reserve(&context, 12).unwrap();
            let other = CheckpointOperationContext::from(limits.clone());
            let second = scope.spawn(move || Budget::Upload.reserve(&other, 12).map(drop));
            wait_for_requests(&limits, 1);

            // Let the second transfer finish before reading the pool's next target.
            drop(first);
            assert_eq!(second.join().unwrap(), Ok(()));
        });

        // The observed peak was 12 bytes, even though the transfer cap was 16. Both workers get a six-byte target. A
        // larger element can still fit, and neither limit can be exceeded.
        assert_eq!(Budget::Download.transfer_limit(&context, 1), 6);
        assert_eq!(Budget::Upload.transfer_limit(&context, 8), 8);
        assert_eq!(Budget::Upload.transfer_limit(&context, 20), 12);
        assert_eq!(Budget::Download.transfer_limit(&context, 20), 16);

        // A lone download lets the next transfer use the full cap again.
        assert_eq!(Budget::Download.reserve(&context, 6).map(drop), Ok(()));
        assert_eq!(Budget::Download.transfer_limit(&context, 1), 16);
    }

    #[test]
    fn test_memory_limits_read_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let context = CheckpointOperationContext::from(limits.clone());

        // Live buffers reduce the available space, while the configured limit stays fixed.
        let _buffer = Budget::Read.reserve(&context, 5).unwrap();
        assert_eq!(limits.read_bytes(), 8);
        assert_eq!(Budget::Read.limit(&context), 3);
    }

    #[test]
    fn test_memory_limits_write_bytes() {
        let limits = MemoryLimits::new().with_write_bytes(0);
        assert_eq!(limits.clone().with_write_bytes(4).write_bytes(), 4);
        assert_eq!(limits.write_bytes(), 0);
    }

    #[test]
    fn test_memory_limits_transfer_bytes() {
        let limits = MemoryLimits::new().with_transfer_bytes(32).with_adaptive_transfers(true).with_read_bytes(8);
        assert_eq!(limits.transfer_bytes(), 32);
        assert_eq!(Budget::Upload.capacity(&CheckpointOperationContext::from(limits)), 8);
    }

    #[test]
    fn test_memory_limits_adaptive_transfers() {
        let limits = MemoryLimits::new().with_adaptive_transfers(true).with_transfer_bytes(64);
        assert!(limits.adaptive_transfers());
        assert!(!limits.with_adaptive_transfers(false).adaptive_transfers());
    }

    #[test]
    fn test_memory_limits_debug() {
        let limits = MemoryLimits::new().with_read_bytes(0).with_adaptive_transfers(true);
        assert_eq!(
            format!("{limits:?}"),
            "MemoryLimits { read_bytes: Some(0), write_bytes: None, transfer_bytes: None, adaptive_transfers: true }",
        );
    }

    #[test]
    fn test_budget_reserve_panic() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let result = catch_unwind(|| {
            let context = CheckpointOperationContext::from(limits.clone());

            // Leave the entire budget reserved so unwinding must release it.
            let _buffer = Budget::Read.reserve(&context, 8).unwrap();
            panic!("interrupted conversion")
        });
        assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"interrupted conversion"));
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_budget_reserve_concurrent_loads() {
        let temporary = tempdir().unwrap();
        let source = temporary.path().join("source");
        let copy = temporary.path().join("copy");
        let values = Array::vector(vec![7i32; 8]).unwrap();
        let target = ArrayType::new_static(DataType::I16, [8]);
        let expected = Array::vector(vec![7i16; 8]).unwrap();
        let limits = MemoryLimits::new().with_read_bytes(12).with_write_bytes(12);
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat))
            .with_options(ParameterizedOptions::new().with_data_type_conversion(true));
        let (sender, receiver) = channel();
        let context =
            Context::new(handler).with_memory_limits(limits.clone()).with_statistics_reporter(move |report| {
                if report.operation() == CheckpointOperation::Load {
                    sender.send(report.peak_reserved_bytes()).unwrap();
                }
            });
        context.save(&source, &values, &SaveOptions::new()).unwrap();

        // Exhaust the shared read budget. A writer can still finish before either conversion begins.
        let held = Budget::Read.reserve(&CheckpointOperationContext::from(limits.clone()), 12).unwrap();
        let mut first = context.load_async(&source, target.clone()).unwrap();
        let mut canceled = context.load_async(&source, target.clone()).unwrap();
        let mut second = context.clone().load_async(&source, target).unwrap();
        let mut save = context.save_async(&copy, values, SaveOptions::new()).unwrap();
        let timeout = Some(Duration::from_secs(10));
        let saved = save.result(timeout);
        let cancellation = canceled.cancel();
        let result = canceled.result(timeout);
        let blocked = first.result(Some(Duration::ZERO));

        // Unblock both loads before the assertions. If one fails, dropping the responses joins the waiting workers.
        drop(held);
        assert_eq!(saved, Ok(()));
        assert_eq!(cancellation, Cancellation::Requested);
        assert_eq!(result, Err(CheckpointError::Canceled));
        assert_eq!(
            blocked,
            Err(CheckpointError::Timeout {
                message: "the asynchronous operation did not finish within 0ns".to_string(),
            }),
        );

        assert_eq!(first.result(timeout), Ok(expected.clone()));
        assert_eq!(second.result(timeout), Ok(expected));
        assert_eq!(receiver.try_iter().collect::<Vec<_>>(), vec![0, 12, 12]);
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_budget_reserve_fairness() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(8);
        let context = CheckpointOperationContext::from(limits.clone());
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Keep two bytes free. A later one-byte load would otherwise overtake the earlier full-buffer load.
            let held = Budget::Read.reserve(&context, 6).unwrap();
            scope.spawn(|| {
                // Send while the entire budget is held, before another worker can begin reading.
                let _large = Budget::Upload.reserve(&context, 8).unwrap();
                sender.send(8).unwrap();
            });
            wait_for_requests(&limits, 1);
            scope.spawn(|| {
                // The smaller load must wait its turn even though it would fit.
                let _small = Budget::Read.reserve(&context, 1).unwrap();
                sender.send(1).unwrap();
            });
            wait_for_requests(&limits, 2);

            // Optional reads yield to the queue. An independent writer can proceed immediately.
            assert!(Budget::Read.try_reserve(&context, 1).unwrap().is_none());
            assert!(Budget::Write.try_reserve(&context, 8).unwrap().is_some());

            // Allow both readers to finish in order.
            drop(held);
        });
        assert_eq!(receiver.try_iter().collect::<Vec<_>>(), vec![8, 1]);
        assert!(limits.pool.usage.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn test_budget_reserve_nested() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let context = CheckpointOperationContext::from(limits);

        // Keep half the shared capacity occupied until the second worker tries to grow its buffer.
        let held = Budget::Read.reserve(&context, 4).unwrap();
        let mut response = AsyncResponse::spawn("load", "weights", &context, |context| {
            // Two workers must never each hold half the pool while waiting to grow their buffers.
            let _read = Budget::Read.reserve(context, 4)?;
            assert!(Budget::Read.try_reserve(context, 1)?.is_none());
            Budget::Read.reserve(context, 1).map(drop)
        })
        .unwrap();
        let result = response.result(Some(Duration::from_secs(10)));

        // Ensure that even a timed-out worker can finish before the response joins it.
        drop(held);
        assert_eq!(
            result,
            Err(CheckpointError::InvalidArgument {
                message: "cannot wait for more space while holding a checkpoint buffer".to_string(),
            }),
        );
    }

    #[test]
    fn test_budget_reserve_multipart_writer() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(16).with_transfer_bytes(8);
        let context = CheckpointOperationContext::from(limits.clone());
        let check_input = |input: Budget| {
            thread::scope(|scope| {
                let upload = Budget::Upload.reserve(&context, 8).unwrap();
                let writer = scope.spawn(|| {
                    // Keep the multipart output live while waiting for the input to become available.
                    let _part = Budget::Write.reserve(&context, 8)?;
                    input.reserve(&context, 8).map(drop)
                });
                wait_for_requests(&limits, 1);

                // Free the read and transfer budgets so the writer can supply its next part.
                drop(upload);
                assert_eq!(writer.join().unwrap(), Ok(()));
            });
        };
        check_input(Budget::Download);
        check_input(Budget::Staging);
    }

    #[test]
    fn test_budget_reserve_competing_writers() {
        let limits = MemoryLimits::new().with_write_bytes(8);
        let context = CheckpointOperationContext::from(limits.clone());
        thread::scope(|scope| {
            // Each writer needs a four-byte output part and a four-byte input. If both reserve their parts first,
            // neither has space to finish its upload.
            let first = Budget::Write.reserve(&context, 4).unwrap();
            let second = scope.spawn(|| {
                // The output remains live until the next input is written.
                let _part = Budget::Write.reserve(&context, 4)?;
                Budget::Staging.reserve(&context, 4).map(drop)
            });
            wait_for_requests(&limits, 1);

            let charged = limits.pool.usage.lock().unwrap().total[WRITE];
            assert_eq!(charged, 4);
            assert_eq!(Budget::Download.reserve(&context, 4).map(drop), Ok(()));

            // The queued writer can now claim both the part and its input.
            drop(first);
            assert_eq!(second.join().unwrap(), Ok(()));
        });
    }

    #[test]
    fn test_budget_reserve_cancel_waiter() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let first = CheckpointOperationContext::from(limits.clone());
        let second = CheckpointOperationContext::from(limits.clone());
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Both loads must wait until the first request is canceled. The smaller request can then use the remaining
            // two bytes without waiting for the original reservation to be released.
            let held = Budget::Read.reserve(&second, 6).unwrap();
            let large = scope.spawn(|| Budget::Read.reserve(&first, 8).map(drop));
            wait_for_requests(&limits, 1);
            scope.spawn(|| sender.send(Budget::Read.reserve(&second, 2).map(drop)).unwrap());
            wait_for_requests(&limits, 2);

            assert_eq!(first.cancel(), Cancellation::Requested);
            assert_eq!(receiver.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
            assert_eq!(large.join().unwrap(), Err(CheckpointError::Canceled));

            // Release the test's reservation before checking for leaked buffers.
            drop(held);
        });
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
        assert!(limits.pool.usage.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn test_budget_retained() {
        let limits = MemoryLimits::new().with_write_bytes(17).with_transfer_bytes(5);
        let caller = CheckpointOperationContext::from(limits.clone());
        let worker = CheckpointOperationContext::from(limits.clone());
        let first = Budget::Retained.try_reserve(&caller, 5).unwrap().unwrap();
        assert_eq!(Budget::Write.capacity(&worker), 12);
        assert_eq!(Budget::Download.limit(&worker), 5);
        assert!(Budget::Retained.try_reserve(&worker, 4).unwrap().is_none());
        let second = Budget::Retained.try_reserve(&worker, 3).unwrap().unwrap();
        assert_eq!(Budget::Staging.limit(&caller), 9);

        thread::scope(|scope| {
            scope
                .spawn(|| {
                    // The worker can fill the remaining space with an output part and its input.
                    let part = Budget::Write.reserve(&worker, 4).unwrap();
                    assert_eq!(Budget::Write.limit(&worker), 5);
                    let input = Budget::Download.reserve(&worker, 5).unwrap();
                    assert_eq!(Budget::Write.limit(&worker), 0);
                    assert_eq!(limits.pool.usage.lock().unwrap().total[WRITE], 17);

                    // Retire the transfer and part before releasing the earlier save's retained tiles.
                    drop((input, part, first));

                    assert_eq!(Budget::Write.limit(&worker), 14);
                })
                .join()
                .unwrap();
        });

        assert_eq!(Budget::Write.limit(&caller), 14);

        // The last retained allocation may be released on either thread.
        drop(second);

        assert_eq!(Budget::Write.capacity(&caller), 17);
        assert_eq!(limits.pool.usage.lock().unwrap().total, [0; 3]);
    }

    #[test]
    fn test_budget_reserve_with_read_scratch() {
        let limits = MemoryLimits::new().with_read_bytes(12).with_transfer_bytes(4);
        let first = CheckpointOperationContext::from(limits.clone());
        let second = CheckpointOperationContext::from(limits.clone());
        assert!(matches!(
            Budget::Upload.reserve_with_read_scratch(&first, 4, 9),
            Err(CheckpointError::InvalidArgument { message })
                if message == "a 4-byte checkpoint buffer and 9 bytes of decoder scratch exceed the read limit",
        ));

        thread::scope(|scope| {
            // Both destinations would fit, but the two decoders need more than the available space. Admit the second
            // destination only when its decoder can run.
            let upload = Budget::Upload.reserve_with_read_scratch(&first, 4, 8).unwrap();
            let other = scope.spawn(|| {
                // Keep the host destination live through the read, as in a chunked conversion.
                let _destination = Budget::Read.reserve_with_read_scratch(&second, 4, 8)?;
                Budget::Read.reserve(&second, 8).map(drop)
            });
            wait_for_requests(&limits, 1);

            // The upload can reuse the promised space for successive chunks, even while a second reader waits.
            assert_eq!(Budget::Upload.limit(&first), 0);
            assert_eq!(Budget::Read.limit(&first), 8);
            assert_eq!(Budget::Read.reserve(&first, 8).map(drop), Ok(()));
            assert_eq!(Budget::Read.reserve(&first, 8).map(drop), Ok(()));

            // The queued host reader can now use the entire read budget.
            drop(upload);
            assert_eq!(other.join().unwrap(), Ok(()));
        });
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_budget_reserve_with_read_scratch_parallel() {
        let limits = MemoryLimits::new().with_read_bytes(24).with_write_bytes(4);
        let first = CheckpointOperationContext::from(limits.clone());
        let second = CheckpointOperationContext::from(limits);
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Staging charges four bytes against both budgets. Decoding uses only the read budget.
            let _staged = Budget::Staging.reserve_with_read_scratch(&first, 4, 8).unwrap();
            assert_eq!(Budget::Write.limit(&first), 0);

            // A live decoder consumes its promised bytes once. A second reader can use the remaining twelve.
            let _decoder = Budget::Read.reserve(&first, 8).unwrap();
            scope.spawn(|| {
                // Hold the second destination until the corresponding decoder has finished.
                let _read = Budget::Read.reserve_with_read_scratch(&second, 4, 8).unwrap();
                sender.send(Budget::Read.reserve(&second, 8).map(drop)).unwrap();
            });
            assert_eq!(receiver.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
        });
    }

    #[test]
    fn test_budget_try_reserve() {
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(8));
        assert!(Budget::Read.try_reserve(&context, 9).unwrap().is_none());
        assert!(Budget::Read.try_reserve(&context, 8).unwrap().is_some());
        assert_eq!(context.cancel(), Cancellation::Requested);
        assert!(matches!(Budget::Read.try_reserve(&context, 1), Err(CheckpointError::Canceled)));
    }
}
