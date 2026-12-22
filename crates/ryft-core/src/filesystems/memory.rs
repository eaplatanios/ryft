//! Bound the temporary host buffers of concurrent transfers.
//!
//! Attach [`MemoryLimits`] to the [`TransferContext`] of each operation to share its limits across operations and their
//! worker threads. Use clones of the same value to share its memory. Creating a new value or changing a limit with a
//! builder starts a separate pool.
//!
//! The limits cover the buffers that callers reserve through a [`MemoryBudget`] before allocating them. The file
//! systems reserve their own upload parts and the combined buffers of nearby reads. Memory that a caller supplies or
//! receives (e.g., the bytes of a whole file) and allocations inside storage libraries are not included. A library that
//! stages or converts data must reserve its own buffers.
//!
//! A device transfer consumes the transfer budget and the corresponding read or write budget. Copying from one file to
//! another uses both read and write space. To avoid two multipart writers waiting for each other's buffers, a finite
//! write limit lets one worker at a time hold write space until it releases its last buffer. Buffers handed from one
//! worker to another can be retained across that handoff. They use up to half the finite write budget across all
//! operations and leave transfer space free between copies. An operation that needs an entire element, part or array at
//! once can fail if the limit is too small.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use crate::filesystems::FileSystemError;
use crate::filesystems::transfers::{TransferContext, TransferObserver};

// Each array of limits or charges uses the same order so a transfer can charge two budgets atomically.
const READ: usize = 0;
const WRITE: usize = 1;
const TRANSFER: usize = 2;

/// Shared limits in bytes for temporary host buffers. All three limits default to [`usize::MAX`].
///
/// Convert the limits to a [`TransferContext`] to apply them to an operation. Workers can split a large array into
/// smaller transfers. A zero limit allows only operations that require no space in that budget.
///
/// Workers waiting for the same finite budget take turns in request order. A reader can also [leave room for a
/// decoder](MemoryBudget::reserve_with_read_scratch) alongside its own buffers. A writer holding only its exclusive
/// write space can wait for readers to release read or transfer space. Other nested requests must fit immediately so
/// two workers cannot each hold the space the other needs.
#[derive(Clone)]
pub struct MemoryLimits {
    /// Maximum bytes for reads, writes and transfers in that order.
    limits: [usize; 3],

    /// Whether device transfers adjust their chunk sizes to account for competing workers.
    adaptive_transfers: bool,

    /// Shared by all operations using these limits.
    pool: Arc<Pool>,
}

impl MemoryLimits {
    /// Creates an unlimited pool.
    #[inline]
    pub fn new() -> Self {
        Self { limits: [usize::MAX; 3], adaptive_transfers: false, pool: Arc::default() }
    }

    /// Limits temporary buffers used for reading arrays, including conversion and uploads to a device.
    pub fn with_read_bytes(self, bytes: usize) -> Self {
        Self { limits: [bytes, self.write_bytes(), self.transfer_bytes()], pool: Arc::default(), ..self }
    }

    /// Limits temporary buffers used for writing arrays, including downloads and multipart uploads to storage.
    /// A finite limit admits one writer at a time so it has space for both its output and the next input chunk.
    pub fn with_write_bytes(self, bytes: usize) -> Self {
        Self { limits: [self.read_bytes(), bytes, self.transfer_bytes()], pool: Arc::default(), ..self }
    }

    /// Limits temporary host buffers for both directions of device transfer together.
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

/// The [limits](MemoryLimits) charged for one buffer. A device transfer charges two limits atomically but allocates the
/// bytes only once.
///
/// Call [`Self::limit`] to choose a buffer size and [`Self::reserve`] before allocating the buffer. Libraries built on
/// [`FileSystem`](crate::filesystems::FileSystem) use this to count the buffers that they stage, decode or transfer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MemoryBudget {
    /// Read from storage.
    Read,

    /// Write to storage.
    Write,

    /// Keep host buffers across a handoff between workers. Combine this with [`Self::try_reserve`], since at most half
    /// of a finite write limit can be retained.
    Retained,

    /// Read from storage and write to storage through one buffer.
    Staging,

    /// Read from storage and upload to a device.
    Upload,

    /// Download from a device and write to storage.
    Download,
}

impl MemoryBudget {
    /// Returns the capacity available for working buffers after accounting for [retained](Self::Retained) ones. Returns
    /// [`usize::MAX`] if no limit applies.
    pub fn capacity(self, context: &TransferContext) -> usize {
        let limits = context.memory_limits();
        let mut used = [0; 3];
        if limits.write_bytes() != usize::MAX && self.indices().contains(&WRITE) {
            let usage = limits.pool.usage.lock().expect("the memory pool was poisoned");
            used[WRITE] = usage.retained;
        }
        self.available(limits, used)
    }

    /// Returns the largest buffer this worker can reserve alongside its own buffers and all [retained](Self::Retained)
    /// ones. Ordinary reservations on other threads can delay acquisition without reducing this limit.
    pub fn limit(self, context: &TransferContext) -> usize {
        if self.available(context.memory_limits(), [0; 3]) == usize::MAX {
            return usize::MAX;
        }

        let limits = context.memory_limits();
        let usage = limits.pool.usage.lock().expect("the memory pool was poisoned");
        self.available(limits, usage.committed(thread::current().id()))
    }

    /// Chooses a chunk size for a splittable transfer. Always leave room for at least one element when possible,
    /// including its conversion buffers. The caller still reserves the actual chunk size against the hard limits.
    ///
    /// The result differs from [`Self::limit`] only with [adaptive transfers](MemoryLimits::with_adaptive_transfers).
    /// It never exceeds that limit, even if `minimum` does.
    pub fn transfer_limit(self, context: &TransferContext, minimum: usize) -> usize {
        let limits = context.memory_limits();
        if !limits.adaptive_transfers() || limits.transfer_bytes() == usize::MAX {
            return self.limit(context);
        }

        let usage = limits.pool.usage.lock().expect("the memory pool was poisoned");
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
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if the buffer exceeds a limit, or if this worker already holds a
    /// buffer and would have to wait for more space. Returns [`FileSystemError::Canceled`] if the operation is canceled
    /// before the space becomes available.
    pub fn reserve(self, context: &TransferContext, bytes: usize) -> Result<MemoryReservation, FileSystemError> {
        self.reserve_with_read_scratch(context, bytes, 0)
    }

    /// Reserves `bytes` like [`Self::reserve`] and keeps `scratch` more bytes available for a decoder to reserve on
    /// this thread. Another reader must leave room for the buffer and the decoder together. Only live buffers
    /// contribute to the memory that a [`TransferObserver`] sees.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::reserve`], and [`FileSystemError::InvalidArgument`] if the buffer and the decoder
    /// cannot fit within the read limit together.
    pub fn reserve_with_read_scratch(
        self,
        context: &TransferContext,
        bytes: usize,
        scratch: usize,
    ) -> Result<MemoryReservation, FileSystemError> {
        Ok(self.acquire(context, bytes, scratch, true)?.unwrap())
    }

    /// Reserves `bytes` for an optional buffer without waiting. Returns [`None`] if the buffer would exceed a limit or
    /// delay an earlier request.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Canceled`] if the operation was canceled.
    pub fn try_reserve(
        self,
        context: &TransferContext,
        bytes: usize,
    ) -> Result<Option<MemoryReservation>, FileSystemError> {
        self.acquire(context, bytes, 0, false)
    }

    /// Reserves a buffer immediately or, for required buffers, queues the request behind earlier competitors.
    fn acquire(
        self,
        context: &TransferContext,
        bytes: usize,
        scratch: usize,
        wait: bool,
    ) -> Result<Option<MemoryReservation>, FileSystemError> {
        context.validate_not_canceled()?;
        let allocation = if bytes == 0 || self.available(context.memory_limits(), [0; 3]) == usize::MAX {
            None
        } else {
            let limits = context.memory_limits();
            let owner = thread::current().id();
            let pool = &limits.pool;
            let mut usage = pool.usage.lock().expect("the memory pool was poisoned");
            let held = usage.held(owner);
            let reading = self.indices().contains(&READ) && limits.read_bytes() != usize::MAX;
            let scratch = if reading { scratch } else { 0 };
            let available = self.available(limits, usage.committed(owner));

            // Leave at least half the pool for transfers and writers across all operations.
            let available = if matches!(self, Self::Retained) {
                available.min(limits.write_bytes() / 2 - usage.retained)
            } else {
                available
            };

            if bytes > available {
                if !wait {
                    return Ok(None);
                }

                return Err(FileSystemError::InvalidArgument {
                    message: format!("the buffer needs {bytes} bytes but its limit allows {available}"),
                });
            }

            if scratch > limits.read_bytes().saturating_sub(held[READ]).saturating_sub(bytes) {
                return Err(FileSystemError::InvalidArgument {
                    message: format!(
                        "a {bytes}-byte buffer and {scratch} bytes of decoder scratch exceed the read limit",
                    ),
                });
            }

            // Keep a writer's share until its last buffer leaves. Otherwise, two multipart writers can each hold a
            // partial upload while waiting for the remaining space to allocate their next input chunk.
            let writing = self.indices().contains(&WRITE) && limits.write_bytes() != usize::MAX;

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
                    return Err(FileSystemError::InvalidArgument {
                        message: "cannot wait for more space while holding another buffer".to_string(),
                    });
                }

                if !queued {
                    usage.waiters.push((owner, self));
                    queued = true;

                    if adaptive {
                        let active = usage.owners.values().filter(|used| used.bytes[TRANSFER] != 0).count();
                        if active != 0 {
                            let waiting =
                                usage.waiters.iter().filter(|(_, budget)| budget.indices().contains(&TRANSFER)).count();
                            usage.transfer_workers = active + waiting;
                        }
                    }
                }

                (usage, _) =
                    pool.released.wait_timeout(usage, Duration::from_millis(20)).expect("the memory pool was poisoned");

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

        Ok(Some(MemoryReservation::new(context, bytes, allocation)))
    }

    /// Returns the applicable indices into [`MemoryLimits`].
    fn indices(self) -> &'static [usize] {
        match self {
            Self::Read => &[READ],
            Self::Write => &[WRITE],
            Self::Retained => &[WRITE],
            Self::Staging => &[READ, WRITE],
            Self::Upload => &[READ, TRANSFER],
            Self::Download => &[WRITE, TRANSFER],
        }
    }

    /// Returns the tightest remaining limit among the budgets this buffer needs.
    fn available(self, limits: &MemoryLimits, used: [usize; 3]) -> usize {
        self.indices().iter().map(|&index| limits.limits[index] - used[index]).min().unwrap()
    }
}

/// Space for a temporary buffer, reserved through a [`MemoryBudget`]. Keep this guard for as long as the buffer is in
/// use. Dropping it returns the space, even on an error or panic. The guard can move to another thread along with its
/// buffer.
#[derive(Debug)]
pub struct MemoryReservation {
    /// Charge to the shared pool when at least one limit applies.
    allocation: Option<Allocation>,

    /// Observer of the operation that reserved the space. It counts the buffer once, even when no limits were set.
    observer: Option<Arc<dyn TransferObserver>>,

    /// Size of the buffer.
    bytes: usize,
}

impl MemoryReservation {
    /// Reports a buffer of `bytes` bytes to the observer of `context` without charging it to any limit. Use this for a
    /// buffer that is already allocated or that must exist regardless of the limits, so that the peak memory of the
    /// operation still includes it.
    pub fn uncharged(context: &TransferContext, bytes: usize) -> Self {
        Self::new(context, bytes, None)
    }

    /// Reports a buffer to the observer of `context` after charging `allocation` to its pool.
    fn new(context: &TransferContext, bytes: usize, allocation: Option<Allocation>) -> Self {
        let observer = context.observer().cloned();
        if let Some(observer) = &observer {
            observer.record_memory_reserved(bytes);
        }

        Self { allocation, observer, bytes }
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        // Another worker can reuse this space as soon as the pool unlocks. Report the release first so that the
        // operation's peak cannot include both buffers.
        if let Some(observer) = &self.observer {
            observer.record_memory_released(self.bytes);
        }

        let Some(Allocation { pool, owner, budget, floor }) = &self.allocation else { return };
        let bytes = self.bytes;
        let mut usage = pool.usage.lock().expect("the memory pool was poisoned");

        for &index in budget.indices() {
            usage.total[index] -= bytes;

            if matches!(budget, MemoryBudget::Retained) {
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
    budget: MemoryBudget,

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
    waiters: Vec<(ThreadId, MemoryBudget)>,

    /// Largest simultaneous transfer reservation seen by this pool.
    transfer_peak: usize,

    /// Number of workers that shared or waited for transfer space at the most recent contention.
    transfer_workers: usize,
}

impl Usage {
    /// Includes retained buffers when sizing working buffers on either side of a handoff.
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
    fn has_predecessor(&self, limits: &MemoryLimits, owner: ThreadId, budget: MemoryBudget) -> bool {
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

    use crate::filesystems::tests::RecordingObserver;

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
        let context = TransferContext::from(limits);

        // Keep six bytes in use while checking how much space another read can claim.
        let buffer = MemoryBudget::Read.reserve(&context, 6).unwrap();
        assert_eq!(MemoryBudget::Read.limit(&context), 2);
        assert_eq!(MemoryBudget::Write.limit(&context), usize::MAX);
        assert!(matches!(
            MemoryBudget::Read.reserve(&context, 3),
            Err(FileSystemError::InvalidArgument { message })
                if message == "the buffer needs 3 bytes but its limit allows 2",
        ));

        // Release the buffer before checking that the full read budget is available again.
        drop(buffer);
        assert_eq!(MemoryBudget::Read.limit(&context), 8);
    }

    #[test]
    fn test_memory_limits_with_write_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(6);
        assert_eq!(limits.write_bytes(), 6);
        let context = TransferContext::from(limits);

        // Keep the writer's current part in memory while staging the next chunk.
        let _part = MemoryBudget::Write.reserve(&context, 2).unwrap();

        // Staging uses both budgets. Hold both reservations while checking the remaining capacity.
        let _staged = MemoryBudget::Staging.reserve(&context, 4).unwrap();
        assert_eq!(MemoryBudget::Write.limit(&context), 0);
        assert_eq!(MemoryBudget::Read.limit(&context), 4);
        assert_eq!(MemoryBudget::Staging.limit(&context), 0);
    }

    #[test]
    fn test_memory_limits_with_transfer_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(16).with_transfer_bytes(8);
        assert_eq!(limits.transfer_bytes(), 8);

        let context = TransferContext::from(limits);

        // An upload holds space in both the read and transfer budgets until the device has the data.
        let _upload = MemoryBudget::Upload.reserve(&context, 6).unwrap();
        assert_eq!(MemoryBudget::Read.limit(&context), 10);
        assert_eq!(MemoryBudget::Download.transfer_limit(&context, 4), 2);

        // A concurrent download uses the last two bytes of the shared transfer budget.
        let _download = MemoryBudget::Download.reserve(&context, 2).unwrap();
        assert_eq!(MemoryBudget::Upload.limit(&context), 0);
    }

    #[test]
    fn test_memory_limits_with_adaptive_transfers() {
        let limits = MemoryLimits::new().with_adaptive_transfers(true).with_read_bytes(12).with_transfer_bytes(16);
        let context = TransferContext::from(limits.clone());
        assert_eq!(MemoryBudget::Upload.transfer_limit(&context, 1), 12);

        thread::scope(|scope| {
            // Keep one upload live until a second worker requests the same space.
            let first = MemoryBudget::Upload.reserve(&context, 12).unwrap();
            let other = TransferContext::from(limits.clone());
            let second = scope.spawn(move || MemoryBudget::Upload.reserve(&other, 12).map(drop));
            wait_for_requests(&limits, 1);

            // Let the second transfer finish before reading the pool's next target.
            drop(first);
            assert_eq!(second.join().unwrap(), Ok(()));
        });

        // The observed peak was 12 bytes, even though the transfer cap was 16. Both workers get a six-byte target. A
        // larger element can still fit, and neither limit can be exceeded.
        assert_eq!(MemoryBudget::Download.transfer_limit(&context, 1), 6);
        assert_eq!(MemoryBudget::Upload.transfer_limit(&context, 8), 8);
        assert_eq!(MemoryBudget::Upload.transfer_limit(&context, 20), 12);
        assert_eq!(MemoryBudget::Download.transfer_limit(&context, 20), 16);

        // A lone download lets the next transfer use the full cap again.
        assert_eq!(MemoryBudget::Download.reserve(&context, 6).map(drop), Ok(()));
        assert_eq!(MemoryBudget::Download.transfer_limit(&context, 1), 16);
    }

    #[test]
    fn test_memory_limits_read_bytes() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let context = TransferContext::from(limits.clone());

        // Live buffers reduce the available space, while the configured limit stays fixed.
        let _buffer = MemoryBudget::Read.reserve(&context, 5).unwrap();
        assert_eq!(limits.read_bytes(), 8);
        assert_eq!(MemoryBudget::Read.limit(&context), 3);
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
        assert_eq!(MemoryBudget::Upload.capacity(&TransferContext::from(limits)), 8);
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
    fn test_memory_budget_reserve_panic() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let result = catch_unwind(|| {
            let context = TransferContext::from(limits.clone());

            // Leave the entire budget reserved so unwinding must release it.
            let _buffer = MemoryBudget::Read.reserve(&context, 8).unwrap();
            panic!("interrupted conversion")
        });
        assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"interrupted conversion"));
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_memory_budget_reserve_fairness() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(8);
        let context = TransferContext::from(limits.clone());
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Keep two bytes free. A later one-byte load would otherwise overtake the earlier full-buffer load.
            let held = MemoryBudget::Read.reserve(&context, 6).unwrap();
            scope.spawn(|| {
                // Send while the entire budget is held, before another worker can begin reading.
                let _large = MemoryBudget::Upload.reserve(&context, 8).unwrap();
                sender.send(8).unwrap();
            });
            wait_for_requests(&limits, 1);
            scope.spawn(|| {
                // The smaller load must wait its turn even though it would fit.
                let _small = MemoryBudget::Read.reserve(&context, 1).unwrap();
                sender.send(1).unwrap();
            });
            wait_for_requests(&limits, 2);

            // Optional reads yield to the queue. An independent writer can proceed immediately.
            assert!(MemoryBudget::Read.try_reserve(&context, 1).unwrap().is_none());
            assert!(MemoryBudget::Write.try_reserve(&context, 8).unwrap().is_some());

            // Allow both readers to finish in order.
            drop(held);
        });
        assert_eq!(receiver.try_iter().collect::<Vec<_>>(), vec![8, 1]);
        assert!(limits.pool.usage.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn test_memory_budget_reserve_nested() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let context = TransferContext::from(limits);

        // Keep half the shared capacity occupied until the second worker tries to grow its buffer.
        let held = MemoryBudget::Read.reserve(&context, 4).unwrap();
        let result = thread::scope(|scope| {
            scope
                .spawn(|| {
                    // Two workers must never each hold half the pool while waiting to grow their buffers.
                    let _read = MemoryBudget::Read.reserve(&context, 4)?;
                    assert!(MemoryBudget::Read.try_reserve(&context, 1)?.is_none());
                    MemoryBudget::Read.reserve(&context, 1).map(drop)
                })
                .join()
                .unwrap()
        });

        // Holding the first buffer until here ensures that the worker could not have succeeded by waiting.
        drop(held);
        assert_eq!(
            result,
            Err(FileSystemError::InvalidArgument {
                message: "cannot wait for more space while holding another buffer".to_string(),
            }),
        );
    }

    #[test]
    fn test_memory_budget_reserve_multipart_writer() {
        let limits = MemoryLimits::new().with_read_bytes(8).with_write_bytes(16).with_transfer_bytes(8);
        let context = TransferContext::from(limits.clone());
        let check_input = |input: MemoryBudget| {
            thread::scope(|scope| {
                let upload = MemoryBudget::Upload.reserve(&context, 8).unwrap();
                let writer = scope.spawn(|| {
                    // Keep the multipart output live while waiting for the input to become available.
                    let _part = MemoryBudget::Write.reserve(&context, 8)?;
                    input.reserve(&context, 8).map(drop)
                });
                wait_for_requests(&limits, 1);

                // Free the read and transfer budgets so the writer can supply its next part.
                drop(upload);
                assert_eq!(writer.join().unwrap(), Ok(()));
            });
        };
        check_input(MemoryBudget::Download);
        check_input(MemoryBudget::Staging);
    }

    #[test]
    fn test_memory_budget_reserve_competing_writers() {
        let limits = MemoryLimits::new().with_write_bytes(8);
        let context = TransferContext::from(limits.clone());
        thread::scope(|scope| {
            // Each writer needs a four-byte output part and a four-byte input. If both reserve their parts first,
            // neither has space to finish its upload.
            let first = MemoryBudget::Write.reserve(&context, 4).unwrap();
            let second = scope.spawn(|| {
                // The output remains live until the next input is written.
                let _part = MemoryBudget::Write.reserve(&context, 4)?;
                MemoryBudget::Staging.reserve(&context, 4).map(drop)
            });
            wait_for_requests(&limits, 1);

            let charged = limits.pool.usage.lock().unwrap().total[WRITE];
            assert_eq!(charged, 4);
            assert_eq!(MemoryBudget::Download.reserve(&context, 4).map(drop), Ok(()));

            // The queued writer can now claim both the part and its input.
            drop(first);
            assert_eq!(second.join().unwrap(), Ok(()));
        });
    }

    #[test]
    fn test_memory_budget_reserve_cancel_waiter() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let first = TransferContext::from(limits.clone());
        let second = TransferContext::from(limits.clone());
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Both loads must wait until the first request is canceled. The smaller request can then use the remaining
            // two bytes without waiting for the original reservation to be released.
            let held = MemoryBudget::Read.reserve(&second, 6).unwrap();
            let large = scope.spawn(|| MemoryBudget::Read.reserve(&first, 8).map(drop));
            wait_for_requests(&limits, 1);
            scope.spawn(|| sender.send(MemoryBudget::Read.reserve(&second, 2).map(drop)).unwrap());
            wait_for_requests(&limits, 2);

            assert!(first.cancel());
            assert_eq!(receiver.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
            assert_eq!(large.join().unwrap(), Err(FileSystemError::Canceled));

            // Release the test's reservation before checking for leaked buffers.
            drop(held);
        });
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
        assert!(limits.pool.usage.lock().unwrap().waiters.is_empty());
    }

    #[test]
    fn test_memory_budget_retained() {
        let limits = MemoryLimits::new().with_write_bytes(17).with_transfer_bytes(5);
        let caller = TransferContext::from(limits.clone());
        let worker = TransferContext::from(limits.clone());
        let first = MemoryBudget::Retained.try_reserve(&caller, 5).unwrap().unwrap();
        assert_eq!(MemoryBudget::Write.capacity(&worker), 12);
        assert_eq!(MemoryBudget::Download.limit(&worker), 5);
        assert!(MemoryBudget::Retained.try_reserve(&worker, 4).unwrap().is_none());
        let second = MemoryBudget::Retained.try_reserve(&worker, 3).unwrap().unwrap();
        assert_eq!(MemoryBudget::Staging.limit(&caller), 9);

        thread::scope(|scope| {
            scope
                .spawn(|| {
                    // The worker can fill the remaining space with an output part and its input.
                    let part = MemoryBudget::Write.reserve(&worker, 4).unwrap();
                    assert_eq!(MemoryBudget::Write.limit(&worker), 5);
                    let input = MemoryBudget::Download.reserve(&worker, 5).unwrap();
                    assert_eq!(MemoryBudget::Write.limit(&worker), 0);
                    assert_eq!(limits.pool.usage.lock().unwrap().total[WRITE], 17);

                    // Retire the transfer and part before releasing the earlier save's retained tiles.
                    drop((input, part, first));

                    assert_eq!(MemoryBudget::Write.limit(&worker), 14);
                })
                .join()
                .unwrap();
        });

        assert_eq!(MemoryBudget::Write.limit(&caller), 14);

        // The last retained allocation may be released on either thread.
        drop(second);

        assert_eq!(MemoryBudget::Write.capacity(&caller), 17);
        assert_eq!(limits.pool.usage.lock().unwrap().total, [0; 3]);
    }

    #[test]
    fn test_memory_budget_reserve_with_read_scratch() {
        let limits = MemoryLimits::new().with_read_bytes(12).with_transfer_bytes(4);
        let first = TransferContext::from(limits.clone());
        let second = TransferContext::from(limits.clone());
        assert!(matches!(
            MemoryBudget::Upload.reserve_with_read_scratch(&first, 4, 9),
            Err(FileSystemError::InvalidArgument { message })
                if message == "a 4-byte buffer and 9 bytes of decoder scratch exceed the read limit",
        ));

        thread::scope(|scope| {
            // Both destinations would fit, but the two decoders need more than the available space. Admit the second
            // destination only when its decoder can run.
            let upload = MemoryBudget::Upload.reserve_with_read_scratch(&first, 4, 8).unwrap();
            let other = scope.spawn(|| {
                // Keep the host destination live through the read, as in a chunked conversion.
                let _destination = MemoryBudget::Read.reserve_with_read_scratch(&second, 4, 8)?;
                MemoryBudget::Read.reserve(&second, 8).map(drop)
            });
            wait_for_requests(&limits, 1);

            // The upload can reuse the promised space for successive chunks, even while a second reader waits.
            assert_eq!(MemoryBudget::Upload.limit(&first), 0);
            assert_eq!(MemoryBudget::Read.limit(&first), 8);
            assert_eq!(MemoryBudget::Read.reserve(&first, 8).map(drop), Ok(()));
            assert_eq!(MemoryBudget::Read.reserve(&first, 8).map(drop), Ok(()));

            // The queued host reader can now use the entire read budget.
            drop(upload);
            assert_eq!(other.join().unwrap(), Ok(()));
        });
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_memory_budget_reserve_with_read_scratch_parallel() {
        let limits = MemoryLimits::new().with_read_bytes(24).with_write_bytes(4);
        let first = TransferContext::from(limits.clone());
        let second = TransferContext::from(limits);
        let (sender, receiver) = channel();
        thread::scope(|scope| {
            // Staging charges four bytes against both budgets. Decoding uses only the read budget.
            let _staged = MemoryBudget::Staging.reserve_with_read_scratch(&first, 4, 8).unwrap();
            assert_eq!(MemoryBudget::Write.limit(&first), 0);

            // A live decoder consumes its promised bytes once. A second reader can use the remaining twelve.
            let _decoder = MemoryBudget::Read.reserve(&first, 8).unwrap();
            scope.spawn(|| {
                // Hold the second destination until the corresponding decoder has finished.
                let _read = MemoryBudget::Read.reserve_with_read_scratch(&second, 4, 8).unwrap();
                sender.send(MemoryBudget::Read.reserve(&second, 8).map(drop)).unwrap();
            });
            assert_eq!(receiver.recv_timeout(Duration::from_secs(10)).unwrap(), Ok(()));
        });
    }

    #[test]
    fn test_memory_budget_try_reserve() {
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(8));
        assert!(MemoryBudget::Read.try_reserve(&context, 9).unwrap().is_none());
        assert!(MemoryBudget::Read.try_reserve(&context, 8).unwrap().is_some());
        assert!(context.cancel());
        assert!(matches!(MemoryBudget::Read.try_reserve(&context, 1), Err(FileSystemError::Canceled)));
    }

    #[test]
    fn test_memory_reservation_drop() {
        let observer = Arc::new(RecordingObserver::default());
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(8)).with_observer(observer.clone());
        let limited = MemoryBudget::Read.reserve(&context, 6).unwrap();

        // Buffers count even when no limit applies to them.
        let unlimited = MemoryBudget::Write.reserve(&context, 20).unwrap();
        assert_eq!(observer.reserved_bytes(), 26);

        // Another thread can release a buffer on behalf of the thread that reserved it.
        thread::scope(|scope| scope.spawn(|| drop(limited)).join().unwrap());
        assert_eq!(observer.reserved_bytes(), 20);
        assert_eq!(MemoryBudget::Read.limit(&context), 8);

        // Release the last buffer to check that the observer sees every byte returned.
        drop(unlimited);
        assert_eq!(observer.reserved_bytes(), 0);
    }
}
