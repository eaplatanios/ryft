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
//! buffers, a finite write limit lets one worker at a time hold write space until it releases its last buffer.
//! A format or device that needs an entire element, part or array at once can fail if the limit is too small.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use crate::statistics::Reservation as StatisticsReservation;
use crate::{CheckpointError, CheckpointOperationContext};

/// Shared limits in bytes for temporary host buffers. All three limits default to [`usize::MAX`].
///
/// Use [`Context::with_memory_limits`](crate::Context::with_memory_limits) to apply these limits. Workers can split a
/// large array into smaller transfers. A worker waits when another worker holds the required bytes. A zero limit allows
/// only operations that require no space in that budget.
#[derive(Clone)]
pub struct MemoryLimits {
    /// Maximum bytes for reads, writes and transfers in that order.
    limits: [usize; 3],

    /// Shared by all contexts using these limits.
    pool: Arc<Pool>,
}

impl MemoryLimits {
    /// Creates an unlimited pool.
    #[inline]
    pub fn new() -> Self {
        Self { limits: [usize::MAX; 3], pool: Arc::default() }
    }

    /// Limits temporary buffers used for reading arrays, including conversion and uploads to a device.
    #[inline]
    pub fn with_read_bytes(self, bytes: usize) -> Self {
        Self { limits: [bytes, self.write_bytes(), self.transfer_bytes()], pool: Arc::default() }
    }

    /// Limits temporary buffers used for writing arrays, including downloads and multipart uploads to storage.
    #[inline]
    pub fn with_write_bytes(self, bytes: usize) -> Self {
        Self { limits: [self.read_bytes(), bytes, self.transfer_bytes()], pool: Arc::default() }
    }

    /// Limits temporary host buffers for both directions of device transfer together.
    #[inline]
    pub fn with_transfer_bytes(self, bytes: usize) -> Self {
        Self { limits: [self.read_bytes(), self.write_bytes(), bytes], pool: Arc::default() }
    }

    /// Returns the shared limit for temporary read buffers.
    #[inline]
    pub fn read_bytes(&self) -> usize {
        self.limits[0]
    }

    /// Returns the shared limit for temporary write buffers.
    #[inline]
    pub fn write_bytes(&self) -> usize {
        self.limits[1]
    }

    /// Returns the shared limit for transfers between host and device.
    #[inline]
    pub fn transfer_bytes(&self) -> usize {
        self.limits[2]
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

    /// Copy staged tiles from temporary storage to the final format.
    Staging,

    /// Read from storage and upload to a device.
    #[cfg(feature = "xla")]
    Upload,

    /// Download from a device and write to storage.
    #[cfg(feature = "xla")]
    Download,
}

impl Budget {
    /// Returns the total capacity of an empty pool.
    pub(crate) fn capacity(self, context: &CheckpointOperationContext) -> usize {
        self.available(context.memory_limits(), [0; 3])
    }

    /// Returns the largest buffer this worker can reserve while keeping its current buffers. Other workers' buffers
    /// affect when the reservation can succeed, never how a transfer is split.
    pub(crate) fn limit(self, context: &CheckpointOperationContext) -> usize {
        if self.capacity(context) == usize::MAX {
            return usize::MAX;
        }

        let limits = context.memory_limits();
        let usage = limits.pool.usage.lock().expect("the checkpoint memory pool was poisoned");
        self.available(limits, usage.held(thread::current().id()))
    }

    /// Reserves all the temporary bytes for a unit of work before allocating any of them. Keep the returned guard
    /// alive while the buffers are in use. Dropping it returns the bytes to the pool and wakes waiting workers.
    /// Waiters periodically poll for cancellation because a worker holding memory can still be blocked on I/O.
    pub(crate) fn reserve(
        self,
        context: &CheckpointOperationContext,
        bytes: usize,
    ) -> Result<Reservation, CheckpointError> {
        context.check_cancellation()?;
        let allocation = if bytes == 0 || self.capacity(context) == usize::MAX {
            None
        } else {
            let limits = context.memory_limits();
            let owner = thread::current().id();
            let pool = &limits.pool;
            let mut usage = pool.usage.lock().expect("the checkpoint memory pool was poisoned");
            let held = usage.held(owner);
            let available = self.available(limits, held);
            if bytes > available {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("the checkpoint buffer needs {bytes} bytes but its limit allows {available}"),
                });
            }

            // Keep a writer's share until its last buffer leaves. Otherwise, two multipart writers can each hold
            // a partial upload while waiting for the remaining space to allocate their next input chunk.
            let writing = self.indices().contains(&1) && limits.write_bytes() != usize::MAX;
            while bytes > self.available(limits, usage.total) || (writing && usage.total[1] > held[1]) {
                (usage, _) = pool
                    .released
                    .wait_timeout(usage, Duration::from_millis(20))
                    .expect("the checkpoint memory pool was poisoned");
                context.check_cancellation()?;
            }

            for &index in self.indices() {
                usage.total[index] += bytes;
                usage.owners.entry(owner).or_default()[index] += bytes;
            }

            Some((pool.clone(), owner, self, bytes))
        };

        Ok(Reservation { allocation, _statistics: context.recorder().reserve(bytes) })
    }

    /// Returns the applicable indices into [`MemoryLimits`].
    fn indices(self) -> &'static [usize] {
        match self {
            Self::Read => &[0],
            Self::Write => &[1],
            Self::Staging => &[0, 1],
            #[cfg(feature = "xla")]
            Self::Upload => &[0, 2],
            #[cfg(feature = "xla")]
            Self::Download => &[1, 2],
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
    /// Pool, worker that made the reservation, budget and size.
    allocation: Option<(Arc<Pool>, ThreadId, Budget, usize)>,

    /// Counts the payload once in this operation's peak usage, even when no limits were set.
    _statistics: StatisticsReservation,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let Some((pool, owner, budget, bytes)) = &self.allocation else { return };
        let mut usage = pool.usage.lock().expect("the checkpoint memory pool was poisoned");

        for &index in budget.indices() {
            usage.total[index] -= bytes;
            usage.owners.get_mut(owner).unwrap()[index] -= bytes;
        }

        if usage.held(*owner) == [0; 3] {
            usage.owners.remove(owner);
        }

        pool.released.notify_all();
    }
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

    /// Contributions of workers currently holding buffers.
    owners: HashMap<ThreadId, [usize; 3]>,
}

impl Usage {
    /// Returns the charge for this worker, including any enclosing operation on the same pool.
    fn held(&self, owner: ThreadId) -> [usize; 3] {
        self.owners.get(&owner).copied().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::panic::catch_unwind;
    use std::sync::mpsc::{channel, sync_channel};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{Array, ArrayType, DataType};

    use crate::formats::tests::TestFormat;
    use crate::{
        AsyncResponse, Cancellation, CheckpointOperation, Context, HostArrayHandler, ParameterizedHandler,
        ParameterizedOptions, SaveOptions,
    };

    use super::*;

    #[test]
    fn test_memory_limits_new() {
        let limits = MemoryLimits::new();
        assert_eq!(limits.read_bytes(), usize::MAX);
        assert_eq!(limits.write_bytes(), usize::MAX);
        assert_eq!(limits.transfer_bytes(), usize::MAX);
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

        #[cfg(feature = "xla")]
        {
            let context = CheckpointOperationContext::from(limits);

            // An upload holds space in both the read and transfer budgets until the device has the data.
            let _upload = Budget::Upload.reserve(&context, 6).unwrap();
            assert_eq!(Budget::Read.limit(&context), 10);
            assert_eq!(Budget::Download.limit(&context), 2);

            // A concurrent download uses the last two bytes of the shared transfer budget.
            let _download = Budget::Download.reserve(&context, 2).unwrap();
            assert_eq!(Budget::Upload.limit(&context), 0);
        }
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
        assert!(result.is_err());
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_budget_reserve_concurrent_transfers() {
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
        assert_eq!(result, Err(CheckpointError::Cancelled));
        assert!(matches!(blocked, Err(CheckpointError::Timeout { .. })));

        assert_eq!(first.result(timeout), Ok(expected.clone()));
        assert_eq!(second.result(timeout), Ok(expected));
        assert_eq!(receiver.try_iter().collect::<Vec<_>>(), vec![0, 12, 12]);
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }

    #[test]
    fn test_budget_reserve_cancel_waiter() {
        let limits = MemoryLimits::new().with_read_bytes(8);
        let context = CheckpointOperationContext::from(limits.clone());

        // Hold all eight bytes so the worker must wait for space or observe cancellation.
        let held = Budget::Read.reserve(&context, 8).unwrap();
        let (signal, ready) = sync_channel(1);
        let mut response = AsyncResponse::spawn("load", "weights", &context, move |context| {
            signal.send(()).unwrap();

            // The test only needs the result of waiting. Release the byte immediately if the request succeeds.
            Budget::Read.reserve(context, 1).map(drop)
        })
        .unwrap();

        ready.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(response.cancel(), Cancellation::Requested);
        let result = response.result(Some(Duration::from_secs(10)));

        // Release the test's reservation so any remaining allocation would belong to the canceled worker.
        drop(held);
        assert_eq!(result, Err(CheckpointError::Cancelled));
        assert!(limits.pool.usage.lock().unwrap().owners.is_empty());
    }
}
