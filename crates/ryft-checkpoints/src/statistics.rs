//! Measure how much time a checkpoint takes and how much data this process transfers.
//!
//! Register a callback with [`Context::with_statistics_reporter`](crate::Context::with_statistics_reporter) to receive
//! one [report](CheckpointStatistics) per operation. A [`Checkpointer`](crate::Checkpointer) includes the save
//! decision, publication and retention in the same report. Paths and workers share counters through the
//! [`CheckpointOperationContext`]. A nested save or load gets its own counters, even on the same thread.
//!
//! The callback runs once the caller and any worker have finished their work. Either thread may finish last. Keep the
//! callback short, for example by sending the report to a channel. If the callback unwinds, Ryft catches the panic
//! without changing the operation's result.
//!
//! For an asynchronous save, compare [blocking time](CheckpointStatistics::blocking_time) with
//! [completion time](CheckpointStatistics::completion_time). The first tells you when training can continue.
//! The second tells you how long the whole save took, including the part that could overlap the next update.
//!
//! ```rust
//! # use std::sync::mpsc::channel;
//! # use ryft_checkpoints::{CheckpointOutcome, Context, JsonHandler, SaveOptions};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let directory = tempfile::tempdir()?;
//! let (sender, reports) = channel();
//! let context = Context::new(JsonHandler::default())
//!     .with_statistics_reporter(move |report| sender.send(report).unwrap());
//! let path = directory.path().join("model");
//! let mut save = context.save_async(&path, serde_json::json!({"width": 16}), SaveOptions::new())?;
//! save.result(None)?;
//!
//! let report = reports.try_recv()?;
//! assert_eq!(report.outcome(), CheckpointOutcome::Completed);
//! assert!(report.blocking_time() <= report.completion_time());
//! assert!(report.bytes_written() > 0);
//! # Ok(())
//! # }
//! ```

use std::fmt::{Debug, Formatter};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use crate::{CheckpointError, CheckpointOperationContext, MemoryLimits};

/// Work requested from a [context](crate::Context) or [checkpointer](crate::Checkpointer).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CheckpointOperation {
    /// Save one or more named values, including any retention work for the new step.
    Save,

    /// Load one or more named values from a single checkpoint.
    Load,

    /// Explicitly remove a checkpoint.
    Delete,
}

/// How a checkpoint operation ended on this process.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CheckpointOutcome {
    /// All requested work completed successfully.
    Completed,

    /// The checkpointer declined to save this step.
    Skipped,

    /// The worker honored a cancellation request or the caller aborted a staged save.
    Canceled,

    /// The operation failed or panicked. A failure after publication can leave a readable checkpoint.
    Failed,
}

/// Measurements for one operation on this process. Times can overlap. For example, retention can include a barrier.
///
/// The counters describe data requests through [checkpoint paths](crate::CheckpointPath). An upload counts as one
/// write even if the file system sends several parts. File size queries, directory listings and retries inside the file
/// system do not count as transfers. Failed transfers count as requests but contribute no bytes. A batch contributes
/// bytes only when all its reads succeed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointStatistics {
    /// Type of work the caller requested.
    operation: CheckpointOperation,

    /// Managed step, if known.
    step: Option<u64>,

    /// Result of the decision and any subsequent work.
    outcome: CheckpointOutcome,

    /// Time spent on the caller's thread.
    blocking_time: Duration,

    /// Time from the call until both the caller and worker finish.
    completion_time: Duration,

    /// Time waiting for other processes.
    barrier_time: Duration,

    /// Time publishing the new checkpoint.
    publication_time: Duration,

    /// Time selecting and removing older checkpoints.
    retention_time: Duration,

    /// Number of data reads attempted.
    read_requests: u64,

    /// Number of file writes attempted.
    write_requests: u64,

    /// Bytes returned by successful reads.
    bytes_read: u64,

    /// Bytes accepted by successful writes.
    bytes_written: u64,

    /// Bytes written under a temporary directory or to staged shards.
    temporary_bytes_written: u64,

    /// Largest total of concurrent reservations.
    peak_reserved_bytes: usize,
}

impl CheckpointStatistics {
    /// Starts counting before the first decision or storage request.
    fn new(operation: CheckpointOperation, step: Option<u64>) -> Self {
        Self {
            operation,
            step,
            outcome: CheckpointOutcome::Completed,
            blocking_time: Duration::ZERO,
            completion_time: Duration::ZERO,
            barrier_time: Duration::ZERO,
            publication_time: Duration::ZERO,
            retention_time: Duration::ZERO,
            read_requests: 0,
            write_requests: 0,
            bytes_read: 0,
            bytes_written: 0,
            temporary_bytes_written: 0,
            peak_reserved_bytes: 0,
        }
    }

    /// Returns the requested operation, even if the checkpointer skipped it.
    #[inline]
    pub fn operation(&self) -> CheckpointOperation {
        self.operation
    }

    /// Returns the requested or resolved step. A direct path or an unresolved latest step has no step number.
    #[inline]
    pub fn step(&self) -> Option<u64> {
        self.step
    }

    /// Returns the final outcome, including any failure in background work.
    #[inline]
    pub fn outcome(&self) -> CheckpointOutcome {
        self.outcome
    }

    /// Returns the time from entry until the synchronous call or asynchronous submission finishes. This includes any
    /// wait for an earlier operation. It excludes the callback and any later call to collect the result. A staged
    /// save spans the entire session, including time between contributions.
    #[inline]
    pub fn blocking_time(&self) -> Duration {
        self.blocking_time
    }

    /// Returns the elapsed time through completion of all work, including submission. This equals
    /// [blocking time](Self::blocking_time) when the caller waits for all work, including retention.
    #[inline]
    pub fn completion_time(&self) -> Duration {
        self.completion_time
    }

    /// Returns time spent at process barriers and exchanging decisions and results with peers.
    #[inline]
    pub fn barrier_time(&self) -> Duration {
        self.barrier_time
    }

    /// Returns time spent writing final metadata and publishing the checkpoint on this process.
    #[inline]
    pub fn publication_time(&self) -> Duration {
        self.publication_time
    }

    /// Returns time spent applying the preservation policy and pruning older checkpoints.
    #[inline]
    pub fn retention_time(&self) -> Duration {
        self.retention_time
    }

    /// Counts reads of entire files or byte ranges. Adjacent ranges in a batch count as one read.
    #[inline]
    pub fn read_requests(&self) -> u64 {
        self.read_requests
    }

    /// Counts writes of entire files and writers opened, including failed attempts.
    #[inline]
    pub fn write_requests(&self) -> u64 {
        self.write_requests
    }

    /// Returns bytes read successfully, including metadata and repeated reads of the same range.
    #[inline]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Returns bytes written successfully, including metadata. Streamed writes count only after the writer finishes.
    #[inline]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns the subset of [bytes written](Self::bytes_written) under a temporary checkpoint directory or in a
    /// `_shards` staging directory. Renaming a temporary directory does not count its contents a second time.
    #[inline]
    pub fn temporary_bytes_written(&self) -> u64 {
        self.temporary_bytes_written
    }

    /// Returns the largest number of bytes reserved simultaneously for temporary buffers by this operation. Model
    /// storage, final results, device allocations and memory allocated independently by a backend are outside this
    /// count.
    #[inline]
    pub fn peak_reserved_bytes(&self) -> usize {
        self.peak_reserved_bytes
    }
}

/// Starts a measurement for each operation when a callback is configured. Clones share the callback.
#[derive(Clone, Default)]
pub(crate) struct StatisticsReporter(Option<Arc<dyn Fn(CheckpointStatistics) + Send + Sync>>);

impl StatisticsReporter {
    /// Registers the callback for subsequent operations.
    pub(crate) fn new(callback: impl 'static + Send + Sync + Fn(CheckpointStatistics)) -> Self {
        Self(Some(Arc::new(callback)))
    }

    /// Creates an independent operation even when a handler starts another save or load on the same thread.
    pub(crate) fn measure<T>(
        &self,
        operation: CheckpointOperation,
        step: Option<u64>,
        limits: &MemoryLimits,
        run: impl FnOnce(&CheckpointOperationContext) -> Result<T, CheckpointError>,
    ) -> Result<T, CheckpointError> {
        let Some(callback) = &self.0 else {
            return run(&CheckpointOperationContext::new(limits.clone(), StatisticsRecorder::default()));
        };
        let measurement = Measurement::new(callback.clone(), operation, step, Instant::now);
        let context = CheckpointOperationContext::new(limits.clone(), StatisticsRecorder(Arc::downgrade(&measurement)));
        measurement.run(true, || run(&context))
    }
}

impl Debug for StatisticsReporter {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("StatisticsReporter").field("enabled", &self.0.is_some()).finish()
    }
}

/// Records work against one operation. Keeping a path or a context after the operation finishes must not delay the
/// report, so only the caller and its workers hold the measurement alive.
#[derive(Clone, Debug, Default)]
pub(crate) struct StatisticsRecorder(Weak<Measurement>);

impl StatisticsRecorder {
    /// Keeps a staged save open between calls. Abandoning the session reports a failed save.
    pub(crate) fn session(&self) -> Option<Scope> {
        self.0.upgrade().map(|measurement| Scope {
            measurement,
            caller: true,
            failure: Some(CheckpointOutcome::Failed),
        })
    }

    /// Returns whether this operation is collecting statistics.
    pub(crate) fn enabled(&self) -> bool {
        self.0.strong_count() != 0
    }

    /// Takes a strong reference before starting the thread. Dropping the closure after a failed spawn releases it.
    pub(crate) fn background<T, F: FnOnce() -> Result<T, CheckpointError>>(
        &self,
        run: F,
    ) -> impl FnOnce() -> Result<T, CheckpointError> + use<T, F> {
        let measurement = self.0.upgrade();
        move || match measurement {
            Some(measurement) => measurement.run(false, run),
            None => run(),
        }
    }

    /// Records the actual step when loading the latest checkpoint.
    pub(crate) fn set_step(&self, step: u64) {
        self.update(|report| report.step = Some(step));
    }

    /// Records that the checkpointer declined to save the proposed step.
    pub(crate) fn skip(&self) {
        self.update(|report| report.outcome = CheckpointOutcome::Skipped);
    }

    /// Measures the work that makes a completed checkpoint visible to readers.
    pub(crate) fn publication<T>(&self, run: impl FnOnce() -> T) -> T {
        self.timed(run, |report, elapsed| report.publication_time += elapsed)
    }

    /// Measures selection and deletion of older checkpoints.
    pub(crate) fn retention<T>(&self, run: impl FnOnce() -> T) -> T {
        self.timed(run, |report, elapsed| report.retention_time += elapsed)
    }

    /// Adds time spent coordinating with other processes.
    pub(crate) fn record_barrier(&self, duration: Duration) {
        self.update(|report| report.barrier_time += duration);
    }

    /// Records attempted data requests and the number of bytes returned to the caller.
    pub(crate) fn record_read(&self, requests: u64, bytes: usize) {
        self.update(|report| {
            report.read_requests += requests;
            report.bytes_read += bytes as u64;
        });
    }

    /// Counts one logical file write when it starts, even if the upload later fails.
    pub(crate) fn record_write(&self) {
        self.update(|report| report.write_requests += 1);
    }

    /// Commits the byte count once a complete file or writer succeeds.
    pub(crate) fn record_written(&self, bytes: u64, temporary: bool) {
        self.update(|report| {
            report.bytes_written += bytes;
            if temporary {
                report.temporary_bytes_written += bytes;
            }
        });
    }

    /// Counts these bytes toward the operation's memory usage until the returned guard is dropped.
    pub(crate) fn reserve(&self, bytes: usize) -> StatisticsReservation {
        if let Some(measurement) = self.0.upgrade() {
            let mut counters = measurement.counters();
            counters.reserved_bytes += bytes;
            counters.report.peak_reserved_bytes = counters.report.peak_reserved_bytes.max(counters.reserved_bytes);
        }

        StatisticsReservation { recorder: self.clone(), bytes }
    }

    /// Updates a counter while the operation is active.
    fn update(&self, change: impl FnOnce(&mut CheckpointStatistics)) {
        if let Some(measurement) = self.0.upgrade() {
            change(&mut measurement.counters().report);
        }
    }

    /// Measures a phase without locking the counters for its duration.
    fn timed<T>(&self, run: impl FnOnce() -> T, change: impl FnOnce(&mut CheckpointStatistics, Duration)) -> T {
        let Some(measurement) = self.0.upgrade() else { return run() };
        let start = (measurement.now)();
        let result = run();
        let elapsed = (measurement.now)().duration_since(start);
        change(&mut measurement.counters().report, elapsed);
        result
    }
}

/// Keeps a temporary buffer in the current operation's total until its owner releases it.
#[derive(Debug)]
pub(crate) struct StatisticsReservation {
    /// Records the release against the operation that reserved these bytes.
    recorder: StatisticsRecorder,

    /// Number of bytes this reservation contributed.
    bytes: usize,
}

impl StatisticsReservation {
    /// Removes the buffer from the operation's live byte count and returns its size. A second release is a no-op.
    pub(crate) fn release(&mut self) -> usize {
        let bytes = std::mem::take(&mut self.bytes);
        if bytes != 0
            && let Some(measurement) = self.recorder.0.upgrade()
        {
            measurement.counters().reserved_bytes -= bytes;
        }

        bytes
    }
}

impl Drop for StatisticsReservation {
    fn drop(&mut self) {
        self.release();
    }
}

/// Captures elapsed time even when the caller or a worker unwinds.
pub(crate) struct Scope {
    /// Held until this part of the operation has reported its outcome.
    measurement: Arc<Measurement>,

    /// Only the submitting thread contributes to blocking time.
    caller: bool,

    /// A failure or cancellation to report when the scope exits.
    failure: Option<CheckpointOutcome>,
}

impl Scope {
    /// Records successful publication or an explicit abort before releasing the session's measurement.
    pub(crate) fn finish(mut self, aborted: bool) {
        self.failure = aborted.then_some(CheckpointOutcome::Canceled);
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let elapsed = (self.measurement.now)().duration_since(self.measurement.start);
        let report = &mut self.measurement.counters().report;

        if self.caller {
            report.blocking_time = elapsed;
        }

        report.completion_time = report.completion_time.max(elapsed);

        if let Some(outcome) = self.failure {
            report.outcome = outcome;
        }
    }
}

/// Shared by a caller and its workers. The last thread to finish delivers the report, even when a worker finishes
/// before the caller returns from spawning it.
struct Measurement {
    /// Destination for the completed report.
    callback: Arc<dyn Fn(CheckpointStatistics) + Send + Sync>,

    /// Monotonic time source shared by the caller and workers.
    now: fn() -> Instant,

    /// Start of the measured operation.
    start: Instant,

    /// Updated only at the boundaries of the work being measured.
    counters: Mutex<Counters>,
}

impl Measurement {
    /// Starts one operation with a common time origin for all participating threads.
    fn new(
        callback: Arc<dyn Fn(CheckpointStatistics) + Send + Sync>,
        operation: CheckpointOperation,
        step: Option<u64>,
        now: fn() -> Instant,
    ) -> Arc<Self> {
        Arc::new(Self {
            callback,
            start: now(),
            now,
            counters: Mutex::new(Counters { report: CheckpointStatistics::new(operation, step), reserved_bytes: 0 }),
        })
    }

    /// Locks the counters for one update. Storage, handler and callback code run outside the lock.
    fn counters(&self) -> MutexGuard<'_, Counters> {
        self.counters.lock().expect("the checkpoint statistics lock was poisoned")
    }

    /// Measures a caller or worker through completion, including a failure or panic.
    fn run<T>(
        self: Arc<Self>,
        caller: bool,
        run: impl FnOnce() -> Result<T, CheckpointError>,
    ) -> Result<T, CheckpointError> {
        // If the call unwinds, the scope still reports the failure. A successful return preserves a skipped step
        // or an outcome already reported by another thread.
        let mut scope = Scope { measurement: self, caller, failure: Some(CheckpointOutcome::Failed) };
        let result = run();
        scope.failure = match &result {
            Ok(_) => None,
            Err(CheckpointError::Canceled) => Some(CheckpointOutcome::Canceled),
            Err(_) => Some(CheckpointOutcome::Failed),
        };
        result
    }
}

impl Drop for Measurement {
    fn drop(&mut self) {
        let report = self.counters.get_mut().expect("the checkpoint statistics lock was poisoned").report.clone();

        // An observer panic must not replace a checkpoint error or cause a second panic during worker unwinding.
        drop(catch_unwind(AssertUnwindSafe(|| (self.callback)(report))));
    }
}

/// Tracks live buffers alongside the measurements that the caller receives.
struct Counters {
    /// Accumulated statistics for this operation.
    report: CheckpointStatistics,

    /// Live reservations across participating threads.
    reserved_bytes: usize,
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::mpsc::channel;
    use std::thread;

    use pretty_assertions::assert_eq;

    use crate::CheckpointPath;
    use crate::synchronization::Worker;
    use crate::tests::RecordingFileSystem;

    use super::*;

    /// Advances the calling test's clock by one millisecond per observation.
    fn clock() -> Instant {
        thread_local! {
            static NOW: Cell<Instant> = Cell::new(Instant::now());
        }

        NOW.set(NOW.get() + Duration::from_millis(1));
        NOW.get()
    }

    /// Measures a synchronous request with a deterministic clock.
    fn measure(run: impl FnOnce(&CheckpointOperationContext)) -> CheckpointStatistics {
        let (sender, receiver) = channel();
        let measurement = Measurement::new(
            Arc::new(move |report| sender.send(report).unwrap()),
            CheckpointOperation::Save,
            None,
            clock,
        );
        let context =
            CheckpointOperationContext::new(MemoryLimits::new(), StatisticsRecorder(Arc::downgrade(&measurement)));
        measurement
            .run(true, || {
                run(&context);
                Ok(())
            })
            .unwrap();
        receiver.try_recv().unwrap()
    }

    #[test]
    fn test_checkpoint_statistics_operation() {
        let (sender, receiver) = channel();
        let report = measure(|outer_context| {
            let nested_reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());
            nested_reporter
                .measure(CheckpointOperation::Load, Some(4), &MemoryLimits::new(), |inner_context| {
                    inner_context.recorder().record_read(1, 10);
                    outer_context.recorder().record_write();
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(report.operation(), CheckpointOperation::Save);
        assert_eq!(report.read_requests(), 0);
        assert_eq!(report.write_requests(), 1);

        let nested = receiver.try_recv().unwrap();
        assert_eq!(nested.operation(), CheckpointOperation::Load);
        assert_eq!(nested.read_requests(), 1);
        assert_eq!(nested.write_requests(), 0);
    }

    #[test]
    fn test_checkpoint_statistics_step() {
        assert_eq!(measure(|_| {}).step(), None);
        assert_eq!(measure(|context| context.recorder().set_step(8)).step(), Some(8));
    }

    #[test]
    fn test_checkpoint_statistics_outcome() {
        assert_eq!(measure(|_| {}).outcome(), CheckpointOutcome::Completed);
        assert_eq!(measure(|context| context.recorder().skip()).outcome(), CheckpointOutcome::Skipped);

        let (sender, receiver) = channel();
        let statistics_reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());
        let result = statistics_reporter.measure(CheckpointOperation::Load, Some(3), &MemoryLimits::new(), |_| {
            Err::<(), _>(CheckpointError::Canceled)
        });
        assert_eq!(result, Err(CheckpointError::Canceled));
        assert_eq!(receiver.try_recv().unwrap().outcome(), CheckpointOutcome::Canceled);

        let result =
            statistics_reporter.measure(CheckpointOperation::Delete, Some(3), &MemoryLimits::new(), |context| {
                Worker::<()>::spawn("test", "path", context, |_| panic!("worker failed"))
            });
        assert_eq!(
            result.unwrap().join(),
            Err(CheckpointError::WorkerPanicked { message: "worker failed".to_string() }),
        );
        assert_eq!(receiver.try_recv().unwrap().outcome(), CheckpointOutcome::Failed);
        assert_eq!(receiver.try_iter().count(), 0);
    }

    #[test]
    fn test_checkpoint_statistics_blocking_time() {
        // Even when the worker finishes first, submission continues until the caller returns.
        let report = measure(|context| {
            let work = context.recorder().background(|| Ok(3));
            assert_eq!(work(), Ok(3));
        });
        assert_eq!(report.blocking_time(), Duration::from_millis(2));
        assert_eq!(report.completion_time(), report.blocking_time());
    }

    #[test]
    fn test_checkpoint_statistics_completion_time() {
        let (sender, receiver) = channel();
        let measurement = Measurement::new(
            Arc::new(move |report| sender.send(report).unwrap()),
            CheckpointOperation::Load,
            Some(12),
            clock,
        );
        let recorder = StatisticsRecorder(Arc::downgrade(&measurement));
        let work = measurement.run(true, || Ok(recorder.background(|| Ok(1)))).unwrap();
        assert_eq!(receiver.try_iter().count(), 0);
        assert_eq!(work(), Ok(1));
        assert!(!recorder.enabled());

        let report = receiver.try_recv().unwrap();
        assert_eq!(report.blocking_time(), Duration::from_millis(1));
        assert_eq!(report.completion_time(), Duration::from_millis(2));
        assert_eq!(receiver.try_iter().count(), 0);
    }

    #[test]
    fn test_checkpoint_statistics_barrier_time() {
        let report = measure(|context| {
            context.recorder().record_barrier(Duration::from_micros(100));
            context.recorder().record_barrier(Duration::from_micros(200));
        });
        assert_eq!(report.barrier_time(), Duration::from_micros(300));
    }

    #[test]
    fn test_checkpoint_statistics_publication_time() {
        let report = measure(|context| {
            let recorder = context.recorder();
            recorder.publication(|| recorder.record_barrier(Duration::from_micros(300)));
        });
        assert_eq!(report.publication_time(), Duration::from_millis(1));
        assert_eq!(report.barrier_time(), Duration::from_micros(300));
    }

    #[test]
    fn test_checkpoint_statistics_retention_time() {
        let report = measure(|context| {
            let recorder = context.recorder();
            recorder.retention(|| assert!(recorder.enabled()));
        });
        assert_eq!(report.retention_time(), Duration::from_millis(1));
    }

    #[test]
    fn test_checkpoint_statistics_read_requests() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = CheckpointPath::new(filesystem.clone(), temporary.path().join("numbers"));
        path.write(b"01234567").unwrap();

        let mut bytes = [0; 6];
        let report = measure(|context| {
            let path = path.clone().with_context(context);
            path.read_ranges_into(&mut [0..2, 2..4, 6..8].into_iter(), &mut bytes).unwrap();
        });
        assert_eq!(&bytes, b"012367");
        assert_eq!(filesystem.take_reads(), vec![(path.path().to_path_buf(), 0..4), (path.path().to_path_buf(), 6..8)]);
        assert_eq!(report.read_requests(), 2);
        assert_eq!(report.bytes_read(), 6);
    }

    #[test]
    fn test_checkpoint_statistics_write_requests() {
        let temporary = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default().with_failing_write("failed"));
        let path = CheckpointPath::new(filesystem, temporary.path().join("failed"));
        let (sender, receiver) = channel();
        let statistics_reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());
        let result = statistics_reporter.measure(CheckpointOperation::Save, None, &MemoryLimits::new(), |context| {
            path.clone().with_context(context).write(b"incomplete")
        });
        assert_eq!(result, Err(CheckpointError::Io { path: path.to_string(), message: "full".to_string() }));

        let report = receiver.try_recv().unwrap();
        assert_eq!(report.write_requests(), 1);
        assert_eq!(report.bytes_written(), 0);
        assert_eq!(report.outcome(), CheckpointOutcome::Failed);
    }

    #[test]
    fn test_checkpoint_statistics_bytes_read() {
        let temporary = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(temporary.path().join("numbers"));
        path.write(b"1234").unwrap();

        // Only reads made through the operation's path contribute, even when a helper thread reads the file.
        let report = measure(|context| {
            assert_eq!(path.read(), Ok(b"1234".to_vec()));
            let path = path.with_context(context);
            thread::scope(|scope| {
                assert_eq!(scope.spawn(|| path.read()).join().unwrap(), Ok(b"1234".to_vec()));
            });
            assert_eq!(path.read_range(1..3), Ok(b"23".to_vec()));
            assert_eq!(path.read_range_into(1, &mut [0; 1]), Ok(()));
        });
        assert_eq!(report.read_requests(), 3);
        assert_eq!(report.bytes_read(), 7);
    }

    #[test]
    fn test_checkpoint_statistics_bytes_written() {
        let temporary = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(temporary.path().join("numbers"));
        let report = measure(|context| {
            let path = path.clone().with_context(context);
            let mut writer = path.writer().unwrap();
            writer.write_all(b"01").unwrap();
            writer.write_all(b"23").unwrap();
            writer.finish().unwrap();

            // Moving the cursor does not count as a transfer, but rewriting a byte does.
            let mut shared = path.shared_writer().unwrap();
            shared.seek(SeekFrom::Start(1)).unwrap();
            shared.write_all(b"4").unwrap();
            shared.finish().unwrap();
        });
        assert_eq!(report.write_requests(), 2);
        assert_eq!(report.bytes_written(), 5);
        assert_eq!(path.read(), Ok(b"0423".to_vec()));
    }

    #[test]
    fn test_checkpoint_statistics_temporary_bytes_written() {
        let temporary = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(temporary.path());
        let report = measure(|context| {
            let path = path.with_context(context);
            path.join("state").write(b"12").unwrap();
            path.join("other").temporary_path().write(b"345").unwrap();
            path.join("_shards").create_directory().unwrap();
            path.join("_shards/one").write(b"6789").unwrap();
        });
        assert_eq!(report.bytes_written(), 9);
        assert_eq!(report.temporary_bytes_written(), 7);
    }

    #[test]
    fn test_checkpoint_statistics_peak_reserved_bytes() {
        let report = measure(|context| {
            // The first two buffers overlap, so both count toward the peak.
            let first = context.recorder().reserve(10);

            // Keep the second buffer live when the first one is replaced.
            let _second = context.recorder().reserve(20);

            // Release the first buffer before allocating its replacement.
            drop(first);

            // The replacement brings current usage to 24 bytes, below the earlier peak of 30.
            let _third = context.recorder().reserve(4);
        });
        assert_eq!(report.peak_reserved_bytes(), 30);
    }

    #[test]
    fn test_statistics_reporter_measure() {
        let (sender, receiver) = channel();
        let nested_reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());
        let outer_reporter = StatisticsReporter::new(move |_| {
            nested_reporter
                .measure(CheckpointOperation::Delete, Some(7), &MemoryLimits::new(), |_| Ok(()))
                .unwrap();
            panic!("observer failed");
        });
        let saved_context = outer_reporter
            .measure(CheckpointOperation::Load, None, &MemoryLimits::new(), |context| Ok(context.clone()))
            .unwrap();
        assert_eq!(receiver.try_recv().unwrap().step(), Some(7));
        assert!(!saved_context.recorder().enabled());
    }

    #[test]
    fn test_statistics_reservation_release() {
        let report = measure(|context| {
            let measurement = context.recorder().0.upgrade().unwrap();
            let mut buffer = context.recorder().reserve(12);
            assert_eq!(buffer.release(), 12);
            assert_eq!(measurement.counters().reserved_bytes, 0);

            // Keep the replacement live while testing the old guard's destructor.
            let _replacement = context.recorder().reserve(8);

            // Dropping the first guard after an explicit release must leave its replacement's bytes intact.
            drop(buffer);
            assert_eq!(measurement.counters().reserved_bytes, 8);
        });
        assert_eq!(report.peak_reserved_bytes(), 12);
    }
}
