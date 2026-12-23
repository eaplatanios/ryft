//! Choose a handler for the `state` entry and control how Ryft publishes checkpoints.
//!
//! Pass a [`CheckpointableHandler`] to [`Context::new`] to use [`Context::save`] and [`Context::load`] with that
//! handler. For example, a [`JsonHandler`](crate::JsonHandler) stores a JSON value, while a [`ParameterizedHandler`]
//! stores a model as named arrays. Use [`Context::without_handler`] when each named value supplies its own handler.
//!
//! [`MultiprocessingOptions`] determines which processes write the checkpoint. [`PublicationMode`] determines when
//! readers can see it. Pass the context to a [`Checkpointer`](crate::Checkpointer) to apply those settings to every
//! step of a run.

use std::any::Any;
use std::path::Path;

#[cfg(feature = "xla")]
use std::sync::Arc;

use ryft_core::{MemoryLimits, TransferContext, TransferObserver};

use crate::statistics::{StatisticsRecorder, StatisticsReporter};
use crate::{
    CheckpointError, CheckpointOperation, CheckpointStatistics, CheckpointableHandler, MultiprocessingOptions,
    ParameterizedHandler, PublicationMode,
};

#[cfg(feature = "xla")]
use crate::xla::broadcast::CollectiveRestore;

/// Coordinates checkpoint publication and deletion. The default handler `H` determines
/// which operations you can use on `state`. For example, [`Self::state_metadata`]
/// requires a [`CheckpointableInspector`](crate::CheckpointableInspector). You can also
/// [save several named values](Self::save_checkpointables) with independent handlers.
///
/// With the `safetensors` feature, [`Context::default`](Default::default) uses a [`ParameterizedHandler`] for host
/// arrays and the safetensors format. Cloning a context clones its handler and keeps the same publication settings.
///
/// Each public save, load or deletion starts an independent operation, even within a handler. Operations on the same
/// context share its memory limits, but each has its own outcome and cancellation decision. A handler can call
/// [`directory.context()`](ryft_core::FileSystemPath::context) to reach the [`TransferContext`] of its operation, for
/// example to [check for cancellation](TransferContext::validate_not_canceled) between chunks. Paths derived from the
/// directory share this context, including on helper threads. Finish any helper work before returning from the handler.
#[derive(Clone, Debug)]
pub struct Context<H = ParameterizedHandler> {
    /// Handler for `state`, or `()` when each entry supplies its own handler.
    handler: H,

    /// Role of this process among the processes that save checkpoints together.
    multiprocessing_options: MultiprocessingOptions,

    /// How to publish a checkpoint. [`None`] lets the destination file system choose.
    publication_mode: Option<PublicationMode>,

    /// Reservations shared across calls using this context or its clones.
    memory_limits: MemoryLimits,

    /// Sends each completed report to the callback shared by clones of this context.
    statistics_reporter: StatisticsReporter,
}

impl<H: CheckpointableHandler> Context<H> {
    /// Uses `handler` for the `state` entry. By default, one process saves the checkpoint and the destination file
    /// system determines how to publish it.
    ///
    /// For example, save a JSON value and pass `()` on load because the file describes the whole value.
    ///
    /// ```rust
    /// # use ryft_checkpoints::{Context, JsonHandler, SaveOptions};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let directory = tempfile::tempdir()?;
    /// let path = directory.path().join("checkpoint");
    /// let context = Context::new(JsonHandler::default());
    /// let position = serde_json::json!({"next_batch": 42});
    /// context.save(&path, &position, &SaveOptions::new())?;
    /// assert_eq!(context.load(&path, ())?, position);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn new(handler: H) -> Self {
        Context::without_handler().with_handler(handler)
    }

    /// Returns the default handler for `state`. Pass it to [`Checkpointables::with`](crate::Checkpointables::with)
    /// or [`checkpointable_metadata`](crate::checkpointable_metadata) to use the same handler for another entry.
    #[inline]
    pub fn handler(&self) -> &H {
        &self.handler
    }
}

impl Context<()> {
    /// Creates a context for [saving named values](Self::save_checkpointables) without a default handler. This works
    /// with all optional features disabled. Each entry supplies its own handler. To save, load or inspect `state`
    /// through the context, first call [`Self::with_handler`] with a handler that supports the operation.
    ///
    /// For example, a training run can save a data loader's position as JSON and restore it from the latest step.
    ///
    /// ```rust
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ryft_checkpoints::{Checkpointables, Checkpointer, CheckpointerOptions, Context, JsonHandler, SaveOptions};
    ///
    /// let run = tempfile::tempdir()?;
    /// let mut checkpointer = Checkpointer::new(run.path(), Context::without_handler(), CheckpointerOptions::new())?;
    /// let json = JsonHandler::default();
    /// let position = serde_json::json!({"next_batch": 42});
    /// let entries = Checkpointables::new().with("loader", &json, &position);
    /// checkpointer.save_checkpointables(1, &entries, &SaveOptions::new())?;
    /// assert_eq!(checkpointer.load_checkpointable(None, "loader", &json, ())?, position);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn without_handler() -> Self {
        Self {
            handler: (),
            multiprocessing_options: MultiprocessingOptions::default(),
            publication_mode: None,
            memory_limits: MemoryLimits::default(),
            statistics_reporter: StatisticsReporter::default(),
        }
    }
}

impl<H> Context<H> {
    /// Uses `handler` for `state` while keeping the process and publication settings.
    pub fn with_handler<T: CheckpointableHandler>(self, handler: T) -> Context<T> {
        Context {
            handler,
            multiprocessing_options: self.multiprocessing_options,
            publication_mode: self.publication_mode,
            memory_limits: self.memory_limits,
            statistics_reporter: self.statistics_reporter,
        }
    }

    /// Copies the settings for an operation that supplies its own handlers. The worker can own these settings even
    /// when the default handler borrows from the caller.
    pub(crate) fn without_default_handler(&self) -> Context<()> {
        Context {
            handler: (),
            multiprocessing_options: self.multiprocessing_options.clone(),
            publication_mode: self.publication_mode,
            memory_limits: self.memory_limits.clone(),
            statistics_reporter: self.statistics_reporter.clone(),
        }
    }

    /// Assigns this process its role in a shared save and configures how it waits for the other processes. See
    /// [`multiprocessing`](crate::multiprocessing) for the order in which they must participate.
    pub fn with_multiprocessing_options(mut self, multiprocessing_options: MultiprocessingOptions) -> Self {
        self.multiprocessing_options = multiprocessing_options;
        self
    }

    /// Overrides the file system's default publication mode. [`PublicationMode::Atomic`] requires a file system that
    /// [supports publications](ryft_core::FileSystem::supports_publications). Readers recognize checkpoints written in
    /// either mode.
    pub fn with_publication_mode(mut self, publication_mode: PublicationMode) -> Self {
        self.publication_mode = Some(publication_mode);
        self
    }

    /// Shares `limits` across calls, including background workers. The default context imposes no byte limits.
    /// See [`MemoryLimits`] for which allocations count toward each limit.
    pub fn with_memory_limits(mut self, limits: MemoryLimits) -> Self {
        self.memory_limits = limits;
        self
    }

    /// Calls `reporter` once with the [`CheckpointStatistics`] for each save, load or deletion, including skipped or
    /// failed operations. The callback can run on the calling thread or a background worker. Return promptly so a
    /// worker can finish. A [`Checkpointer`](crate::Checkpointer) includes policy decisions and cleanup in the same
    /// report.
    pub fn with_statistics_reporter(mut self, reporter: impl 'static + Send + Sync + Fn(CheckpointStatistics)) -> Self {
        self.statistics_reporter = StatisticsReporter::new(reporter);
        self
    }

    /// Returns this process's role and synchronization settings for a save.
    #[inline]
    pub fn multiprocessing_options(&self) -> &MultiprocessingOptions {
        &self.multiprocessing_options
    }

    /// Returns the mode set by [`Self::with_publication_mode`] or [`None`] to use each file system's default.
    #[inline]
    pub fn publication_mode(&self) -> Option<PublicationMode> {
        self.publication_mode
    }

    /// Returns the shared limits for temporary host memory.
    #[inline]
    pub fn memory_limits(&self) -> &MemoryLimits {
        &self.memory_limits
    }

    /// Starts an independent operation even when a handler calls another context on this thread.
    pub(crate) fn measure<T>(
        &self,
        operation: CheckpointOperation,
        step: Option<u64>,
        run: impl FnOnce(&TransferContext) -> Result<T, CheckpointError>,
    ) -> Result<T, CheckpointError> {
        self.statistics_reporter.measure(operation, step, &self.memory_limits, run)
    }
}

#[cfg(feature = "safetensors")]
impl Default for Context {
    #[inline]
    fn default() -> Self {
        Self::new(ParameterizedHandler::default())
    }
}

/// Checkpoint state that a [`TransferContext`] carries along with its paths, including to helper threads.
///
/// Handlers receive only a directory. Recovering this state from its context lets nested handlers record statistics and
/// join a collective load without extra arguments.
pub(crate) trait CheckpointTransferContext: Sized {
    /// Returns the [`StatisticsRecorder`] of this operation. Without a statistics callback, the recorder ignores all
    /// updates.
    fn recorder(&self) -> &StatisticsRecorder;

    /// Selects collective or local reads while sharing cancellation, limits and statistics with the caller.
    #[cfg(feature = "xla")]
    fn with_broadcast(&self, broadcast: Option<Arc<CollectiveRestore>>) -> Self;

    /// Returns the collective coordinating the handlers of this load, if any.
    #[cfg(feature = "xla")]
    fn broadcast(&self) -> Option<&CollectiveRestore>;
}

impl CheckpointTransferContext for TransferContext {
    fn recorder(&self) -> &StatisticsRecorder {
        /// Serves standalone paths, which have no report to update.
        static DISABLED: StatisticsRecorder = StatisticsRecorder::disabled();

        CheckpointObserver::from_context(self).map_or(&DISABLED, |observer| &observer.recorder)
    }

    #[cfg(feature = "xla")]
    fn with_broadcast(&self, broadcast: Option<Arc<CollectiveRestore>>) -> Self {
        self.clone()
            .with_observer(Arc::new(CheckpointObserver { recorder: self.recorder().clone(), broadcast }))
    }

    #[cfg(feature = "xla")]
    fn broadcast(&self) -> Option<&CollectiveRestore> {
        CheckpointObserver::from_context(self)?.broadcast.as_deref()
    }
}

/// Adds the transfers of one save, load or deletion to its [statistics](CheckpointStatistics).
#[derive(Debug)]
pub(crate) struct CheckpointObserver {
    /// Records contributions without keeping the report alive.
    recorder: StatisticsRecorder,

    /// Present only on paths inside one collective load. Cloned handlers can serve unrelated loads concurrently.
    #[cfg(feature = "xla")]
    broadcast: Option<Arc<CollectiveRestore>>,
}

impl CheckpointObserver {
    /// Observes an operation that reads and writes independently of other processes.
    pub(crate) fn new(recorder: StatisticsRecorder) -> Self {
        Self {
            recorder,
            #[cfg(feature = "xla")]
            broadcast: None,
        }
    }

    /// Returns the observer of `context`, or [`None`] for a standalone path or an operation without a statistics
    /// callback.
    fn from_context(context: &TransferContext) -> Option<&Self> {
        let observer: &dyn Any = context.observer()?.as_ref();
        observer.downcast_ref()
    }
}

impl TransferObserver for CheckpointObserver {
    fn record_read(&self, path: &Path, requests: u64, bytes: u64) {
        let _ = path;
        self.recorder.record_read(requests, bytes);
    }

    fn record_write_started(&self, path: &Path) {
        let _ = path;
        self.recorder.record_write_started();
    }

    fn record_write_finished(&self, path: &Path, bytes: u64) {
        self.recorder.record_write_finished(path, bytes);
    }

    fn record_memory_reserved(&self, bytes: usize) {
        self.recorder.record_memory_reserved(bytes);
    }

    fn record_memory_released(&self, bytes: usize) {
        self.recorder.record_memory_released(bytes);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayType, DataType, FileSystemPath, MemoryBudget};

    use crate::formats::tests::TestFormat;
    use crate::{
        Cancellation, CheckpointOutcome, CheckpointableSaver, HostArrayHandler, JsonHandler, LocalProcessBarrier,
        OwnedCheckpointables, ParameterizedOptions, ProcessBarrier, SaveOptions,
    };

    use super::*;

    /// Uses the in-crate [`TestFormat`] so host array tests can run even with all optional features disabled.
    pub(crate) fn test_context() -> Context {
        Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)))
    }

    #[test]
    fn test_context_new() {
        let context = Context::new(JsonHandler::default());
        assert_eq!(context.handler(), &JsonHandler::default());
        assert!(context.multiprocessing_options().is_primary());
        assert_eq!(context.publication_mode(), None);
    }

    #[test]
    fn test_context_without_handler() {
        let context = Context::without_handler();
        assert!(context.multiprocessing_options().is_primary());
        assert_eq!(context.publication_mode(), None);
    }

    #[test]
    fn test_context_with_handler() {
        let context = test_context()
            .with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap())
            .with_publication_mode(PublicationMode::CommitFile)
            .with_handler(JsonHandler::default());
        assert_eq!(context.handler(), &JsonHandler::default());
        assert_eq!(context.multiprocessing_options().process_index(), 1);
        assert_eq!(context.publication_mode(), Some(PublicationMode::CommitFile));
    }

    #[test]
    fn test_context_with_multiprocessing_options() {
        let context =
            Context::without_handler().with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert!(!context.multiprocessing_options().is_primary());
    }

    #[test]
    fn test_context_with_publication_mode() {
        let context = Context::without_handler().with_publication_mode(PublicationMode::CommitFile);
        assert_eq!(context.publication_mode(), Some(PublicationMode::CommitFile));
    }

    #[test]
    fn test_context_with_memory_limits() {
        let context = Context::without_handler().with_memory_limits(MemoryLimits::new().with_read_bytes(32));
        let json = context.with_handler(JsonHandler::default());
        assert_eq!(json.memory_limits().read_bytes(), 32);
        assert_eq!(json.without_default_handler().memory_limits().read_bytes(), 32);
    }

    #[test]
    fn test_context_with_memory_limits_concurrent_loads() {
        let temporary = tempfile::tempdir().unwrap();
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
        let transfer_context = TransferContext::from(limits);
        let held = MemoryBudget::Read.reserve(&transfer_context, 12).unwrap();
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

        // Every operation has returned its space.
        assert!(MemoryBudget::Read.try_reserve(&transfer_context, 12).unwrap().is_some());
        assert!(MemoryBudget::Write.try_reserve(&transfer_context, 12).unwrap().is_some());
    }

    #[test]
    fn test_context_with_statistics_reporter() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("checkpoint");
        let (send, receive) = channel();
        let context = Context::without_handler().with_statistics_reporter(move |report| send.send(report).unwrap());
        let group = OwnedCheckpointables::new().with("batch", JsonHandler::default(), serde_json::json!(17));
        let mut save = context.save_checkpointables_async(&path, group, SaveOptions::new()).unwrap();
        assert_eq!(save.result(None), Ok(()));

        let mut load = context.load_checkpointables_async(&path, (("batch", JsonHandler::default(), ()),)).unwrap();
        assert_eq!(load.result(None), Ok((serde_json::json!(17),)));
        let reports = receive.try_iter().collect::<Vec<_>>();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].operation(), CheckpointOperation::Save);
        assert_eq!(reports[0].outcome(), CheckpointOutcome::Completed);
        assert_eq!(reports[0].step(), None);
        assert_eq!(reports[1].operation(), CheckpointOperation::Load);
        assert_eq!(reports[1].bytes_read(), reports[0].bytes_written());
        assert!(reports[1].bytes_read() > 0);
    }

    #[test]
    fn test_context_with_statistics_reporter_nested_operations() {
        /// Publishes an independent checkpoint, then reloads it after the caller cancels the outer save.
        #[derive(Clone)]
        struct NestedSave {
            inner: Context<JsonHandler>,
            barrier: Arc<LocalProcessBarrier>,
        }

        impl CheckpointableHandler for NestedSave {
            fn name(&self) -> String {
                "NestedSave".to_string()
            }
        }

        impl CheckpointableSaver<()> for NestedSave {
            fn save(
                &self,
                directory: &FileSystemPath,
                checkpointable: &(),
                multiprocessing: &MultiprocessingOptions,
            ) -> Result<(), CheckpointError> {
                let _ = (checkpointable, multiprocessing);
                let timeout = Some(Duration::from_secs(10));
                let sibling = directory.parent().unwrap().parent().unwrap().join("independent");
                self.inner.save(&sibling, &serde_json::json!(17), &SaveOptions::new())?;
                directory.join("partial").write(b"abc")?;
                self.barrier.wait("saved", timeout)?;
                self.barrier.wait("canceled", timeout)?;
                assert_eq!(self.inner.load(&sibling, ())?, serde_json::json!(17));
                assert_eq!(directory.context().memory_limits().write_bytes(), 64);
                Ok(directory.context().validate_not_canceled()?)
            }
        }

        let root = tempfile::tempdir().unwrap();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let (first, inner_reports) = channel();
        let (second, outer_reports) = channel();
        let inner =
            Context::new(JsonHandler::default()).with_statistics_reporter(move |report| first.send(report).unwrap());
        let outer = Context::new(NestedSave { inner, barrier: barrier.clone() })
            .with_memory_limits(MemoryLimits::new().with_write_bytes(64))
            .with_statistics_reporter(move |report| second.send(report).unwrap());
        let timeout = Some(Duration::from_secs(10));
        let path = root.path().join("outer");
        let mut save = outer.save_async(&path, (), SaveOptions::new()).unwrap();
        barrier.wait("saved", timeout).unwrap();
        assert_eq!(save.cancel(), Cancellation::Requested);
        barrier.wait("canceled", timeout).unwrap();
        assert_eq!(save.result(timeout), Err(CheckpointError::Canceled));
        assert!(!path.exists());
        assert!(root.path().join("independent").exists());

        let reports = inner_reports.try_iter().collect::<Vec<_>>();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].bytes_written(), reports[1].bytes_read());
        assert!(reports.iter().all(|report| report.outcome() == CheckpointOutcome::Completed));
        let reports = outer_reports.try_iter().collect::<Vec<_>>();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].outcome(), CheckpointOutcome::Canceled);
        assert_eq!(reports[0].bytes_written(), 3);
        assert_eq!(reports[0].bytes_read(), 0);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_default() {
        let context = Context::default();
        assert_eq!(context.handler().parameter_handler(), &HostArrayHandler);
        assert_eq!(context.handler().format().name(), "safetensors");
    }

    #[test]
    fn test_context_debug() {
        let context = test_context().with_publication_mode(PublicationMode::CommitFile);
        assert_eq!(
            format!("{context:?}"),
            concat!(
                "Context { handler: ParameterizedHandler { parameter_handler: HostArrayHandler, format: \"test\", ",
                "options: ParameterizedOptions { partial_load: false, convert_data_types: false, ",
                "shape_adjustment: None, names: None } }, ",
                "multiprocessing_options: MultiprocessingOptions { process_index: 0, process_count: 1, ",
                "primary_process: Some(0), barrier: None, barrier_timeout: None, attempt_id: \"\" }, ",
                "publication_mode: Some(CommitFile), memory_limits: MemoryLimits { read_bytes: None, ",
                "write_bytes: None, transfer_bytes: None, adaptive_transfers: false }, ",
                "statistics_reporter: StatisticsReporter { enabled: false } }",
            ),
        );
    }

    #[test]
    fn test_checkpoint_transfer_context_recorder() {
        // Without a statistics callback, an operation has no observer and its recorder has no measurement.
        let context = TransferContext::default();
        assert!(context.observer().is_none());
        assert!(context.recorder().session().is_none());

        let observed = context.with_observer(Arc::new(CheckpointObserver::new(StatisticsRecorder::disabled())));
        assert!(CheckpointObserver::from_context(&observed).is_some());
    }
}
