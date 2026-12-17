//! Choose a handler for the `state` entry and control how Ryft publishes checkpoints.
//!
//! Pass a [`CheckpointableHandler`] to [`Context::new`] to use [`Context::save`] and [`Context::load`] with that
//! handler. For example, a [`JsonHandler`](crate::JsonHandler) stores a JSON value, while a [`ParameterizedHandler`]
//! stores a model as named arrays. Use [`Context::without_handler`] when each named value supplies its own handler.
//!
//! [`MultiprocessingOptions`] determines which processes write the checkpoint. [`PublicationMode`] determines when
//! readers can see it. Pass the same context to a [`Checkpointer`](crate::training::Checkpointer) to apply those
//! settings to every step of a training run.

use crate::{CheckpointableHandler, MultiprocessingOptions, ParameterizedHandler, PublicationMode};

/// Coordinates checkpoint publication and deletion. The default handler `H` determines
/// which operations you can use on `state`. For example, [`Self::state_metadata`]
/// requires a [`CheckpointableInspector`](crate::CheckpointableInspector). You can also
/// [save several named values](Self::save_checkpointables) with independent handlers.
///
/// With the `safetensors` feature, [`Context::default`](Default::default) uses a [`ParameterizedHandler`] for host
/// arrays and the safetensors format. Cloning a context clones its handler and keeps the same publication settings.
#[derive(Clone, Debug)]
pub struct Context<H = ParameterizedHandler> {
    /// Handler for `state`, or `()` when each entry supplies its own handler.
    handler: H,

    /// Role of this process among the processes that save checkpoints together.
    multiprocessing_options: MultiprocessingOptions,

    /// How to publish a checkpoint. [`None`] lets the destination file system choose.
    publication_mode: Option<PublicationMode>,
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
    /// use ryft_checkpoints::training::{Checkpointer, CheckpointerOptions};
    /// use ryft_checkpoints::{Checkpointables, Context, JsonHandler, SaveOptions};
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
        Self { handler: (), multiprocessing_options: MultiprocessingOptions::default(), publication_mode: None }
    }
}

impl<H> Context<H> {
    /// Uses `handler` for `state` while keeping the process and publication settings.
    #[inline]
    pub fn with_handler<T: CheckpointableHandler>(self, handler: T) -> Context<T> {
        Context {
            handler,
            multiprocessing_options: self.multiprocessing_options,
            publication_mode: self.publication_mode,
        }
    }

    /// Assigns this process its role in a shared save and configures how it waits for the other processes. See
    /// [`multiprocessing`](crate::multiprocessing) for the order in which they must participate.
    #[inline]
    pub fn with_multiprocessing_options(mut self, multiprocessing_options: MultiprocessingOptions) -> Self {
        self.multiprocessing_options = multiprocessing_options;
        self
    }

    /// Overrides the file system's default publication mode. [`PublicationMode::AtomicRename`] requires a file system
    /// that supports atomic directory renames. Readers recognize checkpoints written in either mode.
    #[inline]
    pub fn with_publication_mode(mut self, publication_mode: PublicationMode) -> Self {
        self.publication_mode = Some(publication_mode);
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
}

#[cfg(feature = "safetensors")]
impl Default for Context {
    #[inline]
    fn default() -> Self {
        Self::new(ParameterizedHandler::default())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use crate::formats::tests::TestFormat;
    use crate::{HostArrayHandler, JsonHandler};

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
                "options: ParameterizedOptions { partial_load: false, convert_data_types: false, renamed: false } }, ",
                "multiprocessing_options: MultiprocessingOptions { process_index: 0, process_count: 1, ",
                "primary_process: Some(0), barrier: None, barrier_timeout: None }, ",
                "publication_mode: Some(CommitFile) }",
            ),
        );
    }
}
