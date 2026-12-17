//! Choose how to publish a checkpoint and, for model parameters, how to store and restore the arrays.
//!
//! Use a [`Context`] to [save named values](Context::save_checkpointables) or pass it to a
//! [`training::Checkpointer`](crate::training::Checkpointer) to manage a run. [`MultiprocessingOptions`] determines
//! which processes write the checkpoint and [`PublicationMode`] determines when readers can see it. If each value has
//! its own handler, start with [`Context::without_arrays`].
//!
//! For [`Context::save`] and [`Context::load`], a [`ParameterHandler`] moves parameters to and from the backend. The
//! [`ArrayFormat`] determines how Ryft reads and writes the arrays. You can use a different context to restore the
//! model on other devices. [`ParameterizedOptions`] lets you restore just the weights from a checkpoint that also
//! contains optimizer state.

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use ryft_core::ParameterPath;

#[cfg(feature = "safetensors")]
use crate::SafetensorsFormat;
use crate::{
    ArrayFormat, HostArrayHandler, MultiprocessingOptions, ParameterHandler, ParameterizedHandler, PublicationMode,
};

// TODO(eaplatanios): Review this module.

/// Rules for matching requested parameters to stored arrays.
///
/// By default, each stored name must match a [`ParameterPath`] in the requested structure, and each array must have the
/// requested shape and data type. Use [`Self::with_prefix`] to select a subtree or [`Self::with_names`] to map
/// individual paths. If the checkpoint contains other arrays, enable [`Self::with_partial_load`].
/// [`Self::with_data_type_conversion`] lets you change the data type on load. Shapes must always match.
#[derive(Clone, Default)]
pub struct ParameterizedOptions {
    /// Whether to ignore stored arrays left over after matching all requested paths.
    partial_load: bool,

    /// Whether to convert stored elements to the requested data types.
    convert_data_types: bool,

    /// How to translate a requested path into a stored name. [`None`] uses the path as displayed.
    names: Option<NameMapping>,
}

impl ParameterizedOptions {
    /// Creates loading options that require an exact match of names, shapes and data types. Each parameter path names
    /// its stored array.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allows extra arrays in the checkpoint when `partial_load` is `true`. A missing requested array still causes an
    /// error.
    #[inline]
    pub fn with_partial_load(mut self, partial_load: bool) -> Self {
        self.partial_load = partial_load;
        self
    }

    /// Converts stored elements to the requested data types when `convert` is `true`. Host arrays follow
    /// [`ConvertElementType`](ryft_core::ConvertElementType). With conversion disabled, a data type mismatch is an
    /// error.
    #[inline]
    pub fn with_data_type_conversion(mut self, convert: bool) -> Self {
        self.convert_data_types = convert;
        self
    }

    /// Uses `names` to select a stored array for each requested [`ParameterPath`], replacing any previous mapping or
    /// prefix. Each load resolves each path once. Distinct paths can select the same array, for example when two layers
    /// share weights.
    #[inline]
    pub fn with_names<N: 'static + Send + Sync + Fn(&ParameterPath) -> String>(mut self, names: N) -> Self {
        self.names = Some(NameMapping::Custom(Arc::new(names)));
        self
    }

    /// Loads the part of a saved structure rooted at `prefix`. For example, if you saved a pair of models, `"$.0"` maps
    /// `$.weight` to `$.0.weight` in the first model. To load just that model, also enable [`Self::with_partial_load`]
    /// so the second model can remain unread.
    ///
    /// The prefix replaces the leading `$` in each displayed path. It supersedes any mapping set with
    /// [`Self::with_names`] and requires a distinct stored name for each requested path.
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.names = Some(NameMapping::Prefix(prefix.into()));
        self
    }

    /// Returns whether a load ignores arrays outside the requested structure.
    #[inline]
    pub fn partial_load(&self) -> bool {
        self.partial_load
    }

    /// Returns whether a load converts stored elements to the requested data types.
    #[inline]
    pub fn convert_data_types(&self) -> bool {
        self.convert_data_types
    }

    /// Returns the stored array name for `path` after applying the configured prefix or mapping, if any.
    pub fn array_name(&self, path: &ParameterPath) -> String {
        match &self.names {
            None => path.to_string(),
            Some(NameMapping::Prefix(prefix)) => {
                let path = path.to_string();
                format!("{prefix}{}", path.strip_prefix('$').unwrap_or(&path))
            }
            Some(NameMapping::Custom(names)) => names(path),
        }
    }

    /// Returns whether a custom mapping allows distinct paths to select the same stored array.
    pub(crate) fn allows_shared_arrays(&self) -> bool {
        matches!(self.names, Some(NameMapping::Custom(_)))
    }
}

impl Debug for ParameterizedOptions {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ParameterizedOptions")
            .field("partial_load", &self.partial_load)
            .field("convert_data_types", &self.convert_data_types)
            .field("renamed", &self.names.is_some())
            .finish()
    }
}

/// Controls how Ryft publishes and deletes checkpoints. Use [`Self::without_arrays`] when you supply the handlers for
/// all named values to [`Self::save_checkpointables`].
///
/// To save and restore a parameterized structure as `state`, use [`Self::new`] to pair a [`ParameterHandler`] with an
/// [`ArrayFormat`]. With the `safetensors` feature, [`Context::default`](Default::default) uses [`HostArrayHandler`]
/// and `SafetensorsFormat`. Cloning a context clones the handler but shares the format and any name mapping.
#[derive(Clone)]
pub struct Context<H = HostArrayHandler> {
    /// Conversion between parameters and host arrays, or `()` when each entry supplies its own handler.
    parameter_handler: H,

    /// Options for matching stored arrays to the requested structure.
    parameterized_options: ParameterizedOptions,

    /// Only [`Context::without_arrays`] omits the format.
    array_format: Option<Arc<dyn ArrayFormat>>,

    /// Role of this process among the processes that save checkpoints together.
    multiprocessing_options: MultiprocessingOptions,

    /// How to publish a checkpoint. [`None`] lets the destination file system choose.
    publication_mode: Option<PublicationMode>,
}

impl Context<()> {
    /// Creates a context for [saving named values](Self::save_checkpointables) and managing checkpoints without a
    /// parameter handler or array format. This works with all optional features disabled.
    ///
    /// The returned `Context<()>` and any [`Checkpointer<()>`](crate::training::Checkpointer) built from it use the
    /// handlers you supply for each entry. To use [`Context::save`], [`Context::load`] or their asynchronous
    /// counterparts, choose a handler and format with [`Context::new`].
    ///
    /// For example, a training run can save a data loader's position as JSON and restore it from the latest step.
    ///
    /// ```rust
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use ryft_checkpoints::training::{Checkpointer, CheckpointerOptions};
    /// use ryft_checkpoints::{Checkpointables, Context, JsonHandler, SaveOptions};
    ///
    /// let run = tempfile::tempdir()?;
    /// let mut checkpointer = Checkpointer::new(run.path(), Context::without_arrays(), CheckpointerOptions::new())?;
    /// let json = JsonHandler::default();
    /// let position = serde_json::json!({"next_batch": 42});
    /// let entries = Checkpointables::new().with("loader", &json, &position);
    /// checkpointer.save_checkpointables(1, &entries, &SaveOptions::new())?;
    /// assert_eq!(checkpointer.load_checkpointable(None, "loader", &json, ())?, position);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn without_arrays() -> Self {
        Self {
            parameter_handler: (),
            parameterized_options: ParameterizedOptions::default(),
            array_format: None,
            multiprocessing_options: MultiprocessingOptions::default(),
            publication_mode: None,
        }
    }
}

impl<H: ParameterHandler> Context<H> {
    /// Pairs `parameter_handler` with `array_format`. By default one process saves the checkpoint, the destination file
    /// system determines how to publish it, and loads require an exact match of names, shapes and data types.
    #[inline]
    pub fn new(parameter_handler: H, array_format: Arc<dyn ArrayFormat>) -> Self {
        Self {
            parameter_handler,
            parameterized_options: ParameterizedOptions::default(),
            array_format: Some(array_format),
            multiprocessing_options: MultiprocessingOptions::default(),
            publication_mode: None,
        }
    }

    /// Sets how a load matches stored arrays to the requested structure. Saving still writes the complete structure
    /// under its original parameter paths.
    #[inline]
    pub fn with_parameterized_options(mut self, parameterized_options: ParameterizedOptions) -> Self {
        self.parameterized_options = parameterized_options;
        self
    }

    /// Uses `array_format` for both reading and writing parameter arrays. The parameter handler stays the same.
    #[inline]
    pub fn with_array_format(mut self, array_format: Arc<dyn ArrayFormat>) -> Self {
        self.array_format = Some(array_format);
        self
    }

    /// Returns the handler that converts individual parameters to and from host arrays.
    #[inline]
    pub fn parameter_handler(&self) -> &H {
        &self.parameter_handler
    }

    /// Returns the rules for matching requested parameters to stored arrays.
    #[inline]
    pub fn parameterized_options(&self) -> &ParameterizedOptions {
        &self.parameterized_options
    }

    /// Returns the format used to save and load arrays.
    #[inline]
    pub fn array_format(&self) -> &dyn ArrayFormat {
        // Only `Context<()>` can omit the format, and `()` does not implement `ParameterHandler`.
        self.array_format.as_deref().unwrap()
    }

    /// Builds the [`ParameterizedHandler`] that [`Self::save`] and [`Self::load`] use for `state`. It borrows the
    /// parameter handler, array format and loading options from this context. Use it to save parameters alongside other
    /// named values with [`Self::save_checkpointables`].
    #[inline]
    pub fn parameterized_handler(&self) -> ParameterizedHandler<'_, H> {
        ParameterizedHandler::new(&self.parameter_handler, self.array_format(), &self.parameterized_options)
    }
}

impl<H> Context<H> {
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
    fn default() -> Self {
        Self::new(HostArrayHandler, Arc::new(SafetensorsFormat))
    }
}

impl<H: Debug> Debug for Context<H> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let mut context = formatter.debug_struct("Context");
        if let Some(format) = &self.array_format {
            context
                .field("parameter_handler", &self.parameter_handler)
                .field("parameterized_options", &self.parameterized_options)
                .field("array_format", &format.name());
        }
        context
            .field("multiprocessing_options", &self.multiprocessing_options)
            .field("publication_mode", &self.publication_mode)
            .finish()
    }
}

/// How a load maps a path in the requested structure to a stored array name.
#[derive(Clone)]
enum NameMapping {
    /// Replaces the root of a displayed path, preserving the requirement that names be unique.
    Prefix(Arc<str>),

    /// Maps distinct paths to arbitrary names, including the same name for shared weights.
    Custom(Arc<dyn Fn(&ParameterPath) -> String + Send + Sync>),
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ptr;

    use pretty_assertions::assert_eq;

    use crate::formats::tests::TestFormat;

    use super::*;

    /// Uses the in-crate [`TestFormat`] so host array tests can run even with all optional features disabled.
    pub(crate) fn test_context() -> Context {
        Context::new(HostArrayHandler, Arc::new(TestFormat))
    }

    #[test]
    fn test_parameterized_options_new() {
        let options = ParameterizedOptions::new();
        assert!(!options.partial_load());
        assert!(!options.convert_data_types());
        assert_eq!(
            format!("{options:?}"),
            "ParameterizedOptions { partial_load: false, convert_data_types: false, renamed: false }",
        );
    }

    #[test]
    fn test_parameterized_options_with_partial_load() {
        let options = ParameterizedOptions::new().with_partial_load(true);
        assert!(options.partial_load());
        assert!(!options.convert_data_types());
        assert!(!options.with_partial_load(false).partial_load());
    }

    #[test]
    fn test_parameterized_options_with_data_type_conversion() {
        let options = ParameterizedOptions::new().with_data_type_conversion(true);
        assert!(!options.partial_load());
        assert!(options.convert_data_types());
        assert!(!options.with_data_type_conversion(false).convert_data_types());
    }

    #[test]
    fn test_parameterized_options_with_names() {
        let options = ParameterizedOptions::new().with_prefix("$.0").with_names(|path| format!("model/{path}"));
        assert_eq!(options.array_name(&ParameterPath::root().field("weight")), "model/$.weight");
        assert!(options.allows_shared_arrays());
    }

    #[test]
    fn test_parameterized_options_with_prefix() {
        let options = ParameterizedOptions::new().with_names(|_| "shared".to_string()).with_prefix("$.0");
        assert_eq!(options.array_name(&ParameterPath::root()), "$.0");
        assert_eq!(options.array_name(&ParameterPath::root().field("weight")), "$.0.weight");
        assert!(!options.allows_shared_arrays());
    }

    #[test]
    fn test_parameterized_options_array_name() {
        let path = ParameterPath::root().tuple_index(1).index(0).field("weight");
        assert_eq!(ParameterizedOptions::new().array_name(&path), "$.1[0].weight");
    }

    #[test]
    fn test_context_without_arrays() {
        let context = Context::without_arrays();
        assert!(context.multiprocessing_options().is_primary());
        assert_eq!(context.publication_mode(), None);
        assert_eq!(
            format!("{context:?}"),
            concat!(
                "Context { multiprocessing_options: MultiprocessingOptions { process_index: 0, process_count: 1, ",
                "primary_process: Some(0), barrier: None, barrier_timeout: None }, publication_mode: None }",
            ),
        );
    }

    #[test]
    fn test_context_new() {
        let context = test_context();
        assert_eq!(context.parameter_handler(), &HostArrayHandler);
        assert!(!context.parameterized_options().partial_load());
        assert_eq!(context.array_format().name(), "test");
        assert!(context.multiprocessing_options().is_primary());
        assert_eq!(context.publication_mode(), None);
    }

    #[test]
    fn test_context_with_parameterized_options() {
        let options = ParameterizedOptions::new().with_partial_load(true).with_prefix("$.1");
        let context = test_context().with_parameterized_options(options);
        assert!(context.parameterized_options().partial_load());
        assert_eq!(context.parameterized_options().array_name(&ParameterPath::root()), "$.1");
    }

    #[test]
    fn test_context_with_array_format() {
        let format: Arc<dyn ArrayFormat> = Arc::new(TestFormat);
        let context = test_context().with_array_format(format.clone());
        assert!(ptr::addr_eq(context.array_format(), format.as_ref()));
    }

    #[test]
    fn test_context_parameterized_handler() {
        let context = test_context();
        let handler = context.parameterized_handler();
        assert_eq!(handler.parameter_handler(), context.parameter_handler());
        assert!(ptr::addr_eq(handler.format(), context.array_format()));
        assert!(ptr::eq(handler.options(), context.parameterized_options()));
    }

    #[test]
    fn test_context_with_multiprocessing_options() {
        let context =
            Context::without_arrays().with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert!(!context.multiprocessing_options().is_primary());
    }

    #[test]
    fn test_context_with_publication_mode() {
        let context = Context::without_arrays().with_publication_mode(PublicationMode::CommitFile);
        assert_eq!(context.publication_mode(), Some(PublicationMode::CommitFile));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_default() {
        assert_eq!(Context::default().array_format().name(), "safetensors");
    }

    #[test]
    fn test_context_debug() {
        let context = test_context().with_publication_mode(PublicationMode::CommitFile);
        assert_eq!(
            format!("{context:?}"),
            concat!(
                "Context { parameter_handler: HostArrayHandler, parameterized_options: ParameterizedOptions { ",
                "partial_load: false, convert_data_types: false, renamed: false }, array_format: \"test\", ",
                "multiprocessing_options: MultiprocessingOptions { process_index: 0, process_count: 1, ",
                "primary_process: Some(0), barrier: None, barrier_timeout: None }, ",
                "publication_mode: Some(CommitFile) }",
            ),
        );
    }
}
