//! Configuration for saving and loading checkpoints.
//!
//! A [`Context`] owns the [`ParameterHandler`] that converts individual parameters to and from host arrays. Its options
//! control how arrays are stored, which parameters are loaded, and how processes coordinate a save.
//!
//!   | Option                     | Configures                                       |
//!   |----------------------------|--------------------------------------------------|
//!   | [`ParameterizedOptions`]   | Partial loading, renaming, and type conversion   |
//!   | [`ArrayFormat`]            | How the arrays are stored                        |
//!   | [`MultiprocessingOptions`] | The role of each process during a save           |
//!   | [`Atomicity`]              | How a checkpoint is finalized                    |
//!
//! Pass the context explicitly to [`save`](crate::save) and [`load`](crate::load). A
//! [`training::Checkpointer`](crate::training::Checkpointer) owns its context and reuses it across steps.

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use ryft_core::ParameterPath;

#[cfg(feature = "safetensors")]
use crate::SafetensorsFormat;
use crate::{ArrayFormat, Atomicity, HostArrayHandler, MultiprocessingOptions, ParameterHandler, ParameterizedHandler};

// TODO(eaplatanios): Review this module.

/// Options for loading parameter structures.
///
/// By default, the parameter paths and data types in the abstract state must match all stored arrays.
/// [`Self::with_partial_load`] allows extra stored arrays. Use [`Self::with_names`] to map paths to array names or
/// [`Self::with_prefix`] to load a substructure. [`Self::with_data_type_conversion`] converts stored elements to the
/// requested data type. Shapes must match exactly in all cases.
#[derive(Clone, Default)]
pub struct ParameterizedOptions {
    /// Whether stored arrays that the abstract state does not name are ignored.
    partial_load: bool,

    /// Whether stored arrays are converted to the data types requested by the abstract state.
    convert_data_types: bool,

    /// Optional mapping from parameter paths in the abstract state to stored array names.
    names: Option<NameMapping>,
}

impl ParameterizedOptions {
    /// Creates new [`ParameterizedOptions`] that require an exact match of names, shapes, and data types. Each
    /// parameter path names its stored array.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with extra stored arrays ignored when `partial_load` is `true`. Every requested array must
    /// still be present.
    #[inline]
    pub fn with_partial_load(mut self, partial_load: bool) -> Self {
        self.partial_load = partial_load;
        self
    }

    /// Returns these options with stored arrays converted to the data types of the abstract state when `convert` is
    /// `true`. Conversions follow [`ConvertElementType`](ryft_core::ConvertElementType) for host arrays.
    #[inline]
    pub fn with_data_type_conversion(mut self, convert: bool) -> Self {
        self.convert_data_types = convert;
        self
    }

    /// Returns these options with `names` mapping each parameter path to the name of the stored array to read. Loading
    /// resolves each path once. Distinct paths may select the same array.
    #[inline]
    pub fn with_names<N: 'static + Send + Sync + Fn(&ParameterPath) -> String>(mut self, names: N) -> Self {
        self.names = Some(NameMapping::Custom(Arc::new(names)));
        self
    }

    /// Returns these options with the abstract state loaded from the substructure at `prefix`. This maps the parameter
    /// path `$<rest>` to the stored name `<prefix><rest>`. For example, the prefix `$.0` loads a single array from the
    /// first element of a saved pair. This replaces names set with [`Self::with_names`]. Each parameter must still name
    /// a distinct array. Use [`Self::with_partial_load`] to ignore the rest of the saved structure.
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.names = Some(NameMapping::Prefix(prefix.into()));
        self
    }

    /// Returns whether stored arrays that the abstract state does not name are ignored.
    #[inline]
    pub fn partial_load(&self) -> bool {
        self.partial_load
    }

    /// Returns whether stored arrays are converted to the data types requested by the abstract state.
    #[inline]
    pub fn convert_data_types(&self) -> bool {
        self.convert_data_types
    }

    /// Returns the name of the stored array that the parameter at `path` is loaded from.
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

    /// Returns whether distinct paths can explicitly select the same stored array.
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

/// Configuration shared by saves and loads. See the [module documentation](self) for the role of each option group.
///
/// A context is cheap to clone when its parameter handler is, because its array format and name mapping are shared.
/// [`Default::default`] creates the context for host arrays stored in one safetensors file, with the `safetensors`
/// feature.
#[derive(Clone)]
pub struct Context<H: ParameterHandler = HostArrayHandler> {
    /// Conversion between parameters and host arrays.
    parameter_handler: H,

    /// Options for loading parameter structures.
    parameterized_options: ParameterizedOptions,

    /// Format for storing the arrays of a parameter structure.
    array_format: Arc<dyn ArrayFormat>,

    /// Role of this process among the processes that save checkpoints together.
    multiprocessing_options: MultiprocessingOptions,

    /// Atomicity mode of saving, or [`None`] for the default mode of the file system of each checkpoint.
    atomicity: Option<Atomicity>,
}

impl<H: ParameterHandler> Context<H> {
    /// Creates a new [`Context`] that converts parameters with `parameter_handler` and stores arrays in `array_format`.
    /// It uses the default [`ParameterizedOptions`] and [`MultiprocessingOptions`] and the default [`Atomicity`] mode
    /// of each checkpoint's file system.
    #[inline]
    pub fn new(parameter_handler: H, array_format: Arc<dyn ArrayFormat>) -> Self {
        Self {
            parameter_handler,
            parameterized_options: ParameterizedOptions::default(),
            array_format,
            multiprocessing_options: MultiprocessingOptions::default(),
            atomicity: None,
        }
    }

    /// Returns this context with the provided options for loading parameter structures.
    #[inline]
    pub fn with_parameterized_options(mut self, parameterized_options: ParameterizedOptions) -> Self {
        self.parameterized_options = parameterized_options;
        self
    }

    /// Returns this context with `array_format` used to save and load arrays.
    #[inline]
    pub fn with_array_format(mut self, array_format: Arc<dyn ArrayFormat>) -> Self {
        self.array_format = array_format;
        self
    }

    /// Returns this context configured to save together with other processes in the role that `multiprocessing_options`
    /// describes. Refer to the [`multiprocessing`](crate::multiprocessing) module for the phases of a save across
    /// processes.
    #[inline]
    pub fn with_multiprocessing_options(mut self, multiprocessing_options: MultiprocessingOptions) -> Self {
        self.multiprocessing_options = multiprocessing_options;
        self
    }

    /// Returns this context configured to save in the `atomicity` mode. Saving with [`Atomicity::Rename`] requires a
    /// file system that supports atomic renames.
    #[inline]
    pub fn with_atomicity(mut self, atomicity: Atomicity) -> Self {
        self.atomicity = Some(atomicity);
        self
    }

    /// Returns the handler that converts individual parameters to and from host arrays.
    #[inline]
    pub fn parameter_handler(&self) -> &H {
        &self.parameter_handler
    }

    /// Returns the options for loading parameter structures.
    #[inline]
    pub fn parameterized_options(&self) -> &ParameterizedOptions {
        &self.parameterized_options
    }

    /// Returns the format used to save and load arrays.
    #[inline]
    pub fn array_format(&self) -> &dyn ArrayFormat {
        self.array_format.as_ref()
    }

    /// Returns the role of this process among the processes that save checkpoints together.
    #[inline]
    pub fn multiprocessing_options(&self) -> &MultiprocessingOptions {
        &self.multiprocessing_options
    }

    /// Returns the configured atomicity mode, or [`None`] if the default mode of each file system is used.
    #[inline]
    pub fn atomicity(&self) -> Option<Atomicity> {
        self.atomicity
    }

    /// Returns the [`ParameterizedHandler`] that [`save`](crate::save) and [`load`](crate::load) use for the `state`
    /// checkpointable. It borrows this context's parameter handler, array format, and loading options.
    #[inline]
    pub fn parameterized_handler(&self) -> ParameterizedHandler<'_, H> {
        ParameterizedHandler::new(&self.parameter_handler, self.array_format(), &self.parameterized_options)
    }
}

#[cfg(feature = "safetensors")]
impl Default for Context {
    fn default() -> Self {
        Self::new(HostArrayHandler, Arc::new(SafetensorsFormat))
    }
}

impl<H: ParameterHandler + Debug> Debug for Context<H> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Context")
            .field("parameter_handler", &self.parameter_handler)
            .field("parameterized_options", &self.parameterized_options)
            .field("array_format", &self.array_format.name())
            .field("multiprocessing_options", &self.multiprocessing_options)
            .field("atomicity", &self.atomicity)
            .finish()
    }
}

/// Mapping from parameter paths in the abstract state to stored array names.
#[derive(Clone)]
enum NameMapping {
    /// Replaces the root of a displayed path, preserving the requirement that names be unique.
    Prefix(Arc<str>),

    /// Maps distinct paths to arbitrary names, including the same name for shared weights.
    Custom(Arc<dyn Fn(&ParameterPath) -> String + Send + Sync>),
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;

    use crate::formats::tests::TestFormat;

    use super::*;

    /// Returns a context for host arrays stored in the [`TestFormat`], which every feature configuration provides.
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

        let options = options.with_partial_load(true).with_data_type_conversion(true);
        assert!(options.partial_load());
        assert!(options.convert_data_types());
    }

    #[test]
    fn test_parameterized_options_array_name() {
        let path = ParameterPath::root().field("weight");
        let options = ParameterizedOptions::new();
        assert_eq!(options.array_name(&path), "$.weight");

        let options = options.with_prefix("$.0");
        assert_eq!(options.array_name(&ParameterPath::root()), "$.0");
        assert_eq!(options.array_name(&path), "$.0.weight");

        let options = options.with_names(|path| format!("model/{path}"));
        assert_eq!(options.array_name(&path), "model/$.weight");
    }

    #[test]
    fn test_context_new() {
        let context = test_context();
        assert_eq!(context.parameter_handler(), &HostArrayHandler);
        assert!(!context.parameterized_options().partial_load());
        assert_eq!(context.array_format().name(), "test");
        assert!(context.multiprocessing_options().is_primary());
        assert_eq!(context.atomicity(), None);
    }

    #[test]
    fn test_context_with_array_format() {
        let format: Arc<dyn ArrayFormat> = Arc::new(TestFormat);
        let context = test_context().with_array_format(format.clone());
        assert!(std::ptr::addr_eq(context.array_format(), format.as_ref()));
        assert!(std::ptr::addr_eq(context.parameterized_handler().format(), format.as_ref()));
    }

    #[test]
    fn test_context_with_multiprocessing_options() {
        let context = test_context().with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert!(!context.multiprocessing_options().is_primary());
    }

    #[test]
    fn test_context_with_atomicity() {
        let context = test_context().with_atomicity(Atomicity::CommitFile);
        assert_eq!(context.atomicity(), Some(Atomicity::CommitFile));
    }

    #[test]
    fn test_context_parameterized_handler() {
        let context = test_context().with_parameterized_options(ParameterizedOptions::new().with_partial_load(true));
        assert!(context.parameterized_handler().options().partial_load());
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_context_default() {
        assert_eq!(Context::default().array_format().name(), "safetensors");
    }
}
