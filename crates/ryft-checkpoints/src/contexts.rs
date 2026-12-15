//! Configuration for saving and loading checkpoints.
//!
//! A [`Context`] owns the [`LeafHandler`] that converts leaves to and from host arrays. Its options control how those
//! arrays are stored, which leaves are loaded, and how processes coordinate a save.
//!
//!   | Option                     | Configures                                       |
//!   |----------------------------|--------------------------------------------------|
//!   | [`ParameterizedOptions`]   | Partial loading, renaming, and type conversion   |
//!   | [`ArrayFormat`]            | How the arrays are stored                        |
//!   | [`MultiprocessingOptions`] | The role of each process during a save           |
//!   | [`Atomicity`]              | How a checkpoint is finalized                    |
//!
//! Pass the context explicitly to [`save`](crate::saving::save) and [`load`](crate::loading::load). A
//! [`training::Checkpointer`](crate::training::Checkpointer) owns its context and reuses it across steps.

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use ryft_core::ParameterPath;

#[cfg(feature = "safetensors")]
use crate::SafetensorsFormat;
use crate::{ArrayFormat, ArrayLeafHandler, Atomicity, LeafHandler, MultiprocessingOptions, ParameterizedHandler};

// TODO(eaplatanios): Review this module.

/// Options for loading parameter structures.
///
/// By default, the leaf names and data types in the abstract state must match all stored arrays.
/// [`Self::with_partial_load`] allows extra stored arrays. Use [`Self::with_names`] to rename leaves or
/// [`Self::with_prefix`] to load a substructure. [`Self::with_data_type_conversion`] converts stored elements to the
/// requested data type. Shapes must match exactly in all cases.
#[derive(Clone, Default)]
pub struct ParameterizedOptions {
    /// Whether stored arrays that the abstract state does not name are ignored.
    partial_load: bool,

    /// Whether stored arrays whose data types differ from the leaf types of the abstract state are converted.
    convert_data_types: bool,

    /// Mapping from the path of every leaf of the abstract state to the name of the stored array that it is loaded
    /// from, if any.
    names: Option<NameMapping>,
}

impl ParameterizedOptions {
    /// Creates new [`ParameterizedOptions`] that load strictly, from the stored arrays named by the leaf paths, and
    /// without data type conversion.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with extra stored arrays ignored when `partial_load` is `true`. All requested leaves must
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

    /// Returns these options with `names` mapping each leaf path in the abstract state to the stored array to read.
    /// Loading resolves each path once. Distinct paths may select the same array.
    #[inline]
    pub fn with_names<N: 'static + Send + Sync + Fn(&ParameterPath) -> String>(mut self, names: N) -> Self {
        self.names = Some(NameMapping::Custom(Arc::new(names)));
        self
    }

    /// Returns these options with the abstract state loaded from the substructure of the saved structure at `prefix`,
    /// which maps the leaf path `$<rest>` to the stored name `<prefix><rest>` (e.g., the prefix `$.0` loads an abstract
    /// state of a single array from the first element of a saved pair). This replaces names set with
    /// [`Self::with_names`]. Each leaf must still name a distinct array. Loading a substructure ignores the rest of
    /// the saved structure only with [`Self::with_partial_load`].
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.names = Some(NameMapping::Prefix(prefix.into()));
        self
    }

    /// Returns whether stored arrays that the abstract state does not name are ignored.
    #[inline]
    pub fn partial_load(&self) -> bool {
        self.partial_load
    }

    /// Returns whether stored arrays whose data types differ from the leaf types of the abstract state are converted.
    #[inline]
    pub fn convert_data_types(&self) -> bool {
        self.convert_data_types
    }

    /// Returns the name of the stored array that the leaf at `path` is loaded from.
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
/// A context is cheap to clone when its leaf handler is, because its array format and name mapping are shared.
/// [`Default::default`] creates the context for host arrays stored in one safetensors file, with the `safetensors`
/// feature.
#[derive(Clone)]
pub struct Context<L: LeafHandler = ArrayLeafHandler> {
    /// Conversion between the leaves of parameter structures and host arrays.
    leaf_handler: L,

    /// Options for loading parameter structures.
    parameterized_options: ParameterizedOptions,

    /// Format for storing the arrays of a parameter structure.
    array_format: Arc<dyn ArrayFormat>,

    /// Role of this process among the processes that save checkpoints together.
    multiprocessing_options: MultiprocessingOptions,

    /// Atomicity mode of saving, or [`None`] for the default mode of the file system of each checkpoint.
    atomicity: Option<Atomicity>,
}

impl<L: LeafHandler> Context<L> {
    /// Creates a new [`Context`] that converts leaves with `leaf_handler` and stores arrays in `array_format`, with
    /// default [`ParameterizedOptions`] and [`MultiprocessingOptions`], saving in the default [`Atomicity`] mode of the
    /// file system of each checkpoint.
    #[inline]
    pub fn new(leaf_handler: L, array_format: Arc<dyn ArrayFormat>) -> Self {
        Self {
            leaf_handler,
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

    /// Returns the conversion between the leaves of parameter structures and host arrays.
    #[inline]
    pub fn leaf_handler(&self) -> &L {
        &self.leaf_handler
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

    /// Returns the [`ParameterizedHandler`] that [`save`](crate::saving::save) and [`load`](crate::loading::load) use
    /// for the `state` checkpointable. It borrows this context's leaf handler, array format, and loading options.
    #[inline]
    pub fn parameterized_handler(&self) -> ParameterizedHandler<'_, L> {
        ParameterizedHandler::new(&self.leaf_handler, self.array_format(), &self.parameterized_options)
    }
}

#[cfg(feature = "safetensors")]
impl Default for Context {
    fn default() -> Self {
        Self::new(ArrayLeafHandler, Arc::new(SafetensorsFormat))
    }
}

impl<L: LeafHandler + Debug> Debug for Context<L> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Context")
            .field("leaf_handler", &self.leaf_handler)
            .field("parameterized_options", &self.parameterized_options)
            .field("array_format", &self.array_format.name())
            .field("multiprocessing_options", &self.multiprocessing_options)
            .field("atomicity", &self.atomicity)
            .finish()
    }
}

/// Mapping from the path of a leaf of an abstract state to the name of the stored array that it is loaded from.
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
        Context::new(ArrayLeafHandler, Arc::new(TestFormat))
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
        assert_eq!(context.leaf_handler(), &ArrayLeafHandler);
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
