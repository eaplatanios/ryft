//! Save a [`Parameterized`] structure as named arrays and restore just the parameters you need.
//!
//! Suppose you save a pair `(weights, biases)` of arrays. [`ParameterizedHandler`] uses the displayed [`ParameterPath`]
//! of each parameter as its array name, so the checkpoint contains `$.0` and `$.1`. The same rule gives a nested
//! parameter a name like `$.layers[2].weight`. [`ParameterizedMetadata`] records the format and each parameter's path,
//! data type, shape and available placement information alongside the arrays.
//!
//! To restore both arrays, pass a pair of [`ArrayType`] values. Use [`Parameterized::parameter_types`] on the
//! current state to preserve each array's layout and sharding. The handler checks every name, shape and data type
//! before reading any array data. By default, the paths must be unique and account for every stored array, and the
//! shapes and data types must match.
//!
//! To load just the biases, pass their type alone. Set the [prefix](ParameterizedOptions::with_prefix) to `$.1` to
//! select the biases and enable [partial loading](ParameterizedOptions::with_partial_load) to ignore the weights.
//!
//! [`ParameterizedOptions`] also lets you [map distinct paths to one array](ParameterizedOptions::with_names) or
//! [convert data types](ParameterizedOptions::with_data_type_conversion). To grow an embedding table, request the
//! larger shape and [supply a scalar](ParameterizedOptions::with_shape_adjustment) for the new rows. The checkpoint
//! stores logical elements in row-major order, so you can request a different layout on restore.
//!
//! A [`ParameterizedHandler`] owns a [`ParameterHandler`] for individual parameters, an [`ArrayFormat`] for storage
//! and [`ParameterizedOptions`] for loading. Pass it to [`Context::new`](crate::Context::new) to save and restore the
//! `state` entry. By default the format requests one host [`Array`] at a time. A handler for distributed arrays can
//! [save local shards](ParameterHandler::save_shards) and [load just the ranges its devices
//! need](ParameterHandler::load_parameter).

use std::any::type_name;
use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use ryft_core::{
    Array, ArrayAddressing, ArrayType, Parameter, ParameterError, ParameterPath, Parameterized, ParameterizedFamily,
    Sharding, Typed,
};

use crate::filesystems::read_buffer;
use crate::handlers::{CheckpointableHandler, CheckpointableInspector, CheckpointableLoader, CheckpointableSaver};
use crate::memory::Budget;
use crate::resizing::{conversion_bytes_per_element, read_elements};
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, CheckpointOperationContext,
    CheckpointPath, MultiprocessingOptions, ParameterMetadata, ParameterizedMetadata,
};

#[cfg(feature = "safetensors")]
use crate::SafetensorsFormat;

/// Converts one parameter to and from a host [`Array`].
///
/// Use [`HostArrayHandler`] for host arrays. For other parameters, [describe the type](ParameterHandler#tymethod.type)
/// and implement [`Self::serialize`] and [`Self::deserialize`] for whole arrays. If a parameter spans several devices,
/// override [`Self::save_shards`] and [`Self::load_parameter`] to transfer the pieces each process holds or needs.
pub trait ParameterHandler {
    /// Type of parameter that this handler converts.
    type Parameter: Parameter;

    /// Returns the host array type of `parameter` at `path` without converting it. [`ParameterizedHandler`] needs the
    /// static shape of every array before the format can write a header.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `parameter` cannot be stored as a host array.
    fn r#type(&self, path: &ParameterPath, parameter: &Self::Parameter) -> Result<ArrayType, CheckpointError>;

    /// Returns the logical placement of `parameter` at save time. The default returns [`None`] for handlers that
    /// have no device placement to record. A load can choose a different placement.
    #[inline]
    fn placement(&self, parameter: &Self::Parameter) -> Option<Sharding> {
        let _ = parameter;
        None
    }

    /// Returns `parameter` as a host array with its [declared type](ParameterHandler#tymethod.type). Borrow an existing
    /// host array when possible. A handler that copies a device array to the host can return an owned array. Use
    /// `context` to check for cancellation before a transfer and to respect the memory limits.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `parameter` cannot be converted.
    fn serialize<'o>(
        &self,
        path: &ParameterPath,
        parameter: &'o Self::Parameter,
        context: &CheckpointOperationContext,
    ) -> Result<Cow<'o, Array>, CheckpointError>;

    /// Takes ownership of the host `array` and converts it to the parameter at `path`. For example, a device handler
    /// can use the path to choose where to place the array.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `array` cannot be converted.
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Self::Parameter, CheckpointError>;

    /// Saves the shards this process contributes to a checkpoint. Each entry in `parameters` pairs the parameter's
    /// metadata with this process's value.
    ///
    /// [`ParameterizedHandler`] calls this function even on a single process so a device handler can stream bounded
    /// transfers. For a shared checkpoint all participants must agree on the result. Return `Ok(true)` once all the
    /// arrays have been written. The default returns `Ok(false)` without writing anything, so the primary must be able
    /// to save complete parameters with [`Self::serialize`]. In either case the primary writes the parameter metadata.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if converting, synchronizing, or writing the shards fails.
    fn save_shards(
        &self,
        directory: &CheckpointPath,
        format: &dyn ArrayFormat,
        parameters: &[(ParameterMetadata, &Self::Parameter)],
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<bool, CheckpointError> {
        let _ = (directory, format, parameters, multiprocessing);
        Ok(false)
    }

    /// Loads the parameter at `path` from the array named `name` in `checkpoint`. Pass [`None`] for `fill` to require
    /// the stored shape, or pass a scalar to [pad or truncate](ParameterizedOptions::with_shape_adjustment) the
    /// array. A direct call allows data type conversion. When loading a structure, [`ParameterizedHandler`] checks
    /// the conversion policy for all parameters before loading any of them.
    ///
    /// The default reads the array, converts its elements and layout as needed, then calls [`Self::deserialize`]. When
    /// a conversion would exceed the [read limit](crate::MemoryLimits::with_read_bytes) of `context`, it converts
    /// smaller chunks into the final buffer. A sharded handler can use [`ArrayCheckpoint::read_bytes`] to read only
    /// local shards.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArray`] for a missing array, a dynamic or incompatible shape, an invalid
    /// fill value, or a change of data type involving `Token` or `Zero`. Reading, converting and placing the parameter
    /// can also fail.
    fn load_parameter(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn ArrayCheckpoint,
        name: &str,
        r#type: ArrayType,
        fill: Option<&Array>,
        context: &CheckpointOperationContext,
    ) -> Result<Self::Parameter, CheckpointError> {
        let descriptor = resolve_array(checkpoint, name, path, &r#type, true, fill)?;
        let fill = fill.filter(|_| r#type.static_dimensions().as_deref() != Some(descriptor.shape()));
        let addressing = ArrayAddressing::new(r#type.clone())?;
        let count = addressing.element_count();

        // A dense result becomes the final host buffer. An explicit layout needs a separate dense intermediate.
        let mut scratch = conversion_bytes_per_element(descriptor.data_type(), r#type.data_type(), fill);
        if r#type.layout().is_some() {
            scratch += addressing.element_byte_width();
        }

        let bytes = count.saturating_mul(scratch);
        let decoding = checkpoint.read_scratch_bytes(name);
        let limit = Budget::Read.limit(context).saturating_sub(decoding);
        if bytes > limit {
            let array = load_chunks(checkpoint, descriptor, addressing, fill, limit, decoding, context)?;
            return self.deserialize(path, array);
        }

        let array = {
            // Release the dense intermediate and its reservation before a custom handler starts deserializing.
            let _reservation = Budget::Read.reserve_with_read_scratch(context, bytes, decoding)?;

            let mut ranges = std::iter::once(0..count);
            let data = read_elements(checkpoint, descriptor, &r#type, fill, count, &mut ranges, context)?;
            if r#type.layout().is_some() {
                Array::from_logical_bytes(r#type, &data)?
            } else {
                Array::new(r#type, data)?
            }
        };

        self.deserialize(path, array)
    }
}

/// A [`ParameterHandler`] for host [`Array`]s. Saving borrows each array. Loading returns the host array directly after
/// [`ParameterHandler::load_parameter`] applies any requested data type or layout conversion.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HostArrayHandler;

impl ParameterHandler for HostArrayHandler {
    type Parameter = Array;

    #[inline]
    fn r#type(&self, path: &ParameterPath, array: &Array) -> Result<ArrayType, CheckpointError> {
        let _ = path;
        Ok(array.r#type().into_owned())
    }

    #[inline]
    fn serialize<'o>(
        &self,
        path: &ParameterPath,
        array: &'o Array,
        context: &CheckpointOperationContext,
    ) -> Result<Cow<'o, Array>, CheckpointError> {
        let _ = (path, context);
        Ok(Cow::Borrowed(array))
    }

    #[inline]
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Array, CheckpointError> {
        let _ = path;
        Ok(array)
    }
}

/// Rules for matching requested parameters to stored arrays.
///
/// By default, each stored name must match a [`ParameterPath`] in the requested structure, and each array must have
/// the requested shape and data type. Use [`Self::with_prefix`] to select a subtree or [`Self::with_names`] to map
/// individual paths. If the checkpoint contains other arrays, enable [`Self::with_partial_load`].
/// You can also [convert data types](Self::with_data_type_conversion) and
/// [pad or truncate arrays](Self::with_shape_adjustment) on load.
#[derive(Clone, Debug, Default)]
pub struct ParameterizedOptions {
    /// Whether to ignore stored arrays left over after matching all requested paths.
    partial_load: bool,

    /// Whether to convert stored elements to the requested data types.
    convert_data_types: bool,

    /// How to fill newly added elements. [`None`] requires the stored shape.
    shape_adjustment: Option<ShapeAdjustment>,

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
    /// [`ConvertElementType`](ryft_core::ConvertElementType). Otherwise, a data type mismatch is an error.
    #[inline]
    pub fn with_data_type_conversion(mut self, convert: bool) -> Self {
        self.convert_data_types = convert;
        self
    }

    /// Allows each requested dimension to grow or shrink while preserving rank. Along each axis the load keeps
    /// indices from zero up to the smaller extent and fills any new positions with `fill`. For example, loading
    /// a `[2, 3]` matrix as `[3, 2]` keeps the upper left `[2, 2]` block and fills the last row.
    ///
    /// Each parameter whose shape changes requires a scalar `fill` in its requested data type. With
    /// [conversion](Self::with_data_type_conversion) enabled, `fill` can have a value that the stored type cannot
    /// represent. Parameters whose shape stays the same ignore `fill`.
    #[inline]
    pub fn with_shape_adjustment(mut self, fill: Array) -> Self {
        self.shape_adjustment = Some(ShapeAdjustment::Scalar(fill));
        self
    }

    /// Chooses a scalar for each requested path and target type, replacing any previous shape adjustment. Use this
    /// when parameters need different fill values or have different data types. Return [`None`] to require an exact
    /// shape match for that parameter. The [same rules](Self::with_shape_adjustment) apply to each scalar.
    ///
    /// The handler calls `fill` once per requested parameter during validation, before reading any parameter data.
    /// Paths refer to the requested structure even when [`Self::with_names`] maps several paths to one stored array.
    #[inline]
    pub fn with_shape_adjustment_fn<F>(mut self, fill: F) -> Self
    where
        F: 'static + Send + Sync + Fn(&ParameterPath, &ArrayType) -> Option<Array>,
    {
        self.shape_adjustment = Some(ShapeAdjustment::Custom(Arc::new(fill)));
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
    #[inline]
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

    /// Returns the fixed scalar set by [`Self::with_shape_adjustment`]. Returns [`None`] for exact shapes or a
    /// [per-parameter selection](Self::with_shape_adjustment_fn).
    #[inline]
    pub fn shape_adjustment(&self) -> Option<&Array> {
        match &self.shape_adjustment {
            Some(ShapeAdjustment::Scalar(fill)) => Some(fill),
            Some(ShapeAdjustment::Custom(_)) | None => None,
        }
    }

    /// Returns the stored array name for `path` after applying the configured prefix or mapping, if any.
    pub fn array_name(&self, path: &ParameterPath) -> String {
        match &self.names {
            None => path.to_string(),
            Some(NameMapping::Prefix(prefix)) => {
                let path = path.to_string();
                format!("{}{}", prefix, path.strip_prefix('$').unwrap_or(&path))
            }
            Some(NameMapping::Custom(names)) => names(path),
        }
    }

    /// Returns whether a custom mapping allows distinct paths to select the same stored array.
    fn allows_shared_arrays(&self) -> bool {
        matches!(self.names, Some(NameMapping::Custom(_)))
    }
}

/// Stores each parameter of a [`Parameterized`] structure as a named array. On load the handler replaces each
/// [`ArrayType`] in the requested structure with the corresponding parameter. See the [module documentation](self)
/// for the stored layout and loading rules.
///
/// Cloning this handler clones the [`ParameterHandler`] and shares the [`ArrayFormat`] and any custom name mapping.
#[derive(Clone)]
pub struct ParameterizedHandler<H = HostArrayHandler> {
    /// Converts individual parameters to and from host arrays.
    parameter_handler: H,

    /// Reads and writes the stored arrays.
    format: Arc<dyn ArrayFormat>,

    /// Controls how requested parameters match stored arrays.
    options: ParameterizedOptions,
}

impl<H: ParameterHandler> ParameterizedHandler<H> {
    /// Uses `parameter_handler` to convert parameters and `format` to read and write arrays. By default, loads require
    /// an exact match of names, shapes and data types.
    #[inline]
    pub fn new(parameter_handler: H, format: Arc<dyn ArrayFormat>) -> Self {
        Self { parameter_handler, format, options: ParameterizedOptions::default() }
    }

    /// Replaces the parameter handler for one collective restore, keeping the format and name mapping.
    #[cfg(feature = "xla")]
    pub(crate) fn with_parameter_handler(mut self, handler: H) -> Self {
        self.parameter_handler = handler;
        self
    }

    /// Changes the storage format for both saving and loading.
    #[inline]
    pub fn with_format(mut self, format: Arc<dyn ArrayFormat>) -> Self {
        self.format = format;
        self
    }

    /// Sets how a load matches stored arrays to the requested structure. Saving still writes the complete structure
    /// under its original parameter paths.
    ///
    /// To change the options for a single load, pass `context.handler().clone().with_options(options)` as the
    /// handler in a request to [`Context::load_checkpointables`](crate::Context::load_checkpointables).
    #[inline]
    pub fn with_options(mut self, options: ParameterizedOptions) -> Self {
        self.options = options;
        self
    }

    /// Returns the handler that converts individual parameters to and from host arrays.
    #[inline]
    pub fn parameter_handler(&self) -> &H {
        &self.parameter_handler
    }

    /// Returns the storage format of the arrays.
    #[inline]
    pub fn format(&self) -> &dyn ArrayFormat {
        self.format.as_ref()
    }

    /// Returns the rules for matching stored arrays to the requested structure.
    #[inline]
    pub fn options(&self) -> &ParameterizedOptions {
        &self.options
    }

    /// Resolves names and static shapes and checks that peers can enter the handler's collectives together.
    pub(crate) fn prepare_save<'o, T: Parameterized<H::Parameter>>(
        &self,
        directory: &CheckpointPath,
        checkpointable: &'o T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(Vec<(ParameterMetadata, &'o H::Parameter)>, Vec<ArraySpecification>), CheckpointError> {
        let prepared = (|| {
            // Resolve all names and types before converting any parameter so the format can write its header first.
            let named_parameters = checkpointable.named_parameters();
            let count = named_parameters.size_hint().0;
            let mut parameters = Vec::with_capacity(count);
            let mut specifications = Vec::with_capacity(count);

            for (path, parameter) in named_parameters {
                let name = path.to_string();
                let r#type = self.parameter_handler.r#type(&path, parameter)?;
                let shape = r#type.static_dimensions().ok_or_else(|| CheckpointError::InvalidArray {
                    name: name.clone(),
                    message: format!("type `{type}` does not have a static shape"),
                })?;

                let metadata = ParameterMetadata::new(path, r#type.data_type(), shape)
                    .with_placement(self.parameter_handler.placement(parameter));
                parameters.push((metadata, parameter));
                specifications.push(ArraySpecification::new(name, r#type));
            }

            // The format identifies parameters by their displayed paths. Even distinct map keys can print identically.
            let mut names = HashSet::with_capacity(specifications.len());
            for specification in &specifications {
                if !names.insert(specification.name()) {
                    return Err(ParameterError::DuplicateParameterPaths {
                        paths: vec![specification.name().to_string()],
                    }
                    .into());
                }
            }

            Ok((parameters, specifications))
        })();

        // Peers must agree before entering a handler that can perform its own collective operations.
        let context = directory.context();
        if multiprocessing.is_shared() && multiprocessing.barrier().is_some() {
            let recorder = context.recorder();
            let prepared = multiprocessing.agree(&format!("parameters:{directory}"), prepared, recorder)?;

            // Writers run the same binary. Rust type names can change between builds, so never persist this identifier.
            let handler = type_name::<H>().as_bytes();
            let handlers = multiprocessing.exchange(&format!("parameter_handler:{directory}"), handler, recorder)?;
            if handlers.iter().any(|name| name != handler) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("writers use different parameter handlers for `{directory}`"),
                });
            }

            Ok(prepared)
        } else {
            prepared
        }
    }

    /// Uses the final parameter names for layout choices while keeping staged array names local to the subtree.
    pub(crate) fn save_with_format<T: Parameterized<H::Parameter>>(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
        format: &dyn ArrayFormat,
    ) -> Result<(), CheckpointError> {
        let context = directory.context();
        let (parameters, specifications) = self.prepare_save(directory, checkpointable, multiprocessing)?;
        let written = self.parameter_handler.save_shards(directory, format, &parameters, multiprocessing)?;
        if !multiprocessing.is_primary() {
            return Ok(());
        }

        if !written {
            format.write(directory, &specifications, &mut |index| {
                context.validate_not_canceled()?;
                let (metadata, parameter) = &parameters[index];
                self.parameter_handler.serialize(metadata.path(), parameter, context)
            })?;
        }

        let metadata = parameters.into_iter().map(|(metadata, _)| metadata).collect();
        ParameterizedMetadata::new(format.name(), metadata)
            .with_structure::<H::Parameter>(checkpointable)
            .write(directory)
    }
}

#[cfg(feature = "safetensors")]
impl Default for ParameterizedHandler {
    #[inline]
    fn default() -> Self {
        Self::new(HostArrayHandler, Arc::new(SafetensorsFormat))
    }
}

impl<H: Debug> Debug for ParameterizedHandler<H> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ParameterizedHandler")
            .field("parameter_handler", &self.parameter_handler)
            .field("format", &self.format.name())
            .field("options", &self.options)
            .finish()
    }
}

impl<H: ParameterHandler> CheckpointableHandler for ParameterizedHandler<H> {
    #[inline]
    fn name(&self) -> String {
        "ParameterizedHandler".to_string()
    }
}

impl<H: ParameterHandler, T: Parameterized<H::Parameter>> CheckpointableSaver<T> for ParameterizedHandler<H> {
    #[inline]
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        self.save_with_format(directory, checkpointable, multiprocessing, self.format())
    }
}

impl<H: ParameterHandler, S: Parameterized<ArrayType>> CheckpointableLoader<S> for ParameterizedHandler<H>
where
    S::Family: ParameterizedFamily<H::Parameter>,
{
    type Output = S::To<H::Parameter>;

    fn load(&self, directory: &CheckpointPath, structure: S) -> Result<Self::Output, CheckpointError> {
        let checkpoint = self.format.open(directory)?;

        // Custom mappings can have state. Keep the names and fills we validate for the second traversal.
        let parameters = structure.named_parameters();
        let count = parameters.size_hint().0;
        let mut names = Vec::with_capacity(count);
        let mut requested = HashSet::with_capacity(count);

        for (path, r#type) in parameters {
            let name = self.options.array_name(&path);
            let fill = match &self.options.shape_adjustment {
                Some(ShapeAdjustment::Custom(select)) => select(&path, r#type),
                Some(ShapeAdjustment::Scalar(fill)) => Some(fill.clone()),
                None => None,
            };

            let descriptor = resolve_array(
                checkpoint.as_ref(),
                &name,
                &path,
                r#type,
                self.options.convert_data_types(),
                fill.as_ref(),
            )?;

            if r#type.layout().is_some() || fill.is_some() {
                ArrayAddressing::new(r#type.clone())?;
            }

            if !requested.insert(descriptor.name()) && !self.options.allows_shared_arrays() {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![path.to_string()] }.into());
            }

            names.push((path, descriptor.name(), fill));
        }

        // A custom mapping may reuse a stored array for distinct parameters. Check uniqueness on the original paths
        // because the mapped names no longer tell us whether a path occurred twice.
        if self.options.allows_shared_arrays() {
            let mut paths = HashSet::with_capacity(names.len());
            for (path, _, _) in &names {
                if !paths.insert(path) {
                    return Err(ParameterError::DuplicateParameterPaths { paths: vec![path.to_string()] }.into());
                }
            }
        }

        if !self.options.partial_load() && requested.len() != checkpoint.arrays().len() {
            let unnamed = checkpoint
                .arrays()
                .iter()
                .filter(|descriptor| !requested.contains(descriptor.name()))
                .map(|descriptor| format!("`{}`", descriptor.name()))
                .collect::<Vec<_>>();
            return Err(CheckpointError::InvalidArgument {
                message: format!(
                    "enable partial loading to skip arrays outside the requested structure ({})",
                    unnamed.join(", "),
                ),
            });
        }

        // `Parameterized` guarantees that this traversal visits parameters in the same order as `named_parameters`.
        let mut names = names.into_iter();
        structure.try_map_parameters(|r#type| {
            directory.context().validate_not_canceled()?;
            let (path, name, fill) = names.next().unwrap();
            self.parameter_handler.load_parameter(
                &path,
                checkpoint.as_ref(),
                name,
                r#type,
                fill.as_ref(),
                directory.context(),
            )
        })
    }
}

impl<H: ParameterHandler> CheckpointableInspector for ParameterizedHandler<H> {
    type Metadata = ParameterizedMetadata;

    /// Reads the saved parameter descriptions from `_METADATA` without opening the arrays. The result describes the
    /// original parameter paths and data types even if the handler renames or converts them on load.
    #[inline]
    fn metadata(&self, directory: &CheckpointPath) -> Result<Self::Metadata, CheckpointError> {
        ParameterizedMetadata::read(directory)
    }
}

/// Selects a fill scalar for a path in the requested structure.
type FillSelector = dyn Fn(&ParameterPath, &ArrayType) -> Option<Array> + Send + Sync;

/// Supplies the same scalar to all parameters or chooses one for each request.
#[derive(Clone)]
enum ShapeAdjustment {
    /// The fixed scalar used for all shape changes.
    Scalar(Array),

    /// Chooses a scalar or requires the stored shape for each parameter.
    Custom(Arc<FillSelector>),
}

impl Debug for ShapeAdjustment {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(fill) => fill.fmt(formatter),
            Self::Custom(_) => formatter.write_str("Custom"),
        }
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

impl Debug for NameMapping {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Prefix(prefix) => formatter.debug_tuple("Prefix").field(prefix).finish(),
            Self::Custom(_) => formatter.write_str("Custom"),
        }
    }
}

/// Converts dense chunks into their final positions. The limit excludes the format's decoding buffers. Reserve space
/// for both the source and the converted elements before allocating either.
fn load_chunks(
    checkpoint: &dyn ArrayCheckpoint,
    descriptor: &ArrayDescriptor,
    addressing: ArrayAddressing,
    fill: Option<&Array>,
    limit: usize,
    decoding: usize,
    context: &CheckpointOperationContext,
) -> Result<Array, CheckpointError> {
    let target_width = addressing.element_byte_width();
    let scratch =
        target_width + conversion_bytes_per_element(descriptor.data_type(), addressing.r#type().data_type(), fill);
    let count = addressing.element_count();
    let size = (limit / scratch).max(1).min(count);

    // Hold space for one source chunk and its conversion throughout the loop. The final array has its own storage.
    let _reservation = Budget::Read.reserve_with_read_scratch(context, size * scratch, decoding)?;

    let mut storage = read_buffer(descriptor.name(), addressing.storage_byte_len())?;
    for start in (0..count).step_by(size) {
        let end = start.saturating_add(size).min(count);
        let mut ranges = std::iter::once(start..end);
        let bytes =
            read_elements(checkpoint, descriptor, addressing.r#type(), fill, end - start, &mut ranges, context)?;
        if addressing.is_dense_row_major() {
            storage[start * target_width..end * target_width].copy_from_slice(&bytes);
        } else {
            for (index, element) in (start..end).zip(bytes.chunks_exact(target_width)) {
                storage[addressing.byte_range_for_flat_index(index)].copy_from_slice(element);
            }
        }
    }

    Ok(Array::new(addressing.r#type().clone(), storage)?)
}

/// Validates the resolved name, shape and data types before any parameter data is read. A scalar fill permits
/// same-rank shape changes. Conversion still excludes changes to or from `Token` and `Zero`.
pub(crate) fn resolve_array<'o>(
    checkpoint: &'o dyn ArrayCheckpoint,
    name: &str,
    path: &ParameterPath,
    r#type: &ArrayType,
    convert_data_types: bool,
    fill: Option<&Array>,
) -> Result<&'o ArrayDescriptor, CheckpointError> {
    let descriptor = checkpoint.array(name).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: format!("the checkpoint has no array for parameter `{path}`"),
    })?;

    let (stored, target) = (descriptor.data_type(), r#type.data_type());
    let convertible =
        convert_data_types && !stored.is_token() && !stored.is_zero() && !target.is_token() && !target.is_zero();
    let shape = r#type.static_dimensions();
    let matches = shape.as_deref() == Some(descriptor.shape());
    let adjustable = fill.is_some() && shape.is_some() && r#type.rank() == descriptor.shape().len();
    if (!matches && !adjustable) || (stored != target && !convertible) {
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "parameter `{}` must have type `{}` but the stored array has type `{}`",
                path,
                r#type,
                descriptor.array_type(),
            ),
        });
    }

    if let Some(fill) = fill
        && !matches
        && (fill.r#type().rank() != 0 || fill.r#type().data_type() != target)
    {
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "resizing parameter `{}` requires a scalar of type `{}` but the fill value has type `{}`",
                path,
                target,
                fill.r#type(),
            ),
        });
    }

    descriptor.validate_byte_range()?;

    Ok(descriptor)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use std::{fs, ptr, thread};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{DataType, DimensionBounds, DimensionVariable, Layout, Memory, Shape, StridedLayout, bf16};

    use crate::formats::tests::TestFormat;
    use crate::{LocalProcessBarrier, MemoryLimits};

    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::filesystems::objects::tests::test_object_store_root;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::metadata::PARAMETERIZED_METADATA_FILE_NAME;

    use super::*;

    /// Distinct keys can have the same lowercase rendering or resemble several consecutive keys.
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct Key(&'static str);

    impl Debug for Key {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str(&self.0.to_ascii_lowercase())
        }
    }

    /// A parameter stored as a vector of floats.
    #[derive(Clone, Debug, PartialEq)]
    struct Values(ArrayType, Vec<f32>);

    impl Parameter for Values {}

    /// Converts between vectors and host arrays.
    struct ValuesHandler;

    impl ParameterHandler for ValuesHandler {
        type Parameter = Values;

        fn r#type(&self, path: &ParameterPath, values: &Values) -> Result<ArrayType, CheckpointError> {
            let _ = path;
            Ok(values.0.clone())
        }

        fn serialize<'o>(
            &self,
            path: &ParameterPath,
            values: &'o Values,
            context: &CheckpointOperationContext,
        ) -> Result<Cow<'o, Array>, CheckpointError> {
            let _ = (path, context);
            Ok(Cow::Owned(Array::from_elements(values.0.clone(), &values.1)?))
        }

        fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Values, CheckpointError> {
            let _ = path;
            Ok(Values(array.r#type().into_owned(), array.elements::<f32>()?))
        }
    }

    /// Returns the structure that most tests save, which nests a vector of arrays in a tuple.
    fn test_state() -> (Array, Vec<Array>) {
        (
            Array::vector(vec![1.5f32, -2.0]).unwrap(),
            vec![Array::scalar(7u8).unwrap(), Array::matrix(1, 2, vec![3i32, 4]).unwrap()],
        )
    }

    /// Returns the structure of [`test_state`] with an [`ArrayType`] in place of each array.
    fn test_structure() -> (ArrayType, Vec<ArrayType>) {
        (
            ArrayType::new_static(DataType::F32, [2]),
            vec![ArrayType::scalar(DataType::U8), ArrayType::new_static(DataType::I32, [1, 2])],
        )
    }

    /// Saves [`test_state`] into `directory` with the [`TestFormat`].
    fn save_test_state(directory: &CheckpointPath) {
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        handler.save(directory, &test_state(), &MultiprocessingOptions::default()).unwrap();
    }

    #[test]
    fn test_host_array_handler_type() {
        let array = Array::vector(vec![1u8, 2]).unwrap();
        assert_eq!(
            HostArrayHandler.r#type(&ParameterPath::root(), &array),
            Ok(ArrayType::new_static(DataType::U8, [2])),
        );
    }

    #[test]
    fn test_host_array_handler_placement() {
        assert_eq!(HostArrayHandler.placement(&Array::scalar(7u8).unwrap()), None);
    }

    #[test]
    fn test_host_array_handler_serialize() {
        let path = ParameterPath::root();
        let array = Array::scalar(7u8).unwrap();
        assert!(matches!(
            HostArrayHandler.serialize(&path, &array, &CheckpointOperationContext::default()),
            Ok(Cow::Borrowed(value)) if ptr::eq(value, &array),
        ));
    }

    #[test]
    fn test_host_array_handler_deserialize() {
        let array = Array::scalar(7u8).unwrap();
        assert_eq!(HostArrayHandler.deserialize(&ParameterPath::root(), array.clone()), Ok(array));
    }

    #[test]
    fn test_host_array_handler_load_parameter() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);
        let checkpoint = TestFormat.open(&directory).unwrap();
        let path = ParameterPath::root().field("weight");
        let context = CheckpointOperationContext::default();

        // A direct call permits conversion and applies the requested placement without an explicit layout.
        let target = ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            HostArrayHandler.load_parameter(&path, checkpoint.as_ref(), "$.1[0]", target.clone(), None, &context),
            Ok(Array::new(target, 7i32.to_ne_bytes().to_vec()).unwrap()),
        );

        let size = DimensionVariable::new("n", DimensionBounds::unbounded());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![size.into()]));
        assert_eq!(
            HostArrayHandler.load_parameter(&path, checkpoint.as_ref(), "$.0", dynamic, None, &context),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$.weight` must have type `f32[n]` but the stored array has type `f32[2]`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_host_array_handler_load_parameter_memory_limit() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let values = Array::vector(vec![1i32, -2, 3, 4, 5]).unwrap();
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        handler.save(&directory, &values, &MultiprocessingOptions::default()).unwrap();
        let checkpoint = TestFormat.open(&directory).unwrap();
        let path = ParameterPath::root();
        let target = ArrayType::new_static(DataType::I16, [5]);

        // Two source elements and their converted values fit together. The last chunk has just one element.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(12));
        let dense = HostArrayHandler
            .load_parameter(&path, checkpoint.as_ref(), "$", target.clone(), None, &context)
            .unwrap();
        assert_eq!(dense.elements::<i16>().unwrap(), vec![1, -2, 3, 4, 5]);

        let reversed = target.clone().with_layout(Layout::Strided(StridedLayout::new(vec![-4])));
        let array = HostArrayHandler
            .load_parameter(&path, checkpoint.as_ref(), "$", reversed.clone(), None, &context)
            .unwrap();
        assert_eq!(array, Array::from_elements(reversed, &[1i16, -2, 3, 4, 5]).unwrap());
        assert_eq!(Budget::Read.limit(&context), 12);

        // The final host allocation is exempt. Converting even one element still requires both encodings.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(5));
        let original = values.r#type().into_owned();
        assert_eq!(
            HostArrayHandler.load_parameter(&path, checkpoint.as_ref(), "$", original, None, &context),
            Ok(values),
        );
        assert!(matches!(
            HostArrayHandler.load_parameter(&path, checkpoint.as_ref(), "$", target, None, &context),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the checkpoint buffer needs 6 bytes but its limit allows 5",
        ));
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_host_array_handler_load_parameter_read_scratch() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::local(temporary.path());
        let values = Array::vector(vec![1i32, -2, 3, 4, 5]).unwrap();
        let format = ZarrFormat::new().with_chunk_shape("$", [2]).with_shard_shape("$", [4]);
        let specification = ArraySpecification::new("$", values.r#type().into_owned());
        format.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&values))).unwrap();

        // The source fits on its own, but decoding a shard leaves room to convert just two elements at a time.
        let scratch = format.open(&directory).unwrap().read_scratch_bytes("$");
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(scratch + 12));
        let checkpoint = format.open(&directory.with_context(&context)).unwrap();
        let target = ArrayType::new_static(DataType::I16, [5]);
        assert_eq!(
            HostArrayHandler.load_parameter(&ParameterPath::root(), checkpoint.as_ref(), "$", target, None, &context),
            Ok(Array::vector(vec![1i16, -2, 3, 4, 5]).unwrap()),
        );
        assert_eq!(Budget::Read.limit(&context), scratch + 12);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_host_array_handler_load_parameter_empty_source() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::local(temporary.path());
        let empty = Array::vector(Vec::<u8>::new()).unwrap();
        let format = ZarrFormat::new().with_shard_shape("$", [8]);
        let specification = ArraySpecification::new("$", empty.r#type().into_owned());
        format.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&empty))).unwrap();

        // Leave room for conversion and the padding flags, but no index or chunk data.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(8));
        let checkpoint = format.open(&directory.with_context(&context)).unwrap();
        let target = ArrayType::new_static(DataType::I32, [4]);
        let fill = Array::scalar(-1i32).unwrap();
        assert_eq!(
            HostArrayHandler.load_parameter(
                &ParameterPath::root(),
                checkpoint.as_ref(),
                "$",
                target,
                Some(&fill),
                &context
            ),
            Ok(Array::vector(vec![-1i32; 4]).unwrap()),
        );
    }

    #[test]
    fn test_parameterized_options_new() {
        let options = ParameterizedOptions::new();
        assert!(!options.partial_load());
        assert!(!options.convert_data_types());
        assert_eq!(options.shape_adjustment(), None);
        assert_eq!(
            format!("{options:?}"),
            "ParameterizedOptions { partial_load: false, convert_data_types: false, shape_adjustment: None, \
             names: None }",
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
    fn test_parameterized_options_with_shape_adjustment() {
        let fill = Array::scalar(0.5f32).unwrap();
        let options = ParameterizedOptions::new().with_shape_adjustment(fill.clone());
        assert_eq!(options.shape_adjustment(), Some(&fill));
        assert!(!options.convert_data_types());
    }

    #[test]
    fn test_parameterized_options_with_shape_adjustment_fn() {
        let fill = Array::scalar(0u8).unwrap();
        let options = ParameterizedOptions::new()
            .with_shape_adjustment(fill.clone())
            .with_shape_adjustment_fn(|_, _| None);
        assert_eq!(options.shape_adjustment(), None);
        assert_eq!(
            format!("{options:?}"),
            "ParameterizedOptions { partial_load: false, convert_data_types: false, shape_adjustment: Some(Custom), \
             names: None }",
        );

        let options = options.with_shape_adjustment(fill.clone());
        assert_eq!(options.shape_adjustment(), Some(&fill));
    }

    #[test]
    fn test_parameterized_options_with_names() {
        let options = ParameterizedOptions::new().with_prefix("$.0").with_names(|path| format!("model/{path}"));
        assert_eq!(options.array_name(&ParameterPath::root().field("weight")), "model/$.weight");
        assert!(options.allows_shared_arrays());
        assert_eq!(format!("{:?}", options.names), "Some(Custom)");
    }

    #[test]
    fn test_parameterized_options_with_prefix() {
        let options = ParameterizedOptions::new().with_names(|_| "shared".to_string()).with_prefix("$.0");
        assert_eq!(options.array_name(&ParameterPath::root()), "$.0");
        assert_eq!(options.array_name(&ParameterPath::root().field("weight")), "$.0.weight");
        assert!(!options.allows_shared_arrays());
        assert_eq!(format!("{:?}", options.names), r#"Some(Prefix("$.0"))"#);
    }

    #[test]
    fn test_parameterized_options_array_name() {
        let path = ParameterPath::root().tuple_index(1).index(0).field("weight");
        assert_eq!(ParameterizedOptions::new().array_name(&path), "$.1[0].weight");
    }

    #[test]
    fn test_parameterized_handler_new() {
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        assert_eq!(handler.name(), "ParameterizedHandler");
        assert_eq!(handler.parameter_handler(), &HostArrayHandler);
        assert_eq!(handler.format().name(), "test");
        assert!(!handler.options().partial_load());
    }

    #[test]
    fn test_parameterized_handler_with_format() {
        let format: Arc<dyn ArrayFormat> = Arc::new(TestFormat);
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_format(format.clone());
        assert!(ptr::addr_eq(handler.format(), format.as_ref()));
        assert!(ptr::addr_eq(handler.clone().format(), handler.format()));
    }

    #[test]
    fn test_parameterized_handler_with_options() {
        let options = ParameterizedOptions::new().with_partial_load(true).with_prefix("$.1");
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);
        assert!(handler.options().partial_load());
        assert_eq!(handler.options().array_name(&ParameterPath::root()), "$.1");
    }

    #[test]
    fn test_parameterized_handler_save() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new().with_prefix("$.9");
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);
        assert_eq!(handler.save(&directory, &test_state(), &MultiprocessingOptions::new(0, 2).unwrap()), Ok(()));

        // Loading options do not rename the arrays on save.
        let checkpoint = TestFormat.open(&directory).unwrap();
        assert_eq!(
            checkpoint.arrays().iter().map(ArrayDescriptor::name).collect::<Vec<_>>(),
            ["$.0", "$.1[0]", "$.1[1]"],
        );
        assert_eq!(
            ParameterizedMetadata::read(&directory),
            Ok(ParameterizedMetadata::new(
                "test",
                vec![
                    ParameterMetadata::new(ParameterPath::root().tuple_index(0), DataType::F32, [2]),
                    ParameterMetadata::new(ParameterPath::root().tuple_index(1).index(0), DataType::U8, []),
                    ParameterMetadata::new(ParameterPath::root().tuple_index(1).index(1), DataType::I32, [1, 2]),
                ],
            )
            .with_structure::<Array>(&test_state())),
        );

        // The host handler declines shard writes, so only the primary writes the arrays and metadata.
        let other = directory.join("other");
        other.create_directory().unwrap();
        assert_eq!(handler.save(&other, &test_state(), &MultiprocessingOptions::new(1, 2).unwrap()), Ok(()));
        assert_eq!(other.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_parameterized_handler_save_shared_validation() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let [primary, peer] = [0, 1].map(|index| {
            MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)))
        });
        let handler = ParameterizedHandler::new(ValuesHandler, Arc::new(TestFormat));
        let values = Values(ArrayType::scalar(DataType::F32), vec![1.0]);
        let size = DimensionVariable::new("n", DimensionBounds::unbounded());
        let invalid = Values(ArrayType::new(DataType::F32, Shape::new(vec![size.into()])), vec![1.0]);

        // Neither writer may enter the shard protocol if one writer cannot describe its parameters.
        thread::scope(|scope| {
            let other = scope.spawn(|| handler.save(&directory, &invalid, &peer));
            let result = handler.save(&directory, &values, &primary);
            let error = CheckpointError::InvalidArray {
                name: "$".to_string(),
                message: "type `f32[n]` does not have a static shape".to_string(),
            };
            assert_eq!(
                result,
                Err(CheckpointError::Barrier {
                    key: format!("parameters:{directory}"),
                    message: format!("process 1 failed: {error}"),
                }),
            );
            assert_eq!(other.join().unwrap(), Err(error));
        });

        // Matching array types alone cannot guarantee that both handlers participate in the same collectives.
        let host = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        thread::scope(|scope| {
            let other = scope.spawn(|| host.save(&directory, &Array::scalar(1f32).unwrap(), &peer));
            let result = handler.save(&directory, &values, &primary);
            assert_eq!(
                result,
                Err(CheckpointError::InvalidArgument {
                    message: format!("writers use different parameter handlers for `{directory}`"),
                }),
            );
            assert_eq!(other.join().unwrap(), result);
        });
        assert_eq!(directory.list(), Ok(Vec::new()));
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_parameterized_handler_save_object_store() {
        // Arrays are streamed into one object and read back through byte ranges.
        let directory = test_object_store_root().join("state");
        let handler = ParameterizedHandler::default();
        assert_eq!(handler.save(&directory, &test_state(), &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(
            directory.list(),
            Ok(vec![PARAMETERIZED_METADATA_FILE_NAME.to_string(), SafetensorsFormat::FILE_NAME.to_string()]),
        );
        assert_eq!(handler.load(&directory, test_structure()), Ok(test_state()));
    }

    #[test]
    fn test_parameterized_handler_save_dynamic_shape() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(ValuesHandler, Arc::new(TestFormat));
        let size = DimensionVariable::new("n", DimensionBounds::unbounded());
        let state = [
            Values(ArrayType::new_static(DataType::F32, [1]), vec![1.0]),
            Values(ArrayType::new(DataType::F32, Shape::new(vec![size.into()])), vec![2.0]),
        ];

        // A later dynamic shape must prevent the format from writing even the first array.
        assert_eq!(
            handler.save(&directory, &state, &MultiprocessingOptions::default()),
            Err(CheckpointError::InvalidArray {
                name: "$[1]".to_string(),
                message: "type `f32[n]` does not have a static shape".to_string(),
            }),
        );
        assert_eq!(directory.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_parameterized_handler_save_duplicate_paths() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let mut state = BTreeMap::from([
            (Key("a"), BTreeMap::from([(Key("b][c"), Array::scalar(7u8).unwrap())])),
            (Key("a][b"), BTreeMap::from([(Key("c"), Array::scalar(8u8).unwrap())])),
        ]);

        let error = CheckpointError::Parameter(ParameterError::DuplicateParameterPaths {
            paths: vec!["$[a][b][c]".to_string()],
        });
        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Err(error.clone()));
        assert_eq!(directory.list(), Ok(Vec::new()));

        // Restoring from a single saved key must not silently duplicate its value.
        let structure = state.parameter_types().unwrap();
        state.remove(&Key("a"));
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();
        assert_eq!(handler.load(&directory, structure.clone()), Err(error.clone()));

        // A prefix changes the array name, but the duplicate still belongs to the requested structure.
        handler.save(&directory, &(state,), &MultiprocessingOptions::default()).unwrap();
        let handler = handler.with_options(ParameterizedOptions::new().with_prefix("$.0"));
        assert_eq!(handler.load(&directory, structure), Err(error));
    }

    #[test]
    fn test_parameterized_handler_load() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        assert_eq!(handler.load(&directory, test_structure()), Ok(test_state()));

        // Only a partial load can skip the two arrays in the vector.
        let first = (ArrayType::new_static(DataType::F32, [2]),);
        assert_eq!(
            handler.load(&directory, first.clone()),
            Err(CheckpointError::InvalidArgument {
                message: "enable partial loading to skip arrays outside the requested structure (`$.1[0]`, `$.1[1]`)"
                    .to_string(),
            }),
        );

        let partial = ParameterizedOptions::new().with_partial_load(true);
        let handler = handler.with_options(partial);
        assert_eq!(handler.load(&directory, first), Ok((test_state().0,)));
    }

    #[test]
    fn test_parameterized_handler_load_duplicate_paths() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        // A custom mapping can share an array between distinct parameters, but the original paths must be unique.
        let options = ParameterizedOptions::new()
            .with_partial_load(true)
            .with_names(|_| "$.0".to_string())
            .with_shape_adjustment(Array::scalar(0f32).unwrap());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let structure = BTreeMap::from([(Key("a"), vector.clone()), (Key("A"), vector)]);
        assert_eq!(
            handler.load(&directory, structure),
            Err(CheckpointError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$[a]".to_string()],
            })),
        );
    }

    #[test]
    fn test_parameterized_handler_load_layout() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let r#type = ArrayType::new_static(DataType::U8, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        let state = Array::new(r#type.clone(), vec![10, 0, 20]).unwrap();
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();

        // The stride leaves a gap between 10 and 20. A dense restore should return just the two logical elements.
        assert_eq!(handler.load(&directory, r#type), Ok(state));
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::U8, [2])),
            Ok(Array::vector(vec![10u8, 20]).unwrap()),
        );
    }

    #[test]
    fn test_parameterized_handler_load_mismatch() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));

        // Remove the first payload so an early read would fail. The missing last parameter must be reported first.
        fs::remove_file(temporary.path().join("array_0")).unwrap();
        let (first, mut rest) = test_structure();
        rest.push(ArrayType::scalar(DataType::F32));
        assert_eq!(
            handler.load(&directory, (first, rest)),
            Err(CheckpointError::InvalidArray {
                name: "$.1[2]".to_string(),
                message: "the checkpoint has no array for parameter `$.1[2]`".to_string(),
            }),
        );

        assert_eq!(
            handler.load(&directory, (ArrayType::new_static(DataType::F32, [3]), test_structure().1)),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$.0` must have type `f32[3]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        // A request to convert `U8` to Zero must also fail before reading the first array.
        let converting = handler.options().clone().with_data_type_conversion(true);
        let handler = handler.with_options(converting);
        let (first, mut rest) = test_structure();
        rest[0] = ArrayType::scalar(DataType::Zero);
        assert_eq!(
            handler.load(&directory, (first, rest)),
            Err(CheckpointError::InvalidArray {
                name: "$.1[0]".to_string(),
                message: "parameter `$.1[0]` must have type `zero[]` but the stored array has type `u8[]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_load_names() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let state = test_state();

        // Strict validation and reading share one resolution of each path, even if the mapping has state.
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let options = ParameterizedOptions::new().with_names(move |path| {
            counter.fetch_add(1, Ordering::Relaxed);
            path.to_string()
        });
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);
        assert_eq!(handler.load(&directory, test_structure()), Ok(state.clone()));
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        // Distinct parameters may explicitly select the same array.
        let renamed = ParameterizedOptions::new()
            .with_partial_load(true)
            .with_names(|path| if path.to_string() == "$.0" { "$.1[1]".to_string() } else { "$.1[0]".to_string() });
        let handler = handler.with_options(renamed);
        let scalar = ArrayType::scalar(DataType::U8);
        let swapped = (ArrayType::new_static(DataType::I32, [1, 2]), scalar.clone(), scalar);
        let expected = (state.1[1].clone(), state.1[0].clone(), state.1[0].clone());
        assert_eq!(handler.load(&directory, swapped), Ok(expected));
    }

    #[test]
    fn test_parameterized_handler_load_prefix() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);
        let state = test_state();

        // A prefix can name a single array or a whole substructure.
        let partial = ParameterizedOptions::new().with_partial_load(true);
        let first = partial.clone().with_prefix("$.0");
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(first);
        assert_eq!(handler.load(&directory, test_structure().0), Ok(state.0));

        let second = partial.clone().with_prefix("$.1");
        let handler = handler.with_options(second);
        assert_eq!(handler.load(&directory, test_structure().1), Ok(state.1));

        let missing = partial.with_prefix("$.9");
        let handler = handler.with_options(missing);
        assert_eq!(
            handler.load(&directory, test_structure().0),
            Err(CheckpointError::InvalidArray {
                name: "$.9".to_string(),
                message: "the checkpoint has no array for parameter `$`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_load_data_type_conversion() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let options = ParameterizedOptions::new().with_partial_load(true).with_prefix("$.0");
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);

        // Enabling data type conversion alone keeps the exact shape requirement.
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [2])),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$` must have type `bf16[2]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        let converting = handler.options().clone().with_data_type_conversion(true);
        let handler = handler.with_options(converting);
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [2])),
            Ok(Array::vector(vec![bf16::from_f32(1.5), bf16::from_f32(-2.0)]).unwrap()),
        );

        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [1, 2])),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$` must have type `bf16[1, 2]` but the stored array has type `f32[2]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_load_shape_adjustment() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let table = Array::matrix(2, 3, vec![1i8, 2, 3, 4, 5, 6]).unwrap();
        handler
            .save(&directory, &(Array::scalar(8u8).unwrap(), table), &MultiprocessingOptions::default())
            .unwrap();

        // Map both requested parameters to the same table, resizing each independently. The fill value cannot
        // round-trip through the stored integer type.
        let options = ParameterizedOptions::new()
            .with_names(|_| "$.1".to_string())
            .with_partial_load(true)
            .with_data_type_conversion(true)
            .with_shape_adjustment(Array::scalar(0.5f32).unwrap());
        let handler = handler.with_options(options);
        let tall = ArrayType::new_static(DataType::F32, [3, 2]);
        let wide = ArrayType::new_static(DataType::F32, [1, 4]);
        assert_eq!(
            handler.load(&directory, (tall.clone(), wide)),
            Ok((
                Array::matrix(3, 2, vec![1f32, 2.0, 4.0, 5.0, 0.5, 0.5]).unwrap(),
                Array::matrix(1, 4, vec![1f32, 2.0, 3.0, 0.5]).unwrap(),
            )),
        );

        // The limit fits one stored byte, one padding flag and one converted element. The explicit layout
        // reverses the columns and leaves a gap between rows.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(6));
        let target = tall.with_layout(Layout::Strided(StridedLayout::new(vec![12, -4])));
        assert_eq!(
            handler.load(&directory.with_context(&context), target.clone()),
            Ok(Array::from_elements(target, &[1f32, 2.0, 4.0, 5.0, 0.5, 0.5]).unwrap()),
        );
        assert_eq!(Budget::Read.limit(&context), 6);
    }

    #[test]
    fn test_parameterized_handler_load_shape_adjustment_fn() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        handler
            .save(&directory, &Array::vector(vec![1f32]).unwrap(), &MultiprocessingOptions::default())
            .unwrap();

        // Both paths select the same array. Each fill must be selected once using the requested path and type.
        let calls = Arc::new(AtomicUsize::new(0));
        let options = ParameterizedOptions::new()
            .with_names(|_| "$".to_string())
            .with_data_type_conversion(true)
            .with_shape_adjustment_fn({
                let calls = calls.clone();
                move |path, target| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    match (path.to_string().as_str(), target.data_type()) {
                        ("$.0", DataType::BF16) => Some(Array::scalar(bf16::from_f32(-1.0)).unwrap()),
                        ("$.1", DataType::F32) => Some(Array::scalar(2.5f32).unwrap()),
                        _ => None,
                    }
                }
            });
        let handler = handler.with_options(options);
        let first = ArrayType::new_static(DataType::BF16, [2]);
        let second = ArrayType::new_static(DataType::F32, [2]);
        assert_eq!(
            handler.load(&directory, (first, second.clone())),
            Ok((
                Array::vector(vec![bf16::from_f32(1.0), bf16::from_f32(-1.0)]).unwrap(),
                Array::vector(vec![1.0f32, 2.5]).unwrap(),
            )),
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // The root path requires the original shape.
        assert_eq!(
            handler.load(&directory, second),
            Err(CheckpointError::InvalidArray {
                name: "$".to_string(),
                message: "parameter `$` must have type `f32[2]` but the stored array has type `f32[1]`".to_string(),
            }),
        );
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_parameterized_handler_load_shape_adjustment_empty_arrays() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new().with_shape_adjustment(Array::scalar(-1i32).unwrap());
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat)).with_options(options);
        let scalar = Array::scalar(7u8).unwrap();
        let empty = Array::matrix(0, 3, Vec::<i32>::new()).unwrap();
        let table = Array::matrix(2, 1, vec![1i32, 2]).unwrap();
        let state = (scalar.clone(), empty.clone(), table.clone());
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();

        // Neither matrix has any overlap to read. The unchanged scalar keeps its own data type.
        fs::remove_file(temporary.path().join("array_1")).unwrap();
        fs::remove_file(temporary.path().join("array_2")).unwrap();
        let structure = (ArrayType::scalar(DataType::U8), table.r#type().into_owned(), empty.r#type().into_owned());
        assert_eq!(
            handler.load(&directory, structure),
            Ok((scalar, Array::matrix(2, 1, vec![-1i32, -1]).unwrap(), empty)),
        );
    }

    #[test]
    fn test_parameterized_handler_load_shape_adjustment_errors() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let options = ParameterizedOptions::new().with_partial_load(true).with_prefix("$.0");
        let handler = handler.with_options(options.clone().with_shape_adjustment(Array::scalar(0f32).unwrap()));

        // A scalar cannot replace a vector, even with explicit padding.
        assert_eq!(
            handler.load(&directory, ArrayType::scalar(DataType::F32)),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$` must have type `f32[]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        let target = ArrayType::new_static(DataType::F32, [3]);
        let handler = handler.with_options(options.clone().with_shape_adjustment(Array::scalar(0u8).unwrap()));
        assert_eq!(
            handler.load(&directory, target.clone()),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "resizing parameter `$` requires a scalar of type `f32` but the fill value has type `u8[]`"
                    .to_string(),
            }),
        );

        let handler = handler.with_options(options.with_shape_adjustment(Array::vector(vec![0f32]).unwrap()));
        assert_eq!(
            handler.load(&directory, target),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "resizing parameter `$` requires a scalar of type `f32` but the fill value has type `f32[1]`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_load_custom_parameter() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let handler = ParameterizedHandler::new(ValuesHandler, Arc::new(TestFormat));
        let first = ArrayType::new_static(DataType::F32, [2]);
        let second = ArrayType::new_static(DataType::F32, [1]);
        let state = (Values(first.clone(), vec![1.0, 2.0]), vec![Values(second.clone(), vec![3.0])]);

        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(handler.load(&directory, (first, vec![second])), Ok(state));
    }

    #[test]
    fn test_parameterized_handler_metadata() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let metadata = ParameterizedMetadata::new(
            "other",
            vec![ParameterMetadata::new(ParameterPath::root(), DataType::F32, [2])],
        );
        metadata.write(&directory).unwrap();

        // The saved description is enough even when the arrays and their format are unavailable.
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        assert_eq!(handler.metadata(&directory), Ok(metadata));
    }
}
