//! Save a [`Parameterized`] structure as named arrays and restore just the parameters you need.
//!
//! Suppose you save a pair `(weights, biases)` of arrays. [`ParameterizedHandler`] uses the displayed [`ParameterPath`]
//! of each parameter as its array name, so the checkpoint contains `$.0` and `$.1`. The same rule gives a nested
//! parameter a name like `$.layers[2].weight`. [`ParameterizedMetadata`] records the format and each parameter's path,
//! data type and shape alongside the arrays.
//!
//! To restore both arrays, pass a pair of [`ArrayType`] values, one for the weights and one for the biases. The handler
//! checks every name, shape and data type before reading any array data. By default, the paths must be unique and
//! account for every stored array, and the data types must match.
//!
//! To load just the biases, pass their type alone. Set the [prefix](ParameterizedOptions::with_prefix) to `$.1` to
//! select the biases and enable [partial loading](ParameterizedOptions::with_partial_load) to ignore the weights.
//!
//! [`ParameterizedOptions`] also lets you [map distinct paths to one array](ParameterizedOptions::with_names) or
//! [convert data types](ParameterizedOptions::with_data_type_conversion). Each requested path must still be unique and
//! its shape must match exactly. The checkpoint stores logical elements in row-major order, so you can request a
//! different layout on restore.
//!
//! [`Context::parameterized_handler`](crate::Context::parameterized_handler) borrows the [`ParameterHandler`],
//! [`ArrayFormat`] and loading options from a [`Context`](crate::Context). By default, the format requests one host
//! [`Array`] at a time. A handler for distributed arrays can [save local shards](ParameterHandler::save_shards) and
//! [restore just the ranges its devices need](ParameterHandler::restore).

use std::borrow::Cow;
use std::collections::HashSet;

use ryft_core::{
    Array, ArrayAddressing, ArrayType, ConvertElementType, Parameter, ParameterError, ParameterPath, Parameterized,
    ParameterizedFamily, Typed,
};

use crate::arrays::data_type_tag;
use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, ArraySpecification, CheckpointError, CheckpointPath,
    MultiprocessingOptions, ParameterMetadata, ParameterizedMetadata, ParameterizedOptions,
};

// TODO(eaplatanios): Review this module.

/// Converts one parameter to and from a host [`Array`].
///
/// Use [`HostArrayHandler`] for host arrays. For a custom parameter, describe its stored type with
/// [`Self::r#type`](Self::type), then implement [`Self::serialize`] and [`Self::deserialize`] for whole arrays. If the
/// parameter spans several devices, override [`Self::save_shards`] and [`Self::restore`] to transfer the pieces each
/// process holds or needs.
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

    /// Returns `parameter` as a host array of the type reported by [`Self::r#type`](Self::type). Borrow an existing
    /// host array when possible. A handler that copies a device array to the host can return an owned array.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `parameter` cannot be converted.
    fn serialize<'o>(
        &self,
        path: &ParameterPath,
        parameter: &'o Self::Parameter,
    ) -> Result<Cow<'o, Array>, CheckpointError>;

    /// Takes ownership of the host `array` and converts it to the parameter at `path`. For example, a device handler
    /// can use the path to choose where to place the array.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `array` cannot be converted.
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Self::Parameter, CheckpointError>;

    /// Saves the shards this process contributes to a shared checkpoint. Each entry in `parameters` pairs the
    /// parameter's metadata with this process's value.
    ///
    /// [`ParameterizedHandler`] calls this function on every participant when several processes share one primary. All
    /// participants must agree on the result. Return `Ok(true)` once the processes have written the arrays together.
    /// The default returns `Ok(false)` without writing anything, so the primary must be able to save complete
    /// parameters with [`Self::serialize`]. In either case the primary writes the parameter metadata.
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

    /// Restores the parameter at `path` from the array named `name` in `checkpoint`. The requested `r#type` must have
    /// the stored shape. A direct call allows data type conversion. When loading a structure, [`ParameterizedHandler`]
    /// checks the conversion policy for all parameters before restoring any of them.
    ///
    /// The default reads the whole array, converts its elements and layout as needed, then calls [`Self::deserialize`].
    /// A handler for sharded arrays can use [`ArrayCheckpoint::read_bytes`] to read only local shards.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArray`] for a missing array, a dynamic or mismatched shape, or a change of
    /// data type involving Token or Zero. Reading, converting and placing the parameter can also fail.
    fn restore(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn ArrayCheckpoint,
        name: &str,
        r#type: ArrayType,
    ) -> Result<Self::Parameter, CheckpointError> {
        resolve_array(checkpoint, name, path, &r#type, true)?;
        let mut array = checkpoint.read(name)?;
        if array.r#type().data_type() != r#type.data_type() {
            array = array.convert_element_type(r#type.data_type())?;
        }

        // The checkpoint and element conversion both produce dense row-major bytes. A change of placement alone can
        // reuse those bytes. An explicit layout may need padding or different strides.
        if array.r#type().as_ref() != &r#type {
            array = if r#type.layout().is_none() {
                Array::new_unchecked(r#type, array.shared_storage_bytes().clone())
            } else {
                Array::from_logical_bytes(r#type, array.storage_bytes())?
            };
        }

        self.deserialize(path, array)
    }
}

/// A [`ParameterHandler`] for host [`Array`]s. Saving borrows each array. Loading returns the host array directly after
/// [`ParameterHandler::restore`] applies any requested data type or layout conversion.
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
    fn serialize<'o>(&self, path: &ParameterPath, array: &'o Array) -> Result<Cow<'o, Array>, CheckpointError> {
        let _ = path;
        Ok(Cow::Borrowed(array))
    }

    #[inline]
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Array, CheckpointError> {
        let _ = path;
        Ok(array)
    }
}

/// A [`CheckpointableHandler`] that saves one array per parameter. On load, it replaces each [`ArrayType`] in the
/// requested structure with the corresponding parameter. It borrows a [`ParameterHandler`] for individual parameters,
/// an [`ArrayFormat`] for storage and [`ParameterizedOptions`] for loading. See the [module documentation](self) for
/// the stored layout and loading rules.
#[derive(Clone)]
pub struct ParameterizedHandler<'o, H: ParameterHandler> {
    /// Conversion between parameters and host arrays.
    parameter_handler: &'o H,

    /// Storage format of the arrays.
    format: &'o dyn ArrayFormat,

    /// Controls how requested parameters match stored arrays.
    options: &'o ParameterizedOptions,
}

impl<'o, H: ParameterHandler> ParameterizedHandler<'o, H> {
    /// Uses `parameter_handler` to convert parameters and `format` to read and write arrays. The `options` affect only
    /// loading. Saving always uses the displayed parameter paths as array names.
    #[inline]
    pub fn new(parameter_handler: &'o H, format: &'o dyn ArrayFormat, options: &'o ParameterizedOptions) -> Self {
        Self { parameter_handler, format, options }
    }

    /// Returns the handler that converts individual parameters to and from host arrays.
    #[inline]
    pub fn parameter_handler(&self) -> &'o H {
        self.parameter_handler
    }

    /// Returns the storage format of the arrays.
    #[inline]
    pub fn format(&self) -> &'o dyn ArrayFormat {
        self.format
    }

    /// Returns the rules for matching stored arrays to the requested structure.
    #[inline]
    pub fn options(&self) -> &'o ParameterizedOptions {
        self.options
    }
}

impl<H: ParameterHandler> CheckpointableHandler for ParameterizedHandler<'_, H> {
    #[inline]
    fn name(&self) -> String {
        "ParameterizedHandler".to_string()
    }
}

impl<H: ParameterHandler, T: Parameterized<H::Parameter>> CheckpointableSaver<T> for ParameterizedHandler<'_, H> {
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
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

            let tag = data_type_tag(r#type.data_type()).map_or_else(|| r#type.data_type().to_string(), str::to_string);
            parameters.push((ParameterMetadata::new(path, tag, shape), parameter));
            specifications.push(ArraySpecification::new(name, r#type));
        }

        // The format identifies parameters by their displayed paths. Even distinct map keys can print identically.
        let mut names = HashSet::with_capacity(specifications.len());
        for specification in &specifications {
            if !names.insert(specification.name()) {
                return Err(
                    ParameterError::DuplicateParameterPaths { paths: vec![specification.name().to_string()] }.into()
                );
            }
        }

        let distributed = multiprocessing.process_count() > 1 && multiprocessing.primary_process().is_some();
        let written =
            distributed && self.parameter_handler.save_shards(directory, self.format, &parameters, multiprocessing)?;
        if !multiprocessing.is_primary() {
            return Ok(());
        }

        if !written {
            self.format.write(directory, &specifications, &mut |index| {
                let (metadata, parameter) = &parameters[index];
                self.parameter_handler.serialize(metadata.path(), parameter)
            })?;
        }

        let metadata = parameters.into_iter().map(|(metadata, _)| metadata).collect();
        ParameterizedMetadata::new(self.format.name(), metadata).write(directory)
    }
}

impl<H: ParameterHandler, S: Parameterized<ArrayType>> CheckpointableLoader<S> for ParameterizedHandler<'_, H>
where
    S::Family: ParameterizedFamily<H::Parameter>,
{
    type Output = S::To<H::Parameter>;

    fn load(&self, directory: &CheckpointPath, structure: S) -> Result<Self::Output, CheckpointError> {
        let checkpoint = self.format.open(directory)?;

        // A custom name mapping can have state. Save each result so the second traversal reads the very array whose
        // descriptor we checked here.
        let parameters = structure.named_parameters();
        let count = parameters.size_hint().0;
        let mut names = Vec::with_capacity(count);
        let mut requested = HashSet::with_capacity(count);

        for (path, r#type) in parameters {
            let name = self.options.array_name(&path);
            let descriptor =
                resolve_array(checkpoint.as_ref(), &name, &path, r#type, self.options.convert_data_types())?;
            if r#type.layout().is_some() {
                ArrayAddressing::new(r#type.clone())?;
            }

            if !requested.insert(descriptor.name()) && !self.options.allows_shared_arrays() {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![name] }.into());
            }
            names.push((path, descriptor.name()));
        }

        // A custom mapping may reuse a stored array for distinct parameters. Check uniqueness on the original paths
        // because the mapped names no longer tell us whether a path occurred twice.
        if self.options.allows_shared_arrays() {
            let mut paths = HashSet::with_capacity(names.len());
            for (path, _) in &names {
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
            let (path, name) = names.next().unwrap();
            self.parameter_handler.restore(&path, checkpoint.as_ref(), name, r#type)
        })
    }
}

/// Checks the descriptor without reading array data. Both structural validation and [`ParameterHandler::restore`]
/// require an exact static shape. Allowing conversion relaxes only the data type check and excludes changes to or from
/// Token and Zero. The conversion itself can still fail when the handler reads the elements.
pub(crate) fn resolve_array<'o>(
    checkpoint: &'o dyn ArrayCheckpoint,
    name: &str,
    path: &ParameterPath,
    r#type: &ArrayType,
    convert_data_types: bool,
) -> Result<&'o ArrayDescriptor, CheckpointError> {
    let descriptor = checkpoint.array(name).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: format!("the checkpoint has no array for parameter `{path}`"),
    })?;

    let (stored, target) = (descriptor.data_type(), r#type.data_type());
    let convertible =
        convert_data_types && !stored.is_token() && !stored.is_zero() && !target.is_token() && !target.is_zero();
    if r#type.static_dimensions().as_deref() != Some(descriptor.shape()) || (stored != target && !convertible) {
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "parameter `{path}` must have type `{type}` but the stored array has type `{}`",
                descriptor.array_type(),
            ),
        });
    }
    Ok(descriptor)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fmt::{Debug, Formatter};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{fs, ptr};

    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, DimensionBounds, DimensionVariable, Layout, Memory, Shape, StridedLayout, bf16};
    use tempfile::tempdir;

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::SafetensorsFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::formats::tests::TestFormat;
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

        fn serialize<'o>(&self, path: &ParameterPath, values: &'o Values) -> Result<Cow<'o, Array>, CheckpointError> {
            let _ = path;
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
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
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
    fn test_host_array_handler_serialize() {
        let path = ParameterPath::root();
        let array = Array::scalar(7u8).unwrap();
        assert!(matches!(
            HostArrayHandler.serialize(&path, &array),
            Ok(Cow::Borrowed(value)) if ptr::eq(value, &array),
        ));
    }

    #[test]
    fn test_host_array_handler_deserialize() {
        let array = Array::scalar(7u8).unwrap();
        assert_eq!(HostArrayHandler.deserialize(&ParameterPath::root(), array.clone()), Ok(array));
    }

    #[test]
    fn test_host_array_handler_restore() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);
        let checkpoint = TestFormat.open(&directory).unwrap();
        let path = ParameterPath::root().field("weight");

        // A direct restore permits conversion and applies the requested placement without an explicit layout.
        let target = ArrayType::scalar(DataType::I32).with_memory(Memory::Host { pinned: true });
        assert_eq!(
            HostArrayHandler.restore(&path, checkpoint.as_ref(), "$.1[0]", target.clone()),
            Ok(Array::new(target, 7i32.to_ne_bytes().to_vec()).unwrap()),
        );

        let size = DimensionVariable::new("n", DimensionBounds::unbounded());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![size.into()]));
        assert_eq!(
            HostArrayHandler.restore(&path, checkpoint.as_ref(), "$.0", dynamic),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$.weight` must have type `f32[n]` but the stored array has type `f32[2]`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_new() {
        let options = ParameterizedOptions::new().with_partial_load(true);
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        assert_eq!(handler.name(), "ParameterizedHandler");
        assert_eq!(handler.parameter_handler(), &HostArrayHandler);
        assert_eq!(handler.format().name(), "test");
        assert!(handler.options().partial_load());
    }

    #[test]
    fn test_parameterized_handler_save() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new().with_prefix("$.9");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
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
                    ParameterMetadata::new(ParameterPath::root().tuple_index(0), "F32", [2]),
                    ParameterMetadata::new(ParameterPath::root().tuple_index(1).index(0), "U8", []),
                    ParameterMetadata::new(ParameterPath::root().tuple_index(1).index(1), "I32", [1, 2]),
                ],
            )),
        );

        // The host handler declines shard writes, so only the primary writes the arrays and metadata.
        let other = directory.join("other");
        other.create_directory().unwrap();
        assert_eq!(handler.save(&other, &test_state(), &MultiprocessingOptions::new(1, 2).unwrap()), Ok(()));
        assert_eq!(other.list(), Ok(Vec::new()));
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_parameterized_handler_save_object_store() {
        // Arrays are streamed into one object and read back through byte ranges.
        let directory = test_object_store_root().join("state");
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &SafetensorsFormat, &options);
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
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ValuesHandler, &TestFormat, &options);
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
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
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
        let structure = state.clone().map_parameters(|array: Array| array.r#type().into_owned()).unwrap();
        state.remove(&Key("a"));
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();
        assert_eq!(handler.load(&directory, structure.clone()), Err(error.clone()));

        // Selecting a subtree does not authorize sharing an array between distinct parameters.
        let options = options.with_prefix("$");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        assert_eq!(handler.load(&directory, structure), Err(error));
    }

    #[test]
    fn test_parameterized_handler_load() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let strict = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &strict);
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
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &partial);
        assert_eq!(handler.load(&directory, first), Ok((test_state().0,)));
    }

    #[test]
    fn test_parameterized_handler_load_duplicate_paths() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        // A custom mapping can share an array between distinct parameters, but the original paths must be unique.
        let options = ParameterizedOptions::new().with_partial_load(true).with_names(|_| "$.1[0]".to_string());
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        let scalar = ArrayType::scalar(DataType::U8);
        let structure = BTreeMap::from([(Key("a"), scalar.clone()), (Key("A"), scalar)]);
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
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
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

        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);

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
        let converting = options.with_data_type_conversion(true);
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &converting);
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
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        assert_eq!(handler.load(&directory, test_structure()), Ok(state.clone()));
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        // A prefix can name a single array or a whole substructure.
        let partial = ParameterizedOptions::new().with_partial_load(true);
        let first = partial.clone().with_prefix("$.0");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &first);
        assert_eq!(handler.load(&directory, test_structure().0), Ok(state.0));

        let second = partial.clone().with_prefix("$.1");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &second);
        assert_eq!(handler.load(&directory, test_structure().1), Ok(state.1.clone()));

        let missing = partial.clone().with_prefix("$.9");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &missing);
        assert_eq!(
            handler.load(&directory, test_structure().0),
            Err(CheckpointError::InvalidArray {
                name: "$.9".to_string(),
                message: "the checkpoint has no array for parameter `$`".to_string(),
            }),
        );

        // Distinct parameters may explicitly select the same array.
        let renamed = partial
            .with_names(|path| if path.to_string() == "$.0" { "$.1[1]".to_string() } else { "$.1[0]".to_string() });
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &renamed);
        let scalar = ArrayType::scalar(DataType::U8);
        let swapped = (ArrayType::new_static(DataType::I32, [1, 2]), scalar.clone(), scalar);
        let expected = (state.1[1].clone(), state.1[0].clone(), state.1[0].clone());
        assert_eq!(handler.load(&directory, swapped), Ok(expected));
    }

    #[test]
    fn test_parameterized_handler_load_data_type_conversion() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let options = ParameterizedOptions::new().with_partial_load(true).with_prefix("$.0");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);

        // Data types are converted only on request, while shapes must always match.
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [2])),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$` must have type `bf16[2]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        let converting = options.with_data_type_conversion(true);
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &converting);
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
    fn test_parameterized_handler_load_custom_parameter() {
        let temporary = tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ValuesHandler, &TestFormat, &options);
        let first = ArrayType::new_static(DataType::F32, [2]);
        let second = ArrayType::new_static(DataType::F32, [1]);
        let state = (Values(first.clone(), vec![1.0, 2.0]), vec![Values(second.clone(), vec![3.0])]);

        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(handler.load(&directory, (first, vec![second])), Ok(state));
    }
}
