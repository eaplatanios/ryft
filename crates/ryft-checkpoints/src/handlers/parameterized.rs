//! Saving and restoring parameter structures.
//!
//! A [`ParameterizedHandler`] stores a [`Parameterized`] structure as one array per parameter. The displayed
//! [`ParameterPath`] names the array (e.g., `$.layers[2].weight`). A [`ParameterHandler`] converts individual
//! parameters to and from host [`Array`]s. By default, the [`ArrayFormat`] requests one array at a time. A handler for
//! distributed arrays can supply bounded ranges from the shards that each process contributes (refer to
//! [`ParameterHandler::save_shards`]). Alongside the arrays, [`ParameterizedMetadata`] records the format and each
//! parameter's path, data type, and shape.
//!
//! To load a structure, provide an abstract state with an [`ArrayType`] in place of each parameter. The handler checks
//! all names, shapes, and data types before reading any array. Each parameter must have a unique path. By default,
//! every stored array must be named and its data type must match. [`ParameterizedOptions`] can select a subset of the
//! arrays, map distinct paths to the same stored array, and enable data type conversion. The saved bytes follow logical
//! row-major order, so loading can materialize a different layout for the same shape. A handler can also read just the
//! ranges that its devices need (refer to [`ParameterHandler::restore`]).
//!
//! [`Context::parameterized_handler`](crate::Context::parameterized_handler) creates a handler that borrows the
//! parameter handler, array format, and loading options from its [`Context`](crate::Context).

use std::borrow::Cow;
use std::collections::HashSet;

use ryft_core::{
    Array, ArrayAddressing, ArrayType, ConvertElementType, Parameter, ParameterError, ParameterPath, Parameterized,
    ParameterizedFamily, Typed,
};

use crate::arrays::data_type_tag;
use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::{
    ArrayDescriptor, ArrayFormat, ArraySpecification, Checkpoint, CheckpointError, CheckpointPath,
    MultiprocessingOptions, ParameterMetadata, ParameterizedMetadata, ParameterizedOptions,
};

// TODO(eaplatanios): Review this module.

/// Conversion between an individual parameter and the host [`Array`] that stores it. For example, a handler for
/// accelerator arrays copies a parameter to the host when saving and places it on the selected devices when loading.
pub trait ParameterHandler {
    /// Type of parameter that this handler converts.
    type Parameter: Parameter;

    /// Returns the host array type of `parameter` without converting it.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `parameter` cannot be stored as a host array.
    fn r#type(&self, path: &ParameterPath, parameter: &Self::Parameter) -> Result<ArrayType, CheckpointError>;

    /// Returns `parameter` as a host array of the type reported by [`Self::r#type`](Self::type).
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `parameter` cannot be converted.
    fn serialize<'o>(
        &self,
        path: &ParameterPath,
        parameter: &'o Self::Parameter,
    ) -> Result<Cow<'o, Array>, CheckpointError>;

    /// Converts the host `array` to a parameter.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `array` cannot be converted.
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Self::Parameter, CheckpointError>;

    /// Saves the shards of `parameters` to a shared checkpoint. Each entry pairs a parameter's metadata with this
    /// process's value. All participants must return the same decision. Return `true` after writing the arrays, or
    /// `false` without writing anything to have the primary process save complete parameters with [`Self::serialize`].
    ///
    /// [`ParameterizedHandler`] calls this function only when several processes share a primary. It writes the
    /// parameter metadata on the primary in either case.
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

    /// Restores the parameter at `path` from the array named `name` in `checkpoint`. A direct call allows data type
    /// conversion to the requested `type`, whose shape must match. [`ParameterizedHandler`] checks the conversion
    /// policy for all parameters before restoring any of them.
    ///
    /// By default, this reads the whole array, converts its elements and layout, and calls [`Self::deserialize`].
    /// Handlers for sharded arrays can use [`Checkpoint::read_bytes`] to read only their local shards.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if reading, converting, or placing the parameter fails.
    fn restore(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn Checkpoint,
        name: &str,
        r#type: ArrayType,
    ) -> Result<Self::Parameter, CheckpointError> {
        resolve_array(checkpoint, name, path, &r#type, true)?;
        let mut array = checkpoint.read(name)?;
        if array.r#type().data_type() != r#type.data_type() {
            array = array.convert_element_type(r#type.data_type())?;
        }

        // Changing only placement leaves the dense storage valid.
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

/// [`ParameterHandler`] for host [`Array`]s. Saving borrows the array and loading returns it unchanged.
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

/// [`CheckpointableHandler`] for parameter structures. It converts parameters with a borrowed [`ParameterHandler`],
/// stores arrays with an [`ArrayFormat`], and applies the borrowed [`ParameterizedOptions`] when loading. See the
/// [module documentation](self) for the stored layout and loading rules.
#[derive(Clone)]
pub struct ParameterizedHandler<'o, H: ParameterHandler> {
    /// Conversion between parameters and host arrays.
    parameter_handler: &'o H,

    /// Storage format of the arrays.
    format: &'o dyn ArrayFormat,

    /// Options for loading.
    options: &'o ParameterizedOptions,
}

impl<'o, H: ParameterHandler> ParameterizedHandler<'o, H> {
    /// Creates a new [`ParameterizedHandler`].
    ///
    /// # Parameters
    ///
    ///   - `parameter_handler`: Conversion between parameters and host arrays.
    ///   - `format`: Storage format of the arrays.
    ///   - `options`: Options for loading.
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

    /// Returns the options for loading.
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

    fn load(&self, directory: &CheckpointPath, abstract_checkpointable: S) -> Result<Self::Output, CheckpointError> {
        let checkpoint = self.format.open(directory)?;

        // Resolve each name once. Only an explicit mapping may select one array for distinct paths.
        let parameters = abstract_checkpointable.named_parameters();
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

        // With a mapping, distinct stored names alone cannot establish that the original paths were unique.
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
                    "the abstract state does not name the stored arrays {}, which only partial loading ignores",
                    unnamed.join(", "),
                ),
            });
        }

        // `Parameterized` guarantees the same parameter order for both traversals.
        let mut names = names.into_iter();
        abstract_checkpointable.try_map_parameters(|r#type| {
            let (path, name) = names.next().unwrap();
            self.parameter_handler.restore(&path, checkpoint.as_ref(), name, r#type)
        })
    }
}

/// Resolves a stored array and checks its type for both structural validation and [`ParameterHandler::restore`].
pub(crate) fn resolve_array<'o>(
    checkpoint: &'o dyn Checkpoint,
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

    use pretty_assertions::assert_eq;
    use ryft_core::{DataType, Layout, StridedLayout, bf16};

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::SafetensorsFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::filesystems::objects::tests::test_object_store_root;
    use crate::formats::tests::TestFormat;
    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    use crate::metadata::PARAMETERIZED_METADATA_FILE_NAME;

    use super::*;

    /// Returns the structure that most tests save, which nests a vector of arrays in a tuple.
    fn test_state() -> (Array, Vec<Array>) {
        (
            Array::vector(vec![1.5f32, -2.0]).unwrap(),
            vec![Array::scalar(7u8).unwrap(), Array::matrix(1, 2, vec![3i32, 4]).unwrap()],
        )
    }

    /// Returns the abstract structure of [`test_state`].
    fn test_abstract_state() -> (ArrayType, Vec<ArrayType>) {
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
    fn test_host_array_handler_serialize() {
        let path = ParameterPath::root();
        let array = Array::vector(vec![1u8, 2]).unwrap();
        assert_eq!(HostArrayHandler.r#type(&path, &array), Ok(ArrayType::new_static(DataType::U8, [2])));
        assert!(matches!(
            HostArrayHandler.serialize(&path, &array),
            Ok(Cow::Borrowed(value)) if std::ptr::eq(value, &array),
        ));
    }

    #[test]
    fn test_host_array_handler_deserialize() {
        let array = Array::scalar(7u8).unwrap();
        assert_eq!(HostArrayHandler.deserialize(&ParameterPath::root(), array.clone()), Ok(array));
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
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        // Parameter paths name the arrays, and the metadata records the format.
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

        // Processes other than the primary one write nothing.
        let other = CheckpointPath::from(temporary.path().join("other"));
        other.create_directory().unwrap();
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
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
        assert_eq!(handler.load(&directory, test_abstract_state()), Ok(test_state()));
    }

    #[test]
    fn test_parameterized_handler_save_duplicate_paths() {
        /// Key whose unquoted rendering can look like several consecutive keys.
        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        struct Key(&'static str);

        impl Debug for Key {
            fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.0)
            }
        }

        let temporary = tempfile::tempdir().unwrap();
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
        let abstract_state = state.clone().map_parameters(|array: Array| array.r#type().into_owned()).unwrap();
        state.remove(&Key("a"));
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();
        assert_eq!(handler.load(&directory, abstract_state.clone()), Err(error.clone()));

        // Selecting a subtree does not authorize sharing an array between distinct parameters.
        let options = options.with_prefix("$");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        assert_eq!(handler.load(&directory, abstract_state), Err(error));
    }

    #[test]
    fn test_parameterized_handler_load() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let strict = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &strict);
        assert_eq!(handler.load(&directory, test_abstract_state()), Ok(test_state()));

        // Stored arrays that the abstract state does not name are an error unless loading is partial.
        let first = (ArrayType::new_static(DataType::F32, [2]),);
        assert_eq!(
            handler.load(&directory, first.clone()),
            Err(CheckpointError::InvalidArgument {
                message: "the abstract state does not name the stored arrays `$.1[0]`, `$.1[1]`, which only partial \
                          loading ignores"
                    .to_string(),
            }),
        );

        let partial = ParameterizedOptions::new().with_partial_load(true);
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &partial);
        assert_eq!(handler.load(&directory, first), Ok((test_state().0,)));
    }

    #[test]
    fn test_parameterized_handler_load_layout() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);
        let r#type = ArrayType::new_static(DataType::U8, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        let state = Array::new(r#type.clone(), vec![10, 0, 20]).unwrap();
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();

        // The stored values are logical elements. Only the requested layout determines the padding on load.
        assert_eq!(handler.load(&directory, r#type), Ok(state));
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::U8, [2])),
            Ok(Array::vector(vec![10u8, 20]).unwrap()),
        );
    }

    #[test]
    fn test_parameterized_handler_load_mismatch() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &options);

        // The last parameter is missing. Validation must fail before reading any arrays.
        std::fs::remove_file(temporary.path().join("array_0")).unwrap();
        let (first, mut rest) = test_abstract_state();
        rest.push(ArrayType::scalar(DataType::F32));
        assert_eq!(
            handler.load(&directory, (first, rest)),
            Err(CheckpointError::InvalidArray {
                name: "$.1[2]".to_string(),
                message: "the checkpoint has no array for parameter `$.1[2]`".to_string(),
            }),
        );

        assert_eq!(
            handler.load(&directory, (ArrayType::new_static(DataType::F32, [3]), test_abstract_state().1)),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "parameter `$.0` must have type `f32[3]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        // A conversion that cannot exist must also fail before reading the first array.
        let converting = options.with_data_type_conversion(true);
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &converting);
        let (first, mut rest) = test_abstract_state();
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
        let temporary = tempfile::tempdir().unwrap();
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
        assert_eq!(handler.load(&directory, test_abstract_state()), Ok(state.clone()));
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        // A prefix can name a single array or a whole substructure.
        let partial = ParameterizedOptions::new().with_partial_load(true);
        let first = partial.clone().with_prefix("$.0");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &first);
        assert_eq!(handler.load(&directory, test_abstract_state().0), Ok(state.0));

        let second = partial.clone().with_prefix("$.1");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &second);
        assert_eq!(handler.load(&directory, test_abstract_state().1), Ok(state.1.clone()));

        let missing = partial.clone().with_prefix("$.9");
        let handler = ParameterizedHandler::new(&HostArrayHandler, &TestFormat, &missing);
        assert_eq!(
            handler.load(&directory, test_abstract_state().0),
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
        let temporary = tempfile::tempdir().unwrap();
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
        /// A parameter stored as a vector of floats.
        #[derive(Clone, Debug, PartialEq)]
        struct Values(Vec<f32>);

        impl Parameter for Values {}

        /// Converts between vectors and host arrays.
        struct ValuesHandler;

        impl ParameterHandler for ValuesHandler {
            type Parameter = Values;

            fn r#type(&self, path: &ParameterPath, values: &Values) -> Result<ArrayType, CheckpointError> {
                let _ = path;
                Ok(ArrayType::new_static(DataType::F32, [values.0.len()]))
            }

            fn serialize<'o>(
                &self,
                path: &ParameterPath,
                values: &'o Values,
            ) -> Result<Cow<'o, Array>, CheckpointError> {
                let _ = path;
                Ok(Cow::Owned(Array::vector(values.0.clone())?))
            }

            fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Values, CheckpointError> {
                let _ = path;
                Ok(Values(array.elements::<f32>()?))
            }
        }

        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ValuesHandler, &TestFormat, &options);
        let state = (Values(vec![1.0, 2.0]), vec![Values(vec![3.0])]);

        assert_eq!(handler.save(&directory, &state, &MultiprocessingOptions::default()), Ok(()));
        assert_eq!(
            handler.load(
                &directory,
                (ArrayType::new_static(DataType::F32, [2]), vec![ArrayType::new_static(DataType::F32, [1])]),
            ),
            Ok(state),
        );
    }
}
