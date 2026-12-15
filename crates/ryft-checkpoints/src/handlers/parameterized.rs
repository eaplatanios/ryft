//! Saving and restoring parameter structures.
//!
//! A [`ParameterizedHandler`] uses a [`LeafHandler`] to store each leaf of a [`Parameterized`] structure as an array
//! named after its displayed [`ParameterPath`] (e.g., `$.layers[2].weight`). By default, the [`ArrayFormat`]
//! requests one host [`Array`] at a time. A handler for distributed arrays can instead supply their contents in
//! bounded ranges from the shards that each process contributes (refer to [`LeafHandler::save_shards`]).
//! Alongside the arrays, [`ParameterizedMetadata`] records the format and each leaf's path, data type, and shape.
//!
//! To load a structure, provide an abstract state with an [`ArrayType`] in place of each leaf. The handler checks all
//! names, shapes, and data types before reading any array. Each leaf must have a unique path. By default, every stored
//! array must be named and its data type must match. [`ParameterizedOptions`] can select a subset of the arrays, map
//! distinct paths to the same stored array, and enable data type conversion. The saved bytes follow logical row-major
//! order, so loading can materialize a different layout for the same shape. A handler can also read just the ranges
//! that its devices need (refer to [`LeafHandler::restore`]).
//!
//! [`Context::parameterized_handler`](crate::contexts::Context::parameterized_handler) creates a handler that borrows
//! the leaf handler, array format, and loading options from its [`Context`](crate::contexts::Context).

use std::borrow::Cow;
use std::collections::HashSet;

use ryft_core::{
    Array, ArrayAddressing, ArrayType, ConvertElementType, Parameter, ParameterError, ParameterPath, Parameterized,
    ParameterizedFamily, Typed,
};

use crate::arrays::data_type_tag;
use crate::handlers::{CheckpointableHandler, CheckpointableLoader, CheckpointableSaver};
use crate::{
    ArrayDescriptor, ArrayFormat, ArraySpecification, Checkpoint, CheckpointError, CheckpointPath, LeafMetadata,
    MultiprocessingOptions, ParameterizedMetadata, ParameterizedOptions,
};

// TODO(eaplatanios): Review this module.

/// Conversion between the leaves of a parameter structure and the host [`Array`]s that store them. For example, a
/// handler for accelerator arrays copies each leaf to the host when saving and places the restored leaf on the selected
/// devices when loading.
pub trait LeafHandler {
    /// Type of the leaves that this handler converts.
    type Leaf: Parameter;

    /// Returns the type of the host array that `leaf` is stored as, without converting `leaf`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `leaf` cannot be stored as a host array.
    fn r#type(&self, path: &ParameterPath, leaf: &Self::Leaf) -> Result<ArrayType, CheckpointError>;

    /// Returns the host array that stores `leaf`, which must have the type that this handler reports for `leaf`.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `leaf` cannot be converted.
    fn serialize<'o>(&self, path: &ParameterPath, leaf: &'o Self::Leaf) -> Result<Cow<'o, Array>, CheckpointError>;

    /// Returns the leaf that `array` stores.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if `array` cannot be converted.
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Self::Leaf, CheckpointError>;

    /// Saves the shards of `leaves` to a shared checkpoint. Each entry pairs a leaf's metadata with this process's
    /// value. All participants must return the same decision. Return `true` after writing the arrays, or `false`
    /// without writing anything to have the primary process save complete leaves with [`Self::serialize`].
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
        leaves: &[(LeafMetadata, &Self::Leaf)],
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<bool, CheckpointError> {
        let _ = (directory, format, leaves, multiprocessing);
        Ok(false)
    }

    /// Restores the leaf at `path` from the array named `name` in `checkpoint`. A direct call allows data type
    /// conversion to the requested `type`, whose shape must match. [`ParameterizedHandler`] checks the conversion
    /// policy for all leaves before restoring any of them.
    ///
    /// By default, this reads the whole array, converts its elements and layout, and calls [`Self::deserialize`].
    /// Handlers for sharded arrays can use [`Checkpoint::read_bytes`] to read only their local shards.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if reading, converting, or placing the leaf fails.
    fn restore(
        &self,
        path: &ParameterPath,
        checkpoint: &dyn Checkpoint,
        name: &str,
        r#type: ArrayType,
    ) -> Result<Self::Leaf, CheckpointError> {
        leaf_descriptor(checkpoint, name, path, &r#type, true)?;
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

/// [`LeafHandler`] for structures whose leaves are host [`Array`]s, for which both conversions are the identity.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ArrayLeafHandler;

impl LeafHandler for ArrayLeafHandler {
    type Leaf = Array;

    #[inline]
    fn r#type(&self, path: &ParameterPath, leaf: &Array) -> Result<ArrayType, CheckpointError> {
        let _ = path;
        Ok(leaf.r#type().into_owned())
    }

    #[inline]
    fn serialize<'o>(&self, path: &ParameterPath, leaf: &'o Array) -> Result<Cow<'o, Array>, CheckpointError> {
        let _ = path;
        Ok(Cow::Borrowed(leaf))
    }

    #[inline]
    fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Array, CheckpointError> {
        let _ = path;
        Ok(array)
    }
}

/// [`CheckpointableHandler`] for parameter structures. It converts leaves with a borrowed [`LeafHandler`], stores
/// arrays with an [`ArrayFormat`], and applies the borrowed [`ParameterizedOptions`] when loading. See the
/// [module documentation](self) for the stored layout and loading rules.
#[derive(Clone)]
pub struct ParameterizedHandler<'o, L: LeafHandler> {
    /// Conversion between leaves and host arrays.
    leaf_handler: &'o L,

    /// Storage format of the arrays.
    format: &'o dyn ArrayFormat,

    /// Options for loading.
    options: &'o ParameterizedOptions,
}

impl<'o, L: LeafHandler> ParameterizedHandler<'o, L> {
    /// Creates a new [`ParameterizedHandler`].
    ///
    /// # Parameters
    ///
    ///   - `leaf_handler`: Conversion between leaves and host arrays.
    ///   - `format`: Storage format of the arrays.
    ///   - `options`: Options for loading.
    #[inline]
    pub fn new(leaf_handler: &'o L, format: &'o dyn ArrayFormat, options: &'o ParameterizedOptions) -> Self {
        Self { leaf_handler, format, options }
    }

    /// Returns the conversion between leaves and host arrays.
    #[inline]
    pub fn leaf_handler(&self) -> &'o L {
        self.leaf_handler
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

impl<L: LeafHandler> CheckpointableHandler for ParameterizedHandler<'_, L> {
    #[inline]
    fn name(&self) -> String {
        "ParameterizedHandler".to_string()
    }
}

impl<L: LeafHandler, T: Parameterized<L::Leaf>> CheckpointableSaver<T> for ParameterizedHandler<'_, L> {
    fn save(
        &self,
        directory: &CheckpointPath,
        checkpointable: &T,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        // Resolve all names and types before converting any leaf so the format can write its header first.
        let parameters = checkpointable.named_parameters();
        let count = parameters.size_hint().0;
        let mut leaves = Vec::with_capacity(count);
        let mut specifications = Vec::with_capacity(count);

        for (path, leaf) in parameters {
            let name = path.to_string();
            let r#type = self.leaf_handler.r#type(&path, leaf)?;
            let shape = r#type.static_dimensions().ok_or_else(|| CheckpointError::InvalidArray {
                name: name.clone(),
                message: format!("type `{type}` does not have a static shape"),
            })?;

            let tag = data_type_tag(r#type.data_type()).map_or_else(|| r#type.data_type().to_string(), str::to_string);
            leaves.push((LeafMetadata::new(path, tag, shape), leaf));
            specifications.push(ArraySpecification::new(name, r#type));
        }

        // The format identifies leaves by their displayed paths. Even distinct map keys can print identically.
        let mut names = HashSet::with_capacity(specifications.len());
        for specification in &specifications {
            if !names.insert(specification.name()) {
                return Err(
                    ParameterError::DuplicateParameterPaths { paths: vec![specification.name().to_string()] }.into()
                );
            }
        }

        let distributed = multiprocessing.process_count() > 1 && multiprocessing.primary_process().is_some();
        let written = distributed && self.leaf_handler.save_shards(directory, self.format, &leaves, multiprocessing)?;
        if !multiprocessing.is_primary() {
            return Ok(());
        }

        if !written {
            self.format.write(directory, &specifications, &mut |index| {
                let (metadata, leaf) = &leaves[index];
                self.leaf_handler.serialize(metadata.path(), leaf)
            })?;
        }

        let metadata = leaves.into_iter().map(|(metadata, _)| metadata).collect();
        ParameterizedMetadata::new(self.format.name(), metadata).write(directory)
    }
}

impl<L: LeafHandler, S: Parameterized<ArrayType>> CheckpointableLoader<S> for ParameterizedHandler<'_, L>
where
    S::Family: ParameterizedFamily<L::Leaf>,
{
    type Output = S::To<L::Leaf>;

    fn load(&self, directory: &CheckpointPath, abstract_checkpointable: S) -> Result<Self::Output, CheckpointError> {
        let checkpoint = self.format.open(directory)?;

        // Resolve each name once. Only an explicit mapping may select one array for distinct paths.
        let parameters = abstract_checkpointable.named_parameters();
        let count = parameters.size_hint().0;
        let mut leaves = Vec::with_capacity(count);
        let mut requested = HashSet::with_capacity(count);

        for (path, r#type) in parameters {
            let name = self.options.array_name(&path);
            let descriptor =
                leaf_descriptor(checkpoint.as_ref(), &name, &path, r#type, self.options.convert_data_types())?;
            if r#type.layout().is_some() {
                ArrayAddressing::new(r#type.clone())?;
            }

            if !requested.insert(descriptor.name()) && !self.options.allows_shared_arrays() {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![name] }.into());
            }
            leaves.push((path, descriptor.name()));
        }

        // With a mapping, distinct stored names alone cannot establish that the original paths were unique.
        if self.options.allows_shared_arrays() {
            let mut paths = HashSet::with_capacity(leaves.len());
            for (path, _) in &leaves {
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

        // `Parameterized` guarantees the same leaf order for both traversals.
        let mut leaves = leaves.into_iter();
        abstract_checkpointable.try_map_parameters(|r#type| {
            let (path, name) = leaves.next().unwrap();
            self.leaf_handler.restore(&path, checkpoint.as_ref(), name, r#type)
        })
    }
}

/// Resolves a stored array and checks its type both during preflight and for direct calls to [`LeafHandler::restore`].
pub(crate) fn leaf_descriptor<'o>(
    checkpoint: &'o dyn Checkpoint,
    name: &str,
    path: &ParameterPath,
    r#type: &ArrayType,
    convert_data_types: bool,
) -> Result<&'o ArrayDescriptor, CheckpointError> {
    let descriptor = checkpoint.array(name).ok_or_else(|| CheckpointError::InvalidArray {
        name: name.to_string(),
        message: format!("leaf `{path}` is loaded from this array, which the checkpoint does not contain"),
    })?;

    let (stored, target) = (descriptor.data_type(), r#type.data_type());
    let convertible =
        convert_data_types && !stored.is_token() && !stored.is_zero() && !target.is_token() && !target.is_zero();
    if r#type.static_dimensions().as_deref() != Some(descriptor.shape()) || (stored != target && !convertible) {
        return Err(CheckpointError::InvalidArray {
            name: name.to_string(),
            message: format!(
                "leaf `{path}` must have type `{type}` but the stored array has type `{}`",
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
        handler.save(directory, &test_state(), &MultiprocessingOptions::default()).unwrap();
    }

    #[test]
    fn test_array_leaf_handler_serialize() {
        let path = ParameterPath::root();
        let array = Array::vector(vec![1u8, 2]).unwrap();
        assert_eq!(ArrayLeafHandler.r#type(&path, &array), Ok(ArrayType::new_static(DataType::U8, [2])));
        assert!(matches!(
            ArrayLeafHandler.serialize(&path, &array),
            Ok(Cow::Borrowed(value)) if std::ptr::eq(value, &array),
        ));
    }

    #[test]
    fn test_array_leaf_handler_deserialize() {
        let array = Array::scalar(7u8).unwrap();
        assert_eq!(ArrayLeafHandler.deserialize(&ParameterPath::root(), array.clone()), Ok(array));
    }

    #[test]
    fn test_parameterized_handler_new() {
        let options = ParameterizedOptions::new().with_partial_load(true);
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
        assert_eq!(handler.name(), "ParameterizedHandler");
        assert_eq!(handler.leaf_handler(), &ArrayLeafHandler);
        assert_eq!(handler.format().name(), "test");
        assert!(handler.options().partial_load());
    }

    #[test]
    fn test_parameterized_handler_save() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        // The arrays are named by the parameter paths of their leaves, and the metadata records the format.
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
                    LeafMetadata::new(ParameterPath::root().tuple_index(0), "F32", [2]),
                    LeafMetadata::new(ParameterPath::root().tuple_index(1).index(0), "U8", []),
                    LeafMetadata::new(ParameterPath::root().tuple_index(1).index(1), "I32", [1, 2]),
                ],
            )),
        );

        // Processes other than the primary one write nothing.
        let other = CheckpointPath::from(temporary.path().join("other"));
        other.create_directory().unwrap();
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
        assert_eq!(handler.save(&other, &test_state(), &MultiprocessingOptions::new(1, 2).unwrap()), Ok(()));
        assert_eq!(other.list(), Ok(Vec::new()));
    }

    #[cfg(all(feature = "safetensors", feature = "object-store"))]
    #[test]
    fn test_parameterized_handler_save_object_store() {
        // Arrays are streamed into one object and read back through byte ranges.
        let directory = test_object_store_root().join("state");
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &SafetensorsFormat, &options);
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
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
        let abstract_state = state.clone().map_parameters(|leaf: Array| leaf.r#type().into_owned()).unwrap();
        state.remove(&Key("a"));
        handler.save(&directory, &state, &MultiprocessingOptions::default()).unwrap();
        assert_eq!(handler.load(&directory, abstract_state.clone()), Err(error.clone()));

        // Selecting a subtree does not authorize sharing an array between distinct leaves.
        let options = options.with_prefix("$");
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
        assert_eq!(handler.load(&directory, abstract_state), Err(error));
    }

    #[test]
    fn test_parameterized_handler_load() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        save_test_state(&directory);

        let strict = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &strict);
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &partial);
        assert_eq!(handler.load(&directory, first), Ok((test_state().0,)));
    }

    #[test]
    fn test_parameterized_handler_load_layout() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);

        // The last leaf is missing. The earlier leaves must not be read before the whole structure is validated.
        std::fs::remove_file(temporary.path().join("array_0")).unwrap();
        let (first, mut rest) = test_abstract_state();
        rest.push(ArrayType::scalar(DataType::F32));
        assert_eq!(
            handler.load(&directory, (first, rest)),
            Err(CheckpointError::InvalidArray {
                name: "$.1[2]".to_string(),
                message: "leaf `$.1[2]` is loaded from this array, which the checkpoint does not contain".to_string(),
            }),
        );

        assert_eq!(
            handler.load(&directory, (ArrayType::new_static(DataType::F32, [3]), test_abstract_state().1)),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "leaf `$.0` must have type `f32[3]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        // A conversion that cannot exist must also fail before reading the first array.
        let converting = options.with_data_type_conversion(true);
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &converting);
        let (first, mut rest) = test_abstract_state();
        rest[0] = ArrayType::scalar(DataType::Zero);
        assert_eq!(
            handler.load(&directory, (first, rest)),
            Err(CheckpointError::InvalidArray {
                name: "$.1[0]".to_string(),
                message: "leaf `$.1[0]` must have type `zero[]` but the stored array has type `u8[]`".to_string(),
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);
        assert_eq!(handler.load(&directory, test_abstract_state()), Ok(state.clone()));
        assert_eq!(calls.load(Ordering::Relaxed), 3);

        // A prefix can name a single array or a whole substructure.
        let partial = ParameterizedOptions::new().with_partial_load(true);
        let first = partial.clone().with_prefix("$.0");
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &first);
        assert_eq!(handler.load(&directory, test_abstract_state().0), Ok(state.0));

        let second = partial.clone().with_prefix("$.1");
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &second);
        assert_eq!(handler.load(&directory, test_abstract_state().1), Ok(state.1.clone()));

        let missing = partial.clone().with_prefix("$.9");
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &missing);
        assert_eq!(
            handler.load(&directory, test_abstract_state().0),
            Err(CheckpointError::InvalidArray {
                name: "$.9".to_string(),
                message: "leaf `$` is loaded from this array, which the checkpoint does not contain".to_string(),
            }),
        );

        // Distinct leaves may explicitly select the same array.
        let renamed = partial
            .with_names(|path| if path.to_string() == "$.0" { "$.1[1]".to_string() } else { "$.1[0]".to_string() });
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &renamed);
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
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &options);

        // Data types are converted only on request, while shapes must always match.
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [2])),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "leaf `$` must have type `bf16[2]` but the stored array has type `f32[2]`".to_string(),
            }),
        );

        let converting = options.with_data_type_conversion(true);
        let handler = ParameterizedHandler::new(&ArrayLeafHandler, &TestFormat, &converting);
        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [2])),
            Ok(Array::vector(vec![bf16::from_f32(1.5), bf16::from_f32(-2.0)]).unwrap()),
        );

        assert_eq!(
            handler.load(&directory, ArrayType::new_static(DataType::BF16, [1, 2])),
            Err(CheckpointError::InvalidArray {
                name: "$.0".to_string(),
                message: "leaf `$` must have type `bf16[1, 2]` but the stored array has type `f32[2]`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameterized_handler_load_custom_leaf_handler() {
        /// A parameter stored as a vector of floats.
        #[derive(Clone, Debug, PartialEq)]
        struct Values(Vec<f32>);

        impl Parameter for Values {}

        /// Converts between vectors and host arrays.
        struct ValuesLeafHandler;

        impl LeafHandler for ValuesLeafHandler {
            type Leaf = Values;

            fn r#type(&self, path: &ParameterPath, leaf: &Values) -> Result<ArrayType, CheckpointError> {
                let _ = path;
                Ok(ArrayType::new_static(DataType::F32, [leaf.0.len()]))
            }

            fn serialize<'o>(&self, path: &ParameterPath, leaf: &'o Values) -> Result<Cow<'o, Array>, CheckpointError> {
                let _ = path;
                Ok(Cow::Owned(Array::vector(leaf.0.clone())?))
            }

            fn deserialize(&self, path: &ParameterPath, array: Array) -> Result<Values, CheckpointError> {
                let _ = path;
                Ok(Values(array.elements::<f32>()?))
            }
        }

        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::from(temporary.path());
        let options = ParameterizedOptions::new();
        let handler = ParameterizedHandler::new(&ValuesLeafHandler, &TestFormat, &options);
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
