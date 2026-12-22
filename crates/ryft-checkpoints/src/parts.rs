//! Assemble the parameter subtrees of one staged checkpointable.
//!
//! Each part keeps its original paths so the session can load it with the handler that saved it. At finalization,
//! Ryft prefixes the paths and presents all the parts to the format as one [`ArrayCheckpoint`]. The format
//! can compute all offsets before reading any array data.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_core::{ArrayType, FileSystemPath, Parameter, ParameterError, ParameterPath, Parameterized};

use crate::contexts::CheckpointTransferContext;
use crate::handlers::parameterized::resolve_array;
use crate::metadata::PARAMETERIZED_METADATA_FILE_NAME;
use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArrayFormat, CheckpointError, MultiprocessingOptions, ParameterMetadata,
    ParameterizedMetadata,
};

/// The parts of one entry, in the order the session accepted them.
pub(crate) struct ParameterParts<'o> {
    /// Storage format shared by every part and the assembled entry.
    format: &'o dyn ArrayFormat,

    /// The session assigns each part its own staging directory.
    parts: Vec<ParameterPart>,

    /// Distinct paths can render as the same array name, for example an index and a numeric map key.
    names: HashSet<String>,
}

impl<'o> ParameterParts<'o> {
    /// Starts an entry without writing anything to storage.
    pub(crate) fn new(format: &'o dyn ArrayFormat) -> Self {
        Self { format, parts: Vec::new(), names: HashSet::new() }
    }

    /// Returns the staging directory for an exact prefix, including a part with no parameters.
    pub(crate) fn directory(&self, prefix: &ParameterPath) -> Option<&FileSystemPath> {
        self.parts.iter().find(|part| &part.prefix == prefix).map(|part| &part.directory)
    }

    /// Reserves a subtree after all writers have validated it. A rejected subtree leaves no names behind, so the caller
    /// can correct the prefix or value and try again.
    pub(crate) fn add<P: Parameter>(
        &mut self,
        prefix: ParameterPath,
        format: &dyn ArrayFormat,
        directory: FileSystemPath,
        value: &impl Parameterized<P>,
        processes: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        let validated = self.validate(&prefix, format, value);
        let (paths, names) =
            processes.agree(&format!("session_parts:{directory}"), validated, directory.context().recorder())?;
        self.names.extend(names);
        self.parts.push(ParameterPart { prefix, directory, paths });
        Ok(())
    }

    /// Validates the staged entries and streams their arrays into the unpublished destination on the primary process.
    pub(crate) fn assemble(&self, destination: &FileSystemPath) -> Result<(), CheckpointError> {
        let mut arrays = PartArrays::default();
        let mut parameters = Vec::with_capacity(self.names.len());
        let mut containers = Vec::new();
        let mut ancestors = HashSet::new();
        for part in &self.parts {
            destination.context().validate_not_canceled()?;
            let directory = part.directory.clone().with_context(destination.context());
            let metadata = ParameterizedMetadata::read(&directory)?;
            let source = self.format.open(&directory)?;
            if metadata.format() != self.format.name()
                || source.arrays().len() != part.paths.len()
                || !metadata.parameters().iter().map(ParameterMetadata::path).eq(&part.paths)
            {
                return Err(CheckpointError::InvalidFile {
                    path: directory.join(PARAMETERIZED_METADATA_FILE_NAME).to_string(),
                    message: format!("the staged arrays do not match the subtree at `{}`", part.prefix),
                });
            }

            // Sibling parts share their parents. Record each ancestor at its first visit, including the root.
            let mut parent = ParameterPath::root();
            for segment in part.prefix.segments() {
                if ancestors.insert(parent.clone()) {
                    containers.push(parent.clone());
                }
                parent = parent.with_segment(segment.clone());
            }

            if let Some(paths) = metadata.container_paths() {
                containers.extend(paths.iter().map(|path| prefixed_path(&part.prefix, path)));
            }

            for parameter in metadata.parameters() {
                let path = prefixed_path(&part.prefix, parameter.path());
                arrays.add(source.as_ref(), parameter, &path)?;
                parameters.push(
                    ParameterMetadata::new(path, parameter.data_type(), parameter.shape())
                        .with_placement(parameter.placement().cloned()),
                );
            }
            arrays.parts.push(source);
        }

        // All processes have finished writing their parts. The primary now owns every output chunk.
        self.format
            .write_from_checkpoint(destination, &arrays, 8 << 20, &MultiprocessingOptions::default())?;
        ParameterizedMetadata::new(self.format.name(), parameters)
            .with_container_paths(containers)
            .write(destination)
    }

    /// Checks the layout, subtree boundaries and rendered names without modifying the staged entry.
    fn validate<P: Parameter>(
        &self,
        prefix: &ParameterPath,
        format: &dyn ArrayFormat,
        value: &impl Parameterized<P>,
    ) -> Result<(Vec<ParameterPath>, HashSet<String>), CheckpointError> {
        if format.name() != self.format.name() || format.distributed_write_key() != self.format.distributed_write_key()
        {
            return Err(CheckpointError::InvalidArgument {
                message: "all parts of a checkpointable must use the same array format and layout".to_string(),
            });
        }

        for part in &self.parts {
            if prefix.is_prefix_of(&part.prefix) || part.prefix.is_prefix_of(prefix) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("parameter subtree `{}` overlaps the staged subtree `{}`", prefix, part.prefix),
                });
            }
        }

        let paths = value.parameter_paths().collect::<Vec<_>>();
        let mut names = HashSet::with_capacity(paths.len());
        for path in &paths {
            let name = prefixed_path(prefix, path).to_string();
            if self.names.contains(&name) || !names.insert(name.clone()) {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![name] }.into());
            }
        }

        Ok((paths, names))
    }
}

/// One staged subtree. Keep only its paths and location so the caller can release the values after saving them.
struct ParameterPart {
    /// Location in the assembled structure.
    prefix: ParameterPath,

    /// Directory the handler wrote using paths relative to the subtree.
    directory: FileSystemPath,

    /// Expected parameter paths in save order, including when the subtree is empty.
    paths: Vec<ParameterPath>,
}

/// Presents disjoint staged arrays as one logical data section without buffering their contents.
#[derive(Default)]
struct PartArrays {
    /// Readers for the original subtrees.
    parts: Vec<Box<dyn ArrayCheckpoint>>,

    /// Descriptors in contribution order, with offsets relative to the assembled data section.
    arrays: Vec<ArrayDescriptor>,

    /// Maps each final name to the descriptor index, part index and original array name.
    indices: HashMap<String, (usize, usize, String)>,
}

impl PartArrays {
    /// Appends one array of the part currently being opened, checking its type against the saved metadata.
    fn add(
        &mut self,
        source: &dyn ArrayCheckpoint,
        parameter: &ParameterMetadata,
        path: &ParameterPath,
    ) -> Result<(), CheckpointError> {
        let original = parameter.path().to_string();
        let r#type = ArrayType::new_static(parameter.data_type(), parameter.shape());
        let array = resolve_array(source, &original, path, &r#type, false, None)?;

        let name = path.to_string();
        let start = self.arrays.last().map_or(0, |array| array.byte_range().end);
        let end = start.checked_add(array.byte_count()).ok_or_else(|| CheckpointError::InvalidArray {
            name: name.clone(),
            message: "array offset overflows".to_string(),
        })?;

        self.indices.insert(name.clone(), (self.arrays.len(), self.parts.len(), original));
        self.arrays.push(ArrayDescriptor::new(name, array.data_type(), array.shape(), start..end));

        Ok(())
    }
}

impl ArrayCheckpoint for PartArrays {
    fn arrays(&self) -> &[ArrayDescriptor] {
        &self.arrays
    }

    fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
        self.indices.get(name).map(|(index, _, _)| &self.arrays[*index])
    }

    fn read_scratch_bytes(&self, name: &str) -> usize {
        self.indices
            .get(name)
            .map_or(0, |(_, part, original)| self.parts[*part].read_scratch_bytes(original))
    }

    fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let (_, part, original) =
            self.indices.get(name).ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
        self.parts[*part].read_bytes(original, byte_range)
    }
}

/// Prepends the original path segments so metadata retains distinctions such as map keys and indices.
fn prefixed_path(prefix: &ParameterPath, path: &ParameterPath) -> ParameterPath {
    path.segments().cloned().fold(prefix.clone(), ParameterPath::with_segment)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fmt::{Debug, Formatter};
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{Array, DataType, FileSystemError, LogicalMesh, MemoryLimits, Sharding, TransferContext};

    use crate::formats::tests::TestFormat;
    use crate::{CheckpointableLoader, CheckpointableSaver, HostArrayHandler, ParameterizedHandler};

    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
    #[cfg(feature = "safetensors")]
    use crate::{IndexedSafetensorsFormat, SafetensorsFormat};

    use super::*;

    /// Saves a part directly so assembly tests can inspect and modify its files.
    fn stage(
        parts: &mut ParameterParts<'_>,
        handler: &ParameterizedHandler,
        prefix: ParameterPath,
        directory: FileSystemPath,
        value: &impl Parameterized<Array>,
    ) {
        let processes = MultiprocessingOptions::default();
        parts.add(prefix, handler.format(), directory.clone(), value, &processes).unwrap();
        directory.create_directory().unwrap();
        handler.save(&directory, value, &processes).unwrap();
    }

    /// Compares staged assembly with saving the same complete parameterized structure.
    fn compare_assembly(format: Arc<dyn ArrayFormat>, read_limit: usize) {
        let temporary = tempdir().unwrap();
        let root = FileSystemPath::from(temporary.path());
        let handler = ParameterizedHandler::new(HostArrayHandler, format);
        let state = (
            Array::vector(vec![1.5f32, -2.0]).unwrap(),
            (vec![Array::scalar(5u8).unwrap(), Array::vector(Vec::<i32>::new()).unwrap()], Vec::<Array>::new()),
        );
        let single = root.join("single");
        single.create_directory().unwrap();
        handler.save(&single, &state, &MultiprocessingOptions::default()).unwrap();

        let mut parts = ParameterParts::new(handler.format());
        let first = ParameterPath::root().tuple_index(0);
        let second = ParameterPath::root().tuple_index(1);
        stage(&mut parts, &handler, first, root.join("first"), &state.0);
        stage(&mut parts, &handler, second.clone().tuple_index(0), root.join("second"), &state.1.0);
        stage(&mut parts, &handler, second.tuple_index(1), root.join("empty"), &state.1.1);

        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(read_limit));
        let staged = root.join("staged").with_context(&context);
        staged.create_directory().unwrap();
        assert_eq!(parts.assemble(&staged), Ok(()));
        assert_eq!(ParameterizedMetadata::read(&staged), Ok(ParameterizedMetadata::read(&single).unwrap()));
        let structure = state.parameter_types().unwrap();
        assert_eq!(handler.load(&staged, structure), Ok(state));
    }

    #[test]
    fn test_parameter_parts_add() {
        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path()).join("empty");
        let processes = MultiprocessingOptions::default();
        let mut parts = ParameterParts::new(&TestFormat);
        let root = ParameterPath::root();
        let prefix = root.clone().field("layers");

        assert_eq!(parts.directory(&prefix), None);
        assert_eq!(parts.add(prefix.clone(), &TestFormat, directory.clone(), &Vec::<Array>::new(), &processes), Ok(()));
        assert_eq!(parts.directory(&prefix), Some(&directory));
        assert_eq!(parts.directory(&root), None);
        assert_eq!(directory.exists(), Ok(false));

        // An empty container still owns its subtree.
        assert_eq!(
            parts.add(prefix.index(0), &TestFormat, directory.clone(), &7u8, &processes),
            Err(CheckpointError::InvalidArgument {
                message: "parameter subtree `$.layers[0]` overlaps the staged subtree `$.layers`".to_string(),
            }),
        );
        assert_eq!(
            parts.add(root, &TestFormat, directory, &7u8, &processes),
            Err(CheckpointError::InvalidArgument {
                message: "parameter subtree `$` overlaps the staged subtree `$.layers`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameter_parts_add_duplicate_names() {
        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        struct Key(u8);

        impl Debug for Key {
            fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("same")
            }
        }

        let temporary = tempdir().unwrap();
        let directory = FileSystemPath::from(temporary.path());
        let processes = MultiprocessingOptions::default();
        let mut parts = ParameterParts::new(&TestFormat);
        let root = ParameterPath::root();
        let state = BTreeMap::from([(Key(1), 1u8), (Key(2), 2u8)]);

        assert_eq!(
            parts.add(root.clone().field("data"), &TestFormat, directory.clone(), &state, &processes),
            Err(CheckpointError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$.data[same]".to_string()],
            })),
        );

        // A duplicate discovered late must not reserve the first occurrence.
        let corrected = BTreeMap::from([(Key(1), 1u8)]);
        parts
            .add(root.clone().field("data"), &TestFormat, directory.join("data"), &corrected, &processes)
            .unwrap();

        // Distinct prefixes can also give parameters in separate parts the same final name.
        parts
            .add(root.clone().index(0), &TestFormat, directory.join("first"), &vec![1u8], &processes)
            .unwrap();
        assert_eq!(
            parts.add(root.key(0), &TestFormat, directory.join("second"), &vec![2u8], &processes),
            Err(CheckpointError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$[0][0]".to_string()],
            })),
        );
        assert_eq!(directory.list(), Ok(Vec::new()));
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_parameter_parts_add_different_layout() {
        let original = ZarrFormat::new();
        let processes = MultiprocessingOptions::default();
        let mut parts = ParameterParts::new(&original);
        let format = ZarrFormat::new().with_chunk_byte_size(Some(4));
        assert_eq!(
            parts.add(ParameterPath::root(), &format, FileSystemPath::local("unused"), &1u8, &processes),
            Err(CheckpointError::InvalidArgument {
                message: "all parts of a checkpointable must use the same array format and layout".to_string(),
            }),
        );
    }

    #[test]
    fn test_parameter_parts_assemble() {
        compare_assembly(Arc::new(TestFormat), usize::MAX);
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_parameter_parts_assemble_safetensors() {
        // The source array spans three reads, with the first boundary inside a float.
        compare_assembly(Arc::new(SafetensorsFormat), 3);
        compare_assembly(Arc::new(IndexedSafetensorsFormat::new().with_shard_byte_size(4)), 3);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_parameter_parts_assemble_zarr() {
        compare_assembly(Arc::new(ZarrFormat::new().with_chunk_byte_size(Some(4))), 3);
    }

    #[test]
    fn test_parameter_parts_assemble_placement() {
        let temporary = tempdir().unwrap();
        let destination = FileSystemPath::from(temporary.path());
        let directory = destination.join("part");
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let mut parts = ParameterParts::new(handler.format());
        let prefix = ParameterPath::root().field("bias");
        stage(&mut parts, &handler, prefix.clone(), directory.clone(), &Array::scalar(5u8).unwrap());

        let placement = Sharding::replicated(LogicalMesh::new(vec![]).unwrap(), 0);
        let saved =
            ParameterMetadata::new(ParameterPath::root(), DataType::U8, []).with_placement(Some(placement.clone()));
        ParameterizedMetadata::new(TestFormat.name(), vec![saved]).write(&directory).unwrap();
        assert_eq!(parts.assemble(&destination), Ok(()));
        let expected = ParameterMetadata::new(prefix, DataType::U8, []).with_placement(Some(placement));
        assert_eq!(ParameterizedMetadata::read(&destination).unwrap().parameters(), &[expected]);
    }

    #[test]
    fn test_parameter_parts_assemble_missing_part() {
        let temporary = tempdir().unwrap();
        let destination = FileSystemPath::from(temporary.path());
        let directory = destination.join("missing");
        let processes = MultiprocessingOptions::default();
        let mut parts = ParameterParts::new(&TestFormat);
        parts
            .add(ParameterPath::root(), &TestFormat, directory.clone(), &Vec::<Array>::new(), &processes)
            .unwrap();
        let missing = directory.join(PARAMETERIZED_METADATA_FILE_NAME);
        assert!(matches!(
            parts.assemble(&destination),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == missing.to_string(),
        ));
        assert_eq!(destination.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_parameter_parts_assemble_changed_paths() {
        let temporary = tempdir().unwrap();
        let root = FileSystemPath::from(temporary.path());
        let source = root.join("part");
        let destination = root.join("assembled");
        destination.create_directory().unwrap();
        let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(TestFormat));
        let mut parts = ParameterParts::new(handler.format());
        let prefix = ParameterPath::root().field("layers");
        stage(&mut parts, &handler, prefix, source.clone(), &vec![Array::scalar(7u8).unwrap()]);

        // A numeric map key looks like an index, but the metadata must preserve the distinction.
        let changed = ParameterMetadata::new(ParameterPath::root().key(0), DataType::U8, []);
        ParameterizedMetadata::new(TestFormat.name(), vec![changed]).write(&source).unwrap();
        assert_eq!(
            parts.assemble(&destination),
            Err(CheckpointError::InvalidFile {
                path: source.join(PARAMETERIZED_METADATA_FILE_NAME).to_string(),
                message: "the staged arrays do not match the subtree at `$.layers`".to_string(),
            }),
        );
        assert_eq!(destination.list(), Ok(Vec::new()));
    }
}
