//! Verify a complete replica of a snapshot. The inventory covers the named entries, including their format metadata.
//! Publication adds its own records at the root, so those files count toward storage use but never enter the inventory.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::filesystems::read_buffer;
use ryft_core::{FileSystemPath, MemoryBudget};

use crate::arrays::array_byte_count;
use crate::manifests::sha256_hex;
use crate::paths::file_size;
use crate::recovery::SNAPSHOT;
use crate::saving::validate_checkpointable_name;
use crate::{ArrayDescriptor, CheckpointError, FileRecord, ParameterizedMetadata};

#[cfg(any(feature = "safetensors", feature = "zarr"))]
use crate::ArrayFormat;
#[cfg(feature = "zarr")]
use crate::ZarrFormat;
#[cfg(feature = "zarr")]
use crate::formats::read_array_range;
#[cfg(feature = "safetensors")]
use crate::{IndexedSafetensorsFormat, SafetensorsFormat};

/// Selects which evidence is already available when inspecting a snapshot.
#[derive(Copy, Clone)]
pub(super) enum Inspection<'o> {
    /// A direct save or restart requires both file digests and logical array validation.
    Full,

    /// The first transfer computed the source digests. The source still needs logical array validation.
    Source(&'o HashMap<PathBuf, [u8; 32]>),

    /// Compare the copy against a source already validated during this save.
    Replica,
}

/// Every node holds all logical ranges and all files. Rebuilding this inventory from the node's own directories
/// detects missing, extra and modified files without following paths from a stored manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Inventory {
    /// Paths relative to the snapshot root, with the byte count and SHA-256 digest of each file.
    files: Vec<FileRecord>,

    /// Logical byte ranges in parameter order within each entry, independent of physical chunking.
    arrays: BTreeMap<String, Vec<ArrayDescriptor>>,

    /// Process directories that contain state for each per-process entry.
    processes: BTreeMap<String, BTreeSet<String>>,
}

impl Inventory {
    /// Discovers files from the handler table and the storage backend. Only the entry names come from metadata.
    pub(super) fn read(
        directory: &FileSystemPath,
        handlers: &BTreeMap<String, String>,
        deadline: Option<Instant>,
        inspection: Inspection,
    ) -> Result<Self, CheckpointError> {
        validate_deadline(deadline)?;
        reject_symlink(directory)?;

        let mut names = HashSet::with_capacity(handlers.len());
        for name in handlers.keys() {
            validate_checkpointable_name(name)?;

            if name.eq_ignore_ascii_case(SNAPSHOT) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("snapshot entry `{name}` would overwrite the snapshot manifest"),
                });
            }

            if !names.insert(name.to_lowercase()) {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("duplicate snapshot entry `{name}` ignoring case"),
                });
            }
        }

        let mut files = Vec::new();
        let mut arrays = BTreeMap::new();
        let mut processes = BTreeMap::new();
        for (name, handler) in handlers {
            validate_deadline(deadline)?;
            let entry = directory.join(name);
            reject_symlink(&entry)?;

            let start = files.len();
            let mut directories = BTreeSet::new();
            visit_files(&entry, deadline, |path, relative, size| {
                if let Some((parent, _)) = relative.split_once('/') {
                    directories.insert(parent.to_string());
                }

                let digest = match inspection {
                    Inspection::Source(digests) => {
                        digests.get(path.path()).copied().ok_or_else(|| CheckpointError::ManifestMismatch {
                            message: format!("source file `{path}` was missing from the first copy"),
                        })?
                    }
                    Inspection::Full | Inspection::Replica => sha256(path, size, deadline)?,
                };

                let checksum = sha256_hex(&digest);
                files.push(FileRecord::new(format!("{name}/{relative}"), size).with_sha256(checksum));

                Ok(())
            })?;

            if files.len() == start {
                return Err(CheckpointError::InvalidManifest {
                    message: format!("snapshot entry `{entry}` contains no files"),
                });
            }

            // Custom handlers can use the same reserved process directory layout as per-process state.
            if directories.iter().any(|name| {
                name.strip_prefix("process-")
                    .and_then(|suffix| suffix.split_once("-of-"))
                    .is_some_and(|(index, count)| index.parse::<usize>().is_ok() && count.parse::<usize>().is_ok())
            }) {
                processes.insert(name.clone(), directories);
            }

            if handler == "ParameterizedHandler" && !matches!(inspection, Inspection::Replica) {
                arrays.insert(name.clone(), parameter_ranges(&entry, deadline)?);
            }
        }

        files.sort_unstable_by(|left, right| left.path().cmp(right.path()));
        validate_deadline(deadline)?;
        Ok(Self { files, arrays, processes })
    }

    /// Identical entry files include the parameter tables, chunks and process directories checked at the source.
    pub(super) fn matches(
        &self,
        directory: &FileSystemPath,
        handlers: &BTreeMap<String, String>,
        deadline: Option<Instant>,
        inspection: Inspection,
    ) -> Result<bool, CheckpointError> {
        let copy = Self::read(directory, handlers, deadline, inspection)?;
        Ok(self.files == copy.files
            && self.processes == copy.processes
            && (matches!(inspection, Inspection::Replica) || self.arrays == copy.arrays))
    }

    /// Returns whether restoring this snapshot requires the original assignment of state to processes.
    #[inline]
    pub(super) fn per_process(&self) -> bool {
        !self.processes.is_empty()
    }

    /// Each participating process must have saved at least one file under its own global index and process count.
    pub(super) fn validate_participants(
        &self,
        process_count: usize,
        participants: &[usize],
    ) -> Result<(), CheckpointError> {
        if participants.is_empty()
            || !participants.is_sorted_by(|left, right| left < right)
            || participants.iter().any(|&index| index >= process_count)
        {
            return Err(CheckpointError::InvalidManifest {
                message: format!("invalid snapshot participants `{participants:?}` for `{process_count}` processes"),
            });
        }

        if !self.per_process() {
            return Ok(());
        }

        let expected = participants
            .iter()
            .map(|index| format!("process-{index}-of-{process_count}"))
            .collect::<BTreeSet<_>>();
        for (name, directories) in &self.processes {
            if directories != &expected {
                return Err(CheckpointError::InvalidManifest {
                    message: format!(
                        "snapshot entry `{name}` has process directories {directories:?}, expected {expected:?}",
                    ),
                });
            }
        }

        Ok(())
    }
}

/// A full replica covers each array from its first element through its last. The physical files can store padding,
/// compression and shard indexes, so their sizes alone cannot establish the logical ranges.
fn parameter_ranges(
    directory: &FileSystemPath,
    deadline: Option<Instant>,
) -> Result<Vec<ArrayDescriptor>, CheckpointError> {
    validate_deadline(deadline)?;
    let metadata = ParameterizedMetadata::read(directory)?;
    let mut arrays = Vec::with_capacity(metadata.parameters().len());
    let mut names = HashSet::with_capacity(metadata.parameters().len());
    let mut start = 0u64;
    for parameter in metadata.parameters() {
        validate_deadline(deadline)?;

        let name = parameter.path().to_string();
        if !names.insert(name.clone()) {
            return Err(CheckpointError::InvalidManifest { message: format!("duplicate parameter `{name}`") });
        }

        let end = array_byte_count(parameter.data_type(), parameter.shape())
            .and_then(|size| start.checked_add(size))
            .ok_or_else(|| CheckpointError::InvalidArray {
                name: name.clone(),
                message: "logical byte range overflows".to_string(),
            })?;

        arrays.push(ArrayDescriptor::new(name, parameter.data_type(), parameter.shape(), start..end));

        start = end;
    }

    // Opening a built-in format checks its array table. Custom formats still have their complete file inventory.
    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    {
        let checkpoint = match metadata.format() {
            #[cfg(feature = "safetensors")]
            "safetensors" => SafetensorsFormat.open(directory)?,
            #[cfg(feature = "safetensors")]
            "indexed-safetensors" => IndexedSafetensorsFormat::new().open(directory)?,
            #[cfg(feature = "zarr")]
            "zarr" => ZarrFormat::new().open(directory)?,
            _ => return Ok(arrays),
        };

        if checkpoint.arrays().len() != arrays.len()
            || arrays.iter().any(|array| {
                let Some(stored) = checkpoint.array(array.name()) else { return true };
                // Grouping arrays by writer can change their file order. The inventory uses parameter order.
                stored.data_type() != array.data_type()
                    || stored.shape() != array.shape()
                    || (metadata.format() != "indexed-safetensors" && stored.byte_range() != array.byte_range())
            })
        {
            return Err(CheckpointError::InvalidManifest {
                message: format!("stored arrays in `{directory}` disagree with their parameter metadata"),
            });
        }

        // Zarr opens even when a chunk is absent. Check every logical range before certifying the source copy.
        #[cfg(feature = "zarr")]
        if metadata.format() == "zarr" {
            for array in &arrays {
                read_array_range(
                    directory.context(),
                    checkpoint.as_ref(),
                    array,
                    0..array.byte_count(),
                    8 << 20,
                    |_, _| validate_deadline(deadline),
                )?;
            }
        }
    }

    Ok(arrays)
}

/// Hashes even a large shard in bounded reads. Empty files have a digest too.
fn sha256(path: &FileSystemPath, size: u64, deadline: Option<Instant>) -> Result<[u8; 32], CheckpointError> {
    let context = path.context();
    let length = size.min(MemoryBudget::Read.limit(context).clamp(1, 8 << 20) as u64) as usize;

    // Hold space in the read budget for one buffer reused across all chunks of the file.
    let _reservation = MemoryBudget::Read.reserve(context, length)?;

    let mut buffer = read_buffer(path, length)?;
    let mut hasher = Sha256::new();
    let mut offset = 0;
    while offset < size {
        validate_deadline(deadline)?;
        context.validate_not_canceled()?;
        let bytes = &mut buffer[..(size - offset).min(length as u64) as usize];
        path.read_range_into(offset, bytes)?;
        hasher.update(&*bytes);
        offset += bytes.len() as u64;
    }

    Ok(hasher.finalize().into())
}

/// Uses strict listings so an unrepresentable name cannot make a replica look complete or a node look empty.
pub(super) fn visit_files(
    root: &FileSystemPath,
    deadline: Option<Instant>,
    mut visit: impl FnMut(&FileSystemPath, &str, u64) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let mut pending = vec![(root.clone(), String::new())];
    while let Some((directory, prefix)) = pending.pop() {
        validate_deadline(deadline)?;
        directory.context().validate_not_canceled()?;
        for entry in directory.entries()? {
            validate_deadline(deadline)?;
            directory.context().validate_not_canceled()?;
            let path = directory.join(entry.name());
            reject_symlink(&path)?;
            let relative = format!("{prefix}{}", entry.name());
            if let Some(size) = file_size(&path, entry.size())? {
                visit(&path, &relative, size)?;
            } else {
                pending.push((path, format!("{relative}/")));
            }
        }
    }
    Ok(())
}

/// A snapshot must remain self-contained when copied to another node.
pub(super) fn reject_symlink(path: &FileSystemPath) -> Result<(), CheckpointError> {
    if path.filesystem().is_symlink(path.path())? {
        return Err(CheckpointError::InvalidFile {
            path: path.to_string(),
            message: "snapshot paths cannot be symbolic links".to_string(),
        });
    }
    Ok(())
}

/// Checks the shared replication deadline between storage operations.
pub(super) fn validate_deadline(deadline: Option<Instant>) -> Result<(), CheckpointError> {
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(CheckpointError::Timeout { message: "snapshot replication exceeded its deadline".to_string() });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{Array, DataType, MemoryLimits, TransferContext};

    #[cfg(feature = "zarr")]
    use ryft_core::FileSystemError;

    use crate::contexts::tests::test_context;
    use crate::paths::copy_tree_until;
    use crate::tests::RecordingFileSystem;
    use crate::{PersistedCheckpointMetadata, SaveOptions};

    #[cfg(any(feature = "safetensors", feature = "zarr"))]
    use crate::Context;

    #[cfg(any(feature = "zarr", feature = "safetensors"))]
    use crate::{HostArrayHandler, ParameterizedHandler};

    #[cfg(feature = "zarr")]
    use crate::paths::copy_tree;

    use super::*;

    #[test]
    fn test_inventory_read() {
        let root = tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(2));
        let directory = FileSystemPath::new(filesystem.clone(), root.path()).with_context(&context);
        directory.join("loader/nested").create_directory().unwrap();
        let cursor = directory.join("loader/nested/cursor");
        cursor.write(b"hello").unwrap();
        directory.join("loader/empty").write(b"").unwrap();
        directory.join("manifest").write(b"unrelated").unwrap();
        let handlers = BTreeMap::from([("loader".to_string(), "StatefulHandler".to_string())]);

        let inventory = Inventory::read(&directory, &handlers, None, Inspection::Full).unwrap();
        assert!(!inventory.per_process());
        assert_eq!(
            inventory.files,
            vec![
                FileRecord::new("loader/empty", 0)
                    .with_sha256("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
                FileRecord::new("loader/nested/cursor", 5)
                    .with_sha256("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
            ],
        );
        let path = cursor.path().to_path_buf();
        assert_eq!(filesystem.take_reads(), vec![(path.clone(), 0..2), (path.clone(), 2..4), (path, 4..5)]);
        assert_eq!(filesystem.whole_read_count(), 0);

        // The digest detects a change that preserves the file size.
        cursor.write(b"world").unwrap();
        assert_ne!(Inventory::read(&directory, &handlers, None, Inspection::Full).unwrap(), inventory);
    }

    #[test]
    fn test_inventory_read_parameters() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("step"));
        let state = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(3u8).unwrap());
        test_context().save(&directory, &state, &SaveOptions::new()).unwrap();
        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();

        let inventory =
            Inventory::read(&directory, metadata.checkpointable_handlers(), None, Inspection::Full).unwrap();
        assert_eq!(
            inventory.arrays["state"],
            vec![
                ArrayDescriptor::new("$.0", DataType::F32, [2], 0..8),
                ArrayDescriptor::new("$.1", DataType::U8, [], 8..9),
            ],
        );
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_inventory_read_indexed_safetensors() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("step"));
        let format = IndexedSafetensorsFormat::new().with_shard_byte_size(1);
        let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(format)));
        let state = (Array::scalar(1u8).unwrap(), Array::scalar(2i32).unwrap());
        context.save(&directory, &state, &SaveOptions::new()).unwrap();
        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();
        let handlers = metadata.checkpointable_handlers();
        let entry = directory.join("state");
        let parameters = ParameterizedMetadata::read(&entry).unwrap();
        assert_eq!(parameters.format(), "indexed-safetensors");

        // Simulate file order differing from parameter order when separate writers group their arrays.
        let reversed = parameters.parameters().iter().rev().cloned().collect();
        ParameterizedMetadata::new(format.name(), reversed).write(&entry).unwrap();
        let inventory = Inventory::read(&directory, handlers, None, Inspection::Full).unwrap();
        assert_eq!(
            inventory.arrays["state"],
            [ArrayDescriptor::new("$.1", DataType::I32, [], 0..4), ArrayDescriptor::new("$.0", DataType::U8, [], 4..5),]
        );

        // An incomplete parameter table cannot certify the same physical files.
        ParameterizedMetadata::new(format.name(), Vec::new()).write(&entry).unwrap();
        assert_eq!(
            Inventory::read(&directory, handlers, None, Inspection::Full),
            Err(CheckpointError::InvalidManifest {
                message: format!("stored arrays in `{entry}` disagree with their parameter metadata"),
            })
        );
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_inventory_read_inconsistent_parameters() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("step"));
        let state = Array::scalar(5u8).unwrap();
        Context::default().save(&directory, &state, &SaveOptions::new()).unwrap();
        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();
        let entry = directory.join("state");
        ParameterizedMetadata::new("safetensors", Vec::new()).write(&entry).unwrap();

        assert_eq!(
            Inventory::read(&directory, metadata.checkpointable_handlers(), None, Inspection::Full),
            Err(CheckpointError::InvalidManifest {
                message: format!("stored arrays in `{entry}` disagree with their parameter metadata"),
            }),
        );
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_inventory_read_missing_chunk() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("step"));
        let format = ZarrFormat::new().with_chunk_shape("$", [2]);
        let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(format)));
        let state = Array::vector(vec![1u8, 2, 3]).unwrap();
        context.save(&directory, &state, &SaveOptions::new()).unwrap();
        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();
        let handlers = metadata.checkpointable_handlers();
        let inventory = Inventory::read(&directory, handlers, None, Inspection::Full).unwrap();
        assert_eq!(inventory.arrays["state"], [ArrayDescriptor::new("$", DataType::U8, [3], 0..3)]);

        let chunk = directory.join("state/$/c/1");
        chunk.remove().unwrap();
        assert!(matches!(
            Inventory::read(&directory, handlers, None, Inspection::Full),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == chunk.to_string(),
        ));
    }

    #[test]
    fn test_inventory_read_invalid_name() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        let handlers = BTreeMap::from([("..".to_string(), "StatefulHandler".to_string())]);
        assert_eq!(
            Inventory::read(&directory, &handlers, None, Inspection::Full),
            Err(CheckpointError::InvalidArgument {
                message: "`..` is not a valid checkpointable name, which must be a single path component".to_string(),
            }),
        );

        let handlers = BTreeMap::from([("_snapshot".to_string(), "StatefulHandler".to_string())]);
        assert_eq!(
            Inventory::read(&directory, &handlers, None, Inspection::Full),
            Err(CheckpointError::InvalidManifest {
                message: "snapshot entry `_snapshot` would overwrite the snapshot manifest".to_string(),
            }),
        );
    }

    #[test]
    fn test_inventory_read_deadline() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        assert_eq!(
            Inventory::read(&directory, &BTreeMap::new(), Some(Instant::now()), Inspection::Full),
            Err(CheckpointError::Timeout { message: "snapshot replication exceeded its deadline".to_string() }),
        );
    }

    #[test]
    fn test_inventory_matches() {
        let root = tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = FileSystemPath::new(filesystem.clone(), root.path().join("source"));
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(2));
        let peer = FileSystemPath::new(filesystem.clone(), root.path().join("peer")).with_context(&context);
        source.join("loader").create_directory().unwrap();
        let cursor = source.join("loader/cursor");
        cursor.write(b"abc").unwrap();
        source.join("loader/empty").write(b"").unwrap();
        let handlers = BTreeMap::from([("loader".to_string(), "StatefulHandler".to_string())]);

        let mut digests = HashMap::new();
        copy_tree_until(&source, &peer, None, Some(&mut digests)).unwrap();
        let inventory = Inventory::read(&source, &handlers, None, Inspection::Source(&digests)).unwrap();
        let path = cursor.path().to_path_buf();
        assert_eq!(filesystem.take_reads(), vec![(path.clone(), 0..2), (path, 2..3)]);
        assert_eq!(inventory.matches(&peer, &handlers, None, Inspection::Replica), Ok(true));
        let path = peer.join("loader/cursor").path().to_path_buf();
        assert_eq!(filesystem.take_reads(), vec![(path.clone(), 0..2), (path, 2..3)]);
        assert_eq!(filesystem.whole_read_count(), 0);

        peer.join("loader/extra").write(b"").unwrap();
        assert_eq!(inventory.matches(&peer, &handlers, None, Inspection::Replica), Ok(false));
        peer.join("loader/extra").remove().unwrap();
        peer.join("loader/cursor").write(b"xyz").unwrap();
        assert_eq!(inventory.matches(&peer, &handlers, None, Inspection::Replica), Ok(false));
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_inventory_matches_zarr() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path().join("step"));
        let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(ZarrFormat::new())));
        context.save(&directory, &Array::vector(vec![1u8, 2, 3]).unwrap(), &SaveOptions::new()).unwrap();
        let metadata = PersistedCheckpointMetadata::read(&directory).unwrap();
        let handlers = metadata.checkpointable_handlers();
        let mut inventory = Inventory::read(&directory, handlers, None, Inspection::Full).unwrap();

        // A promotion reads back each physical chunk once without reopening the array.
        let filesystem = Arc::new(RecordingFileSystem::default());
        let peer = FileSystemPath::new(filesystem.clone(), root.path().join("peer"));
        copy_tree(&directory, &peer).unwrap();
        assert_eq!(inventory.matches(&peer, handlers, None, Inspection::Replica), Ok(true));
        assert_eq!(filesystem.whole_read_count(), 0);
        let chunk = peer.join("state/$/c/0");
        let reads = filesystem.take_reads();
        assert_eq!(reads.iter().filter(|(path, _)| path == chunk.path()).count(), 1);

        // A stored inventory with correct file hashes can still misrepresent logical coverage.
        inventory.arrays.clear();
        assert_eq!(inventory.matches(&peer, handlers, None, Inspection::Full), Ok(false));
    }

    #[test]
    fn test_inventory_validate_participants() {
        let root = tempdir().unwrap();
        let directory = FileSystemPath::local(root.path());
        let handlers = BTreeMap::from([("loader".to_string(), "CustomHandler".to_string())]);
        let first = directory.join("loader/process-1-of-4");
        let second = directory.join("loader/process-3-of-4");
        first.create_directory().unwrap();
        second.create_directory().unwrap();
        first.join("cursor").write(b"1").unwrap();

        // An empty directory on one node would disappear on object storage.
        let inventory = Inventory::read(&directory, &handlers, None, Inspection::Full).unwrap();
        assert!(inventory.per_process());
        assert_eq!(
            inventory.validate_participants(4, &[1, 3]),
            Err(CheckpointError::InvalidManifest {
                message: "snapshot entry `loader` has process directories {\"process-1-of-4\"}, \
                          expected {\"process-1-of-4\", \"process-3-of-4\"}"
                    .to_string(),
            }),
        );

        second.join("cursor").write(b"3").unwrap();
        let inventory = Inventory::read(&directory, &handlers, None, Inspection::Full).unwrap();
        assert_eq!(inventory.validate_participants(4, &[1, 3]), Ok(()));
        assert_eq!(
            inventory.validate_participants(4, &[1, 3, 3]),
            Err(CheckpointError::InvalidManifest {
                message: "invalid snapshot participants `[1, 3, 3]` for `4` processes".to_string(),
            }),
        );
    }
}
