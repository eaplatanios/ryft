//! Publish all the entries of an edit by replacing the checkpoint record once. Readers that opened the old record can
//! keep using its files until the caller stops readers and writers for explicit cleanup.

use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
use crate::paths::{COMMIT_SUCCESS_FILE, read_finalized_checkpoint_metadata};
use crate::saving::validate_checkpointable_name;
use crate::{CheckpointError, CheckpointPath, PersistedCheckpointMetadata};

/// Reserved child of a checkpoint root. Each generation owns one directory named by its attempt digest.
pub(crate) const GENERATIONS: &str = "_ryft_generations";

/// Claim for a single writer. Its JSON array lists the original entry directories still stored directly under the
/// checkpoint root, even if a later edit dropped or renamed an entry.
const ORIGINAL_ENTRIES: &str = "_ORIGINAL_ENTRIES";

/// Checks a generation name before joining it to a path or removing an obsolete generation.
pub(crate) fn is_generation_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

/// Publishes staged `data` if the root record still matches `expected`. The primary supplies [`None`] for a new
/// checkpoint and exact record bytes for an edit. Returns the new physical directory for finalization hooks.
///
/// # Errors
///
/// Rejects unsafe paths, an already claimed generation, a conflicting edit or a storage failure. A failed conditional
/// write can mean that the writer lost the reply after publication. Leave both versions in place for [`cleanup`].
pub(crate) fn publish(
    destination: &CheckpointPath,
    expected: Option<&[u8]>,
    metadata: PersistedCheckpointMetadata,
    data: &CheckpointPath,
    id: &str,
) -> Result<CheckpointPath, CheckpointError> {
    validate_root(destination)?;
    validate_not_link(data)?;

    let metadata = metadata.with_generation(id.to_owned());
    let target = metadata.entry_directory(destination)?;
    let record = destination.join(CHECKPOINT_METADATA_FILE_NAME);
    let replacement = serde_json::to_vec_pretty(&metadata)
        .map_err(|error| CheckpointError::InvalidFile { path: record.to_string(), message: error.to_string() })?;

    let entries = match expected {
        None => b"[]".to_vec(),
        Some(bytes) => {
            let previous: PersistedCheckpointMetadata = serde_json::from_slice(bytes).map_err(|error| {
                CheckpointError::InvalidFile { path: record.to_string(), message: error.to_string() }
            })?;
            if previous.generation().is_some() {
                claim(&previous.entry_directory(destination)?)?.read()?
            } else {
                let names = previous.checkpointable_handlers().keys().collect::<Vec<_>>();
                for name in &names {
                    validate_checkpointable_name(name)?;
                }
                serde_json::to_vec(&names).map_err(|error| CheckpointError::InvalidFile {
                    path: record.to_string(),
                    message: error.to_string(),
                })?
            }
        }
    };

    // Claim the directory before moving a single file. Two writers using the same attempt identifier must never fill
    // different parts of one generation.
    let marker = claim(&target)?;
    marker.parent().unwrap().create_directory()?;
    marker.compare_and_swap(None, &entries)?;
    if destination.filesystem().supports_atomic_renames() {
        data.rename(&target)?;
    } else {
        data.copy_to(&target)?;
    }

    destination.context().begin_commit()?;

    record.compare_and_swap(expected, &replacement)?;

    Ok(target)
}

/// Reclaims obsolete versions after all readers and writers have stopped. Never removes the generation referenced
/// by the current published record. A retry can finish an interrupted cleanup.
///
/// # Errors
///
/// Returns an error if the checkpoint is unpublished, a path or record is invalid, or storage cannot list or remove an
/// entry.
pub(crate) fn cleanup(path: &CheckpointPath) -> Result<(), CheckpointError> {
    validate_root(path)?;
    let current = read_finalized_checkpoint_metadata(path)?;
    if current.generation().is_some() {
        remove_original_entries(path, &current.entry_directory(path)?)?;
    } else {
        // A failed first edit can leave unpublished generations beside a checkpoint with direct entries. Make sure none
        // of the original handlers owns the directory now reserved for generations.
        for name in current.checkpointable_handlers().keys() {
            validate_checkpointable_name(name)?;
        }
    }

    let generations = path.join(GENERATIONS);
    if generations.is_directory()? {
        for id in generations.list()? {
            if is_generation_id(&id) && current.generation() != Some(&id) {
                let obsolete = generations.join(id);
                validate_not_link(&obsolete)?;
                if obsolete.is_directory()? {
                    obsolete.remove()?;
                }
            }
        }
    }

    Ok(())
}

/// Removes only the direct entries recorded at the first edit. Later generations can have different handlers.
fn remove_original_entries(path: &CheckpointPath, data: &CheckpointPath) -> Result<(), CheckpointError> {
    let marker = claim(data)?;
    if !data.is_directory()? {
        return Err(CheckpointError::InvalidFile {
            path: data.to_string(),
            message: "the current checkpoint generation is missing its data".to_string(),
        });
    }

    let bytes = marker.read()?;

    let names: Vec<String> = serde_json::from_slice(&bytes)
        .map_err(|error| CheckpointError::InvalidFile { path: marker.to_string(), message: error.to_string() })?;

    if names.is_empty() {
        return Ok(());
    }

    for name in &names {
        validate_checkpointable_name(name)?;
    }

    // Compare with the exact listing to avoid matching aliases on case-insensitive file systems.
    let children = path.list()?;
    for name in names {
        if children.binary_search(&name).is_ok() {
            let entry = path.join(name);
            validate_not_link(&entry)?;
            if entry.is_directory()? {
                entry.remove()?;
            }
        }
    }

    // A subsequent cleanup must leave a newly created directory with a former entry's name alone.
    marker.compare_and_swap(Some(&bytes), b"[]")
}

/// Checks every shared ancestor and publication marker before changing the tree.
fn validate_root(path: &CheckpointPath) -> Result<(), CheckpointError> {
    path.checkpoint_name()?;
    validate_not_link(path)?;
    validate_not_link(&path.join(CHECKPOINT_METADATA_FILE_NAME))?;
    validate_not_link(&path.join(COMMIT_SUCCESS_FILE))?;
    validate_not_link(&path.join(GENERATIONS))
}

/// Resolves the writer's claim beside a validated generation data path.
fn claim(data: &CheckpointPath) -> Result<CheckpointPath, CheckpointError> {
    let directory = data.parent().unwrap();
    validate_not_link(&directory)?;
    validate_not_link(data)?;
    let marker = directory.join(ORIGINAL_ENTRIES);
    validate_not_link(&marker)?;
    Ok(marker)
}

/// Prevents edits and cleanup from following a link to another checkpoint.
fn validate_not_link(path: &CheckpointPath) -> Result<(), CheckpointError> {
    if path.filesystem().is_symlink(path.path())? {
        return Err(CheckpointError::InvalidArgument {
            message: format!("cannot edit a checkpoint through symbolic link `{path}`"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::thread;

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;

    use crate::tests::RecordingFileSystem;

    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;

    use super::*;

    /// Stages a single entry with distinct bytes for each version.
    fn stage(root: &CheckpointPath, name: &str, value: &[u8]) -> CheckpointPath {
        let data = root.join(name);
        data.join("state").create_directory().unwrap();
        data.join("state/value").write(value).unwrap();
        data
    }

    /// Describes the staged entry. The commit timestamp makes local checkpoints visible without a commit file.
    fn metadata() -> PersistedCheckpointMetadata {
        PersistedCheckpointMetadata::new(BTreeMap::from([("state".into(), "test".into())]), 1)
            .with_commit_timestamp_nanoseconds(2)
    }

    #[test]
    fn test_is_generation_id() {
        assert!(is_generation_id(&"0123456789abcdef".repeat(4)));
        assert!(!is_generation_id(&"A".repeat(64)));
        assert!(!is_generation_id(&"a".repeat(63)));
        assert!(!is_generation_id(&format!("../{}", "a".repeat(61))));
    }

    #[test]
    fn test_publish() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        metadata().write(&path).unwrap();
        let record = path.join(CHECKPOINT_METADATA_FILE_NAME);
        let previous = record.read().unwrap();
        let data = stage(&root, "first", b"first");
        let id = "a".repeat(64);
        let current = publish(&path, Some(&previous), metadata(), &data, &id).unwrap();
        assert!(!data.exists().unwrap());
        assert_eq!(read_finalized_checkpoint_metadata(&path).unwrap().entry_directory(&path), Ok(current.clone()));
        assert_eq!(path.join("state/value").read().unwrap(), b"old");
        assert_eq!(current.join("state/value").read().unwrap(), b"first");

        // Reusing an attempt would overwrite files that a reader can still have open.
        let same = record.read().unwrap();
        let other = stage(&root, "second", b"second");
        assert_eq!(
            publish(&path, Some(&same), metadata(), &other, &id),
            Err(CheckpointError::Io {
                path: claim(&current).unwrap().to_string(),
                message: "the file no longer matches the expected contents".to_string(),
            }),
        );
        assert_eq!(record.read().unwrap(), same);
        assert_eq!(current.join("state/value").read().unwrap(), b"first");
        assert_eq!(other.join("state/value").read().unwrap(), b"second");
    }

    #[test]
    fn test_publish_concurrent_edits() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        metadata().write(&path).unwrap();
        let record = path.join(CHECKPOINT_METADATA_FILE_NAME);
        let previous = record.read().unwrap();
        let first = stage(&root, "first", b"first");
        let second = stage(&root, "second", b"second");

        // Both editors opened the same record. Only one can replace it, regardless of scheduling.
        let (left, right) = thread::scope(|scope| {
            let left = scope.spawn(|| publish(&path, Some(&previous), metadata(), &first, &"a".repeat(64)));
            let right = publish(&path, Some(&previous), metadata(), &second, &"b".repeat(64));
            (left.join().unwrap(), right)
        });
        let (winner, loser) = match (left, right) {
            (Ok(winner), Err(error)) | (Err(error), Ok(winner)) => (winner, error),
            results => panic!("expected exactly one successful publication, got {results:?}"),
        };
        assert_eq!(
            loser,
            CheckpointError::Io {
                path: record.to_string(),
                message: "the file no longer matches the expected contents".to_string(),
            },
        );
        assert_eq!(read_finalized_checkpoint_metadata(&path).unwrap().entry_directory(&path), Ok(winner));
        assert_eq!(path.join("state/value").read().unwrap(), b"old");

        // A store can lose its response after committing the write. Both candidates stay intact until explicit cleanup.
        let generations = path.join(GENERATIONS);
        assert_eq!(generations.join("a".repeat(64)).join("data/state/value").read().unwrap(), b"first");
        assert_eq!(generations.join("b".repeat(64)).join("data/state/value").read().unwrap(), b"second");
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_publish_object_store() {
        let root = test_object_store_root();
        let path = root.join("checkpoint");
        let data = stage(&root, "staged", b"contents");
        let metadata = PersistedCheckpointMetadata::new(BTreeMap::from([("state".into(), "test".into())]), 1);
        let current = publish(&path, None, metadata, &data, &"a".repeat(64)).unwrap();
        assert!(!path.is_checkpoint_finalized().unwrap());
        path.join(COMMIT_SUCCESS_FILE).compare_and_swap(None, &[]).unwrap();
        assert_eq!(read_finalized_checkpoint_metadata(&path).unwrap().entry_directory(&path), Ok(current.clone()));
        assert_eq!(current.join("state/value").read().unwrap(), b"contents");
        assert_eq!(data.join("state/value").read().unwrap(), b"contents");
    }

    #[test]
    fn test_cleanup() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        path.join("loader").create_directory().unwrap();
        let original = BTreeMap::from([("state".into(), "test".into()), ("loader".into(), "test".into())]);
        PersistedCheckpointMetadata::new(original, 1)
            .with_commit_timestamp_nanoseconds(2)
            .write(&path)
            .unwrap();
        let record = path.join(CHECKPOINT_METADATA_FILE_NAME);

        // The first edit drops the loader. The second must still remember its original directory.
        let first = stage(&root, "first", b"first");
        let second = stage(&root, "second", b"second");
        let older = publish(&path, Some(&record.read().unwrap()), metadata(), &first, &"a".repeat(64)).unwrap();
        let current = publish(&path, Some(&record.read().unwrap()), metadata(), &second, &"b".repeat(64)).unwrap();
        path.join("unrelated").write(b"leave alone").unwrap();

        assert_eq!(cleanup(&path), Ok(()));
        assert!(!path.join("state").exists().unwrap());
        assert!(!path.join("loader").exists().unwrap());
        assert!(!older.exists().unwrap());
        assert_eq!(current.join("state/value").read().unwrap(), b"second");
        assert_eq!(path.join("unrelated").read().unwrap(), b"leave alone");

        // A later cleanup has no claim on new directories with the same name as the original entries.
        path.join("state").create_directory().unwrap();
        assert_eq!(cleanup(&path), Ok(()));
        assert!(path.join("state").is_directory().unwrap());
    }

    #[test]
    fn test_cleanup_interrupted() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        path.join("state/state").write(b"partial").unwrap();
        metadata().write(&path).unwrap();
        let previous = path.join(CHECKPOINT_METADATA_FILE_NAME).read().unwrap();
        let data = stage(&root, "staged", b"new");
        let current = publish(&path, Some(&previous), metadata(), &data, &"a".repeat(64)).unwrap();

        let filesystem = Arc::new(RecordingFileSystem::default().with_interrupted_removal("state"));
        assert_eq!(
            cleanup(&CheckpointPath::new(filesystem, path.path())),
            Err(CheckpointError::Io {
                path: path.join("state").to_string(),
                message: "interrupted removal".to_string(),
            }),
        );
        assert_eq!(current.join("state/value").read().unwrap(), b"new");
        assert_eq!(cleanup(&path), Ok(()));
        assert!(!path.join("state").exists().unwrap());
        assert_eq!(current.join("state/value").read().unwrap(), b"new");
    }

    #[test]
    fn test_cleanup_missing_generation_data() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        metadata().write(&path).unwrap();
        let previous = path.join(CHECKPOINT_METADATA_FILE_NAME).read().unwrap();
        let data = stage(&root, "staged", b"new");
        let current = publish(&path, Some(&previous), metadata(), &data, &"a".repeat(64)).unwrap();
        current.remove().unwrap();

        assert_eq!(
            cleanup(&path),
            Err(CheckpointError::InvalidFile {
                path: current.to_string(),
                message: "the current checkpoint generation is missing its data".to_string(),
            }),
        );
        assert_eq!(path.join("state/value").read().unwrap(), b"old");
    }

    #[test]
    fn test_cleanup_invalid_entry_name() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = root.join("checkpoint");
        let data = stage(&root, "staged", b"new");
        let current = publish(&path, None, metadata(), &data, &"a".repeat(64)).unwrap();
        claim(&current).unwrap().write(br#"["_ryft_generations"]"#).unwrap();
        assert_eq!(
            cleanup(&path),
            Err(CheckpointError::InvalidArgument {
                message: format!(
                    "`{GENERATIONS}` is a reserved file name of checkpoints and cannot name a checkpointable",
                ),
            }),
        );
        assert_eq!(current.join("state/value").read().unwrap(), b"new");
    }

    #[cfg(unix)]
    #[test]
    fn test_cleanup_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let path = stage(&root, "checkpoint", b"old");
        metadata().write(&path).unwrap();
        let unrelated = stage(&root, &"a".repeat(64), b"outside");
        let link = path.join(GENERATIONS);
        symlink(root.path(), link.path()).unwrap();
        assert_eq!(
            cleanup(&path),
            Err(CheckpointError::InvalidArgument {
                message: format!("cannot edit a checkpoint through symbolic link `{link}`"),
            }),
        );
        assert_eq!(unrelated.join("state/value").read().unwrap(), b"outside");
    }
}
