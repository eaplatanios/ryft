//! A [`Checkpointer`](crate::Checkpointer) stores each saved step in its own directory. To inspect an existing run
//! without creating directories or cleaning up unfinished saves, call [`StepNameFormat::find_latest`] on its root. This
//! reads step records starting at the highest step number and stops at the first published checkpoint. To see every
//! published step, use [`StepNameFormat::history`] for metadata or [`StepNameFormat::find_all`] for paths.
//!
//! With the prefix `checkpoint` and no padding, [`StepNameFormat::render_name`] turns step 42 into `checkpoint_42`.
//! [`StepNameFormat::parse_name`] accepts `checkpoint_42` but rejects `42` and `checkpoint_042`. Even a directory with
//! the right name can be incomplete. The writer may still be saving arrays.
//!
//! # Publication Modes
//!
//! [`PublicationMode`] determines how the writer publishes the checkpoint. The default depends on the file system.
//!
//! With [`PublicationMode::AtomicRename`], the writer saves the data in a [temporary sibling
//! directory](CheckpointDirectory::temporary_path) whose name ends in [`TEMPORARY_DIRECTORY_SUFFIX`]. It writes
//! [`PersistedCheckpointMetadata`] with a commit timestamp and renames the directory to `checkpoint_42` in one step.
//! This is the default on local disks.
//!
//! With [`PublicationMode::CommitFile`], the writer saves directly into `checkpoint_42`, writes the metadata without
//! a commit timestamp and creates the empty [`COMMIT_SUCCESS_FILE_NAME`] last. This is the default on object stores,
//! where moving a directory requires copying and deleting individual objects.
//!
//! [`CheckpointDirectory::is_checkpoint_finalized`] recognizes both modes regardless of the current configuration.
//! Readers skip temporary names and require `_CHECKPOINT_METADATA` plus either a commit file or a commit timestamp. If
//! the writer recorded a timestamp in commit file mode, a crash just before creating the file would leave a directory
//! that looked like a completed rename.
//!
//! A [staged save](crate::sessions) prepares its entries in a separate sibling for each attempt. In commit file mode
//! the primary copies them into a generation before writing the commit file. An in-place edit keeps the original
//! publication mode and conditionally replaces the checkpoint record to switch all entries at once.
//!
//! # Interrupted Saves and Deletions
//!
//! After writers stop, use [`CheckpointDirectory::temporary_paths`] to inspect unfinished saves and
//! [`CheckpointDirectory::cleanup_temporary_paths`] to remove them. When deleting a checkpoint, [`Context::delete`] and
//! [`CheckpointDirectory::remove_checkpoint`] remove the markers of publication before the data. If deletion stops
//! partway through the arrays, discovery will skip the incomplete checkpoint.

use std::collections::HashMap;
use std::path::{Component, PathBuf};
use std::time::Instant;

use sha2::{Digest, Sha256};

use ryft_core::filesystems::{is_child_name, read_buffer};
use ryft_core::{FileSystem, FileSystemError, FileSystemPath, MemoryBudget};

use crate::metadata::CHECKPOINT_METADATA_FILE_NAME;
use crate::{CheckpointError, CheckpointOperation, Context, PersistedCheckpointMetadata, StepMetadata};

/// Suffix that [`PublicationMode::AtomicRename`] appends to the final directory name while writing a checkpoint.
pub const TEMPORARY_DIRECTORY_SUFFIX: &str = ".ryft-checkpoint-tmp";

/// Directory for temporary array shards before a format assembles them into the final checkpoint.
pub(crate) const SHARDS_DIRECTORY_NAME: &str = "_shards";

/// Name of the empty file that publishes a checkpoint with [`PublicationMode::CommitFile`].
pub const COMMIT_SUCCESS_FILE_NAME: &str = "commit_success.txt";

/// How a writer signals that a new checkpoint is ready for readers.
///
/// [Publication](self#publication-modes) applies to the new checkpoint only. When overwriting,
/// [`Context::save_checkpointables`] removes the previous checkpoint before writing the replacement.
/// A failed save can leave neither version available.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PublicationMode {
    /// Write to a temporary sibling directory and atomically rename it to its final name.
    AtomicRename,

    /// Write to the final directory and create the empty [`COMMIT_SUCCESS_FILE_NAME`] last.
    CommitFile,
}

impl PublicationMode {
    /// Chooses [`PublicationMode::AtomicRename`] if [`FileSystem::supports_atomic_renames`] returns `true` and
    /// [`PublicationMode::CommitFile`] otherwise.
    #[inline]
    pub fn for_filesystem(filesystem: &dyn FileSystem) -> Self {
        if filesystem.supports_atomic_renames() { Self::AtomicRename } else { Self::CommitFile }
    }
}

/// Names step directories and recovers the step number from an exact match.
///
/// The default name is the decimal step number. A prefix adds an underscore before the number, and a fixed length sets
/// the minimum number of digits. With prefix `step` and length 3, steps 7 and 1234 become `step_007` and `step_1234`.
/// Padding never truncates a step number.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StepNameFormat {
    /// Text before the underscore in a prefixed name.
    prefix: Option<String>,

    /// Minimum number of decimal digits, including leading zeros.
    fixed_length: Option<usize>,
}

impl StepNameFormat {
    /// Creates a [`StepNameFormat`] without a prefix or padding. Step 42 becomes `42`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `prefix` and an underscore before the step number. For example, `checkpoint` turns `42` into
    /// `checkpoint_42`.
    ///
    /// Each step must remain a direct child of the root. The checkpointer validates the prefix before creating the
    /// root.
    pub fn with_prefix<P: Into<String>>(mut self, prefix: P) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// Pads the step number with leading zeros to at least `fixed_length` digits. A length of 8 turns `42`
    /// into `00000042`.
    pub fn with_fixed_length(mut self, fixed_length: usize) -> Self {
        self.fixed_length = Some(fixed_length);
        self
    }

    /// Returns the configured prefix without the separator, or [`None`] for unprefixed names.
    #[inline]
    pub fn prefix(&self) -> Option<&str> {
        self.prefix.as_deref()
    }

    /// Returns the minimum number of digits, or [`None`] if no padding was requested.
    #[inline]
    pub fn fixed_length(&self) -> Option<usize> {
        self.fixed_length
    }

    /// Formats `step` as a directory name using the configured prefix and padding.
    pub fn render_name(&self, step: u64) -> String {
        let width = self.fixed_length.unwrap_or(0);
        match &self.prefix {
            Some(prefix) => format!("{prefix}_{step:0width$}"),
            None => format!("{step:0width$}"),
        }
    }

    /// Returns the step number only if [`Self::render_name`] would produce exactly `name`. A different prefix, padding
    /// or suffix yields [`None`], as does a number outside the `u64` range.
    pub fn parse_name(&self, name: &str) -> Option<u64> {
        let digits = match &self.prefix {
            Some(prefix) => name.strip_prefix(prefix.as_str())?.strip_prefix('_')?,
            None => name,
        };

        let step = digits.parse::<u64>().ok()?;

        // Parsing alone would also accept a leading plus sign or the wrong number of padding zeros.
        (self.render_name(step) == name).then_some(step)
    }

    /// Returns finalized checkpoints in `root` as pairs of step numbers and paths, sorted by increasing step number.
    ///
    /// Discovery skips names that [`Self::parse_name`] rejects and paths for which
    /// [`CheckpointDirectory::is_checkpoint_finalized`] returns `false`. A missing local root causes a listing error.
    /// On an object store, a root with no objects below it yields no checkpoints.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix or [`CheckpointError::FileSystem`] if listing
    /// the root or inspecting an entry fails.
    pub fn find_all(&self, root: &FileSystemPath) -> Result<Vec<(u64, FileSystemPath)>, CheckpointError> {
        let mut steps = Vec::new();
        for (step, path) in self.step_paths(root)? {
            if path.is_checkpoint_finalized()? {
                steps.push((step, path));
            }
        }
        Ok(steps)
    }

    /// Returns the highest finalized step, or [`None`] if the listing contains no published checkpoint.
    ///
    /// This lists names once, then checks matching steps in descending numeric order. It skips unfinished saves and
    /// stops before reading any older records. Pass the returned [path](crate::CheckpointMetadata::path) to
    /// [`Context::load`] to restore the state. A separate writer can still delete the step before you load it.
    ///
    /// ```rust
    /// # use ryft_checkpoints::{Checkpointer, CheckpointerOptions, Context, JsonHandler, SaveOptions};
    /// # use ryft_core::FileSystemPath;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let directory = tempfile::tempdir()?;
    /// let root = FileSystemPath::from(directory.path());
    /// let options = CheckpointerOptions::new();
    /// let context = Context::new(JsonHandler::default());
    /// context.save(root.join("42"), &serde_json::json!(42), &SaveOptions::new())?;
    ///
    /// if let Some(latest) = options.step_name_format().find_latest(&root)? {
    ///     let state = context.load(latest.path(), ())?;
    ///     assert_eq!(state, serde_json::json!(42));
    /// }
    ///
    /// // Resuming writes needs the complete history so that retention policies can see earlier steps.
    /// let mut checkpointer = Checkpointer::new(root, context, options)?;
    /// checkpointer.save(43, &serde_json::json!(43), &SaveOptions::new())?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the same listing errors as [`Self::find_all`], including [`CheckpointError::FileSystem`] for a missing
    /// local root. If a commit file marks corrupt metadata as published, [`PersistedCheckpointMetadata::read`] reports
    /// the error instead of silently falling back to an older step.
    pub fn find_latest(&self, root: &FileSystemPath) -> Result<Option<StepMetadata>, CheckpointError> {
        for (step, path) in self.step_paths(root)?.rev() {
            if let Some(metadata) = read_step(step, path)? {
                return Ok(Some(metadata));
            }
        }
        Ok(None)
    }

    /// Reads the metadata at the [rendered name](Self::render_name) for `step` without listing the root.
    /// Returns [`None`] if the checkpoint is missing or unfinished.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix or [`CheckpointError::FileSystem`] if
    /// inspecting the path fails. Propagates errors from [`PersistedCheckpointMetadata::read`] for a published
    /// checkpoint.
    #[inline]
    pub fn find_step(&self, root: &FileSystemPath, step: u64) -> Result<Option<StepMetadata>, CheckpointError> {
        self.validate()?;
        read_step(step, root.join(self.render_name(step)))
    }

    /// Reads metadata for every finalized checkpoint in increasing step order. This is the same history that
    /// [`Checkpointer::new`](crate::Checkpointer::new) reads before the first save. For a read-only lookup,
    /// defer this scan by using [`Self::find_latest`] or [`Self::find_step`].
    ///
    /// # Errors
    ///
    /// Returns the same listing errors as [`Self::find_all`] and propagates errors from
    /// [`PersistedCheckpointMetadata::read`] for any published checkpoint.
    #[inline]
    pub fn history(&self, root: &FileSystemPath) -> Result<Vec<StepMetadata>, CheckpointError> {
        self.history_entries(root)?.collect()
    }

    /// Keeps errors attached to individual steps so recovery can try a different generation.
    pub(crate) fn history_entries(
        &self,
        root: &FileSystemPath,
    ) -> Result<impl Iterator<Item = Result<StepMetadata, CheckpointError>>, CheckpointError> {
        Ok(self.step_paths(root)?.filter_map(|(step, path)| read_step(step, path).transpose()))
    }

    /// Checks a complete step name because the prefix and step must form a single child of the root.
    pub(crate) fn validate(&self) -> Result<(), CheckpointError> {
        if let Some(prefix) = &self.prefix
            && !is_child_name(&format!("{prefix}_0"))
        {
            return Err(CheckpointError::InvalidArgument {
                message: format!("step prefix `{prefix}` must not contain a path separator"),
            });
        }
        Ok(())
    }

    /// Sorts matching names by step number and builds paths only for the steps the caller inspects.
    fn step_paths(
        &self,
        root: &FileSystemPath,
    ) -> Result<impl DoubleEndedIterator<Item = (u64, FileSystemPath)>, CheckpointError> {
        self.validate()?;
        let mut steps = root
            .list()?
            .into_iter()
            .filter_map(|name| self.parse_name(&name).map(|step| (step, name)))
            .collect::<Vec<_>>();
        steps.sort_unstable_by_key(|(step, _)| *step);
        Ok(steps.into_iter().map(|(step, name)| (step, root.join(name))))
    }
}

/// Checkpoint operations on the directory that a [`FileSystemPath`] identifies.
///
/// Import this trait to call the functions on any path, for example to check whether a step is ready for readers.
/// See the [module documentation](self) for how the functions recognize published and unfinished checkpoints.
pub trait CheckpointDirectory: Sized {
    /// Returns the temporary sibling directory for [`PublicationMode::AtomicRename`]. Appending
    /// [`TEMPORARY_DIRECTORY_SUFFIX`] to the last component gives both `root/7/` and `root/7` the same temporary path,
    /// `root/7.ryft-checkpoint-tmp`.
    fn temporary_path(&self) -> Self;

    /// Returns `true` if the last path component ends in [`TEMPORARY_DIRECTORY_SUFFIX`]. Only an exact match authorizes
    /// cleanup, even though new saves also reject case variants on case-insensitive storage. [`Self::temporary_paths`]
    /// also finds unfinished steps written directly to their final directories.
    fn has_temporary_suffix(&self) -> bool;

    /// Returns `true` if the writer published this checkpoint using either [publication mode](PublicationMode).
    ///
    /// A missing directory, a name ending in [`TEMPORARY_DIRECTORY_SUFFIX`] or a missing
    /// [`CHECKPOINT_METADATA_FILE_NAME`] yields `false`. Otherwise, the presence of [`COMMIT_SUCCESS_FILE_NAME`]
    /// suffices, even if loading the metadata later fails. Without that file, the metadata must parse and contain
    /// a commit timestamp. A partial metadata write therefore counts as an
    /// [unfinished save](crate::paths#publication-modes).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if the file system cannot inspect the path or read the required
    /// metadata.
    fn is_checkpoint_finalized(&self) -> Result<bool, CheckpointError>;

    /// Lists directories under this root that may remain after an interrupted save or deletion, sorted by name.
    ///
    /// The list includes every directory with the [`PublicationMode::AtomicRename`] temporary suffix, regardless of the
    /// configured prefix. It also includes unfinalized directories whose names match `step_name_format`, such as a step
    /// awaiting its [`PublicationMode::CommitFile`] marker. An active save can appear in either group.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix or [`CheckpointError::FileSystem`] if listing
    /// the root or inspecting an entry fails.
    fn temporary_paths(&self, step_name_format: &StepNameFormat) -> Result<Vec<Self>, CheckpointError>;

    /// Removes this checkpoint, including any data left by an interrupted deletion. If the path itself is a symbolic
    /// link, removes only the link. An absent checkpoint needs no cleanup. Use [`Context::delete`] when only the
    /// primary process should remove the checkpoint.
    ///
    /// For a directory, removes [`COMMIT_SUCCESS_FILE_NAME`] and [`CHECKPOINT_METADATA_FILE_NAME`] before deleting any
    /// arrays. Discovery can then skip the checkpoint even if deletion fails partway through.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the path lacks a Unicode directory name or
    /// [`CheckpointError::FileSystem`] if inspecting or removing the checkpoint fails.
    fn remove_checkpoint(&self) -> Result<(), CheckpointError>;

    /// Removes every directory that [`Self::temporary_paths`] finds under this root. Wait for writers to stop first. An
    /// active save looks like an interrupted one and cleanup could remove its data.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::temporary_paths`]. If removal fails, returns [`CheckpointError::FileSystem`] and
    /// leaves any later directories untouched.
    fn cleanup_temporary_paths(&self, step_name_format: &StepNameFormat) -> Result<(), CheckpointError>;
}

impl CheckpointDirectory for FileSystemPath {
    fn temporary_path(&self) -> Self {
        // Strip trailing separators and `.` so that the suffix is appended to the last name.
        let mut path = self
            .path()
            .components()
            .filter(|component| !matches!(component, Component::CurDir))
            .collect::<PathBuf>();
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(TEMPORARY_DIRECTORY_SUFFIX);
        path.set_file_name(name);
        Self::new(self.filesystem().clone(), path).with_context(self.context())
    }

    #[inline]
    fn has_temporary_suffix(&self) -> bool {
        self.file_name().is_some_and(|name| name.ends_with(TEMPORARY_DIRECTORY_SUFFIX))
    }

    #[inline]
    fn is_checkpoint_finalized(&self) -> Result<bool, CheckpointError> {
        match validate_finalization(self) {
            Ok(_) => Ok(true),
            Err(CheckpointError::UnfinalizedCheckpoint { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn temporary_paths(&self, step_name_format: &StepNameFormat) -> Result<Vec<Self>, CheckpointError> {
        step_name_format.validate()?;

        let mut paths = Vec::new();
        for name in self.list()? {
            let path = self.join(&name);
            let leftover = if path.has_temporary_suffix() {
                path.is_directory()?
            } else {
                step_name_format.parse_name(&name).is_some()
                    && path.is_directory()?
                    && !path.is_checkpoint_finalized()?
            };

            if leftover {
                paths.push(path);
            }
        }

        Ok(paths)
    }

    fn remove_checkpoint(&self) -> Result<(), CheckpointError> {
        checkpoint_name(self)?;
        if self.filesystem().is_symlink(self.path())? {
            return Ok(self.remove()?);
        }

        for marker in [COMMIT_SUCCESS_FILE_NAME, CHECKPOINT_METADATA_FILE_NAME] {
            let marker = self.join(marker);
            if marker.exists()? {
                marker.remove()?;
            }
        }

        // File systems without real directories have nothing left to remove when the markers were the only files.
        if self.exists()? { Ok(self.remove()?) } else { Ok(()) }
    }

    fn cleanup_temporary_paths(&self, step_name_format: &StepNameFormat) -> Result<(), CheckpointError> {
        for path in self.temporary_paths(step_name_format)? {
            path.remove()?;
        }
        Ok(())
    }
}

impl<H> Context<H> {
    /// Deletes `path` with [`CheckpointDirectory::remove_checkpoint`] only on the primary process. Every process can
    /// call this function. Other processes return immediately without checking the path or waiting for deletion.
    ///
    /// Wait for any [background loads](Self::load_async) or [saves](Self::save_async) at `path` to finish first.
    /// [`Checkpointer::delete`](crate::Checkpointer::delete) waits for its own workers automatically.
    ///
    /// # Errors
    ///
    /// On the primary process, returns [`CheckpointError::MissingCheckpoint`] if `path` does not exist,
    /// [`CheckpointError::FileSystem`] if the existence check fails, or an error from
    /// [`CheckpointDirectory::remove_checkpoint`].
    pub fn delete<P: Into<FileSystemPath>>(&self, path: P) -> Result<(), CheckpointError> {
        self.measure(CheckpointOperation::Delete, None, |operation_context| {
            self.delete_path(&path.into().with_context(operation_context))
        })
    }

    /// Removes a checkpoint on behalf of an existing deletion operation.
    pub(crate) fn delete_path(&self, path: &FileSystemPath) -> Result<(), CheckpointError> {
        if !self.multiprocessing_options().is_primary() {
            return Ok(());
        }

        if !path.exists()? {
            return Err(CheckpointError::MissingCheckpoint { message: format!("`{path}` does not exist") });
        }

        path.remove_checkpoint()
    }
}

/// Requires a Unicode directory name before saving or removing a checkpoint. Accepting a root, `.` or a trailing `..`
/// could let overwrite or cleanup remove the containing directory.
pub(crate) fn checkpoint_name(path: &FileSystemPath) -> Result<&str, CheckpointError> {
    path.file_name().ok_or_else(|| CheckpointError::InvalidArgument {
        message: format!("checkpoint path `{path}` must end in a directory name"),
    })
}

/// Resolves a listing's size hint for `path` during traversal. Only directories return [`None`].
pub(crate) fn file_size(path: &FileSystemPath, listed: Option<u64>) -> Result<Option<u64>, CheckpointError> {
    if listed.is_some() || path.is_directory()? { Ok(listed) } else { Ok(Some(path.size()?)) }
}

/// Copies a file or directory tree into a fresh destination, using its operation context for both ends. The caller
/// supplies trusted parent directories, keeps the source unchanged and removes any partial copy on failure. Reject
/// links at either root or below it and validate every child name before joining it.
pub(crate) fn copy_tree(source: &FileSystemPath, destination: &FileSystemPath) -> Result<(), CheckpointError> {
    copy_tree_until(source, destination, None, None)
}

/// Copies like [`copy_tree`] and checks the replication deadline between directory entries and between bounded
/// transfers of a large file. Adds the SHA-256 digest of each source file to `digests`, if provided, as its bytes pass
/// through the copy buffer.
pub(crate) fn copy_tree_until(
    source: &FileSystemPath,
    destination: &FileSystemPath,
    deadline: Option<Instant>,
    mut digests: Option<&mut HashMap<PathBuf, [u8; 32]>>,
) -> Result<(), CheckpointError> {
    if source.is_ancestor_of(destination)? {
        return Err(CheckpointError::InvalidArgument {
            message: format!("cannot copy `{source}` into itself at `{destination}`"),
        });
    }

    let context = destination.context();
    let check = || {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(CheckpointError::Timeout { message: format!("copy to `{destination}` exceeded its deadline") });
        }
        Ok(context.validate_not_canceled()?)
    };

    let mut pending = vec![(source.clone().with_context(context), destination.clone(), None)];
    while let Some((source, target, size)) = pending.pop() {
        check()?;

        if source.filesystem().is_symlink(source.path())? || target.filesystem().is_symlink(target.path())? {
            return Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{source}` to `{target}` through a symbolic link"),
            });
        }

        if target.exists()? {
            return Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: target.to_string(),
                message: "the destination already exists".to_string(),
            }));
        }

        let Some(size) = file_size(&source, size)? else {
            for entry in source.entries()? {
                pending.push((source.join(entry.name()), target.join(entry.name()), entry.size()));
            }
            target.create_directory()?;
            continue;
        };

        // Opening a multipart writer can reserve part of the write budget. Size the copy buffer afterward.
        let mut writer = target.writer()?;
        let length = size.min(MemoryBudget::Staging.limit(context).clamp(1, 8 << 20) as u64) as usize;

        // Charge the copy buffer to both budgets until the last chunk reaches the writer.
        let _reservation = MemoryBudget::Staging.reserve(context, length)?;

        let mut hasher = digests.as_ref().map(|_| Sha256::new());
        let mut buffer = read_buffer(&source, length)?;
        let mut offset = 0;
        while offset < size {
            check()?;
            let bytes = &mut buffer[..(size - offset).min(length as u64) as usize];
            source.read_range_into(offset, bytes)?;
            if let Some(hasher) = &mut hasher {
                hasher.update(&*bytes);
            }
            writer.write_all(bytes).map_err(|error| CheckpointError::from_stream_error(&target, error))?;
            offset += bytes.len() as u64;
        }

        writer.finish()?;
        if let (Some(digests), Some(hasher)) = (&mut digests, hasher) {
            digests.insert(source.path().to_path_buf(), hasher.finalize().into());
        }
    }

    Ok(())
}

/// Skips an unpublished step and preserves any error reading a published record.
fn read_step(step: u64, path: FileSystemPath) -> Result<Option<StepMetadata>, CheckpointError> {
    match read_finalized_checkpoint_metadata(&path) {
        Ok(metadata) => Ok(Some(StepMetadata::from_persisted_metadata(step, path, &metadata))),
        Err(CheckpointError::UnfinalizedCheckpoint { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Reads [`PersistedCheckpointMetadata`] for a published checkpoint. Reuses the record if the publication check already
/// read it to verify the commit timestamp.
pub(crate) fn read_finalized_checkpoint_metadata(
    path: &FileSystemPath,
) -> Result<PersistedCheckpointMetadata, CheckpointError> {
    match validate_finalization(path)? {
        Some(metadata) => Ok(metadata),
        None => PersistedCheckpointMetadata::read(path),
    }
}

/// Returns the parsed metadata when its timestamp proves publication. If the commit file proves publication instead,
/// returns `Ok(None)` after checking that the metadata file exists. Loading can still fail if the metadata is corrupt.
///
/// Without a commit file, malformed metadata can mean that a save stopped while writing it. Treat that case as an
/// unfinished save, but propagate storage errors so a failed read cannot trigger cleanup of a published checkpoint.
fn validate_finalization(path: &FileSystemPath) -> Result<Option<PersistedCheckpointMetadata>, CheckpointError> {
    if path.has_temporary_suffix() || !path.is_directory()? || !path.join(CHECKPOINT_METADATA_FILE_NAME).exists()? {
        return Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() });
    }

    if path.join(COMMIT_SUCCESS_FILE_NAME).exists()? {
        return Ok(None);
    }

    match PersistedCheckpointMetadata::read(path) {
        Ok(metadata) if metadata.commit_timestamp_nanoseconds().is_some() => Ok(Some(metadata)),
        Ok(_) | Err(CheckpointError::InvalidFile { .. }) => {
            Err(CheckpointError::UnfinalizedCheckpoint { path: path.to_string() })
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{LocalFileSystem, MemoryLimits, TransferContext};

    use crate::tests::RecordingFileSystem;
    use crate::{Checkpointer, CheckpointerOptions, JsonHandler, LatestN, MultiprocessingOptions, SaveOptions};

    #[cfg(feature = "object-store")]
    use crate::tests::test_object_store_root;

    use super::*;

    /// Creates a step with independently selectable publication markers. The timestamp and commit file can be present
    /// together or both absent.
    fn create_checkpoint(root: &FileSystemPath, name: &str, committed: bool, commit_file: bool) -> FileSystemPath {
        let path = root.join(name);
        path.create_directory().unwrap();
        let metadata = PersistedCheckpointMetadata::new(Default::default(), 1);
        let metadata = if committed { metadata.with_commit_timestamp_nanoseconds(2) } else { metadata };
        metadata.write(&path).unwrap();
        if commit_file {
            path.join(COMMIT_SUCCESS_FILE_NAME).write(&[]).unwrap();
        }
        path
    }

    #[test]
    fn test_publication_mode_for_filesystem() {
        assert_eq!(PublicationMode::for_filesystem(&LocalFileSystem), PublicationMode::AtomicRename);
        #[cfg(feature = "object-store")]
        assert_eq!(
            PublicationMode::for_filesystem(test_object_store_root().filesystem().as_ref()),
            PublicationMode::CommitFile,
        );
    }

    #[test]
    fn test_step_name_format_new() {
        let format = StepNameFormat::new();
        assert_eq!(format.prefix(), None);
        assert_eq!(format.fixed_length(), None);
        assert_eq!(format.render_name(42), "42");
    }

    #[test]
    fn test_step_name_format_render_name() {
        let padded = StepNameFormat::new().with_fixed_length(3);
        assert_eq!(padded.fixed_length(), Some(3));
        assert_eq!(padded.render_name(42), "042");
        assert_eq!(padded.render_name(1234), "1234");

        let prefixed = StepNameFormat::new().with_prefix("step");
        assert_eq!(prefixed.prefix(), Some("step"));
        assert_eq!(prefixed.render_name(0), "step_0");

        let format = prefixed.with_fixed_length(3);
        assert_eq!(format.render_name(7), "step_007");
        assert_eq!(format.parse_name(&format.render_name(u64::MAX)), Some(u64::MAX));
    }

    #[test]
    fn test_step_name_format_parse_name() {
        let plain = StepNameFormat::new();
        assert_eq!(plain.parse_name("42"), Some(42));
        assert_eq!(plain.parse_name("0"), Some(0));
        assert_eq!(plain.parse_name("042"), None);
        assert_eq!(plain.parse_name("+42"), None);
        assert_eq!(plain.parse_name(""), None);
        assert_eq!(plain.parse_name("metadata"), None);
        assert_eq!(plain.parse_name("42.ryft-checkpoint-tmp"), None);
        assert_eq!(plain.parse_name("99999999999999999999999"), None);

        let padded = StepNameFormat::new().with_fixed_length(3);
        assert_eq!(padded.parse_name("007"), Some(7));
        assert_eq!(padded.parse_name("1234"), Some(1234));
        assert_eq!(padded.parse_name("7"), None);
        assert_eq!(padded.parse_name("0007"), None);

        let prefixed = StepNameFormat::new().with_prefix("step").with_fixed_length(2);
        assert_eq!(prefixed.parse_name("step_05"), Some(5));
        assert_eq!(prefixed.parse_name("step05"), None);
        assert_eq!(prefixed.parse_name("05"), None);
        assert_eq!(prefixed.parse_name("other_05"), None);
        assert_eq!(prefixed.parse_name("step_"), None);
    }

    #[test]
    fn test_step_name_format_find_all() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let format = StepNameFormat::new();
        let renamed = create_checkpoint(&root, "10", true, false);
        let committed = create_checkpoint(&root, "2", false, true);

        // Only steps 2 and 10 qualify. Even valid markers cannot make a temporary name, a padded name or root metadata
        // match this format.
        create_checkpoint(&root, "3.ryft-checkpoint-tmp", true, false);
        create_checkpoint(&root, "4", false, false);
        root.join("5").create_directory().unwrap();
        create_checkpoint(&root, "007", true, true);
        create_checkpoint(&root, "metadata", true, true);
        root.join("6").write(b"").unwrap();
        assert_eq!(format.find_all(&root), Ok(vec![(2, committed), (10, renamed)]));

        let missing = root.join("missing");
        assert_eq!(format.find_all(&missing), Ok(Vec::new()));

        // Validate the prefix before attempting to list the root.
        assert_eq!(
            format.with_prefix("a/b").find_all(&missing),
            Err(CheckpointError::InvalidArgument {
                message: "step prefix `a/b` must not contain a path separator".to_string(),
            }),
        );
    }

    #[test]
    fn test_step_name_format_find_latest() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let root = FileSystemPath::new(filesystem.clone(), directory.path());
        let format = StepNameFormat::new().with_prefix("step").with_fixed_length(2);
        assert_eq!(format.find_latest(&root), Ok(None));

        // The listing sorts step_99 after step_100. Only the unfinished step and the newest finalized step need
        // metadata reads, regardless of how many older checkpoints remain.
        for step in 0..=100 {
            create_checkpoint(&root, &format.render_name(step), true, false);
        }
        let unfinished = create_checkpoint(&root, "step_101", false, false);
        create_checkpoint(&root, "step_0102", true, false);
        let latest = StepMetadata::new(100, root.join("step_100"), 1).with_commit_timestamp_nanoseconds(2);
        assert_eq!(format.find_latest(&root), Ok(Some(latest)));
        assert_eq!(filesystem.whole_read_count(), 2);
        assert_eq!(unfinished.exists(), Ok(true));

        assert_eq!(format.history(&root).unwrap().len(), 101);
        assert_eq!(filesystem.whole_read_count(), 104);
    }

    #[test]
    fn test_step_name_format_find_latest_invalid_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path()).join("run");
        let format = StepNameFormat::new();
        assert_eq!(format.find_latest(&root), Ok(None));
        assert_eq!(root.exists(), Ok(false));

        // The commit file makes the second step visible. Its invalid record must not cause a fallback to step 1.
        create_checkpoint(&root, "1", true, false);
        let broken = create_checkpoint(&root, "2", false, true).join(CHECKPOINT_METADATA_FILE_NAME);
        broken.write(b"{").unwrap();
        assert!(matches!(
            format.find_latest(&root),
            Err(CheckpointError::InvalidFile { path, .. }) if path == broken.to_string(),
        ));
    }

    #[test]
    fn test_step_name_format_find_step() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let format = StepNameFormat::new().with_prefix("run").with_fixed_length(3);
        let published = create_checkpoint(&root, "run_007", false, true);
        create_checkpoint(&root, "run_008", false, false);
        assert_eq!(format.find_step(&root, 7), Ok(Some(StepMetadata::new(7, published, 1))));
        assert_eq!(format.find_step(&root, 8), Ok(None));
        assert_eq!(format.find_step(&root, 9), Ok(None));
        assert_eq!(
            format.with_prefix("../run").find_step(&root, 7),
            Err(CheckpointError::InvalidArgument {
                message: "step prefix `../run` must not contain a path separator".to_string(),
            }),
        );
    }

    #[test]
    fn test_step_name_format_history() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
        let format = options.step_name_format();
        create_checkpoint(&root, "8", false, true);
        create_checkpoint(&root, "3", true, false);
        create_checkpoint(&root, "9", false, false);
        assert_eq!(format.find_latest(&root).unwrap().unwrap().step(), 8);
        let history = format.history(&root).unwrap();
        assert_eq!(history.iter().map(StepMetadata::step).collect::<Vec<_>>(), vec![3, 8]);

        // The first save after read-only inspection must consider every older step when pruning.
        let mut checkpointer = Checkpointer::new(&root, Context::new(JsonHandler::default()), options).unwrap();
        assert_eq!(checkpointer.checkpoints(), history);
        assert_eq!(checkpointer.save(10, &json!(10), &SaveOptions::new()), Ok(true));
        let remaining = checkpointer.options().step_name_format().history(&root).unwrap();
        assert_eq!(remaining.iter().map(StepMetadata::step).collect::<Vec<_>>(), vec![8, 10]);
        assert_eq!(checkpointer.checkpoints(), remaining);
    }

    #[test]
    fn test_checkpoint_directory_temporary_path() {
        assert_eq!(
            FileSystemPath::local("root/7").temporary_path(),
            FileSystemPath::local("root/7.ryft-checkpoint-tmp"),
        );
        assert_eq!(
            FileSystemPath::local("root/7/").temporary_path(),
            FileSystemPath::local("root/7.ryft-checkpoint-tmp"),
        );
    }

    #[test]
    fn test_checkpoint_directory_has_temporary_suffix() {
        assert!(FileSystemPath::local("root/7.ryft-checkpoint-tmp").has_temporary_suffix());
        assert!(!FileSystemPath::local("root/7.RYFT-CHECKPOINT-TMP").has_temporary_suffix());
        assert!(!FileSystemPath::local("root/7").has_temporary_suffix());
        assert!(!FileSystemPath::local("root/7.ryft-checkpoint-tmp/item").has_temporary_suffix());
    }

    #[test]
    fn test_checkpoint_directory_is_checkpoint_finalized() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());

        // A commit timestamp or a commit file suffices when the directory contains `_CHECKPOINT_METADATA`.
        assert_eq!(create_checkpoint(&root, "1", true, false).is_checkpoint_finalized(), Ok(true));
        assert_eq!(create_checkpoint(&root, "2", false, true).is_checkpoint_finalized(), Ok(true));
        assert_eq!(create_checkpoint(&root, "3", true, true).is_checkpoint_finalized(), Ok(true));

        // A save interrupted before publication, a temporary directory, and a missing path are all unfinalized.
        assert_eq!(create_checkpoint(&root, "4", false, false).is_checkpoint_finalized(), Ok(false));
        assert_eq!(create_checkpoint(&root, "5.ryft-checkpoint-tmp", true, true).is_checkpoint_finalized(), Ok(false));
        assert_eq!(root.join("6").is_checkpoint_finalized(), Ok(false));

        // Without a commit file, the reader must be able to parse the metadata to find a commit timestamp.
        root.join("7").create_directory().unwrap();
        assert_eq!(root.join("7").is_checkpoint_finalized(), Ok(false));
        root.join("7").join(CHECKPOINT_METADATA_FILE_NAME).write(b"{").unwrap();
        assert_eq!(root.join("7").is_checkpoint_finalized(), Ok(false));

        // With a commit file, the metadata file must exist but need not parse for the checkpoint to count as finalized.
        root.join("7").join(COMMIT_SUCCESS_FILE_NAME).write(b"").unwrap();
        assert_eq!(root.join("7").is_checkpoint_finalized(), Ok(true));
        root.join("7").join(CHECKPOINT_METADATA_FILE_NAME).remove().unwrap();
        assert_eq!(root.join("7").is_checkpoint_finalized(), Ok(false));
    }

    #[test]
    fn test_checkpoint_directory_temporary_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let format = StepNameFormat::new().with_prefix("step");
        create_checkpoint(&root, "step_1", true, false);
        let renaming = create_checkpoint(&root, "1.ryft-checkpoint-tmp", true, false);
        let uncommitted = create_checkpoint(&root, "step_2", false, false);
        let empty = root.join("step_10");
        empty.create_directory().unwrap();
        root.join("4.ryft-checkpoint-tmp").write(b"").unwrap();
        create_checkpoint(&root, "3", false, false);

        // Temporary suffixes apply to every prefix. Unpublished steps follow the format and sort by name.
        assert!(!uncommitted.has_temporary_suffix());
        assert_eq!(root.temporary_paths(&format), Ok(vec![renaming, empty, uncommitted]));
    }

    #[test]
    fn test_checkpoint_directory_remove_checkpoint() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        for (name, committed, commit_file) in [("1", true, false), ("2", false, true), ("3", true, true)] {
            let checkpoint = create_checkpoint(&root, name, committed, commit_file);
            checkpoint.join("arrays").write(b"data").unwrap();
            assert_eq!(checkpoint.remove_checkpoint(), Ok(()));
            assert_eq!(checkpoint.exists(), Ok(false));
        }

        // Retrying after an interruption must remove the data even if the first attempt removed both markers.
        root.join("4").create_directory().unwrap();
        root.join("4").join("arrays").write(b"data").unwrap();
        assert_eq!(root.join("4").remove_checkpoint(), Ok(()));
        assert_eq!(root.list(), Ok(Vec::new()));
        assert_eq!(root.join("4").remove_checkpoint(), Ok(()));

        let parent = root.join("missing/..");
        assert_eq!(
            parent.remove_checkpoint(),
            Err(CheckpointError::InvalidArgument {
                message: format!("checkpoint path `{parent}` must end in a directory name"),
            }),
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_checkpoint_directory_remove_checkpoint_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let target = create_checkpoint(&root, "1", false, true);
        symlink(target.path(), root.join("latest").path()).unwrap();

        // A trailing separator must not cause removal to follow the link and strip the target's markers.
        assert_eq!(root.join("latest/").remove_checkpoint(), Ok(()));
        assert_eq!(root.list(), Ok(vec!["1".to_string()]));
        assert_eq!(target.is_checkpoint_finalized(), Ok(true));
    }

    #[test]
    fn test_checkpoint_directory_cleanup_temporary_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let format = StepNameFormat::new();
        let finalized = create_checkpoint(&root, "1", false, true);
        create_checkpoint(&root, "2.ryft-checkpoint-tmp", true, false);
        create_checkpoint(&root, "3", false, false);

        assert_eq!(root.cleanup_temporary_paths(&format), Ok(()));
        assert_eq!(root.temporary_paths(&format), Ok(Vec::new()));
        assert_eq!(root.list(), Ok(vec!["1".to_string()]));
        assert_eq!(finalized.is_directory(), Ok(true));
    }

    #[test]
    fn test_checkpoint_directory_cleanup_temporary_paths_unreadable_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let metadata = root.join("2").join(CHECKPOINT_METADATA_FILE_NAME);
        metadata.create_directory().unwrap();

        // An I/O failure cannot establish that a checkpoint was abandoned.
        assert!(matches!(
            root.cleanup_temporary_paths(&StepNameFormat::new()),
            Err(CheckpointError::FileSystem(FileSystemError::Io { path, .. })) if path == metadata.to_string(),
        ));
        assert_eq!(metadata.exists(), Ok(true));
    }

    #[test]
    fn test_context_delete() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::from(directory.path());
        let checkpoint = create_checkpoint(&root, "1", true, false);
        checkpoint.join("state").create_directory().unwrap();

        // A secondary process can call delete before the primary without affecting discovery.
        let secondary =
            Context::without_handler().with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert_eq!(secondary.delete(&checkpoint), Ok(()));
        assert_eq!(checkpoint.is_checkpoint_finalized(), Ok(true));

        assert_eq!(Context::without_handler().delete(&checkpoint), Ok(()));
        assert_eq!(checkpoint.exists(), Ok(false));
        assert_eq!(
            Context::without_handler().delete(&checkpoint),
            Err(CheckpointError::MissingCheckpoint { message: format!("`{checkpoint}` does not exist") }),
        );
    }
    #[test]
    fn test_checkpoint_name() {
        assert_eq!(checkpoint_name(&FileSystemPath::local("root/7/")), Ok("7"));
        assert_eq!(
            checkpoint_name(&FileSystemPath::local("root/..")),
            Err(CheckpointError::InvalidArgument {
                message: "checkpoint path `root/..` must end in a directory name".to_string(),
            }),
        );
    }

    #[test]
    fn test_copy_tree() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = FileSystemPath::new(filesystem.clone(), directory.path().join("source"));
        source.join("nested").create_directory().unwrap();
        let path = source.join("nested/data");
        path.write(b"abcdefg").unwrap();
        source.join("empty").write(b"").unwrap();

        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(3).with_write_bytes(4));
        let target = FileSystemPath::local(directory.path().join("target")).with_context(&context);
        assert_eq!(copy_tree(&source, &target), Ok(()));
        assert_eq!(target.join("empty").read(), Ok(Vec::new()));
        assert_eq!(target.join("nested/data").read(), Ok(b"abcdefg".to_vec()));
        assert_eq!(filesystem.whole_read_count(), 0);
        let file = path.path().to_path_buf();
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 0..3), (file.clone(), 3..6), (file, 6..7)]);
        assert_eq!(MemoryBudget::Staging.limit(&context), 3);

        let copy = target.join("single");
        assert_eq!(copy_tree(&path, &copy), Ok(()));
        assert_eq!(
            copy_tree(&source.join("empty"), &copy),
            Err(CheckpointError::FileSystem(FileSystemError::Io {
                path: copy.to_string(),
                message: "the destination already exists".to_string(),
            })),
        );
        assert_eq!(copy.read(), Ok(b"abcdefg".to_vec()));
        assert_eq!(path.read(), Ok(b"abcdefg".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn test_copy_tree_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let source = root.join("source");
        let target = root.join("target");
        let outside = root.join("outside");
        source.create_directory().unwrap();
        outside.write(b"original").unwrap();
        symlink(outside.path(), source.join("link").path()).unwrap();

        assert_eq!(
            copy_tree(&source, &target),
            Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{source}/link` to `{target}/link` through a symbolic link"),
            }),
        );
        assert_eq!(target.list(), Ok(Vec::new()));
        assert_eq!(
            copy_tree(&outside, &source.join("link")),
            Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{outside}` to `{source}/link` through a symbolic link"),
            }),
        );
        assert_eq!(outside.read(), Ok(b"original".to_vec()));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_copy_tree_object_store() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let source = root.join("source");
        source.write(b"abcdefg").unwrap();

        // The multipart writer and the copy buffer each use two of the available bytes.
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(4));
        let target = test_object_store_root().with_context(&context).join("copy");
        assert_eq!(copy_tree(&source, &target), Ok(()));
        assert_eq!(MemoryBudget::Write.limit(&context), 4);
        let restored = root.join("restored");
        assert_eq!(copy_tree(&target, &restored), Ok(()));
        assert_eq!(restored.read(), Ok(b"abcdefg".to_vec()));
    }

    #[test]
    fn test_copy_tree_until() {
        let directory = tempfile::tempdir().unwrap();
        let source = FileSystemPath::local(directory.path().join("source"));
        let destination = FileSystemPath::local(directory.path().join("destination"));
        source.write(b"snapshot").unwrap();

        assert_eq!(
            copy_tree_until(&source, &destination, Some(Instant::now()), None),
            Err(CheckpointError::Timeout { message: format!("copy to `{destination}` exceeded its deadline") }),
        );
        assert_eq!(destination.exists(), Ok(false));
    }

    #[test]
    fn test_read_finalized_checkpoint_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let timestamp = create_checkpoint(&root, "1", true, false);
        let marker = create_checkpoint(&root, "2", false, true);
        let staging = create_checkpoint(&root, "3", false, false);
        assert_eq!(read_finalized_checkpoint_metadata(&timestamp).unwrap().commit_timestamp_nanoseconds(), Some(2));
        assert_eq!(read_finalized_checkpoint_metadata(&marker).unwrap().commit_timestamp_nanoseconds(), None);
        assert_eq!(
            read_finalized_checkpoint_metadata(&staging),
            Err(CheckpointError::UnfinalizedCheckpoint { path: staging.to_string() }),
        );
    }
}
