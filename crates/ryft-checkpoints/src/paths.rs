//! Step directory names, checkpoint finalization, and deletion.
//!
//! The checkpoints of a training run live in one root directory that holds one directory per saved step. A
//! [`StepNameFormat`] names these directories (e.g., `42`, `00000042`, or `checkpoint_42`) and recovers the step from a
//! name, accepting only names that it would build itself, so that other entries of the root directory (e.g., the root
//! metadata directory) are never mistaken for steps.
//!
//! # Atomicity
//!
//! The [`Atomicity`] mode determines when a new checkpoint becomes visible to readers.
//!
//!   - [`Atomicity::Rename`] writes a temporary sibling directory whose name ends in [`TEMPORARY_DIRECTORY_SUFFIX`]
//!     (see [`temporary_path`]). After writing [`StepMetadata`] with a commit timestamp, the writer renames the
//!     directory to its final name in one step. This is the default on file systems with atomic renames (e.g., local
//!     disks).
//!   - [`Atomicity::CommitFile`] writes directly into the final directory. The writer stores step metadata without a
//!     commit timestamp and creates the empty [`COMMIT_SUCCESS_FILE`] last. This is the default on file systems without
//!     atomic renames (e.g., object stores).
//!
//! [`is_checkpoint_finalized`] recognizes both modes independently of the current configuration. It requires a
//! directory without the temporary suffix, a step metadata file, and either a commit file or a commit timestamp.
//! Omitting the timestamp in commit file mode is essential. Otherwise a save interrupted just before writing the commit
//! file would look like a completed rename.
//!
//! Interrupted saves can leave temporary directories or unfinalized step directories. [`temporary_paths`] lists both
//! kinds and [`cleanup_temporary_paths`] removes them. [`delete`] and [`remove_checkpoint`] remove the markers of
//! finalization before deleting the data, so readers can recognize an interrupted deletion.

use std::path::{Component, Path, PathBuf};

use crate::metadata::STEP_METADATA_FILE_NAME;
use crate::{CheckpointError, CheckpointPath, Context, FileSystem, ParameterHandler, StepMetadata};

// TODO(eaplatanios): Review this module.

/// Suffix that is appended to the final name of a checkpoint directory to name the temporary directory that the
/// checkpoint is written into in [`Atomicity::Rename`] mode before it is finalized.
pub const TEMPORARY_DIRECTORY_SUFFIX: &str = ".ryft-checkpoint-tmp";

/// Name of the empty file whose presence marks a checkpoint that was saved in [`Atomicity::CommitFile`] mode as
/// finalized.
pub const COMMIT_SUCCESS_FILE: &str = "commit_success.txt";

/// Way in which saving makes a checkpoint visible only once it is complete. Refer to the
/// [module documentation](self#atomicity) for both modes and what each treats as finalized.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Atomicity {
    /// Write to a temporary sibling directory and rename it to its final name.
    Rename,

    /// Write to the final directory and create the empty [`COMMIT_SUCCESS_FILE`] last.
    CommitFile,
}

impl Atomicity {
    /// Returns the default mode for `filesystem`, which is [`Atomicity::Rename`] when it renames atomically and
    /// [`Atomicity::CommitFile`] otherwise.
    #[inline]
    pub fn for_filesystem(filesystem: &dyn FileSystem) -> Self {
        if filesystem.supports_atomic_rename() { Self::Rename } else { Self::CommitFile }
    }
}

/// Format of the names of step directories, which is `<prefix>_<step>` when there is a prefix and `<step>` otherwise,
/// where `<step>` is the decimal step number, padded with leading zeros to the fixed length when there is one. Steps
/// whose decimal representation is longer than the fixed length are not truncated.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StepNameFormat {
    /// Prefix of every step name, which is separated from the step number by an underscore.
    prefix: Option<String>,

    /// Number of digits that step numbers are padded to with leading zeros.
    fixed_length: Option<usize>,
}

impl StepNameFormat {
    /// Creates a new [`StepNameFormat`] without prefix and without padding, which names step 42 `42`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns this format with the provided prefix (e.g., `checkpoint` names step 42 `checkpoint_42`). A prefix must
    /// keep the step directory directly under the root. The checkpointer checks this before creating its root.
    #[inline]
    pub fn with_prefix<P: Into<String>>(mut self, prefix: P) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// Returns this format with step numbers padded to `fixed_length` digits with leading zeros (e.g., `8` names step
    /// 42 `00000042`).
    #[inline]
    pub fn with_fixed_length(mut self, fixed_length: usize) -> Self {
        self.fixed_length = Some(fixed_length);
        self
    }

    /// Returns the prefix of every step name, if any.
    #[inline]
    pub fn prefix(&self) -> Option<&str> {
        self.prefix.as_deref()
    }

    /// Returns the number of digits that step numbers are padded to, if any.
    #[inline]
    pub fn fixed_length(&self) -> Option<usize> {
        self.fixed_length
    }

    /// Returns the name of the directory of `step`.
    pub fn build_name(&self, step: u64) -> String {
        let step = format!("{step:0width$}", width = self.fixed_length.unwrap_or(0));
        match &self.prefix {
            Some(prefix) => format!("{prefix}_{step}"),
            None => step,
        }
    }

    /// Returns the step whose directory is named `name`, or [`None`] if `name` is not exactly the name that
    /// [`Self::build_name`] builds for some step (e.g., because it has a different prefix, padding, or suffix).
    pub fn parse_name(&self, name: &str) -> Option<u64> {
        let digits = match &self.prefix {
            Some(prefix) => name.strip_prefix(prefix.as_str())?.strip_prefix('_')?,
            None => name,
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let step = digits.parse::<u64>().ok()?;
        (self.build_name(step) == name).then_some(step)
    }

    /// Returns the step and path of every finalized checkpoint in `root`, sorted by step. Entries whose names this
    /// format does not parse, temporary directories, and directories that are not finalized are skipped. A missing root
    /// holds no checkpoints on file systems without real directories.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix and [`CheckpointError::Io`] if `root` cannot
    /// be listed or an entry cannot be inspected.
    pub fn find_all(&self, root: &CheckpointPath) -> Result<Vec<(u64, CheckpointPath)>, CheckpointError> {
        let mut steps = Vec::new();
        for (step, path) in self.step_paths(root)? {
            if is_checkpoint_finalized(&path)? {
                steps.push((step, path));
            }
        }
        Ok(steps)
    }

    /// Validates that the prefix keeps each step in one child directory of the root.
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

    /// Lists candidates in step order, leaving the caller to check for publication.
    pub(crate) fn step_paths(&self, root: &CheckpointPath) -> Result<Vec<(u64, CheckpointPath)>, CheckpointError> {
        self.validate()?;
        let mut steps = root
            .list()?
            .into_iter()
            .filter_map(|name| self.parse_name(&name).map(|step| (step, root.join(name))))
            .collect::<Vec<_>>();
        steps.sort_unstable_by_key(|(step, _)| *step);
        Ok(steps)
    }
}

/// Returns the path of the temporary directory that the checkpoint whose final directory is `final_path` is written
/// into in [`Atomicity::Rename`] mode, which is the sibling of `final_path` whose name ends with
/// [`TEMPORARY_DIRECTORY_SUFFIX`].
pub fn temporary_path(final_path: &CheckpointPath) -> CheckpointPath {
    // Strip trailing separators and `.` so that the suffix is appended to the last name.
    let mut path = final_path
        .path()
        .components()
        .filter(|component| !matches!(component, Component::CurDir))
        .collect::<PathBuf>();
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(TEMPORARY_DIRECTORY_SUFFIX);
    path.set_file_name(name);
    CheckpointPath::new(final_path.filesystem().clone(), path)
}

/// Returns `true` if the name of `path` ends with [`TEMPORARY_DIRECTORY_SUFFIX`].
pub fn is_temporary_path(path: &CheckpointPath) -> bool {
    path.file_name().is_some_and(|name| name.ends_with(TEMPORARY_DIRECTORY_SUFFIX))
}

/// Returns `true` if `path` is a finalized checkpoint, which is a directory whose name does not end with
/// [`TEMPORARY_DIRECTORY_SUFFIX`], which contains the [`STEP_METADATA_FILE_NAME`] file, and which either contains the
/// [`COMMIT_SUCCESS_FILE`] or has step metadata that records a commit timestamp. This holds for checkpoints of both
/// [`Atomicity`] modes, as the [module documentation](self#atomicity) explains. Step metadata that is not valid (e.g.,
/// because a save was interrupted while writing it) makes a directory without a commit file unfinalized.
///
/// # Errors
///
/// Returns [`CheckpointError::Io`] if the file system cannot be queried.
pub fn is_checkpoint_finalized(path: &CheckpointPath) -> Result<bool, CheckpointError> {
    match validate_finalization(path) {
        Ok(_) => Ok(true),
        Err(CheckpointError::UnfinalizedCheckpoint { .. }) => Ok(false),
        Err(error) => Err(error),
    }
}

/// Removes the checkpoint at `path`. For a symbolic link this removes only the link. Otherwise it first removes
/// [`COMMIT_SUCCESS_FILE`] and [`STEP_METADATA_FILE_NAME`], so that discovery skips a checkpoint whose deletion was
/// interrupted after some of its arrays were removed.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] if the path has no directory name and [`CheckpointError::Io`] if the
/// checkpoint cannot be removed.
pub fn remove_checkpoint(path: &CheckpointPath) -> Result<(), CheckpointError> {
    checkpoint_name(path)?;
    if path.filesystem().is_symlink(path.path())? {
        return path.remove();
    }

    for marker in [COMMIT_SUCCESS_FILE, STEP_METADATA_FILE_NAME] {
        let marker = path.join(marker);
        if marker.exists()? {
            marker.remove()?;
        }
    }

    // File systems without real directories have nothing left to remove when the markers were the only files.
    if path.exists()? { path.remove() } else { Ok(()) }
}

/// Deletes the checkpoint at `path` with [`remove_checkpoint`]. Only the primary process of `context` removes it. All
/// other processes return immediately, so every process participating in a save can call this function.
///
/// # Errors
///
/// Returns [`CheckpointError::MissingCheckpoint`] if `path` does not exist, and the errors of [`remove_checkpoint`].
pub fn delete<P: Into<CheckpointPath>, H: ParameterHandler>(
    path: P,
    context: &Context<H>,
) -> Result<(), CheckpointError> {
    if !context.multiprocessing_options().is_primary() {
        return Ok(());
    }
    let path = path.into();
    if !path.exists()? {
        return Err(CheckpointError::MissingCheckpoint { message: format!("`{path}` does not exist") });
    }
    remove_checkpoint(&path)
}

/// Returns the paths of everything in `root` that interrupted saves left behind, sorted, which are the temporary
/// directories of [`Atomicity::Rename`] mode and the directories whose names `step_name_format` parses but which are
/// not finalized checkpoints (e.g., those of [`Atomicity::CommitFile`] mode without a commit file).
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix and [`CheckpointError::Io`] if `root` cannot be
/// listed or an entry cannot be inspected.
pub fn temporary_paths(
    root: &CheckpointPath,
    step_name_format: &StepNameFormat,
) -> Result<Vec<CheckpointPath>, CheckpointError> {
    step_name_format.validate()?;
    let mut paths = Vec::new();
    for name in root.list()? {
        let path = root.join(&name);
        let leftover = if is_temporary_path(&path) {
            path.is_directory()?
        } else {
            step_name_format.parse_name(&name).is_some() && path.is_directory()? && !is_checkpoint_finalized(&path)?
        };
        if leftover {
            paths.push(path);
        }
    }
    Ok(paths)
}

/// Removes everything in `root` that [`temporary_paths`] lists.
///
/// # Errors
///
/// Returns the errors of [`temporary_paths`], and [`CheckpointError::Io`] if a directory cannot be removed.
pub fn cleanup_temporary_paths(
    root: &CheckpointPath,
    step_name_format: &StepNameFormat,
) -> Result<(), CheckpointError> {
    for path in temporary_paths(root, step_name_format)? {
        path.remove()?;
    }
    Ok(())
}

/// Requires a named checkpoint before creating or removing files. A root, `.` or trailing `..` can otherwise make
/// overwrite or cleanup remove the containing directory.
pub(crate) fn checkpoint_name(path: &CheckpointPath) -> Result<&str, CheckpointError> {
    path.file_name().ok_or_else(|| CheckpointError::InvalidArgument {
        message: format!("checkpoint path `{path}` must end in a directory name"),
    })
}

/// Returns whether `name` identifies exactly one normal child on local and object storage.
pub(crate) fn is_child_name(name: &str) -> bool {
    !name.contains(['/', '\\', '\0']) && matches!(Path::new(name).components().next(), Some(Component::Normal(_)))
}

/// Reads a published step. A rename already required reading the metadata to check its commit timestamp.
pub(crate) fn read_step_metadata(path: &CheckpointPath) -> Result<StepMetadata, CheckpointError> {
    match validate_finalization(path)? {
        Some(metadata) => Ok(metadata),
        None => StepMetadata::read(path),
    }
}

/// Checks publication and returns any metadata read in the process. A commit file alone confirms publication even if
/// the metadata later proves unreadable. Without it a partial metadata write must be treated as an unfinished save.
fn validate_finalization(path: &CheckpointPath) -> Result<Option<StepMetadata>, CheckpointError> {
    let unfinalized = || CheckpointError::UnfinalizedCheckpoint { path: path.to_string() };
    if is_temporary_path(path) || !path.is_directory()? || !path.join(STEP_METADATA_FILE_NAME).exists()? {
        return Err(unfinalized());
    }
    if path.join(COMMIT_SUCCESS_FILE).exists()? {
        return Ok(None);
    }

    match StepMetadata::read(path) {
        Ok(metadata) if metadata.commit_timestamp_nanoseconds().is_some() => Ok(Some(metadata)),
        Ok(_) | Err(CheckpointError::InvalidFile { .. }) => Err(unfinalized()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::contexts::tests::test_context;
    use crate::{LocalFileSystem, MultiprocessingOptions};

    use super::*;

    /// Creates a directory named `name` in `root` with step metadata that records a commit timestamp if `committed` is
    /// `true`, and with the commit file if `commit_file` is `true`.
    fn create_checkpoint(root: &CheckpointPath, name: &str, committed: bool, commit_file: bool) -> CheckpointPath {
        let path = root.join(name);
        path.create_directory().unwrap();
        let metadata = StepMetadata::new(Default::default(), 1);
        let metadata = if committed { metadata.with_commit_timestamp_nanoseconds(2) } else { metadata };
        metadata.write(&path).unwrap();
        if commit_file {
            path.join(COMMIT_SUCCESS_FILE).write(&[]).unwrap();
        }
        path
    }

    #[test]
    fn test_atomicity_for_filesystem() {
        assert_eq!(Atomicity::for_filesystem(&LocalFileSystem), Atomicity::Rename);
    }

    #[test]
    fn test_step_name_format_build_name() {
        assert_eq!(StepNameFormat::new().build_name(42), "42");
        assert_eq!(StepNameFormat::new().with_fixed_length(5).build_name(42), "00042");
        assert_eq!(StepNameFormat::new().with_fixed_length(2).build_name(1234), "1234");
        assert_eq!(StepNameFormat::new().with_prefix("checkpoint").build_name(0), "checkpoint_0");
        assert_eq!(StepNameFormat::new().with_prefix("step").with_fixed_length(3).build_name(7), "step_007");
        assert_eq!(StepNameFormat::new().with_prefix("step").prefix(), Some("step"));
        assert_eq!(StepNameFormat::new().with_fixed_length(3).fixed_length(), Some(3));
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
        let root = CheckpointPath::from(directory.path());
        let format = StepNameFormat::new();
        let renamed = create_checkpoint(&root, "10", true, false);
        let committed = create_checkpoint(&root, "2", false, true);

        // Temporary, unfinalized, unparsable, and root metadata directories are skipped, as are plain files.
        create_checkpoint(&root, "3.ryft-checkpoint-tmp", true, false);
        create_checkpoint(&root, "4", false, false);
        root.join("5").create_directory().unwrap();
        create_checkpoint(&root, "007", true, true);
        create_checkpoint(&root, "metadata", true, true);
        root.join("6").write(b"").unwrap();
        assert_eq!(format.find_all(&root), Ok(vec![(2, committed), (10, renamed)]));

        let missing = root.join("missing");
        assert!(matches!(
            format.find_all(&missing),
            Err(CheckpointError::Io { path, .. }) if path == missing.to_string(),
        ));
    }

    #[test]
    fn test_temporary_path() {
        assert_eq!(
            temporary_path(&CheckpointPath::local("root/7")),
            CheckpointPath::local("root/7.ryft-checkpoint-tmp"),
        );
        assert_eq!(
            temporary_path(&CheckpointPath::local("root/7/")),
            CheckpointPath::local("root/7.ryft-checkpoint-tmp"),
        );
    }

    #[test]
    fn test_is_temporary_path() {
        assert!(is_temporary_path(&CheckpointPath::local("root/7.ryft-checkpoint-tmp")));
        assert!(!is_temporary_path(&CheckpointPath::local("root/7")));
        assert!(!is_temporary_path(&CheckpointPath::local("root/7.ryft-checkpoint-tmp/item")));
    }

    #[test]
    fn test_is_checkpoint_finalized() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());

        // A commit timestamp or a commit file suffices when the directory contains step metadata.
        assert_eq!(is_checkpoint_finalized(&create_checkpoint(&root, "1", true, false)), Ok(true));
        assert_eq!(is_checkpoint_finalized(&create_checkpoint(&root, "2", false, true)), Ok(true));
        assert_eq!(is_checkpoint_finalized(&create_checkpoint(&root, "3", true, true)), Ok(true));

        // A save interrupted before publication, a temporary directory, and a missing path are all unfinalized.
        assert_eq!(is_checkpoint_finalized(&create_checkpoint(&root, "4", false, false)), Ok(false));
        assert_eq!(is_checkpoint_finalized(&create_checkpoint(&root, "5.ryft-checkpoint-tmp", true, true)), Ok(false));
        assert_eq!(is_checkpoint_finalized(&root.join("6")), Ok(false));

        // Without a commit file, the reader must be able to parse the metadata to find a commit timestamp.
        root.join("7").create_directory().unwrap();
        assert_eq!(is_checkpoint_finalized(&root.join("7")), Ok(false));
        root.join("7").join(STEP_METADATA_FILE_NAME).write(b"{").unwrap();
        assert_eq!(is_checkpoint_finalized(&root.join("7")), Ok(false));

        // With a commit file, the metadata file must exist but need not parse for the checkpoint to count as finalized.
        root.join("7").join(COMMIT_SUCCESS_FILE).write(b"").unwrap();
        assert_eq!(is_checkpoint_finalized(&root.join("7")), Ok(true));
    }

    #[test]
    fn test_remove_checkpoint() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());
        for (name, committed, commit_file) in [("1", true, false), ("2", false, true), ("3", true, true)] {
            let checkpoint = create_checkpoint(&root, name, committed, commit_file);
            checkpoint.join("arrays").write(b"data").unwrap();
            assert_eq!(remove_checkpoint(&checkpoint), Ok(()));
            assert_eq!(checkpoint.exists(), Ok(false));
        }

        // A directory that lost its markers already (e.g., in a removal that was interrupted) is removed as well.
        root.join("4").create_directory().unwrap();
        root.join("4").join("arrays").write(b"data").unwrap();
        assert_eq!(remove_checkpoint(&root.join("4")), Ok(()));
        assert_eq!(root.list(), Ok(Vec::new()));

        let parent = root.join("missing/..");
        assert_eq!(
            remove_checkpoint(&parent),
            Err(CheckpointError::InvalidArgument {
                message: format!("checkpoint path `{parent}` must end in a directory name"),
            }),
        );
    }

    #[test]
    fn test_delete() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());
        let checkpoint = create_checkpoint(&root, "1", true, false);
        checkpoint.join("state").create_directory().unwrap();

        // Processes other than the primary one leave the checkpoint to the primary process.
        let secondary = test_context().with_multiprocessing_options(MultiprocessingOptions::new(1, 2).unwrap());
        assert_eq!(delete(checkpoint.clone(), &secondary), Ok(()));
        assert_eq!(is_checkpoint_finalized(&checkpoint), Ok(true));

        assert_eq!(delete(checkpoint.clone(), &test_context()), Ok(()));
        assert_eq!(checkpoint.exists(), Ok(false));
        assert_eq!(
            delete(checkpoint.clone(), &test_context()),
            Err(CheckpointError::MissingCheckpoint { message: format!("`{checkpoint}` does not exist") }),
        );
    }

    #[test]
    fn test_temporary_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());
        let format = StepNameFormat::new();
        create_checkpoint(&root, "1", true, false);
        let renaming = create_checkpoint(&root, "1.ryft-checkpoint-tmp", true, false);
        let uncommitted = create_checkpoint(&root, "2", false, false);
        let empty = root.join("3");
        empty.create_directory().unwrap();
        root.join("4.ryft-checkpoint-tmp").write(b"").unwrap();
        create_checkpoint(&root, "metadata", false, false);

        assert_eq!(temporary_paths(&root, &format), Ok(vec![renaming, uncommitted, empty]));
    }

    #[test]
    fn test_cleanup_temporary_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::from(directory.path());
        let format = StepNameFormat::new();
        let finalized = create_checkpoint(&root, "1", false, true);
        create_checkpoint(&root, "2.ryft-checkpoint-tmp", true, false);
        create_checkpoint(&root, "3", false, false);

        assert_eq!(cleanup_temporary_paths(&root, &format), Ok(()));
        assert_eq!(temporary_paths(&root, &format), Ok(Vec::new()));
        assert_eq!(root.list(), Ok(vec!["1".to_string()]));
        assert_eq!(finalized.is_directory(), Ok(true));
    }
}
