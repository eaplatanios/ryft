//! A training run stores each saved step in its own directory. To find published checkpoints, call
//! [`StepNameFormat::find_all`] on the run's root. It checks both the directory name and whether the writer finished
//! publishing the checkpoint.
//!
//! For example, if [`StepNameFormat`] names step 42 `checkpoint_42`, discovery skips `42`, `checkpoint_042` and the
//! root metadata directory. Even a directory named `checkpoint_42` can be incomplete. The writer may still be saving
//! arrays.
//!
//! # Atomicity
//!
//! [`Atomicity`] determines how the writer publishes the checkpoint. The default depends on the file system.
//!
//! With [`Atomicity::Rename`], the writer asks [`temporary_path`] for a sibling directory whose name ends in
//! [`TEMPORARY_DIRECTORY_SUFFIX`]. It saves the data there, writes [`StepMetadata`] with a commit timestamp and renames
//! the directory to `checkpoint_42` in one step. This is the default on local disks.
//!
//! With [`Atomicity::CommitFile`], the writer saves directly into `checkpoint_42`, writes the metadata without a commit
//! timestamp and creates the empty [`COMMIT_SUCCESS_FILE`] last. This is the default on object stores, where moving a
//! directory requires copying and deleting individual objects.
//!
//! [`is_checkpoint_finalized`] recognizes both modes regardless of the current configuration. Readers skip temporary
//! names and require step metadata plus either a commit file or a commit timestamp. If the writer recorded a timestamp
//! in commit file mode, a crash just before creating the file would leave a directory that looked like a completed
//! rename.
//!
//! # Interrupted Saves and Deletions
//!
//! After writers stop, use [`temporary_paths`] to inspect unfinished saves and [`cleanup_temporary_paths`] to remove
//! them. When deleting a checkpoint, [`delete`] and [`remove_checkpoint`] remove the markers of publication before the
//! data. If deletion stops partway through the arrays, discovery will skip the incomplete checkpoint.

use std::path::{Component, Path, PathBuf};

use crate::metadata::STEP_METADATA_FILE_NAME;
use crate::{CheckpointError, CheckpointPath, Context, FileSystem, ParameterHandler, StepMetadata};

// TODO(eaplatanios): Review this module.

/// Suffix that [`Atomicity::Rename`] appends to the final directory name while writing a checkpoint.
pub const TEMPORARY_DIRECTORY_SUFFIX: &str = ".ryft-checkpoint-tmp";

/// Name of the empty file that publishes a checkpoint in [`Atomicity::CommitFile`] mode.
pub const COMMIT_SUCCESS_FILE: &str = "commit_success.txt";

/// How a writer signals that a new checkpoint is ready for readers.
///
/// [Publication](self#atomicity) applies to the new checkpoint only. When overwriting,
/// [`save_checkpointables`](crate::save_checkpointables) removes the previous checkpoint before writing the
/// replacement. A failed save can leave neither version available.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Atomicity {
    /// Write to a temporary sibling directory and rename it to its final name.
    Rename,

    /// Write to the final directory and create the empty [`COMMIT_SUCCESS_FILE`] last.
    CommitFile,
}

impl Atomicity {
    /// Chooses [`Atomicity::Rename`] if [`FileSystem::supports_atomic_rename`] returns `true` and
    /// [`Atomicity::CommitFile`] otherwise.
    #[inline]
    pub fn for_filesystem(filesystem: &dyn FileSystem) -> Self {
        if filesystem.supports_atomic_rename() { Self::Rename } else { Self::CommitFile }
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
    #[inline]
    pub fn with_prefix<P: Into<String>>(mut self, prefix: P) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// Pads the step number with leading zeros to at least `fixed_length` digits. A length of 8 turns `42` into
    /// `00000042`.
    #[inline]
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
    pub fn build_name(&self, step: u64) -> String {
        let step = format!("{step:0width$}", width = self.fixed_length.unwrap_or(0));
        match &self.prefix {
            Some(prefix) => format!("{prefix}_{step}"),
            None => step,
        }
    }

    /// Returns the step number only if [`Self::build_name`] would produce exactly `name`. A different prefix, padding
    /// or suffix yields [`None`], as does a number outside the `u64` range.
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

    /// Returns finalized checkpoints in `root` as pairs of step numbers and paths, sorted by increasing step number.
    ///
    /// Discovery skips names that [`Self::parse_name`] rejects and paths for which [`is_checkpoint_finalized`] returns
    /// `false`. A missing local root causes a listing error. On an object store, a root with no objects below it yields
    /// no checkpoints.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix or [`CheckpointError::Io`] if listing the
    /// root or inspecting an entry fails.
    pub fn find_all(&self, root: &CheckpointPath) -> Result<Vec<(u64, CheckpointPath)>, CheckpointError> {
        let mut steps = Vec::new();
        for (step, path) in self.step_paths(root)? {
            if is_checkpoint_finalized(&path)? {
                steps.push((step, path));
            }
        }
        Ok(steps)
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

    /// Lists matching names in numeric order. Callers still need to check whether each path is a published directory.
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

/// Appends [`TEMPORARY_DIRECTORY_SUFFIX`] to the last name of `final_path` for [`Atomicity::Rename`]. For example,
/// `root/7/` and `root/7` both use the sibling `root/7.ryft-checkpoint-tmp`.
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

/// Checks only the last component of `path` for [`TEMPORARY_DIRECTORY_SUFFIX`]. A file inside a temporary directory can
/// have an ordinary name.
pub fn is_temporary_path(path: &CheckpointPath) -> bool {
    path.file_name().is_some_and(|name| name.ends_with(TEMPORARY_DIRECTORY_SUFFIX))
}

/// Returns `true` if `path` shows that the writer published a checkpoint in either [`Atomicity`] mode.
///
/// A missing directory, a name ending in [`TEMPORARY_DIRECTORY_SUFFIX`] or a missing [`STEP_METADATA_FILE_NAME`] yields
/// `false`. Otherwise the presence of [`COMMIT_SUCCESS_FILE`] suffices, even if loading the metadata later fails.
/// Without that file, the metadata must parse and contain a commit timestamp. A partial metadata write therefore counts
/// as an [unfinished save](self#atomicity).
///
/// # Errors
///
/// Returns [`CheckpointError::Io`] if the file system cannot inspect the path or read the required metadata.
pub fn is_checkpoint_finalized(path: &CheckpointPath) -> Result<bool, CheckpointError> {
    match validate_finalization(path) {
        Ok(_) => Ok(true),
        Err(CheckpointError::UnfinalizedCheckpoint { .. }) => Ok(false),
        Err(error) => Err(error),
    }
}

/// Removes the checkpoint at `path`, including any remaining data from an interrupted deletion. If `path` itself is a
/// symbolic link, removes only the link. An already absent checkpoint needs no cleanup.
///
/// For a directory, removes [`COMMIT_SUCCESS_FILE`] and [`STEP_METADATA_FILE_NAME`] before deleting any arrays.
/// Discovery can then skip the checkpoint even if deletion fails partway through.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] if the path lacks a Unicode directory name or [`CheckpointError::Io`]
/// if inspecting or removing the checkpoint fails.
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

/// Deletes `path` with [`remove_checkpoint`] only on the primary process of `context`. Every process can call this
/// function. Other processes return immediately without checking the path or waiting for deletion.
///
/// # Errors
///
/// On the primary process, returns [`CheckpointError::MissingCheckpoint`] if `path` does not exist,
/// [`CheckpointError::Io`] if the existence check fails, or an error from [`remove_checkpoint`].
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

/// Lists possible leftovers from interrupted saves or deletions in `root`, sorted by name.
///
/// The list includes every directory with the [`Atomicity::Rename`] temporary suffix, regardless of the configured
/// prefix. It also includes unfinalized directories whose names match `step_name_format`, such as a step awaiting its
/// [`Atomicity::CommitFile`] marker. An active save can appear in either group.
///
/// # Errors
///
/// Returns [`CheckpointError::InvalidArgument`] for an invalid prefix or [`CheckpointError::Io`] if listing the root or
/// inspecting an entry fails.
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

/// Removes every directory that [`temporary_paths`] finds in `root`. Wait for writers to stop first. An active save
/// looks like an interrupted one and cleanup could remove its data.
///
/// # Errors
///
/// Propagates errors from [`temporary_paths`]. If removal fails, returns [`CheckpointError::Io`] and leaves any later
/// directories untouched.
pub fn cleanup_temporary_paths(
    root: &CheckpointPath,
    step_name_format: &StepNameFormat,
) -> Result<(), CheckpointError> {
    for path in temporary_paths(root, step_name_format)? {
        path.remove()?;
    }
    Ok(())
}

/// Requires a Unicode directory name before creating or removing checkpoint files. Accepting a root, `.` or a trailing
/// `..` could let overwrite or cleanup remove the containing directory.
pub(crate) fn checkpoint_name(path: &CheckpointPath) -> Result<&str, CheckpointError> {
    path.file_name().ok_or_else(|| CheckpointError::InvalidArgument {
        message: format!("checkpoint path `{path}` must end in a directory name"),
    })
}

/// Returns whether `name` identifies exactly one normal child on local and object storage.
pub(crate) fn is_child_name(name: &str) -> bool {
    !name.contains(['/', '\\', '\0']) && matches!(Path::new(name).components().next(), Some(Component::Normal(_)))
}

/// Reads [`StepMetadata`] for a published checkpoint. Reuses the metadata if checking the commit timestamp already
/// required reading it.
pub(crate) fn read_step_metadata(path: &CheckpointPath) -> Result<StepMetadata, CheckpointError> {
    match validate_finalization(path)? {
        Some(metadata) => Ok(metadata),
        None => StepMetadata::read(path),
    }
}

/// Returns the parsed metadata when its timestamp proves publication. If the commit file proves publication instead,
/// returns `Ok(None)` after checking that the metadata file exists. Loading can still fail if the metadata is corrupt.
///
/// Without a commit file, malformed metadata can mean that a save stopped while writing it. Treat that case as an
/// unfinished save, but propagate storage errors so a failed read cannot trigger cleanup of a published step.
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

    /// Creates a step with independently selectable publication markers. The timestamp and commit file can be present
    /// together or both absent.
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

        // Retrying after an interruption must remove the data even if the first attempt removed both markers.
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

        // A secondary process can call delete before the primary without affecting discovery.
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
