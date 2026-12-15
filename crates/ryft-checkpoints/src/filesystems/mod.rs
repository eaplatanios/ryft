//! Storage for checkpoints on local disks and object stores.
//!
//! [`CheckpointPath`] pairs a path with the [`FileSystem`] that handles checkpoint operations. Local paths (e.g.,
//! [`Path`]s, [`PathBuf`]s, and strings) convert to checkpoint paths on the shared [`LocalFileSystem`]. Functions that
//! accept `impl Into<CheckpointPath>` can therefore work with local paths and other storage systems.
//!
//! Three properties of the file system determine how a checkpoint is written.
//!
//!   - **Directories.** Local file systems have real directories. Object stores only have objects whose keys contain
//!     `/` separators, so a directory exists exactly when an object exists below it, and creating a directory does
//!     nothing.
//!   - **Atomic renames.** Local file systems rename a directory in one atomic step, which is how
//!     [`save_checkpointables`](crate::save_checkpointables) finalizes checkpoints by default. Object stores rename by
//!     copying and deleting every object, so checkpoints there are finalized with a commit file instead (see
//!     [`Atomicity`](crate::Atomicity)). [`FileSystem::supports_atomic_rename`] selects the default.
//!   - **Shared writes.** When [`FileSystem::supports_shared_writes`] holds, processes can write disjoint byte ranges
//!     of a new file independently. Object stores require one writer per object.
//!
//! [`FileReader`] reads byte ranges on demand. A [`FileWriter`] accepts successive writes to a single file. The object
//! store writer buffers up to 64 MiB. It uploads larger files one part at a time and completes the upload when
//! [`FileWriter::finish`] is called.
//!
//! The crate provides [`LocalFileSystem`] and, with the `object-store` feature, `ObjectStoreFileSystem`, which stores
//! checkpoints in any store of the [`object_store`](https://docs.rs/object_store) crate (e.g., S3, GCS, or Azure Blob
//! Storage).

use std::fmt::{Debug, Display, Formatter};
use std::io::{Error as IoError, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use crate::CheckpointError;

pub mod local;
#[cfg(feature = "object-store")]
pub mod objects;

pub use local::LocalFileSystem;
#[cfg(feature = "object-store")]
pub use objects::ObjectStoreFileSystem;

// TODO(eaplatanios): Review this module.

/// Storage system that checkpoints live in. Paths are interpreted by each implementation (e.g., relative to a key
/// prefix of an object store), and every failure is reported as a [`CheckpointError::Io`] that names the path.
pub trait FileSystem: Debug + Send + Sync {
    /// Returns `true` if [`Self::rename`] moves a directory in one atomic step, which makes renaming a temporary
    /// directory a safe way to finalize a checkpoint.
    fn supports_atomic_rename(&self) -> bool;

    /// Returns whether independent writers can fill disjoint ranges of one file with [`Self::shared_writer`].
    fn supports_shared_writes(&self) -> bool {
        false
    }

    /// Returns `true` if a file or a directory exists at `path`.
    fn exists(&self, path: &Path) -> Result<bool, CheckpointError>;

    /// Returns `true` if a directory exists at `path`. On file systems without real directories, a directory exists
    /// when a file exists below it.
    fn is_directory(&self, path: &Path) -> Result<bool, CheckpointError>;

    /// Returns whether `path` itself is a symbolic link. File systems with links must override this so removing a
    /// checkpoint can unlink the directory without removing files from the target.
    fn is_symlink(&self, path: &Path) -> Result<bool, CheckpointError> {
        let _ = path;
        Ok(false)
    }

    /// Returns the names of the immediate children (i.e., files and directories) of the directory `path`, sorted.
    fn list(&self, path: &Path) -> Result<Vec<String>, CheckpointError>;

    /// Creates the directory `path` and its missing ancestors, which does nothing on file systems without real
    /// directories.
    fn create_directory(&self, path: &Path) -> Result<(), CheckpointError>;

    /// Removes the file or the whole directory tree at `path`, failing if nothing exists there.
    fn remove(&self, path: &Path) -> Result<(), CheckpointError>;

    /// Moves the file or directory tree at `from` to `to`, which must not exist. Only file systems whose
    /// [`Self::supports_atomic_rename`] returns `true` do this atomically.
    fn rename(&self, from: &Path, to: &Path) -> Result<(), CheckpointError>;

    /// Reads the whole file at `path`.
    fn read(&self, path: &Path) -> Result<Vec<u8>, CheckpointError>;

    /// Reads exactly the bytes in `range` from the file at `path`. Both bounds must lie within the file, in order. An
    /// empty range is valid up to and including the end of the file.
    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, CheckpointError>;

    /// Fills `buffer` from `path` starting at byte `offset` under the same bounds as [`Self::read_range`]. File systems
    /// can override this function to read directly into the caller's buffer.
    fn read_range_into(&self, path: &Path, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        let bytes = self.read_range(path, buffer_range(path, offset, buffer.len())?)?;
        validate_read_length(path, buffer.len(), bytes.len())?;
        buffer.copy_from_slice(&bytes);
        Ok(())
    }

    /// Returns the size of the file at `path` in bytes.
    fn size(&self, path: &Path) -> Result<u64, CheckpointError>;

    /// Writes `bytes` as the whole contents of the file at `path`, replacing an existing file. The parent directory
    /// must exist on file systems with real directories.
    fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), CheckpointError>;

    /// Returns a writer that streams the contents of a new file at `path`, replacing an existing file. The file is
    /// complete only once [`FileWriter::finish`] returns successfully.
    fn writer(&self, path: &Path) -> Result<Box<dyn FileWriter>, CheckpointError>;

    /// Opens or creates a file without truncating it. Each writer has an independent cursor. The callers must
    /// write disjoint ranges and finish every writer before publishing the file.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if this file system does not support shared writes or opening the file fails.
    fn shared_writer(&self, path: &Path) -> Result<Box<dyn SharedFileWriter>, CheckpointError> {
        Err(CheckpointError::Io {
            path: path.display().to_string(),
            message: "the file system does not support shared writes".to_string(),
        })
    }
}

/// Writer of one file of a [`FileSystem`], whose contents are complete only once [`Self::finish`] returns successfully.
/// Dropping a writer without finishing it may leave a partial file behind or no file at all, depending on the file
/// system.
pub trait FileWriter: Send + Write {
    /// Completes the file (e.g., flushes buffered bytes or uploads an object).
    fn finish(self: Box<Self>) -> Result<(), CheckpointError>;
}

/// A [`FileWriter`] that can seek independently of the other writers of the same file.
pub trait SharedFileWriter: FileWriter + Seek {}

impl<W: FileWriter + Seek> SharedFileWriter for W {}

/// Path of a file or directory together with the [`FileSystem`] that stores it. Cloning a path shares the file system.
/// Two checkpoint paths are equal when they belong to the same file system instance and have equal paths.
#[derive(Clone)]
pub struct CheckpointPath {
    /// File system that the path belongs to.
    filesystem: Arc<dyn FileSystem>,

    /// Path within the file system.
    path: PathBuf,
}

impl CheckpointPath {
    /// Creates a new [`CheckpointPath`] for `path` within `filesystem`.
    #[inline]
    pub fn new<P: Into<PathBuf>>(filesystem: Arc<dyn FileSystem>, path: P) -> Self {
        Self { filesystem, path: path.into() }
    }

    /// Creates a new [`CheckpointPath`] for `path` on the local file system, which all local checkpoint paths share.
    #[inline]
    pub fn local<P: Into<PathBuf>>(path: P) -> Self {
        Self::new(LOCAL_FILE_SYSTEM.clone(), path)
    }

    /// Returns the path within the file system.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the file system that the path belongs to.
    #[inline]
    pub fn filesystem(&self) -> &Arc<dyn FileSystem> {
        &self.filesystem
    }

    /// Returns the path of `name` within this directory, on the same file system.
    #[inline]
    pub fn join<P: AsRef<Path>>(&self, name: P) -> Self {
        Self { filesystem: self.filesystem.clone(), path: self.path.join(name) }
    }

    /// Returns the last component of this path, or [`None`] if it has none or if it is not valid Unicode.
    #[inline]
    pub fn file_name(&self) -> Option<&str> {
        self.path.file_name().and_then(|name| name.to_str())
    }

    /// Returns the parent of this path, on the same file system, or [`None`] if it has none.
    #[inline]
    pub fn parent(&self) -> Option<Self> {
        self.path
            .parent()
            .map(|parent| Self { filesystem: self.filesystem.clone(), path: parent.to_path_buf() })
    }

    /// Returns `true` if a file or a directory exists at this path (refer to [`FileSystem::exists`]).
    #[inline]
    pub fn exists(&self) -> Result<bool, CheckpointError> {
        self.filesystem.exists(&self.path)
    }

    /// Returns `true` if a directory exists at this path (refer to [`FileSystem::is_directory`]).
    #[inline]
    pub fn is_directory(&self) -> Result<bool, CheckpointError> {
        self.filesystem.is_directory(&self.path)
    }

    /// Returns the sorted names of the immediate children of this directory (refer to [`FileSystem::list`]).
    #[inline]
    pub fn list(&self) -> Result<Vec<String>, CheckpointError> {
        self.filesystem.list(&self.path)
    }

    /// Creates this directory and its missing ancestors (refer to [`FileSystem::create_directory`]).
    #[inline]
    pub fn create_directory(&self) -> Result<(), CheckpointError> {
        self.filesystem.create_directory(&self.path)
    }

    /// Removes the file or the whole directory tree at this path (refer to [`FileSystem::remove`]).
    #[inline]
    pub fn remove(&self) -> Result<(), CheckpointError> {
        self.filesystem.remove(&self.path)
    }

    /// Moves the file or directory tree at this path to `to` (refer to [`FileSystem::rename`]).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `to` belongs to another file system, and the errors of
    /// [`FileSystem::rename`].
    pub fn rename(&self, to: &CheckpointPath) -> Result<(), CheckpointError> {
        if !Arc::ptr_eq(&self.filesystem, &to.filesystem) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("cannot rename `{self}` to `{to}` on another file system"),
            });
        }
        self.filesystem.rename(&self.path, &to.path)
    }

    /// Reads the whole file at this path (refer to [`FileSystem::read`]).
    #[inline]
    pub fn read(&self) -> Result<Vec<u8>, CheckpointError> {
        self.filesystem.read(&self.path)
    }

    /// Reads the bytes `range` of the file at this path (refer to [`FileSystem::read_range`]).
    #[inline]
    pub fn read_range(&self, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        self.filesystem.read_range(&self.path, range)
    }

    /// Fills `buffer` starting at byte `offset` of this file (refer to [`FileSystem::read_range_into`]).
    #[inline]
    pub fn read_range_into(&self, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        self.filesystem.read_range_into(&self.path, offset, buffer)
    }

    /// Returns the size of the file at this path in bytes (refer to [`FileSystem::size`]).
    #[inline]
    pub fn size(&self) -> Result<u64, CheckpointError> {
        self.filesystem.size(&self.path)
    }

    /// Writes `bytes` as the whole contents of the file at this path (refer to [`FileSystem::write`]).
    #[inline]
    pub fn write(&self, bytes: &[u8]) -> Result<(), CheckpointError> {
        self.filesystem.write(&self.path, bytes)
    }

    /// Returns a writer that streams the contents of a new file at this path (refer to [`FileSystem::writer`]).
    #[inline]
    pub fn writer(&self) -> Result<Box<dyn FileWriter>, CheckpointError> {
        self.filesystem.writer(&self.path)
    }

    /// Opens a writer for disjoint ranges of this file (refer to [`FileSystem::shared_writer`]).
    #[inline]
    pub fn shared_writer(&self) -> Result<Box<dyn SharedFileWriter>, CheckpointError> {
        self.filesystem.shared_writer(&self.path)
    }
}

impl PartialEq for CheckpointPath {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.filesystem, &other.filesystem) && self.path == other.path
    }
}

impl Eq for CheckpointPath {}

impl Debug for CheckpointPath {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CheckpointPath")
            .field("filesystem", &self.filesystem)
            .field("path", &self.path)
            .finish()
    }
}

impl Display for CheckpointPath {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.path.display())
    }
}

impl From<&Path> for CheckpointPath {
    fn from(path: &Path) -> Self {
        Self::local(path)
    }
}

impl From<PathBuf> for CheckpointPath {
    fn from(path: PathBuf) -> Self {
        Self::local(path)
    }
}

impl From<&PathBuf> for CheckpointPath {
    fn from(path: &PathBuf) -> Self {
        Self::local(path.as_path())
    }
}

impl From<&str> for CheckpointPath {
    fn from(path: &str) -> Self {
        Self::local(path)
    }
}

impl From<&CheckpointPath> for CheckpointPath {
    fn from(path: &CheckpointPath) -> Self {
        path.clone()
    }
}

/// Reader of one file of a [`FileSystem`] that reads byte ranges on demand, so that seeking within a large file and
/// reading parts of it (e.g., one array of a safetensors file) never loads the whole file.
#[derive(Clone, Debug)]
pub struct FileReader {
    /// Path of the file.
    path: CheckpointPath,

    /// Size of the file in bytes.
    size: u64,

    /// Offset of the next byte to read.
    position: u64,
}

impl FileReader {
    /// Opens the file at `path` for reading, starting at its first byte.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FileSystem::size`].
    pub fn open(path: CheckpointPath) -> Result<Self, CheckpointError> {
        let size = path.size()?;
        Ok(Self { path, size, position: 0 })
    }

    /// Returns the path of the file.
    #[inline]
    pub fn path(&self) -> &CheckpointPath {
        &self.path
    }

    /// Returns the size of the file in bytes.
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Read for FileReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        // Every call reads at most the requested number of bytes with one range read, so `read_exact` of a whole array
        // issues a single request.
        if buffer.is_empty() || self.position >= self.size {
            return Ok(0);
        }

        let byte_count = (self.size - self.position).min(buffer.len() as u64) as usize;
        self.path.read_range_into(self.position, &mut buffer[..byte_count]).map_err(IoError::other)?;
        self.position += byte_count as u64;
        Ok(byte_count)
    }
}

impl Seek for FileReader {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        let position = match position {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.size.checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        self.position = position.ok_or_else(|| {
            IoError::new(ErrorKind::InvalidInput, "cannot seek before the start of the file or past `u64::MAX`")
        })?;
        Ok(self.position)
    }
}

/// Local file system that every local [`CheckpointPath`] shares, so that local paths compare equal across conversions.
static LOCAL_FILE_SYSTEM: LazyLock<Arc<dyn FileSystem>> = LazyLock::new(|| Arc::new(LocalFileSystem));

/// Allocates the destination for a range read, reporting an allocation failure with its source.
pub(crate) fn read_buffer(source: impl Display, length: usize) -> Result<Vec<u8>, CheckpointError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|error| CheckpointError::Io {
        path: source.to_string(),
        message: format!("cannot allocate {length} bytes for a range read: {error}"),
    })?;
    bytes.resize(length, 0);
    Ok(bytes)
}

/// Returns the range of a read into a buffer of `length` bytes at `offset` in `path`.
fn buffer_range(path: &Path, offset: u64, length: usize) -> Result<Range<u64>, CheckpointError> {
    let end = offset.checked_add(length as u64).ok_or_else(|| CheckpointError::Io {
        path: path.display().to_string(),
        message: format!("reading {length} bytes at offset {offset} overflows `u64`"),
    })?;
    Ok(offset..end)
}

/// Returns the byte count of `range` after checking that it fits in one buffer.
fn validate_range(path: &Path, range: &Range<u64>) -> Result<usize, CheckpointError> {
    match range.end.checked_sub(range.start) {
        Some(length) if length <= isize::MAX as u64 => Ok(length as usize),
        _ => Err(CheckpointError::Io {
            path: path.display().to_string(),
            message: format!("invalid byte range {}..{}", range.start, range.end),
        }),
    }
}

/// Rejects a range read that returned a different number of bytes than requested.
fn validate_read_length(path: &Path, expected: usize, actual: usize) -> Result<(), CheckpointError> {
    if actual != expected {
        return Err(CheckpointError::Io {
            path: path.display().to_string(),
            message: format!("expected to read {expected} bytes but received {actual}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::tests::RecordingFileSystem;

    use super::*;

    /// Checks that both directory and file names from a listing identify the child that was written.
    pub(super) fn check_file_system_list(root: &CheckpointPath) {
        let step = root.join("step%_1");
        step.create_directory().unwrap();
        step.join("λ%2F").write(b"state").unwrap();
        root.join("metadata").write(b"run").unwrap();

        let children = root.list().unwrap();
        assert_eq!(children, ["metadata", "step%_1"]);
        let directory = root.join(&children[1]);
        assert_eq!(directory.is_directory(), Ok(true));
        let files = directory.list().unwrap();
        assert_eq!(files, ["λ%2F"]);
        let file = directory.join(&files[0]);
        assert_eq!(file.exists(), Ok(true));
        assert_eq!(file.is_directory(), Ok(false));
        assert_eq!(file.read(), Ok(b"state".to_vec()));
    }

    /// Checks that renaming a tree moves its descendants and that removing it deletes all of them.
    pub(super) fn check_file_system_rename(root: &CheckpointPath) {
        let source = root.join("source");
        let destination = root.join("destination");
        source.join("item").create_directory().unwrap();
        source.join("item/file").write(b"contents").unwrap();
        source.join("other").write(b"x").unwrap();

        assert_eq!(source.rename(&destination), Ok(()));
        assert_eq!(root.list(), Ok(vec!["destination".to_string()]));

        // Renaming onto an existing file must preserve both files.
        let file = destination.join("item/file");
        assert_eq!(
            destination.join("other").rename(&file),
            Err(CheckpointError::Io { path: file.to_string(), message: "the destination already exists".to_string() }),
        );
        assert_eq!(file.read(), Ok(b"contents".to_vec()));
        assert_eq!(destination.join("other").remove(), Ok(()));
        assert_eq!(destination.remove(), Ok(()));
        assert_eq!(root.list(), Ok(Vec::new()));
    }

    /// Checks that each range read returns exactly the requested bytes or reports an error.
    pub(super) fn check_file_system_read_range(path: &CheckpointPath) {
        path.write(b"0123").unwrap();
        assert_eq!(path.size(), Ok(4));
        assert_eq!(path.read_range(1..3), Ok(b"12".to_vec()));
        assert_eq!(path.read_range(4..4), Ok(Vec::new()));

        assert_eq!(
            path.read_range(Range { start: 3, end: 1 }),
            Err(CheckpointError::Io { path: path.to_string(), message: "invalid byte range 3..1".to_string() }),
        );
        assert_eq!(
            path.read_range(0..u64::MAX),
            Err(CheckpointError::Io { path: path.to_string(), message: format!("invalid byte range 0..{}", u64::MAX) }),
        );
    }

    /// Checks that a read into an existing buffer honors the offset and rejects an overflowing end.
    pub(super) fn check_file_system_read_range_into(path: &CheckpointPath) {
        path.write(b"0123").unwrap();
        let mut buffer = [0; 2];
        assert_eq!(path.read_range_into(2, &mut buffer), Ok(()));
        assert_eq!(&buffer, b"23");
        assert_eq!(path.read_range_into(4, &mut []), Ok(()));

        assert_eq!(
            path.read_range_into(u64::MAX, &mut buffer),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: format!("reading 2 bytes at offset {} overflows `u64`", u64::MAX),
            }),
        );
    }

    #[test]
    fn test_checkpoint_path_new() {
        let filesystem: Arc<dyn FileSystem> = Arc::new(LocalFileSystem);
        let path = CheckpointPath::new(filesystem.clone(), "root/1");
        assert_eq!(path.path(), Path::new("root/1"));
        assert!(Arc::ptr_eq(path.filesystem(), &filesystem));

        // Paths of distinct file system instances differ even when their paths are equal, while local paths share one
        // instance.
        assert_ne!(path, CheckpointPath::local("root/1"));
        assert_eq!(CheckpointPath::from("root/1"), CheckpointPath::local(PathBuf::from("root/1")));
        assert_eq!(CheckpointPath::from(Path::new("root/1")), CheckpointPath::from(&PathBuf::from("root/1")));
        assert_eq!(CheckpointPath::from(&path), path);
        assert_eq!(path.to_string(), "root/1");
        assert_eq!(format!("{path:?}"), r#"CheckpointPath { filesystem: LocalFileSystem, path: "root/1" }"#);
    }

    #[test]
    fn test_checkpoint_path_join() {
        let path = CheckpointPath::local("root").join("1").join("item");
        assert_eq!(path, CheckpointPath::local("root/1/item"));
        assert_eq!(path.file_name(), Some("item"));
        assert_eq!(path.parent(), Some(CheckpointPath::local("root/1")));
        assert_eq!(CheckpointPath::local("").parent(), None);
    }

    #[test]
    fn test_checkpoint_path_rename() {
        // The shared rename checks cover moves within one file system.
        let from = CheckpointPath::local("a");
        let other = CheckpointPath::new(Arc::new(LocalFileSystem), "b");
        assert_eq!(
            from.rename(&other),
            Err(CheckpointError::InvalidArgument {
                message: "cannot rename `a` to `b` on another file system".to_string(),
            }),
        );
    }

    #[test]
    fn test_file_reader_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(directory.path()).join("file");
        path.write(b"0123456789").unwrap();
        let reader = FileReader::open(path.clone()).unwrap();
        assert_eq!(reader.path(), &path);
        assert_eq!(reader.size(), 10);
    }

    #[test]
    fn test_file_reader_read() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::new(Arc::new(RecordingFileSystem::default()), directory.path().join("file"));
        path.write(b"012").unwrap();
        let mut reader = FileReader::open(path).unwrap();

        // A file system that implements only `read_range` also supports short reads at the end of a file.
        let mut buffer = [0; 4];
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        assert_eq!(reader.read(&mut buffer).unwrap(), 3);
        assert_eq!(&buffer, b"012\0");
        assert_eq!(reader.read(&mut buffer).unwrap(), 0);
    }

    #[test]
    fn test_file_reader_seek() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(directory.path()).join("file");
        path.write(b"0123456789").unwrap();
        let mut reader = FileReader::open(path).unwrap();

        let mut buffer = [0u8; 4];
        assert_eq!(reader.seek(SeekFrom::Start(3)).unwrap(), 3);
        reader.read_exact(&mut buffer).unwrap();
        assert_eq!(&buffer, b"3456");

        assert_eq!(reader.seek(SeekFrom::End(-2)).unwrap(), 8);
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, b"89".to_vec());

        assert_eq!(reader.seek(SeekFrom::Current(-10)).unwrap(), 0);
        let error = reader.seek(SeekFrom::Current(-1)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "cannot seek before the start of the file or past `u64::MAX`");
    }
}
