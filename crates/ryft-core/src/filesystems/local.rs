//! [`struct@LocalFileSystem`] accesses local files through the standard library's [`fs`] module. A directory can be
//! written under a temporary name and published with one atomic rename. Several processes can fill disjoint regions of
//! the same file through [`FileSystem::shared_writer`].
//!
//! To replace a small record that others can read, [`FileSystem::compare_and_swap`] opens a writable sibling with the
//! suffix `.ryft-lock` and holds an exclusive file lock across comparison and atomic replacement. Readers can open the
//! old or new file throughout the update. All writers must use this protocol on a file system that honors exclusive
//! locks across writers and supports atomic file replacement.
//!
//! Closing the handle releases the lock, including on process exit. The empty file stays in place so waiting writers
//! and newcomers always lock the same file. A writer can remove a partial staging file left by an interrupted writer
//! at the sibling name ending in `.ryft-pending`.
//!
//! [`FileSystem::read_ranges_into`] opens the file once and checks its size once, even when the requested rows are
//! separated by gaps. Each read goes directly into its part of the destination buffer.
//!
//! With a finite [write budget](crate::filesystems::memory::MemoryLimits), local writers skip their usual buffering.
//! This leaves the entire budget available to the caller for assembling and transferring its data.
//!
//! By default, [`FileSystem::write`], [`FileWriter::finish`] and [`FileSystem::compare_and_swap`] synchronize each file
//! before publication. A power failure can still lose the rename. Use [`LocalFileSystem::with_synchronization`] to
//! synchronize directory entries as well or to skip synchronization for disposable files.
//!
//! On Apple platforms Ryft uses `fsync` to hand data to the drive without waiting for the drive to empty its cache.
//! This costs less per file than the `F_FULLFSYNC` request that [`File::sync_all`] makes there, but a power failure
//! can lose cached writes. Other platforms use [`File::sync_all`].

use std::fs::{self, File};
use std::io::{BufWriter, Error, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf, absolute};

#[cfg(target_vendor = "apple")]
use std::os::fd::AsRawFd;

use crate::filesystems::memory::{MemoryBudget, MemoryReservation};
use crate::filesystems::transfers::TransferContext;
use crate::filesystems::{
    DirectoryEntry, FileSystem, FileSystemError, FileWriter, LOCAL_FILE_SYSTEM, ListingMode, SeekableFileWriter,
    StorageLocation, buffer_range, read_buffer, read_ranges, validate_range,
};

/// Suffix of the empty file next to a record that [`FileSystem::compare_and_swap`] locks on a local file system.
/// The file stays in place after the update, so a listing of the directory includes it.
pub const LOCK_SUFFIX: &str = ".ryft-lock";

/// Suffix of the file next to a record that holds its replacement until [`FileSystem::compare_and_swap`] publishes it
/// on a local file system. An interrupted writer can leave this file behind.
pub const PENDING_SUFFIX: &str = ".ryft-pending";

/// Controls which changes [`struct@LocalFileSystem`] asks the operating system to persist. All modes flush buffered
/// writes and use the same locking and atomic publication protocols. See the [platform limits](self) on power loss.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LocalFileSynchronization {
    /// Leave persistence to the operating system. A crash can lose file contents as well as directory entries.
    None,

    /// Synchronize each completed file. A crash can still lose a directory entry, including a publication rename.
    #[default]
    Files,

    /// Also synchronize the parent directories of created, replaced, renamed and removed entries. A failure to
    /// synchronize a directory can surface after the change has become visible. On non-Unix platforms, mutations
    /// return [`FileSystemError::Unsupported`] before changing any files.
    FilesAndDirectories,
}

/// A [`FileSystem`] with real directories, atomic renames and shared writes. Use [`Self::with_synchronization`] to
/// choose which changes to persist before returning success.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalFileSystem {
    /// Changes to synchronize before reporting a successful operation.
    synchronization: LocalFileSynchronization,
}

/// The [`struct@LocalFileSystem`] used for ordinary paths. It synchronizes [files](LocalFileSynchronization::Files).
#[allow(non_upper_case_globals)]
pub const LocalFileSystem: LocalFileSystem = LocalFileSystem { synchronization: LocalFileSynchronization::Files };

impl LocalFileSystem {
    /// Returns a file system that uses `synchronization` for all subsequent writes and directory changes.
    #[inline]
    pub fn with_synchronization(mut self, synchronization: LocalFileSynchronization) -> Self {
        self.synchronization = synchronization;
        self
    }

    /// Returns the synchronization policy for writes and directory changes.
    #[inline]
    pub fn synchronization(&self) -> LocalFileSynchronization {
        self.synchronization
    }

    /// Rejects an unsupported policy before opening a file for writing or changing a directory entry.
    fn validate_mutation(&self, path: &Path) -> Result<(), FileSystemError> {
        if cfg!(not(unix)) && self.synchronization == LocalFileSynchronization::FilesAndDirectories {
            return Err(FileSystemError::Unsupported {
                path: path.display().to_string(),
                message: "directory synchronization requires Unix".to_string(),
            });
        }
        Ok(())
    }

    /// Synchronizes the completed file before it can be published.
    fn synchronize_file(&self, file: &File) -> std::io::Result<()> {
        match self.synchronization {
            LocalFileSynchronization::None => Ok(()),
            LocalFileSynchronization::Files | LocalFileSynchronization::FilesAndDirectories => synchronize(file),
        }
    }

    /// Persists the directory entry for `path`, including when the caller supplied a bare file name.
    fn synchronize_parent(&self, path: &Path) -> Result<(), FileSystemError> {
        if self.synchronization == LocalFileSynchronization::FilesAndDirectories
            && let Some(parent) = path.parent()
        {
            let parent = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
            File::open(parent)
                .and_then(|directory| synchronize(&directory))
                .map_err(|error| FileSystemError::from_io_error(parent.display(), error))?;
        }
        Ok(())
    }
}

impl FileSystem for LocalFileSystem {
    #[inline]
    fn supports_atomic_renames(&self) -> bool {
        true
    }

    #[inline]
    fn supports_shared_writes(&self) -> bool {
        true
    }

    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
        // Resolve links in the longest existing ancestor. A missing parent followed by `..` would change how
        // the path resolves as directories are created, so reject that case.
        let path = absolute(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        let mut ancestor = path.as_path();
        loop {
            match ancestor.canonicalize() {
                Ok(resolved) => {
                    let suffix = path.strip_prefix(ancestor).unwrap();
                    return Ok(StorageLocation::new(LOCAL_FILE_SYSTEM.clone(), resolved.join(suffix)));
                }
                Err(error) if error.kind() == ErrorKind::NotFound && ancestor.file_name().is_some() => {
                    ancestor = ancestor.parent().unwrap();
                }
                Err(error) => return Err(FileSystemError::from_io_error(ancestor.display(), error)),
            }
        }
    }

    fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
        path.try_exists().map_err(|error| FileSystemError::from_io_error(path.display(), error))
    }

    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
        match fs::metadata(path) {
            Ok(metadata) => Ok(metadata.is_dir()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(FileSystemError::from_io_error(path.display(), error)),
        }
    }

    fn is_symlink(&self, path: &Path) -> Result<bool, FileSystemError> {
        // A trailing separator can cause the lookup to follow a directory link. Inspect the link itself so that
        // removing it leaves its target intact.
        match fs::symlink_metadata(path.components().as_path()) {
            Ok(metadata) => Ok(metadata.is_symlink()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(FileSystemError::from_io_error(path.display(), error)),
        }
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let entries = match fs::read_dir(path) {
            Ok(entries) => entries,
            Err(error) if mode == ListingMode::Discovery && error.kind() == ErrorKind::NotFound => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(FileSystemError::from_io_error(path.display(), error)),
        };

        let mut children = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
            let name = match entry.file_name().into_string() {
                Ok(name) => name,
                Err(_) if mode == ListingMode::Discovery => continue,
                Err(_) => {
                    return Err(FileSystemError::InvalidFile {
                        path: path.display().to_string(),
                        message: "a child name is not valid Unicode".to_string(),
                    });
                }
            };

            // Listing a history of steps needs only their names. Avoid a metadata query per step.
            let size = match mode {
                ListingMode::Discovery => None,
                ListingMode::Strict => {
                    let metadata = entry
                        .metadata()
                        .map_err(|error| FileSystemError::from_io_error(entry.path().display(), error))?;
                    metadata.is_file().then_some(metadata.len())
                }
            };

            children.push(DirectoryEntry::new(name, size));
        }
        children.sort_unstable_by(|left, right| left.name().cmp(right.name()));
        Ok(children)
    }

    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
        self.validate_mutation(path)?;

        // Each new directory needs its own entry persisted in the directory above it.
        let mut missing = 0;
        if self.synchronization == LocalFileSynchronization::FilesAndDirectories {
            for directory in path.ancestors() {
                if directory.as_os_str().is_empty() || self.exists(directory)? {
                    break;
                }
                missing += 1;
            }
        }

        fs::create_dir_all(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;

        for directory in path.ancestors().take(missing) {
            self.synchronize_parent(directory)?;
        }

        Ok(())
    }

    fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
        self.validate_mutation(path)?;
        let path = path.components().as_path();
        let result = if self.is_directory(path)? { fs::remove_dir_all(path) } else { fs::remove_file(path) };
        result.map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        self.synchronize_parent(path)
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
        self.validate_mutation(from)?;

        // A local rename can replace the destination. Check links separately because `exists` returns false for
        // a dangling link. Callers still need to exclude concurrent creation between the checks and the rename.
        if self.exists(to)? || self.is_symlink(to)? {
            return Err(FileSystemError::Io {
                path: to.display().to_string(),
                message: "the destination already exists".to_string(),
            });
        }

        fs::rename(from, to).map_err(|error| FileSystemError::Io {
            path: from.display().to_string(),
            message: format!("cannot rename to `{}`: {}", to.display(), error),
        })?;

        self.synchronize_parent(to)?;

        if from.parent() != to.parent() {
            self.synchronize_parent(from)?;
        }

        Ok(())
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
        fs::read(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
        let length = validate_range(path, &range)?;
        let (mut file, size) = open_file(path)?;
        seek_range(path, &mut file, size, range)?;

        let mut bytes = read_buffer(path.display(), length)?;
        file.read_exact(&mut bytes).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        Ok(bytes)
    }

    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let range = buffer_range(path, offset, buffer.len())?;
        self.read_ranges_into(path, &mut std::iter::once(range), buffer, context)
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let mut file = None;
        for request in read_ranges(path, ranges, buffer) {
            context.validate_not_canceled()?;
            let (range, bytes) = request?;
            let (file, size) = match &mut file {
                Some(open) => open,
                None => file.insert(open_file(path)?),
            };
            seek_range(path, file, *size, range)?;
            file.read_exact(bytes).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        }
        Ok(())
    }

    fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
        Ok(fs::metadata(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?.len())
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
        context.validate_not_canceled()?;
        self.validate_mutation(path)?;
        let mut file = File::create(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        file.write_all(bytes).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        self.synchronize_file(&file)
            .map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        self.synchronize_parent(path)
    }

    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), FileSystemError> {
        if let Some(name) = path.file_name()
            && is_reserved_sibling(&name.to_string_lossy())
        {
            return Err(FileSystemError::InvalidArgument {
                message: format!("`{}` is reserved for local conditional writes", path.display()),
            });
        }

        self.validate_mutation(path)?;

        // Keep the handle open through comparison, replacement and any cleanup on failure.
        let _lock = lock_record(path)?;

        let matches = match (fs::symlink_metadata(path), expected) {
            (Ok(metadata), Some(bytes)) => {
                metadata.is_file() && metadata.len() == bytes.len() as u64 && self.read(path)? == bytes
            }
            (Ok(_), None) => false,
            (Err(error), _) if error.kind() == ErrorKind::NotFound => expected.is_none(),
            (Err(error), _) => return Err(FileSystemError::from_io_error(path.display(), error)),
        };
        if !matches {
            return Err(FileSystemError::Conflict { path: path.display().to_string() });
        }

        // The lock excludes a live writer. Reclaim its predecessor's reserved file without following a link
        // or truncating a file that might have another hard link.
        let mut staged = path.to_path_buf();
        staged.as_mut_os_string().push(PENDING_SUFFIX);
        let mut file = File::create_new(&staged)
            .or_else(|error| {
                if error.kind() != ErrorKind::AlreadyExists || !fs::symlink_metadata(&staged)?.is_file() {
                    return Err(error);
                }

                fs::remove_file(&staged)?;
                File::create_new(&staged)
            })
            .map_err(|error| FileSystemError::from_io_error(staged.display(), error))?;
        let written = file.write_all(replacement).and_then(|()| self.synchronize_file(&file));

        // Close the staged file before renaming it or removing it after a failed write.
        drop(file);

        if let Err(error) = written.and_then(|()| fs::rename(&staged, path)) {
            let cleanup =
                fs::remove_file(&staged).map_err(|error| FileSystemError::from_io_error(staged.display(), error));
            return Err(FileSystemError::from_io_error(path.display(), error).with_recovery(cleanup));
        }

        self.synchronize_parent(path)
    }

    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
        context.validate_not_canceled()?;
        self.validate_mutation(path)?;
        let file = File::create(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        Ok(Box::new(LocalFileWriter::new(*self, path, file, context)))
    }

    fn shared_writer(
        &self,
        path: &Path,
        context: &TransferContext,
    ) -> Result<Box<dyn SeekableFileWriter>, FileSystemError> {
        context.validate_not_canceled()?;
        self.validate_mutation(path)?;
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
        Ok(Box::new(LocalFileWriter::new(*self, path, file, context)))
    }
}

/// Buffers local writes. [`FileWriter::finish`] flushes the buffer before applying the synchronization policy.
struct LocalFileWriter {
    /// File system that opened the writer.
    filesystem: LocalFileSystem,

    /// Path to use for directory synchronization and error messages.
    path: PathBuf,

    /// Each writer has a separate buffer and file cursor, including writers that share a file.
    writer: BufWriter<File>,

    /// Counts the local buffer until the writer releases it.
    _reservation: MemoryReservation,
}

impl LocalFileWriter {
    /// Leaves the caller's entire write budget available when a limit applies.
    fn new(filesystem: LocalFileSystem, path: &Path, file: File, context: &TransferContext) -> Self {
        let writer = if MemoryBudget::Write.capacity(context) == usize::MAX {
            BufWriter::new(file)
        } else {
            BufWriter::with_capacity(0, file)
        };

        // Keep reporting the buffer to the observer until the writer releases it, even between writes.
        let reservation = MemoryReservation::uncharged(context, writer.capacity());

        Self { filesystem, path: path.to_path_buf(), writer, _reservation: reservation }
    }
}

impl Write for LocalFileWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.writer.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

impl Seek for LocalFileWriter {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.writer.seek(position)
    }
}

impl FileWriter for LocalFileWriter {
    fn finish(mut self: Box<Self>) -> Result<(), FileSystemError> {
        self.writer
            .flush()
            .and_then(|()| self.filesystem.synchronize_file(self.writer.get_ref()))
            .map_err(|error| FileSystemError::from_io_error(self.path.display(), error))?;
        self.filesystem.synchronize_parent(&self.path)
    }
}

/// Reads the size from the same handle that will supply the file contents.
fn open_file(path: &Path) -> Result<(File, u64), FileSystemError> {
    let file = File::open(path).map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
    let size = file.metadata().map_err(|error| FileSystemError::from_io_error(path.display(), error))?.len();
    Ok((file, size))
}

/// Checks the range before allocating or reading. A seek alone can succeed past the end of the file, where even an
/// empty range must fail.
fn seek_range(path: &Path, file: &mut File, size: u64, range: Range<u64>) -> Result<(), FileSystemError> {
    if range.end > size {
        return Err(FileSystemError::Io {
            path: path.display().to_string(),
            message: format!("byte range {}..{} exceeds the file size of {size} bytes", range.start, range.end),
        });
    }

    file.seek(SeekFrom::Start(range.start))
        .map_err(|error| FileSystemError::from_io_error(path.display(), error))?;
    Ok(())
}

/// Returns whether `name` ends in [`LOCK_SUFFIX`] or [`PENDING_SUFFIX`]. The comparison ignores ASCII case, because
/// some file systems treat names that differ only in case as the same file. A library that stores user-defined names
/// next to a conditionally written record should reject these names.
pub fn is_reserved_sibling(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(LOCK_SUFFIX) || name.ends_with(PENDING_SUFFIX)
}

/// Locks a stable sibling because replacing the record would leave an existing lock on the old file.
/// Some shared mounts require write access for an exclusive lock.
fn lock_record(path: &Path) -> Result<File, FileSystemError> {
    let mut sibling = path.to_path_buf();
    sibling.as_mut_os_string().push(LOCK_SUFFIX);
    let file = match File::create_new(&sibling) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            let metadata = fs::symlink_metadata(&sibling).map_err(|error| lock_error(&sibling, error))?;
            if !metadata.is_file() || metadata.len() != 0 {
                return Err(FileSystemError::InvalidFile {
                    path: sibling.display().to_string(),
                    message: "a conditional write lock must be an empty regular file".to_string(),
                });
            }
            File::options().write(true).open(&sibling).map_err(|error| lock_error(&sibling, error))?
        }
        Err(error) => return Err(lock_error(&sibling, error)),
    };
    file.lock().map_err(|error| lock_error(&sibling, error))?;
    Ok(file)
}

/// Distinguishes unavailable locking from permission and other storage errors.
fn lock_error(sibling: &Path, error: Error) -> FileSystemError {
    let path = sibling.display().to_string();
    let message = format!("conditional writes require an exclusive file lock: {error}");
    if error.kind() == ErrorKind::Unsupported {
        FileSystemError::Unsupported { path, message }
    } else {
        FileSystemError::Io { path, message }
    }
}

/// Synchronizes the contents and metadata of a file or directory with [`File::sync_all`].
#[cfg(not(target_vendor = "apple"))]
fn synchronize(file: &File) -> std::io::Result<()> {
    file.sync_all()
}

/// Requests synchronization of file contents and metadata with `fsync`, retrying interrupted calls. The drive can still
/// have [cached writes](self) when this returns.
#[cfg(target_vendor = "apple")]
fn synchronize(file: &File) -> std::io::Result<()> {
    loop {
        // SAFETY: The borrowed file keeps its descriptor valid throughout the call. `fsync` neither retains the
        // descriptor nor accesses process memory.
        if unsafe { libc::fsync(file.as_raw_fd()) } == 0 {
            return Ok(());
        }

        let error = Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::TryLockError;
    use std::process::{self, Command};
    use std::sync::{Arc, Barrier};
    use std::{env, thread};

    #[cfg(unix)]
    use std::os::fd::OwnedFd;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    #[cfg(windows)]
    use std::os::windows::fs::OpenOptionsExt;

    use pretty_assertions::assert_eq;

    use crate::filesystems::FileSystemPath;
    use crate::filesystems::memory::MemoryLimits;
    use crate::filesystems::tests::{
        check_file_system_compare_and_swap, check_file_system_list, check_file_system_read_range,
        check_file_system_read_range_into, check_file_system_read_ranges_into, check_file_system_rename,
    };

    use super::*;

    #[test]
    fn test_local_file_system_with_synchronization() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::None);
        assert_eq!(filesystem.synchronization(), LocalFileSynchronization::None);

        // Changing the policy must not hide overlap between two paths on the same disk.
        let child = FileSystemPath::new(Arc::new(filesystem), directory.path().join("child"));
        assert_eq!(root.is_ancestor_of(&child), Ok(true));
        assert_eq!(child.is_ancestor_of(&root), Ok(false));
    }

    #[cfg(not(unix))]
    #[test]
    fn test_local_file_system_with_synchronization_unsupported() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
        let root = FileSystemPath::new(Arc::new(filesystem), directory.path());
        let file = root.join("file");
        fs::write(file.path(), b"original").unwrap();
        let error = FileSystemError::Unsupported {
            path: file.to_string(),
            message: "directory synchronization requires Unix".to_string(),
        };
        assert_eq!(file.write(b"replacement"), Err(error.clone()));
        assert_eq!(file.writer().err(), Some(error.clone()));
        assert_eq!(file.shared_writer().err(), Some(error.clone()));
        assert_eq!(file.compare_and_swap(Some(b"original"), b"replacement"), Err(error.clone()));
        assert_eq!(file.rename(&root.join("new")), Err(error.clone()));
        assert_eq!(file.remove(), Err(error));
        assert_eq!(
            root.join("new").create_directory(),
            Err(FileSystemError::Unsupported {
                path: root.join("new").to_string(),
                message: "directory synchronization requires Unix".to_string(),
            }),
        );
        assert_eq!(root.list(), Ok(vec!["file".to_string()]));
        assert_eq!(file.read(), Ok(b"original".to_vec()));
    }

    #[test]
    fn test_local_file_system_synchronization() {
        assert_eq!(LocalFileSystem::default(), LocalFileSystem);
        assert_eq!(LocalFileSystem.synchronization(), LocalFileSynchronization::Files);
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
        assert_eq!(filesystem.synchronization(), LocalFileSynchronization::FilesAndDirectories);
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_synchronize_file() {
        // A pipe accepts writes but rejects synchronization, making skipped requests observable.
        let (_reader, writer) = std::io::pipe().unwrap();
        let file = File::from(OwnedFd::from(writer));
        let disposable = LocalFileSystem.with_synchronization(LocalFileSynchronization::None);
        let strict = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
        disposable.synchronize_file(&file).unwrap();
        assert_eq!(LocalFileSystem.synchronize_file(&file).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(strict.synchronize_file(&file).unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn test_local_file_system_supports_atomic_renames() {
        assert!(LocalFileSystem.supports_atomic_renames());
    }

    #[test]
    fn test_local_file_system_supports_shared_writes() {
        assert!(LocalFileSystem.supports_shared_writes());
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_storage_location() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source");
        fs::create_dir(&source).unwrap();
        let alias = directory.path().join("alias");
        symlink(&source, &alias).unwrap();
        let source = LocalFileSystem.storage_location(&source).unwrap();
        let child = LocalFileSystem.storage_location(&alias.join("new/state")).unwrap();
        let sibling = LocalFileSystem.storage_location(&directory.path().join("source2/state")).unwrap();
        assert!(source.is_ancestor_of(&child));
        assert!(!source.is_ancestor_of(&sibling));
    }

    #[test]
    fn test_local_file_system_exists() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("file");
        assert_eq!(LocalFileSystem.exists(&path), Ok(false));
        fs::write(&path, b"").unwrap();
        assert_eq!(LocalFileSystem.exists(&path), Ok(true));
        assert_eq!(LocalFileSystem.exists(directory.path()), Ok(true));
    }

    #[test]
    fn test_local_file_system_is_directory() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("file");
        assert_eq!(LocalFileSystem.is_directory(&file), Ok(false));
        fs::write(&file, b"").unwrap();
        assert_eq!(LocalFileSystem.is_directory(&file), Ok(false));
        assert_eq!(LocalFileSystem.is_directory(directory.path()), Ok(true));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_is_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let link = directory.path().join("link");
        assert_eq!(LocalFileSystem.is_symlink(&link), Ok(false));
        symlink("missing", &link).unwrap();
        assert_eq!(LocalFileSystem.exists(&link), Ok(false));
        assert_eq!(LocalFileSystem.is_symlink(&link.join("")), Ok(true));
    }

    #[test]
    fn test_local_file_system_list() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_list(&FileSystemPath::from(directory.path()));
        let children = LocalFileSystem.list(directory.path(), ListingMode::Discovery).unwrap();
        assert_eq!(children, [DirectoryEntry::new("metadata", None), DirectoryEntry::new("step%_1", None)]);
    }

    #[test]
    fn test_local_file_system_create_directory() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::from(directory.path()).join("a/b");
        assert_eq!(path.create_directory(), Ok(()));
        assert_eq!(path.is_directory(), Ok(true));
        assert_eq!(path.list(), Ok(Vec::new()));

        path.join("file").write(b"keep").unwrap();
        assert_eq!(path.create_directory(), Ok(()));
        assert_eq!(path.join("file").read(), Ok(b"keep".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_remove() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = directory.path().join("link");
        symlink(&target, &link).unwrap();

        assert_eq!(LocalFileSystem.remove(&link.join("")), Ok(()));
        assert!(!link.is_symlink());
        assert!(target.is_dir());
    }

    #[test]
    fn test_local_file_system_remove_missing() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing");
        assert!(matches!(
            LocalFileSystem.remove(&missing),
            Err(FileSystemError::Io { path, .. }) if path == missing.display().to_string(),
        ));
    }

    #[test]
    fn test_local_file_system_rename() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_rename(&FileSystemPath::from(directory.path()));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_rename_with_directory_synchronization() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
        let root = FileSystemPath::new(Arc::new(filesystem), directory.path());
        let staged = root.join("tmp/staged");
        let published = root.join("steps/1");
        assert_eq!(staged.create_directory(), Ok(()));
        assert_eq!(staged.create_directory(), Ok(()));
        assert_eq!(staged.join("data").write(b"saved"), Ok(()));
        assert_eq!(root.join("steps").create_directory(), Ok(()));
        assert_eq!(staged.rename(&published), Ok(()));
        assert_eq!(staged.exists(), Ok(false));
        assert_eq!(published.join("data").read(), Ok(b"saved".to_vec()));
        assert_eq!(published.join("data").remove(), Ok(()));
        assert_eq!(published.remove(), Ok(()));
        assert_eq!(published.exists(), Ok(false));
    }

    #[test]
    fn test_local_file_system_rename_missing_source() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("missing");
        let destination = directory.path().join("destination");
        assert!(matches!(
            LocalFileSystem.rename(&source, &destination),
            Err(FileSystemError::Io { path, message })
                if path == source.display().to_string()
                    && message.starts_with(&format!("cannot rename to `{}`", destination.display())),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_rename_dangling_destination() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source");
        let destination = directory.path().join("destination");
        fs::write(&source, b"data").unwrap();
        symlink("missing", &destination).unwrap();

        assert_eq!(
            LocalFileSystem.rename(&source, &destination),
            Err(FileSystemError::Io {
                path: destination.display().to_string(),
                message: "the destination already exists".to_string(),
            }),
        );
        assert_eq!(fs::read(&source).unwrap(), b"data");
        assert_eq!(fs::read_link(&destination).unwrap(), Path::new("missing"));
    }

    #[test]
    fn test_local_file_system_read() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data");
        assert!(matches!(
            LocalFileSystem.read(&path),
            Err(FileSystemError::Io { path: missing, .. }) if missing == path.display().to_string(),
        ));
        fs::write(&path, [0, 1, 255]).unwrap();
        assert_eq!(LocalFileSystem.read(&path), Ok(vec![0, 1, 255]));
    }

    #[test]
    fn test_local_file_system_read_range() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::from(directory.path()).join("file");
        check_file_system_read_range(&path);

        assert_eq!(
            path.read_range(3..5),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "byte range 3..5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
        assert_eq!(
            path.read_range(5..5),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "byte range 5..5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_local_file_system_read_range_into() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_read_range_into(&FileSystemPath::from(directory.path()).join("file"));
    }

    #[test]
    fn test_local_file_system_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("file"));
        check_file_system_read_ranges_into(&path);
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_read_ranges_into_reuses_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("file"));
        path.write(b"01234").unwrap();

        // The reader looks ahead one range. Unlink the file after the first read to catch any attempt to reopen it.
        let mut ranges = [0..1, 2..3, 4..5].into_iter().inspect(|range| {
            if range.start == 4 {
                fs::remove_file(path.path()).unwrap();
            }
        });
        let mut bytes = [0; 3];
        assert_eq!(path.read_ranges_into(&mut ranges, &mut bytes), Ok(()));
        assert_eq!(&bytes, b"024");
    }

    #[test]
    fn test_local_file_system_size() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data");
        assert!(matches!(
            LocalFileSystem.size(&path),
            Err(FileSystemError::Io { path: missing, .. }) if missing == path.display().to_string(),
        ));
        fs::write(&path, b"data").unwrap();
        assert_eq!(LocalFileSystem.size(&path), Ok(4));
    }

    #[test]
    fn test_local_file_system_write() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data");
        let context = TransferContext::default();
        assert_eq!(LocalFileSystem.write(&path, b"previous", &context), Ok(()));
        assert_eq!(LocalFileSystem.write(&path, b"new", &context), Ok(()));
        assert_eq!(fs::read(&path).unwrap(), b"new");
    }

    #[test]
    fn test_local_file_system_write_canceled() {
        let directory = tempfile::tempdir().unwrap();
        let file = FileSystemPath::local(directory.path().join("model"));
        file.write(b"saved").unwrap();

        // Check cancellation before opening the file for writing, since opening it would truncate the old data.
        let context = TransferContext::default();
        let interrupted = file.clone().with_context(&context);
        assert!(context.cancel());
        assert_eq!(interrupted.write(b"replacement"), Err(FileSystemError::Canceled));
        assert!(matches!(interrupted.writer(), Err(FileSystemError::Canceled)));
        assert_eq!(file.read(), Ok(b"saved".to_vec()));
    }

    #[test]
    fn test_local_file_system_compare_and_swap() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        check_file_system_compare_and_swap(&record);
        assert_eq!(root.list(), Ok(vec!["record".to_string(), "record.ryft-lock".to_string()]));

        // The staging name belongs to an unrelated entry. Neither a failed update nor cleanup may touch it.
        let sibling = root.join("record.ryft-pending");
        sibling.create_directory().unwrap();
        sibling.join("data").write(b"untouched").unwrap();
        let current = record.read().unwrap();
        assert!(matches!(
            record.compare_and_swap(Some(&current), b"new"),
            Err(FileSystemError::Io { path, .. }) if path == sibling.to_string(),
        ));
        assert_eq!(record.read(), Ok(current));
        assert_eq!(sibling.list(), Ok(vec!["data".to_string()]));
        assert_eq!(sibling.join("data").read(), Ok(b"untouched".to_vec()));
    }

    #[test]
    fn test_local_file_system_compare_and_swap_synchronization() {
        for synchronization in [
            LocalFileSynchronization::None,
            LocalFileSynchronization::Files,
            #[cfg(unix)]
            LocalFileSynchronization::FilesAndDirectories,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let filesystem = LocalFileSystem.with_synchronization(synchronization);
            let root = FileSystemPath::new(Arc::new(filesystem), directory.path());
            check_file_system_compare_and_swap(&root.join("record"));
            assert_eq!(root.list(), Ok(vec!["record".to_string(), "record.ryft-lock".to_string()]));
        }
    }

    #[test]
    fn test_local_file_system_compare_and_swap_first_writer() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let ready = Barrier::new(2);
        let results = thread::scope(|scope| {
            let writers = [b"first", b"other"].map(|bytes| {
                let ready = &ready;
                let record = &record;
                scope.spawn(move || {
                    ready.wait();
                    record.compare_and_swap(None, bytes)
                })
            });
            writers.map(|writer| writer.join().unwrap())
        });

        let conflict = Err(FileSystemError::Conflict { path: record.to_string() });
        match record.read().unwrap().as_slice() {
            b"first" => assert_eq!(results, [Ok(()), conflict]),
            b"other" => assert_eq!(results, [conflict, Ok(())]),
            bytes => panic!("unexpected published bytes {bytes:?}"),
        }
        assert_eq!(root.join("record.ryft-lock").size(), Ok(0));
        assert_eq!(root.join("record.ryft-pending").exists(), Ok(false));
    }

    #[test]
    fn test_local_file_system_compare_and_swap_reserved_names() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        for name in ["record.ryft-lock", "record.RYFT-LOCK", "record.ryft-pending"] {
            let path = root.join(name);
            assert_eq!(
                path.compare_and_swap(None, b"other"),
                Err(FileSystemError::InvalidArgument {
                    message: format!("`{path}` is reserved for local conditional writes"),
                })
            );
        }
        assert_eq!(root.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_local_file_system_compare_and_swap_lock_collision() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let lock = root.join("record.ryft-lock");
        let pending = root.join("record.ryft-pending");
        record.write(b"old").unwrap();
        pending.write(b"partial").unwrap();
        lock.write(b"unrelated").unwrap();
        assert_eq!(
            record.compare_and_swap(Some(b"old"), b"new"),
            Err(FileSystemError::InvalidFile {
                path: lock.to_string(),
                message: "a conditional write lock must be an empty regular file".to_string(),
            })
        );
        assert_eq!(lock.read(), Ok(b"unrelated".to_vec()));
        assert_eq!(record.read(), Ok(b"old".to_vec()));
        assert_eq!(pending.read(), Ok(b"partial".to_vec()));

        lock.remove().unwrap();
        lock.create_directory().unwrap();
        assert!(matches!(
            record.compare_and_swap(Some(b"old"), b"new"),
            Err(FileSystemError::InvalidFile { path, .. } | FileSystemError::Io { path, .. })
                if path == lock.to_string(),
        ));
        assert_eq!(lock.is_directory(), Ok(true));
        assert_eq!(record.read(), Ok(b"old".to_vec()));
        assert_eq!(pending.read(), Ok(b"partial".to_vec()));
    }

    #[cfg(windows)]
    #[test]
    fn test_local_file_system_compare_and_swap_sharing_violation() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let lock = root.join("record.ryft-lock");
        record.compare_and_swap(None, b"old").unwrap();

        // Deny other opens of the lock. A writer must report the failure before staging any bytes.
        let handle = File::options().read(true).share_mode(0).open(lock.path()).unwrap();
        assert!(matches!(
            record.compare_and_swap(Some(b"old"), b"new"),
            Err(FileSystemError::Io { path, message })
                if path == lock.to_string() && message.starts_with(
                    "conditional writes require an exclusive file lock: ",
                ),
        ));
        assert_eq!(record.read(), Ok(b"old".to_vec()));
        assert_eq!(root.join("record.ryft-pending").exists(), Ok(false));

        // Closing the handle allows the writer to reopen the same lock and retry.
        drop(handle);
        assert_eq!(record.compare_and_swap(Some(b"old"), b"new"), Ok(()));
        assert_eq!(record.read(), Ok(b"new".to_vec()));
        assert_eq!(lock.size(), Ok(0));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_compare_and_swap_lock_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let lock = root.join("record.ryft-lock");
        let other = root.join("other");
        other.write(&[]).unwrap();
        symlink(other.path(), lock.path()).unwrap();

        assert_eq!(
            record.compare_and_swap(None, b"first"),
            Err(FileSystemError::InvalidFile {
                path: lock.to_string(),
                message: "a conditional write lock must be an empty regular file".to_string(),
            })
        );
        assert_eq!(record.exists(), Ok(false));
        assert_eq!(fs::read_link(lock.path()).unwrap(), other.path());
        assert_eq!(other.read(), Ok(Vec::new()));
    }

    #[test]
    fn test_local_file_system_compare_and_swap_interrupted_write() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let pending = root.join("record.ryft-pending");

        // An interrupted writer may leave the staging file before the first publication or during an update.
        pending.write(b"partial").unwrap();
        assert_eq!(record.compare_and_swap(None, b"first"), Ok(()));
        assert_eq!(record.read(), Ok(b"first".to_vec()));

        pending.write(b"partial").unwrap();
        let other = root.join("other");
        fs::hard_link(pending.path(), other.path()).unwrap();
        assert_eq!(record.compare_and_swap(Some(b"first"), b"second"), Ok(()));
        assert_eq!(record.read(), Ok(b"second".to_vec()));
        assert_eq!(pending.exists(), Ok(false));
        assert_eq!(other.read(), Ok(b"partial".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_compare_and_swap_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let pending = root.join("record.ryft-pending");
        record.write(b"old").unwrap();
        symlink(record.path(), pending.path()).unwrap();

        assert!(matches!(
            record.compare_and_swap(Some(b"old"), b"new"),
            Err(FileSystemError::Io { path, .. }) if path == pending.to_string(),
        ));
        assert_eq!(fs::read_link(pending.path()).unwrap(), record.path());
        assert_eq!(record.read(), Ok(b"old".to_vec()));
    }

    #[test]
    fn test_local_file_system_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("streamed");
        fs::write(&path, b"previous contents").unwrap();
        let mut writer = LocalFileSystem.writer(&path, &TransferContext::default()).unwrap();
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(fs::read(&path).unwrap(), b"abc");

        // With no buffer space, the first write reaches the file before the final flush.
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(0));
        let mut writer = LocalFileSystem.writer(&path, &context).unwrap();
        writer.write_all(b"direct").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"direct");
        assert_eq!(writer.finish(), Ok(()));
    }

    #[test]
    fn test_local_file_system_writer_without_synchronization() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::None);
        let path = FileSystemPath::new(Arc::new(filesystem), directory.path().join("file"));
        let mut writer = path.writer().unwrap();
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.finish(), Ok(()));
        let mut shared = path.shared_writer().unwrap();
        shared.seek(SeekFrom::Start(1)).unwrap();
        shared.write_all(b"z").unwrap();
        assert_eq!(shared.finish(), Ok(()));
        assert_eq!(path.read(), Ok(b"azc".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_writer_directory_synchronization_failure() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
        let root = FileSystemPath::new(Arc::new(filesystem), directory.path());
        let parent = root.join("before");
        parent.create_directory().unwrap();
        let mut writer = parent.join("one").writer().unwrap();
        let mut shared = parent.join("two").shared_writer().unwrap();
        writer.write_all(b"one").unwrap();
        shared.write_all(b"two").unwrap();

        // The open files can still be flushed, but the original directory can no longer be synchronized.
        let moved = root.join("after");
        parent.rename(&moved).unwrap();
        let error = FileSystemError::from_io_error(parent.path().display(), File::open(parent.path()).unwrap_err());
        assert_eq!(writer.finish(), Err(error.clone()));
        assert_eq!(shared.finish(), Err(error));
        assert_eq!(moved.join("one").read(), Ok(b"one".to_vec()));
        assert_eq!(moved.join("two").read(), Ok(b"two".to_vec()));
    }

    #[test]
    fn test_local_file_system_shared_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("shared"));

        // Flush the first byte before opening the second writer so an accidental truncation would be visible. Seeking
        // the second writer must also leave the first cursor at byte one.
        let mut first = path.shared_writer().unwrap();
        first.write_all(b"a").unwrap();
        first.flush().unwrap();
        let mut second = path.shared_writer().unwrap();
        second.seek(SeekFrom::Start(2)).unwrap();
        second.write_all(b"cd").unwrap();
        first.write_all(b"b").unwrap();
        assert_eq!(second.finish(), Ok(()));
        assert_eq!(first.finish(), Ok(()));
        assert_eq!(path.read(), Ok(b"abcd".to_vec()));
    }

    #[test]
    fn test_lock_record_process_exit() {
        const CHILD_ROOT: &str = "RYFT_TEST_LOCK_ROOT";
        if let Some(path) = env::var_os(CHILD_ROOT) {
            let root = FileSystemPath::local(path);
            let sibling = File::options().write(true).open(root.join("record.ryft-lock").path()).unwrap();
            assert!(matches!(sibling.try_lock(), Err(TryLockError::WouldBlock)));

            // Exit without dropping the second lock or publishing the partial write.
            let _lock = lock_record(root.join("other").path()).unwrap();
            root.join("other.ryft-pending").write(b"partial").unwrap();
            process::exit(0);
        }

        let directory = tempfile::tempdir().unwrap();
        let root = FileSystemPath::local(directory.path());
        let record = root.join("record");
        let other = root.join("other");

        // Keep a handle to the original lock across both publication and replacement.
        let lock = lock_record(record.path()).unwrap();
        lock.unlock().unwrap();
        assert_eq!(record.compare_and_swap(None, b"one"), Ok(()));
        assert_eq!(record.compare_and_swap(Some(b"one"), b"two"), Ok(()));
        lock.try_lock().unwrap();

        // The child opens the current sibling name and must contend with the original handle.
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", "filesystems::local::tests::test_lock_record_process_exit"])
            .env(CHILD_ROOT, directory.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(root.join("other.ryft-pending").read(), Ok(b"partial".to_vec()));
        assert_eq!(other.compare_and_swap(None, b"first"), Ok(()));
        assert_eq!(root.join("other.ryft-pending").exists(), Ok(false));

        assert_eq!(record.read(), Ok(b"two".to_vec()));
        assert_eq!(other.read(), Ok(b"first".to_vec()));
    }

    #[test]
    fn test_lock_error() {
        let sibling = Path::new("run.ryft-lock");
        let error = Error::new(ErrorKind::Unsupported, "unsupported operation");
        assert_eq!(
            lock_error(sibling, error),
            FileSystemError::Unsupported {
                path: "run.ryft-lock".to_string(),
                message: "conditional writes require an exclusive file lock: unsupported operation".to_string(),
            },
        );

        let error = Error::new(ErrorKind::PermissionDenied, "access denied");
        assert_eq!(
            lock_error(sibling, error),
            FileSystemError::Io {
                path: "run.ryft-lock".to_string(),
                message: "conditional writes require an exclusive file lock: access denied".to_string(),
            },
        );
    }
}
