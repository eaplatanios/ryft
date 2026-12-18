//! [`LocalFileSystem`] saves checkpoints through the standard library's [`fs`] module. A local save normally writes
//! into a temporary directory and publishes the completed checkpoint with one atomic rename. Other processes can fill
//! disjoint regions of the same file through [`FileSystem::shared_writer`].
//!
//! To edit a published checkpoint, [`FileSystem::compare_and_swap`] locks the containing directory while it checks
//! and replaces the metadata file. This requires a file system that supports exclusive directory locks and atomic
//! file replacement. Readers can open the old or new file throughout the update.
//!
//! [`FileSystem::read_ranges_into`] opens the file once and checks its size once, even when the requested rows are
//! separated by gaps. Each read goes directly into its part of the destination buffer.
//!
//! With a finite [write budget](crate::MemoryLimits), local writers skip their usual buffering. This leaves the entire
//! budget available for assembling and transferring array data.
//!
//! [`FileSystem::write`] and [`FileWriter::finish`] synchronize each file before returning success. This puts file
//! synchronization before publication. Ryft does not synchronize the containing directory, so a power failure can still
//! lose the rename.
//!
//! On Apple platforms Ryft uses `fsync` to hand data to the drive without waiting for the drive to empty its cache.
//! This costs less per file than the `F_FULLFSYNC` request that [`File::sync_all`] makes there, but a power failure can
//! lose cached writes. Other platforms use [`File::sync_all`].

use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, absolute};

#[cfg(target_vendor = "apple")]
use std::os::fd::AsRawFd;

use crate::filesystems::{
    DirectoryEntry, FileSystem, FileWriter, LOCAL_FILE_SYSTEM, ListingMode, SeekableFileWriter, StorageLocation,
    buffer_range, read_buffer, read_ranges, validate_range,
};
use crate::memory::Budget;
use crate::statistics::Reservation;
use crate::{CheckpointError, CheckpointOperationContext};

/// A [`FileSystem`] with real directories, atomic renames and shared writes. See the [synchronization guarantees](self)
/// for what can survive a power failure.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalFileSystem;

impl FileSystem for LocalFileSystem {
    #[inline]
    fn supports_atomic_renames(&self) -> bool {
        true
    }

    #[inline]
    fn supports_shared_writes(&self) -> bool {
        true
    }

    fn storage_location(&self, path: &Path) -> Result<StorageLocation, CheckpointError> {
        // Resolve links in the longest existing ancestor. A missing parent followed by `..` would change how
        // the path resolves as directories are created, so reject that case.
        let path = absolute(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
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
                Err(error) => return Err(CheckpointError::from_io_error(ancestor, error)),
            }
        }
    }

    fn exists(&self, path: &Path) -> Result<bool, CheckpointError> {
        path.try_exists().map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn is_directory(&self, path: &Path) -> Result<bool, CheckpointError> {
        match fs::metadata(path) {
            Ok(metadata) => Ok(metadata.is_dir()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(CheckpointError::from_io_error(path, error)),
        }
    }

    fn is_symlink(&self, path: &Path) -> Result<bool, CheckpointError> {
        // A trailing separator can cause the lookup to follow a directory link. Inspect the link itself so checkpoint
        // removal leaves its target intact.
        match fs::symlink_metadata(path.components().as_path()) {
            Ok(metadata) => Ok(metadata.is_symlink()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(CheckpointError::from_io_error(path, error)),
        }
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, CheckpointError> {
        let mut children = Vec::new();
        for entry in fs::read_dir(path).map_err(|error| CheckpointError::from_io_error(path, error))? {
            let entry = entry.map_err(|error| CheckpointError::from_io_error(path, error))?;
            let name = match entry.file_name().into_string() {
                Ok(name) => name,
                Err(_) if mode == ListingMode::Discovery => continue,
                Err(_) => {
                    return Err(CheckpointError::InvalidFile {
                        path: path.display().to_string(),
                        message: "a child name is not valid Unicode".to_string(),
                    });
                }
            };

            // Listing a history of steps needs only their names. Avoid a metadata query per step.
            let size = match mode {
                ListingMode::Discovery => None,
                ListingMode::Strict => {
                    let metadata =
                        entry.metadata().map_err(|error| CheckpointError::from_io_error(&entry.path(), error))?;
                    metadata.is_file().then_some(metadata.len())
                }
            };

            children.push(DirectoryEntry::new(name, size));
        }
        children.sort_unstable_by(|left, right| left.name().cmp(right.name()));
        Ok(children)
    }

    fn create_directory(&self, path: &Path) -> Result<(), CheckpointError> {
        fs::create_dir_all(path).map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn remove(&self, path: &Path) -> Result<(), CheckpointError> {
        let path = path.components().as_path();
        let result = if self.is_directory(path)? { fs::remove_dir_all(path) } else { fs::remove_file(path) };
        result.map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), CheckpointError> {
        // A local rename can replace the destination. Check links separately because `exists` returns false for
        // a dangling link. Callers still need to exclude concurrent creation between the checks and the rename.
        if self.exists(to)? || self.is_symlink(to)? {
            return Err(CheckpointError::Io {
                path: to.display().to_string(),
                message: "the destination already exists".to_string(),
            });
        }
        fs::rename(from, to).map_err(|error| CheckpointError::from_io_error(to, error))
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CheckpointError> {
        fs::read(path).map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let length = validate_range(path, &range)?;
        let (mut file, size) = open_file(path)?;
        seek_range(path, &mut file, size, range)?;

        let mut bytes = read_buffer(path.display(), length)?;
        file.read_exact(&mut bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(bytes)
    }

    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &CheckpointOperationContext,
    ) -> Result<(), CheckpointError> {
        let range = buffer_range(path, offset, buffer.len())?;
        self.read_ranges_into(path, &mut std::iter::once(range), buffer, context)
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &CheckpointOperationContext,
    ) -> Result<(), CheckpointError> {
        let mut file = None;
        for request in read_ranges(path, ranges, buffer) {
            context.check_cancellation()?;
            let (range, bytes) = request?;
            let (file, size) = match &mut file {
                Some(open) => open,
                None => file.insert(open_file(path)?),
            };
            seek_range(path, file, *size, range)?;
            file.read_exact(bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
        }
        Ok(())
    }

    fn size(&self, path: &Path) -> Result<u64, CheckpointError> {
        Ok(fs::metadata(path).map_err(|error| CheckpointError::from_io_error(path, error))?.len())
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &CheckpointOperationContext) -> Result<(), CheckpointError> {
        context.check_cancellation()?;
        let mut file = File::create(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
        file.write_all(bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
        synchronize(&file).map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), CheckpointError> {
        // A lock on the file itself would stay with the old inode after replacement. The directory is stable even
        // when the first writer has yet to create the file.
        let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let directory = File::open(parent).map_err(|error| CheckpointError::from_io_error(parent, error))?;
        directory.lock().map_err(|error| CheckpointError::from_io_error(parent, error))?;

        let matches = match (fs::symlink_metadata(path), expected) {
            (Ok(metadata), Some(bytes)) => {
                metadata.is_file() && metadata.len() == bytes.len() as u64 && self.read(path)? == bytes
            }
            (Ok(_), None) => false,
            (Err(error), _) if error.kind() == ErrorKind::NotFound => expected.is_none(),
            (Err(error), _) => return Err(CheckpointError::from_io_error(path, error)),
        };
        if !matches {
            return Err(CheckpointError::Io {
                path: path.display().to_string(),
                message: "the file no longer matches the expected contents".to_string(),
            });
        }

        // Only remove a staging file that this call created. Another entry or a previous interrupted write can
        // already occupy the name.
        let staged = path.with_added_extension("ryft-pending");

        let mut file = File::create_new(&staged).map_err(|error| CheckpointError::from_io_error(&staged, error))?;
        let written = file.write_all(replacement).and_then(|()| synchronize(&file));

        // Close the staged file before renaming it or removing it after a failed write.
        drop(file);

        if let Err(error) = written.and_then(|()| fs::rename(&staged, path)) {
            let cleanup = fs::remove_file(&staged).map_err(|error| CheckpointError::from_io_error(&staged, error));
            return Err(CheckpointError::from_io_error(path, error).with_recovery(cleanup));
        }

        Ok(())
    }

    fn writer(
        &self,
        path: &Path,
        context: &CheckpointOperationContext,
    ) -> Result<Box<dyn FileWriter>, CheckpointError> {
        context.check_cancellation()?;
        let file = File::create(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(Box::new(LocalFileWriter::new(path, file, context)))
    }

    fn shared_writer(
        &self,
        path: &Path,
        context: &CheckpointOperationContext,
    ) -> Result<Box<dyn SeekableFileWriter>, CheckpointError> {
        context.check_cancellation()?;
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(Box::new(LocalFileWriter::new(path, file, context)))
    }
}

/// Buffers local writes. [`FileWriter::finish`] flushes the buffer before synchronizing the underlying file.
struct LocalFileWriter {
    /// Path to include in errors that surface only when finishing the file.
    path: String,

    /// Each writer has a separate buffer and file cursor, including writers that share a file.
    writer: BufWriter<File>,

    /// Count the local buffer until the writer releases it.
    _reservation: Reservation,
}

impl LocalFileWriter {
    /// Leaves the caller's entire write budget available when a limit applies.
    fn new(path: &Path, file: File, context: &CheckpointOperationContext) -> Self {
        let writer = if Budget::Write.capacity(context) == usize::MAX {
            BufWriter::new(file)
        } else {
            BufWriter::with_capacity(0, file)
        };

        // Keep the buffer in the memory statistics until the writer releases it, even between writes.
        let reservation = context.recorder().reserve(writer.capacity());

        Self { path: path.display().to_string(), writer, _reservation: reservation }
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
    fn finish(mut self: Box<Self>) -> Result<(), CheckpointError> {
        self.writer
            .flush()
            .and_then(|()| synchronize(self.writer.get_ref()))
            .map_err(|error| CheckpointError::Io { path: self.path.clone(), message: error.to_string() })
    }
}

/// Reads the size from the same handle that will supply the file contents.
fn open_file(path: &Path) -> Result<(File, u64), CheckpointError> {
    let file = File::open(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
    let size = file.metadata().map_err(|error| CheckpointError::from_io_error(path, error))?.len();
    Ok((file, size))
}

/// Checks the range before allocating or reading. A seek alone can succeed past the end of the file, where even an
/// empty range must fail.
fn seek_range(path: &Path, file: &mut File, size: u64, range: Range<u64>) -> Result<(), CheckpointError> {
    if range.end > size {
        return Err(CheckpointError::Io {
            path: path.display().to_string(),
            message: format!("byte range {}..{} exceeds the file size of {size} bytes", range.start, range.end),
        });
    }

    file.seek(SeekFrom::Start(range.start))
        .map_err(|error| CheckpointError::from_io_error(path, error))?;
    Ok(())
}

/// Synchronizes file contents and metadata with [`File::sync_all`]. The [containing directory](self) can still lose a
/// rename on power failure.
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

        let error = std::io::Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    use pretty_assertions::assert_eq;

    use crate::filesystems::CheckpointPath;
    use crate::filesystems::tests::{
        check_file_system_compare_and_swap, check_file_system_list, check_file_system_read_range,
        check_file_system_read_range_into, check_file_system_read_ranges_into, check_file_system_rename,
    };
    use crate::{Cancellation, MemoryLimits};

    use super::*;

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_storage_location() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source");
        fs::create_dir(&source).unwrap();
        let alias = directory.path().join("alias");
        symlink(&source, &alias).unwrap();
        let source = LocalFileSystem.storage_location(&source).unwrap();
        let child = LocalFileSystem.storage_location(&alias.join("new/checkpoint")).unwrap();
        let sibling = LocalFileSystem.storage_location(&directory.path().join("source2/checkpoint")).unwrap();
        assert!(source.is_ancestor_of(&child));
        assert!(!source.is_ancestor_of(&sibling));
    }

    #[test]
    fn test_local_file_system_list() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_list(&CheckpointPath::from(directory.path()));
        let children = LocalFileSystem.list(directory.path(), ListingMode::Discovery).unwrap();
        assert_eq!(children, [DirectoryEntry::new("metadata", None), DirectoryEntry::new("step%_1", None)]);
    }

    #[test]
    fn test_local_file_system_create_directory() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(directory.path()).join("a/b");
        assert_eq!(path.exists(), Ok(false));
        assert_eq!(path.is_directory(), Ok(false));

        assert_eq!(path.create_directory(), Ok(()));
        assert_eq!(path.is_directory(), Ok(true));
        assert_eq!(path.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_local_file_system_remove_missing() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing");
        assert!(matches!(
            LocalFileSystem.remove(&missing),
            Err(CheckpointError::Io { path, .. }) if path == missing.display().to_string(),
        ));
    }

    #[test]
    fn test_local_file_system_rename() {
        let directory = tempfile::tempdir().unwrap();
        assert!(LocalFileSystem.supports_atomic_renames());
        check_file_system_rename(&CheckpointPath::from(directory.path()));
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
            Err(CheckpointError::Io {
                path: destination.display().to_string(),
                message: "the destination already exists".to_string(),
            }),
        );
        assert_eq!(fs::read(&source).unwrap(), b"data");
        assert_eq!(fs::read_link(&destination).unwrap(), Path::new("missing"));
    }

    #[test]
    fn test_local_file_system_read_range() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(directory.path()).join("file");
        check_file_system_read_range(&path);

        assert_eq!(
            path.read_range(3..5),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "byte range 3..5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
        assert_eq!(
            path.read_range(5..5),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "byte range 5..5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_local_file_system_read_range_into() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_read_range_into(&CheckpointPath::from(directory.path()).join("file"));
    }

    #[test]
    fn test_local_file_system_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("file"));
        check_file_system_read_ranges_into(&path);
    }

    #[cfg(unix)]
    #[test]
    fn test_local_file_system_read_ranges_into_reuses_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("file"));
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
    fn test_local_file_system_write_cancelled() {
        let directory = tempfile::tempdir().unwrap();
        let file = CheckpointPath::local(directory.path().join("model"));
        file.write(b"saved").unwrap();

        // Check cancellation before opening the file for writing, since opening it would truncate the old data.
        let context = CheckpointOperationContext::default();
        let interrupted = file.clone().with_context(&context);
        assert_eq!(context.cancel(), Cancellation::Requested);
        assert_eq!(interrupted.write(b"replacement"), Err(CheckpointError::Cancelled));
        assert!(matches!(interrupted.writer(), Err(CheckpointError::Cancelled)));
        assert_eq!(file.read(), Ok(b"saved".to_vec()));
    }

    #[test]
    fn test_local_file_system_compare_and_swap() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let record = root.join("record");
        check_file_system_compare_and_swap(&record);
        assert_eq!(root.list(), Ok(vec!["record".to_string()]));

        // The staging name belongs to an unrelated entry. Neither a failed update nor cleanup may touch it.
        let sibling = root.join("record.ryft-pending");
        sibling.create_directory().unwrap();
        sibling.join("data").write(b"untouched").unwrap();
        let current = record.read().unwrap();
        assert!(matches!(
            record.compare_and_swap(Some(&current), b"new"),
            Err(CheckpointError::Io { path, .. }) if path == sibling.to_string(),
        ));
        assert_eq!(record.read(), Ok(current));
        assert_eq!(sibling.list(), Ok(vec!["data".to_string()]));
        assert_eq!(sibling.join("data").read(), Ok(b"untouched".to_vec()));
    }

    #[test]
    fn test_local_file_system_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("streamed");
        fs::write(&path, b"previous contents").unwrap();
        let mut writer = LocalFileSystem.writer(&path, &CheckpointOperationContext::default()).unwrap();
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(fs::read(&path).unwrap(), b"abc");

        // With no buffer space, the first write reaches the file before the final flush.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(0));
        let mut writer = LocalFileSystem.writer(&path, &context).unwrap();
        writer.write_all(b"direct").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"direct");
        assert_eq!(writer.finish(), Ok(()));
    }

    #[test]
    fn test_local_file_system_shared_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("shared"));
        assert!(path.filesystem().supports_shared_writes());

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
}
