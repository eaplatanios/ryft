//! Local file system, which stores checkpoints with the standard library's [`fs`] module.
//!
//! The local file system synchronizes each file before [`FileSystem::write`] or [`FileWriter::finish`] returns. This
//! puts file synchronization before checkpoint finalization. Directories are not synchronized, so a power failure can
//! still lose the rename that publishes the checkpoint.
//!
//! On Apple platforms the writer uses `fsync`. This hands the data to the drive without waiting for it to empty its
//! cache. It costs less per file than the `F_FULLFSYNC` request that [`File::sync_all`] makes there, but cached writes
//! can be lost on power failure. On other platforms the writer calls [`File::sync_all`].

use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
#[cfg(target_vendor = "apple")]
use std::os::fd::AsRawFd;
use std::path::Path;

use crate::CheckpointError;
use crate::filesystems::{FileSystem, FileWriter, SharedFileWriter, buffer_range, read_buffer, validate_range};

// TODO(eaplatanios): Review this module.

/// [`FileSystem`] of the local machine, which has real directories, renames them atomically, and synchronizes every
/// file that it writes to durable storage (refer to the [module documentation](self)).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalFileSystem;

impl FileSystem for LocalFileSystem {
    #[inline]
    fn supports_atomic_rename(&self) -> bool {
        true
    }

    #[inline]
    fn supports_shared_writes(&self) -> bool {
        true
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
        // Strip trailing separators so the final component is inspected without following it.
        match fs::symlink_metadata(path.components().as_path()) {
            Ok(metadata) => Ok(metadata.is_symlink()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(CheckpointError::from_io_error(path, error)),
        }
    }

    fn list(&self, path: &Path) -> Result<Vec<String>, CheckpointError> {
        // Names that are not valid Unicode cannot be checkpoint names, so they are skipped.
        let mut names = Vec::new();
        for entry in fs::read_dir(path).map_err(|error| CheckpointError::from_io_error(path, error))? {
            let entry = entry.map_err(|error| CheckpointError::from_io_error(path, error))?;
            if let Ok(name) = entry.file_name().into_string() {
                names.push(name);
            }
        }
        names.sort();
        Ok(names)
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
        // A local rename can replace an existing file, including a dangling symbolic link.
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
        let mut file = open_range(path, range)?;

        let mut bytes = read_buffer(path.display(), length)?;
        file.read_exact(&mut bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(bytes)
    }

    fn read_range_into(&self, path: &Path, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        let range = buffer_range(path, offset, buffer.len())?;
        open_range(path, range)?
            .read_exact(buffer)
            .map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn size(&self, path: &Path) -> Result<u64, CheckpointError> {
        Ok(fs::metadata(path).map_err(|error| CheckpointError::from_io_error(path, error))?.len())
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), CheckpointError> {
        let mut file = File::create(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
        file.write_all(bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
        synchronize(&file).map_err(|error| CheckpointError::from_io_error(path, error))
    }

    fn writer(&self, path: &Path) -> Result<Box<dyn FileWriter>, CheckpointError> {
        let file = File::create(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(Box::new(LocalFileWriter { path: path.display().to_string(), writer: BufWriter::new(file) }))
    }

    fn shared_writer(&self, path: &Path) -> Result<Box<dyn SharedFileWriter>, CheckpointError> {
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| CheckpointError::from_io_error(path, error))?;
        Ok(Box::new(LocalFileWriter { path: path.display().to_string(), writer: BufWriter::new(file) }))
    }
}

/// [`FileWriter`] of a local file, which buffers writes, and flushes and synchronizes them to durable storage when it
/// is finished.
struct LocalFileWriter {
    /// Path of the file, which is used in diagnostics.
    path: String,

    /// Buffered writer of the file.
    writer: BufWriter<File>,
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

/// Checks the end of a range before allocating its buffer and positions the file at its start. Seeking alone also
/// succeeds past the end of a file, even when the requested range is empty.
fn open_range(path: &Path, range: Range<u64>) -> Result<File, CheckpointError> {
    let mut file = File::open(path).map_err(|error| CheckpointError::from_io_error(path, error))?;
    let size = file.metadata().map_err(|error| CheckpointError::from_io_error(path, error))?.len();
    if range.end > size {
        return Err(CheckpointError::Io {
            path: path.display().to_string(),
            message: format!("byte range {}..{} exceeds the file size of {size} bytes", range.start, range.end),
        });
    }

    file.seek(SeekFrom::Start(range.start))
        .map_err(|error| CheckpointError::from_io_error(path, error))?;
    Ok(file)
}

/// Synchronizes the contents and the metadata of `file` to durable storage, as the [module documentation](self)
/// describes.
#[cfg(not(target_vendor = "apple"))]
fn synchronize(file: &File) -> std::io::Result<()> {
    file.sync_all()
}

/// Synchronizes the contents and the metadata of `file` to durable storage with a plain `fsync`, as the
/// [module documentation](self) describes.
#[cfg(target_vendor = "apple")]
fn synchronize(file: &File) -> std::io::Result<()> {
    loop {
        // SAFETY: `file` is open for the duration of the call, so its descriptor is valid, and `fsync` neither retains
        // the descriptor nor accesses memory of this process.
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
    use pretty_assertions::assert_eq;

    use crate::filesystems::CheckpointPath;
    use crate::filesystems::tests::{
        check_file_system_list, check_file_system_read_range, check_file_system_read_range_into,
        check_file_system_rename,
    };

    use super::*;

    #[test]
    fn test_local_file_system_list() {
        let directory = tempfile::tempdir().unwrap();
        check_file_system_list(&CheckpointPath::from(directory.path()));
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
        assert!(LocalFileSystem.supports_atomic_rename());
        check_file_system_rename(&CheckpointPath::from(directory.path()));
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
    fn test_local_file_system_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("streamed");
        let mut writer = LocalFileSystem.writer(&path).unwrap();
        writer.write_all(b"abc").unwrap();
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(fs::read(&path).unwrap(), b"abc");
    }

    #[test]
    fn test_local_file_system_shared_writer() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("shared"));
        assert!(path.filesystem().supports_shared_writes());

        // Opening a second writer must preserve earlier writes. The two cursors advance independently.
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
