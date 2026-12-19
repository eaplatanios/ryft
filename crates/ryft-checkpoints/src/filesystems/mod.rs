//! A [`CheckpointPath`] tells Ryft where to find a checkpoint and which [`FileSystem`] to use. Paths you derive with
//! [`CheckpointPath::join`] share the original path's file system and [`CheckpointOperationContext`].
//!
//! Functions that accept `impl Into<CheckpointPath>` use the shared [`struct@LocalFileSystem`] when you pass a borrowed
//! [`Path`], a [`PathBuf`] or a string slice. For S3, Google Cloud Storage or Azure Blob Storage, enable `object-store`
//! on `ryft-checkpoints` and wrap a store from the [`object_store`](https://docs.rs/object_store) crate in an
//! `ObjectStoreFileSystem`. Pass that file system in an [`Arc`] to [`CheckpointPath::new`].
//!
//! # Locating and Listing Checkpoints
//!
//! A [`FileSystem`] resolves each [`StorageLocation`] before a copy so Ryft can reject destinations inside the source.
//! Two handles can reach the same location through different prefixes or local aliases. Wrappers should delegate
//! [`FileSystem::storage_location`] to the file system that owns the storage.
//!
//! [`CheckpointPath::list`] uses [`ListingMode::Discovery`] to find readable names among unrelated files. When
//! validating or copying entries, Ryft uses [`ListingMode::Strict`] so a name that cannot be reopened stops the
//! operation. A [`DirectoryEntry`] can carry the size of a file along with its name.
//!
//! # Writing and Publishing a Checkpoint
//!
//! A [`FileWriter`] accepts successive writes to one file. Call [`FileWriter::finish`] after the last write. For
//! example, the object store writer buffers up to 64 MiB and uploads larger files one part at a time. Finishing the
//! writer publishes that one object.
//!
//! If [`FileSystem::supports_shared_writes`] returns `true`, each process can open its own [`SeekableFileWriter`] with
//! [`FileSystem::shared_writer`]. Assign each process a separate byte range and have it finish its own writer. Object
//! stores require a single writer per object.
//!
//! After all writers finish, [`Context::save_checkpointables`](crate::Context::save_checkpointables) publishes the
//! checkpoint. [`FileSystem::supports_atomic_renames`] determines the default [mode](crate::PublicationMode).
//! On local disks Ryft renames a temporary directory in one step. On object stores, keys with a common prefix form
//! a directory. Creating the directory writes nothing, and renaming it copies and deletes individual objects.
//! Ryft writes a commit file last so readers can tell when the whole checkpoint is complete.
//!
//! # Reading Part of a File
//!
//! Use [`CheckpointPath::reader`] to seek to an array in a large file and read its bytes on demand. Opening the reader
//! queries the file size. Seeking changes the cursor, and only a read requests data from storage.
//!
//! If you know the ranges up front, [`CheckpointPath::read_ranges_into`] gathers them into one buffer. For example,
//! you can read the first few columns of each row of a matrix without fetching the intervening columns. On remote
//! storage, [allowing a few extra bytes](FileSystem::maximum_extra_read_bytes) can reduce the number of requests.

use std::collections::HashMap;
use std::fmt::{Debug, Display, Formatter};
use std::io::{Error as IoError, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::memory::Budget;
use crate::paths::{TEMPORARY_DIRECTORY_SUFFIX, is_child_name};
use crate::statistics::StatisticsRecorder;
use crate::{CheckpointError, CheckpointOperationContext};

pub mod local;

#[cfg(feature = "object-store")]
pub mod objects;

pub use local::{LocalFileSynchronization, LocalFileSystem};

#[cfg(feature = "object-store")]
pub use objects::ObjectStoreFileSystem;

/// Suffix reserved for the stable lock file of a local conditional write.
pub(crate) const LOCK_SUFFIX: &str = ".ryft-lock";

/// Suffix reserved for the file a local conditional write stages next to the published record.
pub(crate) const PENDING_SUFFIX: &str = ".ryft-pending";

/// Directory used for temporary array shards before a format assembles them into the final checkpoint.
pub(crate) const SHARDS_DIRECTORY_NAME: &str = "_shards";

/// Number of ranges gathered at once. The table takes 4 KiB even when reading millions of rows.
pub(crate) const RANGE_BATCH_SIZE: usize = 256;

/// Identifies a path in the underlying storage, even when multiple file system handles expose it under different names.
/// Ryft compares these locations before staging an edit or copying a directory into a new destination.
#[derive(Clone, Debug)]
pub struct StorageLocation {
    /// All views of the same storage share this allocation.
    storage: Arc<dyn Debug + Send + Sync>,

    /// Optional identity shared by independently opened clients of the same store.
    storage_id: Option<Arc<str>>,

    /// Normalized path including any prefix configured on the file system.
    path: PathBuf,
}

impl StorageLocation {
    /// Pairs a normalized path with a shared handle. Use the same [`Arc`] or a matching
    /// [storage identifier](Self::with_storage_id) for every view of one store. A wrapper can delegate to the
    /// underlying [`FileSystem::storage_location`].
    #[inline]
    pub fn new(storage: Arc<dyn Debug + Send + Sync>, path: impl Into<PathBuf>) -> Self {
        Self { storage, storage_id: None, path: path.into() }
    }

    /// Identifies a storage namespace across independent clients. Use the same identifier for all views of the
    /// same root, excluding any prefix. A shared handle always identifies the same storage.
    #[inline]
    pub fn with_storage_id(mut self, id: impl Into<Arc<str>>) -> Self {
        self.storage_id = Some(id.into());
        self
    }

    /// Returns whether `other` lies strictly below this location in the same storage.
    #[inline]
    pub fn is_ancestor_of(&self, other: &Self) -> bool {
        self.path != other.path && self.contains(other)
    }

    /// Includes the location itself so aliases of a single replica cannot count as separate copies.
    pub(crate) fn contains(&self, other: &Self) -> bool {
        let shared = Arc::ptr_eq(&self.storage, &other.storage)
            || (self.storage_id.is_some() && self.storage_id == other.storage_id);
        shared && other.path.starts_with(&self.path)
    }
}

/// Determines how [`FileSystem::list`] handles names that cannot be represented by a checkpoint path.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ListingMode {
    /// Find checkpoints among unrelated files. Skip unrepresentable names and return each visible name once.
    Discovery,

    /// Account for every child when copying, validating or cleaning up a staged checkpoint. Reject any omission
    /// or ambiguity, including an object that shares its key with a directory.
    Strict,
}

/// One immediate child returned by [`FileSystem::list`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectoryEntry {
    /// Name relative to the listed directory.
    name: String,

    /// File size in bytes when available.
    size: Option<u64>,
}

impl DirectoryEntry {
    /// Creates an entry for a file or directory. Pass [`None`] for directories and files of unknown size.
    #[inline]
    pub fn new(name: impl Into<String>, size: Option<u64>) -> Self {
        Self { name: name.into(), size }
    }

    /// Returns the child name to pass to [`CheckpointPath::join`].
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the file size in bytes when known. An empty file has size `Some(0)`.
    #[inline]
    pub fn size(&self) -> Option<u64> {
        self.size
    }
}

/// Provides file and directory operations for [`CheckpointPath`].
///
/// Each implementation interprets paths within its own storage, such as an object store prefix. Report storage failures
/// as [`CheckpointError::Io`] with the affected path. If cleanup also fails, [`CheckpointError::Recovery`] preserves
/// both errors.
///
/// [`CheckpointPath`] passes a [`CheckpointOperationContext`] to range readers and writers. Reuse it when delegating
/// a request or moving work to another thread so that cancellation and memory limits still apply.
pub trait FileSystem: Debug + Send + Sync {
    /// Returns `true` if [`Self::rename`] can publish a completed temporary directory in one atomic step.
    fn supports_atomic_renames(&self) -> bool;

    /// Returns `true` if [`Self::shared_writer`] lets independent writers fill disjoint ranges of one file.
    /// The default is `false`.
    #[inline]
    fn supports_shared_writes(&self) -> bool {
        false
    }

    /// Returns the total number of gap bytes [a path](CheckpointPath::read_ranges_into) may fetch to combine
    /// nearby ranges in one call. The default of zero reads exact ranges. Allowing gaps can save requests on
    /// remote storage. The combined buffer must fit the read budget.
    #[inline]
    fn maximum_extra_read_bytes(&self) -> usize {
        0
    }

    /// Resolves `path` for containment checks, including destinations that do not exist yet. Resolve aliases in
    /// existing ancestors and include the file system's prefix. Views of the same storage must share its identity.
    ///
    /// # Errors
    ///
    /// Return an error if the location cannot be determined safely.
    fn storage_location(&self, path: &Path) -> Result<StorageLocation, CheckpointError>;

    /// Returns `true` if a file or a directory exists at `path`.
    fn exists(&self, path: &Path) -> Result<bool, CheckpointError>;

    /// Returns `true` for a directory at `path`. On an object store, a file below a prefix makes that prefix
    /// a directory.
    fn is_directory(&self, path: &Path) -> Result<bool, CheckpointError>;

    /// Checks whether `path` itself is a symbolic link. File systems with links must override the default of `false`
    /// so checkpoint removal can unlink the directory without first deleting markers from its target.
    #[inline]
    fn is_symlink(&self, path: &Path) -> Result<bool, CheckpointError> {
        let _ = path;
        Ok(false)
    }

    /// Lists immediate children in name order. Each name must identify the same child when joined back onto `path`.
    /// Include file sizes when available so a copy can avoid a separate query for every chunk. In
    /// [discovery mode](ListingMode::Discovery), a missing directory has no children.
    ///
    /// # Errors
    ///
    /// Propagate storage failures in both modes. In [`ListingMode::Strict`], also reject missing directories and any
    /// directory that cannot be traversed completely through its child names.
    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, CheckpointError>;

    /// Creates `path` and any missing parent directories. On an object store this validates the path without writing
    /// an object.
    fn create_directory(&self, path: &Path) -> Result<(), CheckpointError>;

    /// Removes a file or a directory and all its descendants. Returns an error if there is nothing to remove.
    fn remove(&self, path: &Path) -> Result<(), CheckpointError>;

    /// Moves a file or a directory tree from `from` to a new path `to`. The destination must be absent. If
    /// [`Self::supports_atomic_renames`] returns `false`, readers may see a partial move. Even an atomic rename can
    /// return an error after the move if [directory synchronization](LocalFileSynchronization::FilesAndDirectories)
    /// fails.
    fn rename(&self, from: &Path, to: &Path) -> Result<(), CheckpointError>;

    /// Reads the whole file at `path`.
    fn read(&self, path: &Path) -> Result<Vec<u8>, CheckpointError>;

    /// Reads exactly the bytes in `range`, including the start and excluding the end. The bounds must satisfy
    /// `start <= end <= file_size`, so an empty range at the end of the file succeeds.
    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, CheckpointError>;

    /// Fills `buffer` starting at byte `offset` under the same bounds as [`Self::read_range`]. Implementations
    /// can read directly into the buffer, so a failed read may have changed part of it.
    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &CheckpointOperationContext,
    ) -> Result<(), CheckpointError> {
        context.validate_not_canceled()?;
        let bytes = self.read_range(path, buffer_range(path, offset, buffer.len())?)?;
        validate_read_length(path, buffer.len(), bytes.len())?;
        buffer.copy_from_slice(&bytes);
        Ok(())
    }

    /// Fills `buffer` in iterator order. Each range follows the bounds of [`Self::read_range`]. Ranges may repeat or
    /// overlap. For example, reading `[2..4, 0..3]` from `abcd` yields `cdabc`.
    ///
    /// The default combines adjacent ranges and calls [`Self::read_range_into`] for each resulting range. A file system
    /// can reuse an open file or issue independent requests concurrently. The iterator must be [`Send`] because a
    /// worker thread may advance it.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the ranges do not exactly fill `buffer`. Invalid ranges and
    /// failed reads return [`CheckpointError::Io`]. A canceled read returns [`CheckpointError::Canceled`].
    /// Failure can leave the buffer partially filled.
    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &CheckpointOperationContext,
    ) -> Result<(), CheckpointError> {
        for request in read_ranges(path, ranges, buffer) {
            let (range, bytes) = request?;
            self.read_range_into(path, range.start, bytes, context)?;
        }
        Ok(())
    }

    /// Returns the size of the file at `path` in bytes.
    fn size(&self, path: &Path) -> Result<u64, CheckpointError>;

    /// Creates or replaces the file at `path` with `bytes`. On file systems with real directories, create the parent
    /// directory first.
    fn write(&self, path: &Path, bytes: &[u8], context: &CheckpointOperationContext) -> Result<(), CheckpointError>;

    /// Atomically publishes a small metadata file if its current bytes equal `expected`. Pass [`None`] to require
    /// that the file does not exist. Competing writers must all use this function to publish a new generation.
    /// [`struct@LocalFileSystem`] reserves sibling names ending in `.ryft-lock` and `.ryft-pending`. Each writer
    /// locks the same empty, writable file and can reclaim an interrupted staging file. Leave the lock file in place
    /// for the lifetime of the record, including between updates.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Conflict`] if the file differs from `expected` or another writer wins the race.
    /// Returns [`CheckpointError::Unsupported`] if the backend cannot guarantee a conditional update. A storage error
    /// such as a lost response can leave the outcome unknown. Keep both generations until a reader can confirm which
    /// one is current.
    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), CheckpointError> {
        let _ = (expected, replacement);
        Err(CheckpointError::Unsupported {
            path: path.display().to_string(),
            message: "the file system does not support conditional writes".to_string(),
        })
    }

    /// Starts writing a new file at `path`, replacing any existing contents. Only a successful [`FileWriter::finish`]
    /// confirms that the file is complete.
    fn writer(&self, path: &Path, context: &CheckpointOperationContext)
    -> Result<Box<dyn FileWriter>, CheckpointError>;

    /// Opens or creates a file without truncating it. Each call returns a [`SeekableFileWriter`] with an independent
    /// cursor, so one process can seek without changing where another process writes.
    ///
    /// Give each writer disjoint byte ranges and call [`FileWriter::finish`] on every writer before publishing the
    /// checkpoint. Use [`Self::supports_shared_writes`] to check whether the file system supports this access pattern.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Unsupported`] if this file system does not support shared writes and
    /// [`CheckpointError::Io`] if opening the file fails.
    fn shared_writer(
        &self,
        path: &Path,
        context: &CheckpointOperationContext,
    ) -> Result<Box<dyn SeekableFileWriter>, CheckpointError> {
        let _ = context;
        Err(CheckpointError::Unsupported {
            path: path.display().to_string(),
            message: "the file system does not support shared writes".to_string(),
        })
    }
}

/// Reads byte ranges from a [`FileSystem`] on demand. Call [`CheckpointPath::reader`] to open a reader. For example,
/// you can seek to one array in a safetensors file and read it without loading the other arrays.
///
/// Each clone starts with a copy of the current cursor and seeks independently. Seeking past the end is valid and the
/// next read returns zero bytes. Seeking before the start or past `u64::MAX` fails without moving the cursor.
///
/// The reader records the size at open time but fetches each range by path. Keep the file unchanged while reading it.
#[derive(Clone, Debug)]
pub struct FileReader {
    /// Path of the file.
    path: CheckpointPath,

    /// File size at open time, used for reads and seeks relative to the end.
    size: u64,

    /// Offset of the next byte to read.
    position: u64,
}

impl FileReader {
    /// Returns the path of the file.
    #[inline]
    pub fn path(&self) -> &CheckpointPath {
        &self.path
    }

    /// Returns the size in bytes recorded when the reader opened the file.
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }
}

impl Read for FileReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        // Request the entire available range at once so `read_exact` can fetch an array in one range read,
        // even on a remote store.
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

/// Streams bytes to one file on a [`FileSystem`]. Call [`Self::finish`] after the last write so you can handle errors
/// before publishing the checkpoint. Even after [`Write::flush`], the object store writer keeps the final part buffered
/// until you finish the upload. Dropping an unfinished writer can leave a partial local file or discard an upload.
pub trait FileWriter: Send + Write {
    /// Consumes the writer and completes its writes. Local writers flush the file and apply the configured
    /// [synchronization policy](LocalFileSynchronization). Object store writers publish the buffered object
    /// or complete the multipart upload.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if completing the file fails, [`CheckpointError::Canceled`] if cancellation
    /// interrupts an upload or [`CheckpointError::Recovery`] if cleanup also fails.
    fn finish(self: Box<Self>) -> Result<(), CheckpointError>;
}

/// A [`FileWriter`] that implements [`Seek`], so you can choose the byte offset of the next write. The file system
/// determines whether several writers can use the same file. See [`FileSystem::shared_writer`].
pub trait SeekableFileWriter: FileWriter + Seek {}

impl<W: FileWriter + Seek> SeekableFileWriter for W {}

/// Pairs a file or directory path with the [`FileSystem`] that interprets it.
///
/// Clones share the same file system. Equality requires both equal paths and the same file system instance, even if two
/// instances point at the same storage. Conversions from [`Path`], [`PathBuf`] and string slices all use the shared
/// local instance.
#[derive(Clone)]
pub struct CheckpointPath {
    /// File system that the path belongs to.
    filesystem: Arc<dyn FileSystem>,

    /// Path within the file system.
    path: PathBuf,

    /// Tracks transfers for this operation without changing the identity of the path.
    context: CheckpointOperationContext,
}

impl CheckpointPath {
    /// Pairs `path` with `filesystem` without checking whether the file or directory exists.
    #[inline]
    pub fn new<P: Into<PathBuf>>(filesystem: Arc<dyn FileSystem>, path: P) -> Self {
        Self { filesystem, path: path.into(), context: CheckpointOperationContext::detached() }
    }

    /// Pairs `path` with the same [`struct@LocalFileSystem`] that local path conversions use.
    #[inline]
    pub fn local<P: Into<PathBuf>>(path: P) -> Self {
        Self::new(LOCAL_FILE_SYSTEM.clone(), path)
    }

    /// Shares the caller's operation context with this path and all paths derived from it.
    #[inline]
    pub(crate) fn with_context(mut self, context: &CheckpointOperationContext) -> Self {
        self.context = context.clone();
        self
    }

    /// Returns the file system that the path belongs to.
    #[inline]
    pub fn filesystem(&self) -> &Arc<dyn FileSystem> {
        &self.filesystem
    }

    /// Returns the path within the file system.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the operation context shared by this path, its parents and its children. Paths created outside a
    /// checkpoint operation have no memory limits, cancellation requests or statistics to record.
    #[inline]
    pub fn context(&self) -> &CheckpointOperationContext {
        &self.context
    }

    /// Returns the final file or directory name. Returns [`None`] for a path without a final name or a name that is not
    /// valid Unicode.
    #[inline]
    pub fn file_name(&self) -> Option<&str> {
        self.path.file_name().and_then(|name| name.to_str())
    }

    /// Returns the parent on the same file system, or [`None`] if there is no parent. A single relative name has the
    /// empty path as its parent.
    #[inline]
    pub fn parent(&self) -> Option<Self> {
        self.path.parent().map(|parent| Self {
            filesystem: self.filesystem.clone(),
            path: parent.to_path_buf(),
            context: self.context.clone(),
        })
    }

    /// Joins `name` to this path using [`Path::join`] and keeps the same file system. Use a relative name to address a
    /// child. An absolute path replaces the base path.
    #[inline]
    pub fn join<P: AsRef<Path>>(&self, name: P) -> Self {
        Self { filesystem: self.filesystem.clone(), path: self.path.join(name), context: self.context.clone() }
    }

    /// Checks whether a [file or directory exists](FileSystem::exists) at this path.
    #[inline]
    pub fn exists(&self) -> Result<bool, CheckpointError> {
        self.filesystem.exists(&self.path)
    }

    /// Checks whether this path [identifies a directory](FileSystem::is_directory), including a prefix with descendants
    /// on an object store.
    #[inline]
    pub fn is_directory(&self) -> Result<bool, CheckpointError> {
        self.filesystem.is_directory(&self.path)
    }

    /// Returns the [current file size](FileSystem::size) in bytes.
    #[inline]
    pub fn size(&self) -> Result<u64, CheckpointError> {
        self.filesystem.size(&self.path)
    }

    /// Resolves a listing's size hint during traversal. Only directories return [`None`].
    #[inline]
    pub(crate) fn file_size(&self, listed: Option<u64>) -> Result<Option<u64>, CheckpointError> {
        if listed.is_some() || self.is_directory()? { Ok(listed) } else { self.size().map(Some) }
    }

    /// Returns the sorted names of this directory's immediate children using [`ListingMode::Discovery`], or an empty
    /// list if the directory does not exist. Pass a name to [`Self::join`] to obtain the child's path.
    #[inline]
    pub fn list(&self) -> Result<Vec<String>, CheckpointError> {
        Ok(self
            .filesystem
            .list(&self.path, ListingMode::Discovery)?
            .into_iter()
            .map(|entry| entry.name)
            .collect())
    }

    /// Validates the entire listing before joining any child to a staging or destination directory.
    pub(crate) fn entries(&self) -> Result<Vec<DirectoryEntry>, CheckpointError> {
        let children = self.filesystem.list(&self.path, ListingMode::Strict)?;
        for entry in &children {
            if !is_child_name(entry.name()) {
                return Err(CheckpointError::InvalidFile {
                    path: self.to_string(),
                    message: format!("invalid child name `{}`", entry.name()),
                });
            }
        }
        Ok(children)
    }

    /// [Reads the whole file](FileSystem::read) into memory.
    #[inline]
    pub fn read(&self) -> Result<Vec<u8>, CheckpointError> {
        let bytes = self.filesystem.read(&self.path);
        self.context.recorder().record_read(1, bytes.as_ref().map_or(0, Vec::len));
        bytes
    }

    /// Reads [exactly the requested bytes](FileSystem::read_range). The end of `range` is exclusive and may equal the
    /// file size.
    #[inline]
    pub fn read_range(&self, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let bytes = self.filesystem.read_range(&self.path, range);
        self.context.recorder().record_read(1, bytes.as_ref().map_or(0, Vec::len));
        bytes
    }

    /// [Fills `buffer`](FileSystem::read_range_into) starting at byte `offset` of this file. An error can leave the
    /// buffer partially filled.
    #[inline]
    pub fn read_range_into(&self, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        let result = self.filesystem.read_range_into(&self.path, offset, buffer, &self.context);
        self.context.recorder().record_read(1, if result.is_ok() { buffer.len() } else { 0 });
        result
    }

    /// [Gathers the requested ranges](FileSystem::read_ranges_into) into `buffer` in iterator order. Their lengths must
    /// add up to exactly `buffer.len()`. The file system may advance `ranges` on a worker thread. An error can leave
    /// the buffer partially filled. When the file system [allows extra bytes](FileSystem::maximum_extra_read_bytes),
    /// nearby ranges can share a request. The allowance applies across all batches in this call.
    #[inline]
    pub fn read_ranges_into(
        &self,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
    ) -> Result<(), CheckpointError> {
        if self.filesystem.maximum_extra_read_bytes() == 0 {
            return self.read_exact_ranges_into(ranges, buffer);
        }
        let ranges = ranges.map(|range| validate_range(&self.path, &range).map(|_| range));
        self.read_validated_ranges_into(ranges, buffer)
    }

    /// Gathers file offsets already checked against the source, including those supplied by a format reader.
    pub(crate) fn read_validated_ranges_into(
        &self,
        ranges: impl Iterator<Item = Result<Range<u64>, CheckpointError>>,
        buffer: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let mut remaining = self.filesystem.maximum_extra_read_bytes();
        read_range_batches(ranges, buffer, |batch, destination| {
            self.context.validate_not_canceled()?;
            if batch.len() == 1 {
                self.read_range_into(batch[0].start, destination)
            } else if remaining == 0 {
                self.read_exact_ranges_into(&mut batch.iter().cloned(), destination)
            } else {
                remaining -= read_nearby_ranges(self, batch, destination, remaining)?;
                Ok(())
            }
        })
    }

    /// Opens a seekable [`FileReader`] at byte zero. Each call queries the file size and creates an independent cursor.
    /// The reader fetches bytes only when you read from it.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`FileSystem::size`] if the file system cannot determine the size.
    #[inline]
    pub fn reader(&self) -> Result<FileReader, CheckpointError> {
        let size = self.size()?;
        Ok(FileReader { path: self.clone(), size, position: 0 })
    }

    /// [Creates this directory](FileSystem::create_directory) and any missing ancestors. On an object store, a new
    /// directory becomes visible once you write a file below it.
    #[inline]
    pub fn create_directory(&self) -> Result<(), CheckpointError> {
        self.filesystem.create_directory(&self.path)
    }

    /// [Creates or replaces](FileSystem::write) this file with `bytes`. Create the parent directory first on a local
    /// file system.
    #[inline]
    pub fn write(&self, bytes: &[u8]) -> Result<(), CheckpointError> {
        let recorder = self.context.recorder();
        recorder.record_write();
        self.filesystem.write(&self.path, bytes, &self.context)?;
        if recorder.enabled() {
            recorder.record_written(bytes.len() as u64, self.is_temporary());
        }
        Ok(())
    }

    /// Publishes a metadata record with the [conditional write](FileSystem::compare_and_swap) of this file system.
    pub(crate) fn compare_and_swap(&self, expected: Option<&[u8]>, replacement: &[u8]) -> Result<(), CheckpointError> {
        let recorder = self.context.recorder();
        recorder.record_write();
        self.filesystem.compare_and_swap(&self.path, expected, replacement)?;
        if recorder.enabled() {
            recorder.record_written(replacement.len() as u64, self.is_temporary());
        }
        Ok(())
    }

    /// [Opens a writer](FileSystem::writer) to replace this file's contents. Call [`FileWriter::finish`] after the last
    /// write.
    #[inline]
    pub fn writer(&self) -> Result<Box<dyn FileWriter>, CheckpointError> {
        let recorder = self.context.recorder();
        recorder.record_write();
        let writer = self.filesystem.writer(&self.path, &self.context)?;
        if !recorder.enabled() {
            return Ok(writer);
        }
        Ok(Box::new(MeasuredWriter::new(writer, self)))
    }

    /// Opens a [`SeekableFileWriter`] without truncating this file. See [`FileSystem::shared_writer`] for how to divide
    /// writes among processes.
    #[inline]
    pub fn shared_writer(&self) -> Result<Box<dyn SeekableFileWriter>, CheckpointError> {
        let recorder = self.context.recorder();
        recorder.record_write();
        let writer = self.filesystem.shared_writer(&self.path, &self.context)?;
        if !recorder.enabled() {
            return Ok(writer);
        }
        Ok(Box::new(MeasuredWriter::new(writer, self)))
    }

    /// Checks containment before creating any directories. Separate handles can refer to the same local disk or
    /// to different prefixes of one object store.
    pub(crate) fn is_ancestor_of(&self, destination: &Self) -> Result<bool, CheckpointError> {
        let source = self.filesystem.storage_location(self.path())?;
        let target = destination.filesystem.storage_location(destination.path())?;
        Ok(source.is_ancestor_of(&target))
    }

    /// Copies a file or directory tree into a fresh destination, using its operation context for both ends. The caller
    /// supplies trusted parent directories, keeps the source unchanged and removes any partial copy on failure. Reject
    /// links at either root or below it and validate every child name before joining it.
    #[inline]
    pub(crate) fn copy_to(&self, destination: &Self) -> Result<(), CheckpointError> {
        self.copy_to_until(destination, None, None)
    }

    /// Checks the replication deadline between directory entries and between bounded transfers of a large file.
    /// When requested, record the SHA-256 digest of each source file as its bytes pass through the copy buffer.
    pub(crate) fn copy_to_until(
        &self,
        destination: &Self,
        deadline: Option<Instant>,
        mut digests: Option<&mut HashMap<PathBuf, [u8; 32]>>,
    ) -> Result<(), CheckpointError> {
        if self.is_ancestor_of(destination)? {
            return Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{self}` into itself at `{destination}`"),
            });
        }

        let context = destination.context();
        let check = || {
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Err(CheckpointError::Timeout {
                    message: format!("copy to `{destination}` exceeded its deadline"),
                });
            }
            context.validate_not_canceled()
        };

        let mut pending = vec![(self.clone().with_context(context), destination.clone(), None)];
        while let Some((source, target, size)) = pending.pop() {
            check()?;

            if source.filesystem.is_symlink(&source.path)? || target.filesystem.is_symlink(&target.path)? {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("cannot copy `{source}` to `{target}` through a symbolic link"),
                });
            }

            if target.exists()? {
                return Err(CheckpointError::Io {
                    path: target.to_string(),
                    message: "the destination already exists".to_string(),
                });
            }

            let Some(size) = source.file_size(size)? else {
                for entry in source.entries()? {
                    pending.push((source.join(entry.name()), target.join(entry.name()), entry.size()));
                }
                target.create_directory()?;
                continue;
            };

            // Opening a multipart writer can reserve part of the write budget. Size the copy buffer afterward.
            let mut writer = target.writer()?;
            let length = size.min(Budget::Staging.limit(context).clamp(1, 8 << 20) as u64) as usize;

            // Charge the copy buffer to both budgets until the last chunk reaches the writer.
            let _reservation = Budget::Staging.reserve(context, length)?;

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
                digests.insert(source.path, hasher.finalize().into());
            }
        }

        Ok(())
    }

    /// Moves this file or directory tree to an unused path `to` on the same file system instance.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the paths use different file system instances. Otherwise
    /// propagates errors from [`FileSystem::rename`].
    pub fn rename(&self, to: &CheckpointPath) -> Result<(), CheckpointError> {
        if !Arc::ptr_eq(&self.filesystem, &to.filesystem) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("cannot rename `{self}` to `{to}` on another file system"),
            });
        }
        self.filesystem.rename(&self.path, &to.path)
    }

    /// [Removes](FileSystem::remove) this file or the entire directory tree. To remove checkpoint markers before
    /// deleting arrays, use [`CheckpointPath::remove_checkpoint`](crate::CheckpointPath::remove_checkpoint).
    #[inline]
    pub fn remove(&self) -> Result<(), CheckpointError> {
        self.filesystem.remove(&self.path)
    }

    /// Count requests after any expansion so the report includes every gap fetched from storage.
    fn read_exact_ranges_into(
        &self,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let recorder = self.context.recorder();
        if !recorder.enabled() {
            return self.filesystem.read_ranges_into(&self.path, ranges, buffer, &self.context);
        }

        // Count adjacent ranges as a single transfer just as `read_ranges` does. The file system can consume the
        // iterator on another thread, so keep the counters on the stack until it returns.
        let mut requests = 0;
        let mut end = None;
        let mut counted = ranges.inspect(|range| {
            if end != Some(range.start) {
                requests += 1;
            }
            end = Some(range.end);
        });
        let result = self.filesystem.read_ranges_into(&self.path, &mut counted, buffer, &self.context);
        recorder.record_read(requests, if result.is_ok() { buffer.len() } else { 0 });
        result
    }

    /// Recognizes writes to an unpublished sibling directory or staged array shards.
    fn is_temporary(&self) -> bool {
        self.path.iter().any(|part| {
            part == SHARDS_DIRECTORY_NAME
                || part.to_str().is_some_and(|name| name.to_ascii_lowercase().ends_with(TEMPORARY_DIRECTORY_SUFFIX))
        })
    }
}

impl PartialEq for CheckpointPath {
    #[inline]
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
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.path.display())
    }
}

impl From<&Path> for CheckpointPath {
    #[inline]
    fn from(path: &Path) -> Self {
        Self::local(path)
    }
}

impl From<PathBuf> for CheckpointPath {
    #[inline]
    fn from(path: PathBuf) -> Self {
        Self::local(path)
    }
}

impl From<&PathBuf> for CheckpointPath {
    #[inline]
    fn from(path: &PathBuf) -> Self {
        Self::local(path.as_path())
    }
}

impl From<&str> for CheckpointPath {
    #[inline]
    fn from(path: &str) -> Self {
        Self::local(path)
    }
}

impl From<&CheckpointPath> for CheckpointPath {
    #[inline]
    fn from(path: &CheckpointPath) -> Self {
        path.clone()
    }
}

/// Shared instance for local [`CheckpointPath`] conversions. Using one instance lets paths from different conversions
/// compare equal and participate in the same rename.
static LOCAL_FILE_SYSTEM: LazyLock<Arc<dyn FileSystem>> = LazyLock::new(|| Arc::new(LocalFileSystem));

/// Accumulates bytes accepted by an open writer. The last part of an upload can still fail during `finish`.
struct MeasuredWriter<W: ?Sized> {
    /// File system writer, including any seek support.
    writer: Box<W>,

    /// Records bytes for the operation that opened this writer, even if another thread finishes it.
    recorder: StatisticsRecorder,

    /// Whether these bytes contribute to the temporary storage count.
    temporary: bool,

    /// Successful writes to this handle, including any repeated writes after a seek.
    bytes: u64,
}

impl<W: ?Sized> MeasuredWriter<W> {
    /// Counts bytes for this file without retaining the path or its file system.
    fn new(writer: Box<W>, path: &CheckpointPath) -> Self {
        Self { writer, recorder: path.context.recorder().clone(), temporary: path.is_temporary(), bytes: 0 }
    }
}

impl<W: ?Sized + Write> Write for MeasuredWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = self.writer.write(bytes)?;
        self.bytes += count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

impl<W: ?Sized + Seek> Seek for MeasuredWriter<W> {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.writer.seek(position)
    }
}

impl<W: ?Sized + FileWriter> FileWriter for MeasuredWriter<W> {
    fn finish(self: Box<Self>) -> Result<(), CheckpointError> {
        self.writer.finish()?;
        self.recorder.record_written(self.bytes, self.temporary);
        Ok(())
    }
}

/// Passes bounded batches of validated file ranges and their exact output slices to `read`.
pub(crate) fn read_range_batches(
    ranges: impl Iterator<Item = Result<Range<u64>, CheckpointError>>,
    mut bytes: &mut [u8],
    mut read: impl FnMut(&[Range<u64>], &mut [u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let mut batch = [const { 0..0 }; RANGE_BATCH_SIZE];
    let mut ranges = ranges.fuse();
    loop {
        let mut count = 0;
        let mut length = 0;
        for range in ranges.by_ref().take(batch.len()) {
            let range = range?;

            length += (range.end - range.start) as usize;
            if length > bytes.len() {
                return Err(CheckpointError::InvalidArgument {
                    message: "the byte ranges must exactly fill the destination".to_string(),
                });
            }

            batch[count] = range;
            count += 1;
        }

        if count == 0 {
            break;
        }

        let (destination, rest) = bytes.split_at_mut(length);
        read(&batch[..count], destination)?;
        bytes = rest;
    }

    if !bytes.is_empty() {
        return Err(CheckpointError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
    }

    Ok(())
}

/// Extends each eligible range back to the end of the previous one. The file system combines adjacent ranges and
/// counts the actual requests and bytes, including gaps. Later batches share what remains of the limit.
fn read_nearby_ranges(
    path: &CheckpointPath,
    ranges: &[Range<u64>],
    bytes: &mut [u8],
    remaining: usize,
) -> Result<usize, CheckpointError> {
    let context = path.context();
    let capacity = Budget::Read.limit(context).min(isize::MAX as usize);
    let limit = remaining.min(capacity.saturating_sub(bytes.len()));
    let mut gaps = [0; RANGE_BATCH_SIZE];
    let mut extra = 0;
    for (index, pair) in ranges.windows(2).enumerate() {
        if !pair[0].is_empty()
            && !pair[1].is_empty()
            && let Some(gap) = pair[1].start.checked_sub(pair[0].end)
            && gap <= (limit - extra) as u64
        {
            gaps[index + 1] = gap as usize;
            extra += gap as usize;
        }
    }

    // Keep the combined buffer charged through the last copy. If another reader holds the space, read directly into the
    // destination instead of waiting for optional scratch.
    if extra != 0
        && let Some(_reservation) = Budget::Read.try_reserve(context, bytes.len() + extra)?
    {
        let mut buffer = read_buffer(path, bytes.len() + extra)?;
        let mut expanded = ranges.iter().zip(&gaps).map(|(range, &gap)| range.start - gap as u64..range.end);
        path.read_exact_ranges_into(&mut expanded, &mut buffer)?;

        let mut start = 0;
        let mut offset = 0;
        for (range, &gap) in ranges.iter().zip(&gaps) {
            let length = (range.end - range.start) as usize;
            start += gap;
            bytes[offset..offset + length].copy_from_slice(&buffer[start..start + length]);
            start += length;
            offset += length;
        }

        Ok(extra)
    } else {
        path.read_exact_ranges_into(&mut ranges.iter().cloned(), bytes)?;

        Ok(0)
    }
}

/// Pairs file ranges with disjoint slices of the destination. Merging adjacent ranges as they arrive lets a reader
/// process a strided shard without collecting all its rows. The iterator stops after the first error.
pub(crate) fn read_ranges<'o>(
    path: &Path,
    ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
    buffer: &'o mut [u8],
) -> impl Iterator<Item = Result<(Range<u64>, &'o mut [u8]), CheckpointError>> {
    let mut ranges = ranges.peekable();
    let mut remaining = Some(buffer);
    std::iter::from_fn(move || {
        let buffer = remaining.take()?;
        let Some(mut range) = ranges.next() else {
            return (!buffer.is_empty()).then(|| {
                Err(CheckpointError::InvalidArgument {
                    message: "the byte ranges must exactly fill the destination".to_string(),
                })
            });
        };

        while range.start <= range.end
            && let Some(next) = ranges.next_if(|next| range.end == next.start && next.start <= next.end)
        {
            range.end = next.end;
        }

        Some(validate_range(path, &range).and_then(|count| {
            let (bytes, rest) = buffer.split_at_mut_checked(count).ok_or_else(|| CheckpointError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            })?;
            remaining = Some(rest);
            Ok((range, bytes))
        }))
    })
}

/// Allocates a zeroed buffer for a range read. Replication can skip a failed mount, so distinguish allocation
/// failures from storage errors.
pub(crate) fn read_buffer(source: impl Display, length: usize) -> Result<Vec<u8>, CheckpointError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|error| CheckpointError::Allocation {
        path: source.to_string(),
        bytes: length,
        source: error,
    })?;
    bytes.resize(length, 0);
    Ok(bytes)
}

/// Computes the half-open range for a read at `offset`. Reports an error if its end would overflow `u64`.
fn buffer_range(path: &Path, offset: u64, length: usize) -> Result<Range<u64>, CheckpointError> {
    let end = offset.checked_add(length as u64).ok_or_else(|| CheckpointError::Io {
        path: path.display().to_string(),
        message: format!("reading {length} bytes at offset {offset} overflows `u64`"),
    })?;
    Ok(offset..end)
}

/// Returns the range length in bytes. Rejects reversed bounds and lengths greater than `isize::MAX` before allocating a
/// buffer.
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
    use std::sync::Barrier;
    use std::thread;

    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    #[cfg(feature = "object-store")]
    use std::sync::mpsc::sync_channel;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;

    use crate::MemoryLimits;
    use crate::tests::RecordingFileSystem;

    #[cfg(feature = "object-store")]
    use crate::CheckpointOperation;
    #[cfg(feature = "object-store")]
    use crate::filesystems::objects::tests::test_object_store_root;
    #[cfg(feature = "object-store")]
    use crate::statistics::StatisticsReporter;

    use super::*;

    /// Checks that joining each listed name reopens the original child, including names that resemble percent escapes.
    pub(super) fn check_file_system_list(root: &CheckpointPath) {
        let missing = root.join("absent");
        assert_eq!(missing.list(), Ok(Vec::new()));
        assert!(matches!(missing.entries(), Err(CheckpointError::Io { path, .. }) if path == missing.to_string()));

        let step = root.join("step%_1");
        step.create_directory().unwrap();
        step.join("λ%2F").write(b"state").unwrap();
        root.join("metadata").write(b"run").unwrap();

        let children = root.list().unwrap();
        assert_eq!(children, ["metadata", "step%_1"]);
        assert_eq!(
            root.entries(),
            Ok(vec![DirectoryEntry::new("metadata", Some(3)), DirectoryEntry::new("step%_1", None)])
        );
        let directory = root.join(&children[1]);
        assert_eq!(directory.is_directory(), Ok(true));
        let files = directory.list().unwrap();
        assert_eq!(files, ["λ%2F"]);
        assert_eq!(directory.entries(), Ok(vec![DirectoryEntry::new("λ%2F", Some(5))]));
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
        let other = destination.join("other");
        assert_eq!(
            other.rename(&file),
            Err(CheckpointError::Io { path: file.to_string(), message: "the destination already exists".to_string() }),
        );
        assert_eq!(file.read(), Ok(b"contents".to_vec()));

        let moved = destination.join("moved");
        assert_eq!(other.rename(&moved), Ok(()));
        assert_eq!(other.exists(), Ok(false));
        assert_eq!(moved.read(), Ok(b"x".to_vec()));
        assert_eq!(moved.remove(), Ok(()));
        assert_eq!(moved.exists(), Ok(false));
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

    /// Checks that a batch preserves the requested order, including repeated, overlapping and empty ranges.
    pub(super) fn check_file_system_read_ranges_into(path: &CheckpointPath) {
        path.write(b"012345").unwrap();
        let mut bytes = [0; 8];
        let mut ranges = [3..5, 6..6, 0..1, 1..3, 2..3, 3..5].into_iter();
        assert_eq!(path.read_ranges_into(&mut ranges, &mut bytes), Ok(()));
        assert_eq!(&bytes, b"34012234");
        assert_eq!(path.read_ranges_into(&mut std::iter::empty(), &mut []), Ok(()));
        assert!(matches!(
            path.read_ranges_into(&mut std::iter::once(7..7), &mut []),
            Err(CheckpointError::Io { path: file, .. }) if file == path.to_string(),
        ));

        // Joining two ranges must never hide a reversed one.
        let mut reversed = [Range { start: 4, end: 1 }, 1..5].into_iter();
        assert_eq!(
            path.read_ranges_into(&mut reversed, &mut [0]),
            Err(CheckpointError::Io { path: path.to_string(), message: "invalid byte range 4..1".to_string() }),
        );
        let mismatch = Err(CheckpointError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
        assert_eq!(path.read_ranges_into(&mut [1..3, 4..5].into_iter(), &mut [0; 2]), mismatch);
        assert_eq!(path.read_ranges_into(&mut [1..3, 4..5].into_iter(), &mut [0; 4]), mismatch);
    }

    /// Two writers start with the same published record. Exactly one can replace it.
    pub(super) fn check_file_system_compare_and_swap(path: &CheckpointPath) {
        let conflict = Err(CheckpointError::Conflict { path: path.to_string() });
        assert_eq!(path.compare_and_swap(Some(b""), b"missing"), conflict);
        assert_eq!(path.exists(), Ok(false));
        assert_eq!(path.compare_and_swap(None, b"start"), Ok(()));
        assert_eq!(path.compare_and_swap(None, b"again"), conflict);
        assert_eq!(path.compare_and_swap(Some(b"stale"), b"wrong"), conflict);
        assert_eq!(path.read(), Ok(b"start".to_vec()));

        let barrier = Barrier::new(2);
        let [first, second] = thread::scope(|scope| {
            let barrier = &barrier;
            let writers = [b"first", b"other"].map(|replacement| {
                scope.spawn(move || {
                    barrier.wait();
                    path.compare_and_swap(Some(b"start"), replacement)
                })
            });
            writers.map(|writer| writer.join().unwrap())
        });
        let winner = if first.is_ok() {
            assert_eq!(second, conflict);
            b"first"
        } else {
            assert_eq!(first, conflict);
            assert_eq!(second, Ok(()));
            b"other"
        };
        assert_eq!(path.read(), Ok(winner.to_vec()));
    }

    #[test]
    fn test_storage_location_new() {
        let storage: Arc<dyn Debug + Send + Sync> = Arc::new(());
        let location = StorageLocation::new(storage.clone(), "run/1");
        assert!(Arc::ptr_eq(&location.storage, &storage));
        assert_eq!(location.path, Path::new("run/1"));
    }

    #[test]
    fn test_storage_location_with_storage_id() {
        let handle = Arc::new(());
        let root = StorageLocation::new(handle.clone(), "run").with_storage_id("bucket");
        let child = StorageLocation::new(Arc::new(()), "run/step");
        assert!(!root.is_ancestor_of(&child));
        assert!(!root.is_ancestor_of(&child.clone().with_storage_id("other")));
        assert!(root.is_ancestor_of(&child.with_storage_id("bucket")));
        assert!(root.is_ancestor_of(&StorageLocation::new(handle, "run/step")));
    }

    #[test]
    fn test_storage_location_is_ancestor_of() {
        let storage = Arc::new(());
        let source = StorageLocation::new(storage.clone(), "run/1");
        assert!(source.is_ancestor_of(&StorageLocation::new(storage.clone(), "run/1/state")));
        assert!(!source.is_ancestor_of(&source));
        assert!(!source.is_ancestor_of(&StorageLocation::new(storage, "run/10")));
        assert!(!source.is_ancestor_of(&StorageLocation::new(Arc::new(()), "run/1/state")));
    }

    #[test]
    fn test_directory_entry_new() {
        assert_eq!(
            DirectoryEntry::new("weights", Some(5)),
            DirectoryEntry { name: "weights".to_string(), size: Some(5) }
        );
    }

    #[test]
    fn test_directory_entry_name() {
        assert_eq!(DirectoryEntry::new("λ%2F", None).name(), "λ%2F");
    }

    #[test]
    fn test_directory_entry_size() {
        assert_eq!(DirectoryEntry::new("empty", Some(0)).size(), Some(0));
        assert_eq!(DirectoryEntry::new("unknown", None).size(), None);
    }

    #[test]
    fn test_file_system_maximum_extra_read_bytes() {
        assert_eq!(LocalFileSystem.maximum_extra_read_bytes(), 0);
    }

    #[test]
    fn test_file_reader_read() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let path = directory.path().join("file");
        filesystem.write(&path, b"0123", &CheckpointOperationContext::default()).unwrap();
        let mut reader = CheckpointPath::new(filesystem.clone(), &path).reader().unwrap();

        // Only a non-empty read requests bytes, even on a file system that implements only `read_range`.
        reader.seek(SeekFrom::Start(1)).unwrap();
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        assert_eq!(filesystem.take_reads(), Vec::new());

        let mut buffer = [0; 4];
        assert_eq!(reader.read(&mut buffer).unwrap(), 3);
        assert_eq!(&buffer, b"123\0");
        assert_eq!(reader.read(&mut buffer).unwrap(), 0);
        assert_eq!(filesystem.take_reads(), vec![(path, 1..4)]);
    }

    #[test]
    fn test_file_reader_seek() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::from(directory.path()).join("file");
        path.write(b"0123456789").unwrap();
        let mut reader = path.reader().unwrap();

        let mut buffer = [0u8; 4];
        assert_eq!(reader.seek(SeekFrom::Start(3)).unwrap(), 3);
        let mut cloned = reader.clone();
        reader.read_exact(&mut buffer).unwrap();
        assert_eq!(&buffer, b"3456");
        assert_eq!(cloned.stream_position().unwrap(), 3);

        assert_eq!(reader.seek(SeekFrom::End(-2)).unwrap(), 8);
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, b"89".to_vec());

        assert_eq!(reader.seek(SeekFrom::Current(-10)).unwrap(), 0);
        let error = reader.seek(SeekFrom::Current(-1)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "cannot seek before the start of the file or past `u64::MAX`");
        assert_eq!(reader.stream_position().unwrap(), 0);

        // Seeking past the end is valid. Overflow must leave the cursor where it was.
        assert_eq!(reader.seek(SeekFrom::Start(u64::MAX)).unwrap(), u64::MAX);
        assert_eq!(reader.read(&mut buffer).unwrap(), 0);
        assert_eq!(reader.seek(SeekFrom::Current(1)).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(reader.stream_position().unwrap(), u64::MAX);
    }

    #[test]
    fn test_checkpoint_path_new() {
        let filesystem: Arc<dyn FileSystem> = Arc::new(LocalFileSystem);
        let path = CheckpointPath::new(filesystem.clone(), "root/1");
        assert!(Arc::ptr_eq(path.filesystem(), &filesystem));
        assert_eq!(path.path(), Path::new("root/1"));

        assert_ne!(path, CheckpointPath::local("root/1"));
        assert_ne!(path, CheckpointPath::new(filesystem, "root/2"));
        assert_eq!(CheckpointPath::from(&path), path);
        assert_eq!(path.to_string(), "root/1");
        assert_eq!(
            format!("{path:?}"),
            r#"CheckpointPath { filesystem: LocalFileSystem { synchronization: Files }, path: "root/1" }"#,
        );
    }

    #[test]
    fn test_checkpoint_path_local() {
        let path = CheckpointPath::local("root/1");
        let buffer = PathBuf::from("root/1");
        assert_eq!(CheckpointPath::from("root/1"), path);
        assert_eq!(CheckpointPath::from(buffer.as_path()), path);
        assert_eq!(CheckpointPath::from(&buffer), path);
        assert_eq!(CheckpointPath::from(buffer), path);
    }

    #[test]
    fn test_checkpoint_path_context() {
        let path = CheckpointPath::local("root/1");
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(4));
        let child = path.clone().with_context(&context).join("state");
        let parent = child.parent().unwrap();
        assert_eq!(child.context().memory_limits().write_bytes(), 4);
        assert_eq!(parent.context().memory_limits().write_bytes(), 4);
        assert_eq!(path.context().memory_limits().write_bytes(), usize::MAX);
        assert_eq!(parent, path);
        assert_eq!(format!("{parent:?}"), format!("{path:?}"));
    }

    #[test]
    fn test_checkpoint_path_file_name() {
        assert_eq!(CheckpointPath::local("root/1/item").file_name(), Some("item"));
        assert_eq!(CheckpointPath::local("root/1/").file_name(), Some("1"));
        assert_eq!(CheckpointPath::local("").file_name(), None);
    }

    #[test]
    fn test_checkpoint_path_parent() {
        let filesystem: Arc<dyn FileSystem> = Arc::new(LocalFileSystem);
        let root = CheckpointPath::new(filesystem.clone(), "root");
        let empty = CheckpointPath::new(filesystem.clone(), "");
        assert_eq!(CheckpointPath::new(filesystem, "root/1").parent(), Some(root.clone()));
        assert_eq!(root.parent(), Some(empty.clone()));
        assert_eq!(empty.parent(), None);
    }

    #[test]
    fn test_checkpoint_path_join() {
        let root = CheckpointPath::new(Arc::new(LocalFileSystem), "root");
        let path = root.join("1").join("item");
        assert_eq!(path, CheckpointPath::new(root.filesystem().clone(), "root/1/item"));
    }

    #[test]
    fn test_checkpoint_path_size() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("file"));
        path.write("λ".as_bytes()).unwrap();
        assert_eq!(path.size(), Ok(2));
        path.write(b"").unwrap();
        assert_eq!(path.size(), Ok(0));
    }

    #[test]
    fn test_checkpoint_path_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let file = directory.path().join("file");
        let path = CheckpointPath::new(filesystem.clone(), &file);
        path.write(b"012345").unwrap();

        // The default implementation joins adjacent ranges without fetching the gap.
        let mut bytes = [0; 5];
        assert_eq!(path.read_ranges_into(&mut [0..1, 1..3, 4..6].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"01245");
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 0..3), (file, 4..6)]);
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpoint_path_read_ranges_into_nearby() {
        let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_maximum_extra_read_bytes(1);
        let file = CheckpointPath::new(Arc::new(store), "values");
        file.write(b"abcd").unwrap();
        let (sender, receiver) = sync_channel(1);
        let reporter = StatisticsReporter::new(move |report| sender.send(report).unwrap());
        let limits = MemoryLimits::new().with_read_bytes(RANGE_BATCH_SIZE + 1);

        // Both batches contain gaps. Only the first can spend the one-byte allowance.
        let mut ranges = [0..1, 2..3].into_iter().cycle().take(RANGE_BATCH_SIZE + 2);
        let mut bytes = [0; RANGE_BATCH_SIZE + 2];
        reporter
            .measure(CheckpointOperation::Load, None, &limits, |context| {
                file.clone().with_context(context).read_ranges_into(&mut ranges, &mut bytes)
            })
            .unwrap();
        assert_eq!(bytes.as_slice(), b"ac".repeat(RANGE_BATCH_SIZE / 2 + 1));
        let report = receiver.try_recv().unwrap();
        assert_eq!(report.read_requests(), (RANGE_BATCH_SIZE + 1) as u64);
        assert_eq!(report.bytes_read(), (RANGE_BATCH_SIZE + 3) as u64);
        assert_eq!(report.peak_reserved_bytes(), RANGE_BATCH_SIZE + 1);

        // Empty ranges beyond the file still fail even though they add no bytes to the destination.
        assert_eq!(
            file.read_ranges_into(&mut [0..1, 5..5].into_iter(), &mut [0]),
            Err(CheckpointError::Io {
                path: file.to_string(),
                message: "empty range at offset 5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_checkpoint_path_reader() {
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::local(directory.path().join("file"));
        assert!(matches!(
            path.reader(),
            Err(CheckpointError::Io { path: missing, .. }) if missing == path.to_string(),
        ));

        path.write(b"0123456789").unwrap();
        let mut reader = path.reader().unwrap();
        assert_eq!(reader.path(), &path);
        assert_eq!(reader.size(), 10);
        assert_eq!(reader.seek(SeekFrom::Start(3)).unwrap(), 3);
        assert_eq!(path.reader().unwrap().stream_position().unwrap(), 0);
        assert_eq!(reader.stream_position().unwrap(), 3);
    }

    #[test]
    fn test_checkpoint_path_compare_and_swap() {
        // Shared writers and atomic directory renames alone do not guarantee conditional replacement.
        let directory = tempfile::tempdir().unwrap();
        let path = CheckpointPath::new(Arc::new(RecordingFileSystem::default()), directory.path().join("record"));
        path.write(b"old").unwrap();
        assert_eq!(
            path.compare_and_swap(Some(b"old"), b"new"),
            Err(CheckpointError::Unsupported {
                path: path.to_string(),
                message: "the file system does not support conditional writes".to_string(),
            }),
        );
        assert_eq!(path.read(), Ok(b"old".to_vec()));
    }

    #[test]
    fn test_checkpoint_path_is_ancestor_of() {
        let directory = tempfile::tempdir().unwrap();
        let source = CheckpointPath::local(directory.path());
        let nested = CheckpointPath::new(Arc::new(RecordingFileSystem::default()), directory.path().join("step"));
        // A wrapper can delegate location resolution even though the paths have different file system handles.
        assert_ne!(source.join("step"), nested);
        assert_eq!(source.is_ancestor_of(&nested), Ok(true));
    }

    #[test]
    fn test_checkpoint_path_copy_to() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let source = CheckpointPath::new(filesystem.clone(), directory.path().join("source"));
        source.join("nested").create_directory().unwrap();
        let path = source.join("nested/data");
        path.write(b"abcdefg").unwrap();
        source.join("empty").write(b"").unwrap();

        let context = CheckpointOperationContext::from(MemoryLimits::new().with_read_bytes(3).with_write_bytes(4));
        let target = CheckpointPath::local(directory.path().join("target")).with_context(&context);
        assert_eq!(source.copy_to(&target), Ok(()));
        assert_eq!(target.join("empty").read(), Ok(Vec::new()));
        assert_eq!(target.join("nested/data").read(), Ok(b"abcdefg".to_vec()));
        assert_eq!(filesystem.whole_read_count(), 0);
        let file = path.path().to_path_buf();
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 0..3), (file.clone(), 3..6), (file, 6..7)]);
        assert_eq!(Budget::Staging.limit(&context), 3);

        let copy = target.join("single");
        assert_eq!(path.copy_to(&copy), Ok(()));
        assert_eq!(
            source.join("empty").copy_to(&copy),
            Err(CheckpointError::Io { path: copy.to_string(), message: "the destination already exists".to_string() }),
        );
        assert_eq!(copy.read(), Ok(b"abcdefg".to_vec()));
        assert_eq!(path.read(), Ok(b"abcdefg".to_vec()));
    }

    #[cfg(unix)]
    #[test]
    fn test_checkpoint_path_copy_to_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let source = root.join("source");
        let target = root.join("target");
        let outside = root.join("outside");
        source.create_directory().unwrap();
        outside.write(b"original").unwrap();
        symlink(outside.path(), source.join("link").path()).unwrap();

        assert_eq!(
            source.copy_to(&target),
            Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{source}/link` to `{target}/link` through a symbolic link"),
            }),
        );
        assert_eq!(target.list(), Ok(Vec::new()));
        assert_eq!(
            outside.copy_to(&source.join("link")),
            Err(CheckpointError::InvalidArgument {
                message: format!("cannot copy `{outside}` to `{source}/link` through a symbolic link"),
            }),
        );
        assert_eq!(outside.read(), Ok(b"original".to_vec()));
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_checkpoint_path_copy_to_object_store() {
        let directory = tempfile::tempdir().unwrap();
        let root = CheckpointPath::local(directory.path());
        let source = root.join("source");
        source.write(b"abcdefg").unwrap();

        // The multipart writer and the copy buffer each use two of the available bytes.
        let context = CheckpointOperationContext::from(MemoryLimits::new().with_write_bytes(4));
        let target = test_object_store_root().with_context(&context).join("copy");
        assert_eq!(source.copy_to(&target), Ok(()));
        assert_eq!(Budget::Write.limit(&context), 4);
        let restored = root.join("restored");
        assert_eq!(target.copy_to(&restored), Ok(()));
        assert_eq!(restored.read(), Ok(b"abcdefg".to_vec()));
    }

    #[test]
    fn test_checkpoint_path_copy_to_until() {
        let directory = tempfile::tempdir().unwrap();
        let source = CheckpointPath::local(directory.path().join("source"));
        let destination = CheckpointPath::local(directory.path().join("destination"));
        source.write(b"snapshot").unwrap();

        assert_eq!(
            source.copy_to_until(&destination, Some(Instant::now()), None),
            Err(CheckpointError::Timeout { message: format!("copy to `{destination}` exceeded its deadline") }),
        );
        assert_eq!(destination.exists(), Ok(false));
    }

    #[test]
    fn test_checkpoint_path_rename() {
        // Even two local paths cannot be renamed across distinct file system instances.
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
    fn test_checkpoint_path_is_temporary() {
        let root = CheckpointPath::local("run");
        assert!(root.join("1.ryft-checkpoint-tmp/file").is_temporary());
        assert!(root.join("2.RYFT-CHECKPOINT-TMP/file").is_temporary());
        assert!(root.join("3/_shards/file").is_temporary());
        assert!(!root.join("4/not_shards/file").is_temporary());
    }

    #[test]
    fn test_read_buffer() {
        assert_eq!(read_buffer("weights", 3), Ok(vec![0; 3]));

        // An impossible capacity fails deterministically without consuming any memory for the buffer.
        let source = Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let error = CheckpointError::Allocation { path: "weights".to_string(), bytes: usize::MAX, source };
        assert_eq!(read_buffer("weights", usize::MAX), Err(error.clone()));
        assert_eq!(CheckpointError::from_stream_error("replica", IoError::other(error.clone())), error);
    }
}
