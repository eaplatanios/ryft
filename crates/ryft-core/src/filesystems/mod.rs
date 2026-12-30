//! Read and write files on local disks and object stores through one interface.
//!
//! A [`FileSystemPath`] pairs a file or directory path with the [`FileSystem`] that interprets it. Paths you derive
//! with [`FileSystemPath::join`] share the original path's file system and [`TransferContext`].
//!
//! Functions that accept `impl Into<FileSystemPath>` use the shared [`struct@LocalFileSystem`] when you pass a
//! borrowed [`Path`], a [`PathBuf`] or a string slice. For S3, Google Cloud Storage or Azure Blob Storage, enable
//! the `object-store` feature and wrap a store from the [`object_store`](https://docs.rs/object_store) crate in an
//! `ObjectStoreFileSystem`. The `hugging-face` feature adds `HuggingFaceFileSystem`, which reads and writes the
//! files of a model or dataset repository on the [Hugging Face Hub](https://huggingface.co). Pass either file
//! system in an [`Arc`] to [`FileSystemPath::new`]. If the location comes from a user or a configuration file,
//! [`FileSystemPath::parse`] opens the file system that its URL names, such as `s3://bucket/runs`.
//!
//! ```rust
//! # use ryft_core::{FileSystemError, FileSystemPath};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let directory = tempfile::tempdir()?;
//! let path = FileSystemPath::from(directory.path()).join("samples");
//! path.write(b"0123456789")?;
//!
//! // Gather two ranges of the file into one buffer without reading the bytes between them.
//! let mut bytes = [0; 4];
//! path.read_ranges_into(&mut [0..2, 6..8].into_iter(), &mut bytes)?;
//! assert_eq!(&bytes, b"0167");
//! # Ok(())
//! # }
//! ```
//!
//! # Locating and Listing Files
//!
//! A [`FileSystem`] resolves each [`StorageLocation`] so that a caller can check whether one path contains another
//! before copying or removing it. Two handles can reach the same location through different prefixes or local aliases.
//! Wrappers should delegate [`FileSystem::storage_location`] to the file system that owns the storage.
//!
//! [`FileSystemPath::list`] uses [`ListingMode::Discovery`] to find readable names among unrelated files.
//! [`FileSystemPath::entries`] uses [`ListingMode::Strict`], which reports a name that cannot be reopened as an error.
//! Use it to copy or validate a directory. A [`DirectoryEntry`] can carry the size of a file along with its name.
//!
//! # Writing Files
//!
//! A [`FileWriter`] accepts successive writes to one file. Call [`FileWriter::finish`] after the last write. For
//! example, the object store writer buffers up to 64 MiB and uploads larger files one part at a time. Finishing the
//! writer publishes that one object.
//!
//! If [`FileSystem::supports_shared_writes`] returns `true`, each process can open its own [`SeekableFileWriter`] with
//! [`FileSystem::shared_writer`]. Assign each process a separate byte range and have it finish its own writer. Object
//! stores require a single writer per object.
//!
//! To publish a whole directory in one step, write its files through a [`Publication`]. On local disks it renames a
//! temporary directory, and on the Hugging Face Hub it creates one commit. Object stores do not support publications.
//! There, keys with a common prefix form a directory. Creating the directory writes nothing, and renaming it copies and
//! deletes individual objects. Write a marker file last instead, so that readers can tell when the directory is
//! complete.
//!
//! # Reading Part of a File
//!
//! Use [`FileSystemPath::reader`] to seek within a large file and read its bytes on demand. Opening the reader queries
//! the file size. Seeking changes the cursor, and only a read requests data from storage.
//!
//! If you know the ranges up front, [`FileSystemPath::read_ranges_into`] gathers them into one buffer. For example,
//! you can read the first few columns of each row of a matrix without fetching the intervening columns. On remote
//! storage, [allowing a few extra bytes](FileSystem::maximum_extra_read_bytes) can reduce the number of requests.
//!
//! # Limiting and Observing Transfers
//!
//! A [`TransferContext`] applies [`MemoryLimits`] to all transfers of one operation, lets a caller cancel them and
//! reports their requests and bytes to a [`TransferObserver`]. See [`transfers`] and [`memory`].

use std::collections::TryReserveError;
use std::fmt::{Debug, Display, Formatter};
use std::io::{Error as IoError, ErrorKind, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock};

#[cfg(any(feature = "hugging-face", feature = "object-store"))]
use std::any::Any;

use thiserror::Error;

pub mod local;
pub mod memory;
pub mod publications;
pub mod transfers;

#[cfg(feature = "hugging-face")]
pub mod hugging_face;
#[cfg(feature = "object-store")]
pub mod objects;

#[cfg(any(feature = "hugging-face", feature = "object-store"))]
mod runtimes;

pub use local::{LocalFileSynchronization, LocalFileSystem};
pub use memory::{MemoryBudget, MemoryLimits, MemoryReservation};
pub use publications::Publication;
pub use transfers::{TransferContext, TransferObserver};

#[cfg(feature = "hugging-face")]
pub use hugging_face::{HuggingFaceFileSystem, RepositoryVisibility};
#[cfg(feature = "object-store")]
pub use objects::ObjectStoreFileSystem;

/// Number of ranges gathered at once. The table takes 4 KiB even when reading millions of rows.
const RANGE_BATCH_SIZE: usize = 256;

/// A failure while accessing files or directories through a [`FileSystem`], or while reserving memory for a transfer.
///
/// If cleanup after a failure also fails, [`Self::Recovery`] retains both errors.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FileSystemError {
    #[error("failed to access `{path}`: {message}")]
    Io { path: String, message: String },

    #[error("cannot allocate {bytes} bytes to read `{path}`: {source}")]
    Allocation { path: String, bytes: usize, source: TryReserveError },

    #[error("`{path}` changed before the conditional write")]
    Conflict { path: String },

    #[error("unsupported file system operation at `{path}`: {message}")]
    Unsupported { path: String, message: String },

    #[error("{source} (recovery also failed: {recovery})")]
    Recovery {
        #[source]
        source: Box<Self>,
        recovery: Box<Self>,
    },

    #[error("invalid file or directory `{path}`: {message}")]
    InvalidFile { path: String, message: String },

    #[error("invalid file system argument: {message}")]
    InvalidArgument { message: String },

    #[error("file system worker panicked: {message}")]
    WorkerPanicked { message: String },

    #[error("file system operation was canceled")]
    Canceled,
}

impl FileSystemError {
    /// Recovers a file system error such as [`Self::Canceled`] that a [`FileReader`] or [`FileWriter`] carried through
    /// [`Read`] or [`Write`]. For other errors, returns [`Self::Io`] with `path` as the source or destination.
    pub fn from_io_error(path: impl Display, error: IoError) -> Self {
        error
            .downcast::<Self>()
            .unwrap_or_else(|error| Self::Io { path: path.to_string(), message: error.to_string() })
    }

    /// Converts a worker's panic payload to [`Self::WorkerPanicked`]. The message comes from the `String` or `&str`
    /// payload. For other payloads, the message is `"unknown panic payload"`.
    #[cfg(any(feature = "hugging-face", feature = "object-store"))]
    fn from_worker_panic(payload: Box<dyn Any + Send>) -> Self {
        let message = match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(payload) => payload.downcast_ref::<&str>().copied().unwrap_or("unknown panic payload").to_string(),
        };
        Self::WorkerPanicked { message }
    }

    /// Keeps the original error if recovery succeeded. Otherwise pairs it with the second error in [`Self::Recovery`].
    fn with_recovery(self, recovery: Result<(), Self>) -> Self {
        match recovery {
            Ok(()) => self,
            Err(error) => Self::Recovery { source: Box::new(self), recovery: Box::new(error) },
        }
    }
}

/// Identifies a path in the underlying storage, even when multiple file system handles expose it under different names.
/// Compare these locations before copying a directory into a new destination, so that a copy cannot contain itself.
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

    /// Returns whether `other` is this location or lies below it in the same storage. Two aliases of one directory
    /// contain each other, so a caller that needs independent copies can use this to reject them.
    #[inline]
    pub fn contains(&self, other: &Self) -> bool {
        let shared = Arc::ptr_eq(&self.storage, &other.storage)
            || (self.storage_id.is_some() && self.storage_id == other.storage_id);
        shared && other.path.starts_with(&self.path)
    }
}

/// Determines how [`FileSystem::list`] handles names that a [`FileSystemPath`] cannot represent.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ListingMode {
    /// Find known names among unrelated files. Skip unrepresentable names and return each visible name once.
    Discovery,

    /// Account for every child when copying, validating or cleaning up a directory. Reject any omission or ambiguity,
    /// including an object that shares its key with a directory.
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

    /// Returns the child name to pass to [`FileSystemPath::join`].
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

/// Provides file and directory operations for [`FileSystemPath`].
///
/// Each implementation interprets paths within its own storage, such as an object store prefix. Report storage failures
/// as [`FileSystemError::Io`] with the affected path. If cleanup also fails, [`FileSystemError::Recovery`] preserves
/// both errors.
///
/// [`FileSystemPath`] passes a [`TransferContext`] to range readers and writers. Reuse it when delegating
/// a request or moving work to another thread so that cancellation and memory limits still apply.
pub trait FileSystem: Debug + Send + Sync {
    /// Returns `true` if [`Self::rename`] can publish a completed temporary directory in one atomic step.
    fn supports_atomic_renames(&self) -> bool;

    /// Returns `true` if [`FileSystemPath::publication`] can make several files visible in one step. The default is
    /// `true` for file systems with [atomic renames](Self::supports_atomic_renames), which need no code of their own.
    #[inline]
    fn supports_publications(&self) -> bool {
        self.supports_atomic_renames()
    }

    /// Returns `true` if [`Self::shared_writer`] lets independent writers fill disjoint ranges of one file.
    /// The default is `false`.
    #[inline]
    fn supports_shared_writes(&self) -> bool {
        false
    }

    /// Returns the total number of gap bytes [a path](FileSystemPath::read_ranges_into) may fetch to combine nearby
    /// ranges in one call. The default of zero reads exact ranges. Allowing gaps can save requests on remote storage.
    /// The combined buffer must fit the read budget.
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
    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError>;

    /// Returns `true` if a file or a directory exists at `path`.
    fn exists(&self, path: &Path) -> Result<bool, FileSystemError>;

    /// Returns `true` for a directory at `path`. On an object store, a file below a prefix makes that prefix
    /// a directory.
    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError>;

    /// Checks whether `path` itself is a symbolic link. File systems with links must override the default of `false`
    /// so that a caller can remove a link to a directory without first deleting files from its target.
    #[inline]
    fn is_symlink(&self, path: &Path) -> Result<bool, FileSystemError> {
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
    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError>;

    /// Creates `path` and any missing parent directories. On an object store this validates the path without writing
    /// an object.
    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError>;

    /// Removes a file or a directory and all its descendants. Returns an error if there is nothing to remove.
    fn remove(&self, path: &Path) -> Result<(), FileSystemError>;

    /// Moves a file or a directory tree from `from` to a new path `to`. The destination must be absent. If
    /// [`Self::supports_atomic_renames`] returns `false`, readers may see a partial move. Even an atomic rename can
    /// return an error after the move if [directory synchronization](LocalFileSynchronization::FilesAndDirectories)
    /// fails.
    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError>;

    /// Reads the whole file at `path`.
    fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError>;

    /// Reads exactly the bytes in `range`, including the start and excluding the end. The bounds must satisfy
    /// `start <= end <= file_size`, so an empty range at the end of the file succeeds.
    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError>;

    /// Fills `buffer` starting at byte `offset` under the same bounds as [`Self::read_range`]. Implementations
    /// can read directly into the buffer, so a failed read may have changed part of it.
    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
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
    /// Returns [`FileSystemError::InvalidArgument`] if the ranges do not exactly fill `buffer`. Invalid ranges and
    /// failed reads return [`FileSystemError::Io`]. A canceled read returns [`FileSystemError::Canceled`]. Failure can
    /// leave the buffer partially filled.
    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        for request in read_ranges(path, ranges, buffer) {
            let (range, bytes) = request?;
            self.read_range_into(path, range.start, bytes, context)?;
        }
        Ok(())
    }

    /// Returns the size of the file at `path` in bytes.
    fn size(&self, path: &Path) -> Result<u64, FileSystemError>;

    /// Creates or replaces the file at `path` with `bytes`. On file systems with real directories, create the parent
    /// directory first.
    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError>;

    /// Atomically publishes a small metadata file if its current bytes equal `expected`. Pass [`None`] to require
    /// that the file does not exist. Competing writers must all use this function to publish a new generation.
    /// [`struct@LocalFileSystem`] reserves sibling names ending in `.ryft-lock` and `.ryft-pending`. Each writer
    /// locks the same empty, writable file and can reclaim an interrupted staging file. Leave the lock file in place
    /// for the lifetime of the record, including between updates.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Conflict`] if the file differs from `expected` or another writer wins the race.
    /// Returns [`FileSystemError::Unsupported`] if the backend cannot guarantee a conditional update. A storage error
    /// such as a lost response can leave the outcome unknown. Keep both generations until a reader can confirm which
    /// one is current.
    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), FileSystemError> {
        let _ = (expected, replacement);
        Err(FileSystemError::Unsupported {
            path: path.display().to_string(),
            message: "the file system does not support conditional writes".to_string(),
        })
    }

    /// Starts writing a new file at `path`, replacing any existing contents. Only a successful [`FileWriter::finish`]
    /// confirms that the file is complete.
    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError>;

    /// Opens or creates a file without truncating it. Each call returns a [`SeekableFileWriter`] with an independent
    /// cursor, so one process can seek without changing where another process writes.
    ///
    /// Give each writer disjoint byte ranges and call [`FileWriter::finish`] on every writer before publishing the
    /// file. Use [`Self::supports_shared_writes`] to check whether the file system supports this access pattern.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Unsupported`] if this file system does not support shared writes and
    /// [`FileSystemError::Io`] if opening the file fails.
    fn shared_writer(
        &self,
        path: &Path,
        context: &TransferContext,
    ) -> Result<Box<dyn SeekableFileWriter>, FileSystemError> {
        let _ = context;
        Err(FileSystemError::Unsupported {
            path: path.display().to_string(),
            message: "the file system does not support shared writes".to_string(),
        })
    }

    /// Starts a [`Publication`] for the directory at `path` on a file system without
    /// [atomic renames](Self::supports_atomic_renames). [`FileSystemPath::publication`] calls this function only for
    /// such file systems. Override it together with [`Self::supports_publications`].
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Unsupported`] if this file system cannot publish several files at once.
    fn publication(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn Publication>, FileSystemError> {
        let _ = context;
        Err(FileSystemError::Unsupported {
            path: path.display().to_string(),
            message: "the file system cannot publish several files at once".to_string(),
        })
    }
}

/// Reads byte ranges from a [`FileSystem`] on demand. Call [`FileSystemPath::reader`] to open a reader. For example,
/// you can seek to one array in a safetensors file and read it without loading the other arrays.
///
/// Each clone starts with a copy of the current cursor and seeks independently. Seeking past the end is valid and the
/// next read returns zero bytes. Seeking before the start or past `u64::MAX` fails without moving the cursor.
///
/// The reader records the size at open time but fetches each range by path. Keep the file unchanged while reading it.
#[derive(Clone, Debug)]
pub struct FileReader {
    /// Path of the file.
    path: FileSystemPath,

    /// File size at open time, used for reads and seeks relative to the end.
    size: u64,

    /// Offset of the next byte to read.
    position: u64,
}

impl FileReader {
    /// Returns the path of the file.
    #[inline]
    pub fn path(&self) -> &FileSystemPath {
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
/// before publishing the file. Even after [`Write::flush`], the object store writer keeps the final part buffered until
/// you finish the upload. Dropping an unfinished writer can leave a partial local file or discard an upload.
pub trait FileWriter: Send + Write {
    /// Consumes the writer and completes its writes. Local writers flush the file and apply the configured
    /// [synchronization policy](LocalFileSynchronization). Object store writers publish the buffered object
    /// or complete the multipart upload.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if completing the file fails, [`FileSystemError::Canceled`] if cancellation
    /// interrupts an upload or [`FileSystemError::Recovery`] if cleanup also fails.
    fn finish(self: Box<Self>) -> Result<(), FileSystemError>;
}

/// A [`FileWriter`] that implements [`Seek`], so you can choose the byte offset of the next write. The file system
/// determines whether several writers can use the same file. See [`FileSystem::shared_writer`].
pub trait SeekableFileWriter: FileWriter + Seek {}

impl<W: FileWriter + Seek> SeekableFileWriter for W {}

/// Pairs a file or directory path with the [`FileSystem`] that interprets it.
///
/// Clones share the same file system. Equality requires both equal paths and the same file system instance, even if two
/// instances point at the same storage. Conversions from [`Path`], [`PathBuf`] and string slices all use the shared
/// local instance, even if a string is a URL. Use [`Self::parse`] for URLs.
#[derive(Clone)]
pub struct FileSystemPath {
    /// File system that the path belongs to.
    filesystem: Arc<dyn FileSystem>,

    /// Path within the file system.
    path: PathBuf,

    /// Tracks transfers for this operation without changing the identity of the path.
    context: TransferContext,
}

impl FileSystemPath {
    /// Pairs `path` with `filesystem` without checking whether the file or directory exists.
    #[inline]
    pub fn new<P: Into<PathBuf>>(filesystem: Arc<dyn FileSystem>, path: P) -> Self {
        Self { filesystem, path: path.into(), context: TransferContext::default() }
    }

    /// Pairs `path` with the same [`struct@LocalFileSystem`] that local path conversions use.
    #[inline]
    pub fn local<P: Into<PathBuf>>(path: P) -> Self {
        Self::new(LOCAL_FILE_SYSTEM.clone(), path)
    }

    /// Opens the file system that `location` names and pairs it with the path in `location`. This only checks the form
    /// of the location and does not send any requests. The supported forms are:
    ///
    ///   - **Local Path:** Any text without `://`, such as `data/statistics`.
    ///   - **Hugging Face Hub:** `hf://owner/name@revision/path` for a model and
    ///     `hf://datasets/owner/name@revision/path` for a dataset, with the `hugging-face` feature. The revision is
    ///     optional and defaults to `main`. Write each `/` in its name as `%2F`. If the environment variable `HF_TOKEN`
    ///     is not empty, its value is the access token.
    ///   - **Amazon S3:** `s3://bucket/path`, with the `s3` feature. The environment variables of AWS determine the
    ///     settings. For example, `AWS_REGION` is the region, which defaults to `us-east-1`. Without credentials in
    ///     variables such as `AWS_ACCESS_KEY_ID`, the requests use the role of the machine. Profiles in the
    ///     configuration files of AWS have no effect.
    ///
    /// Each call for a URL creates another file system, and paths on different ones are not equal. Use [`Self::join`]
    /// for paths that belong together. For other stores and settings, create the file system and call [`Self::new`].
    ///
    /// ```rust
    /// # use ryft_core::{FileSystemError, FileSystemPath};
    /// # fn main() -> Result<(), FileSystemError> {
    /// assert_eq!(FileSystemPath::parse("data/statistics")?, FileSystemPath::local("data/statistics"));
    /// assert!(FileSystemPath::parse("ftp://host/statistics").is_err());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if `location` is a URL of another form, if it needs a feature that
    /// is not enabled, or if an environment variable has an invalid value. Returns [`FileSystemError::Io`] if the
    /// client for the requests cannot be created.
    pub fn parse(location: &str) -> Result<Self, FileSystemError> {
        #[cfg(feature = "hugging-face")]
        if location.starts_with("hf://") {
            let (filesystem, path) = HuggingFaceFileSystem::parse(location)?;
            return Ok(Self::new(Arc::new(filesystem), path));
        }

        #[cfg(feature = "s3")]
        if location.starts_with("s3://") {
            let (filesystem, path) = ObjectStoreFileSystem::parse(location)?;
            return Ok(Self::new(Arc::new(filesystem), path));
        }

        if location.contains("://") {
            return Err(FileSystemError::InvalidArgument {
                message: format!(
                    "`{location}` is not a supported URL. Use `hf://` with the feature `hugging-face` or `s3://` with \
                     the feature `s3`",
                ),
            });
        }

        Ok(Self::local(location))
    }

    /// Attaches this path, and all paths later derived from it, to the operation that owns `context`. Its memory
    /// limits, cancellation and observer replace those of any earlier operation. The path still compares equal to the
    /// original.
    #[inline]
    pub fn with_context(mut self, context: &TransferContext) -> Self {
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

    /// Returns the operation context shared by this path, its parents and its children. Paths created outside an
    /// operation have no memory limits, cancellation requests or [`TransferObserver`].
    #[inline]
    pub fn context(&self) -> &TransferContext {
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

    /// Appends `suffix` to the final name of this path. For example, the suffix `.backup` turns both `runs/7` and
    /// `runs/7/` into `runs/7.backup`.
    pub fn with_name_suffix(&self, suffix: &str) -> Self {
        // Strip trailing separators and `.` so that the suffix is appended to the last name.
        let mut path = self
            .path
            .components()
            .filter(|component| !matches!(component, Component::CurDir))
            .collect::<PathBuf>();
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(suffix);
        path.set_file_name(name);
        Self { filesystem: self.filesystem.clone(), path, context: self.context.clone() }
    }

    /// Checks whether a [file or directory exists](FileSystem::exists) at this path.
    #[inline]
    pub fn exists(&self) -> Result<bool, FileSystemError> {
        self.filesystem.exists(&self.path)
    }

    /// Checks whether this path [identifies a directory](FileSystem::is_directory), including a prefix with descendants
    /// on an object store.
    #[inline]
    pub fn is_directory(&self) -> Result<bool, FileSystemError> {
        self.filesystem.is_directory(&self.path)
    }

    /// Returns the [current file size](FileSystem::size) in bytes.
    #[inline]
    pub fn size(&self) -> Result<u64, FileSystemError> {
        self.filesystem.size(&self.path)
    }

    /// Returns the sorted names of this directory's immediate children using [`ListingMode::Discovery`], or an empty
    /// list if the directory does not exist. Pass a name to [`Self::join`] to obtain the child's path.
    pub fn list(&self) -> Result<Vec<String>, FileSystemError> {
        Ok(self
            .filesystem
            .list(&self.path, ListingMode::Discovery)?
            .into_iter()
            .map(|entry| entry.name)
            .collect())
    }

    /// Lists every immediate child of this directory in name order using [`ListingMode::Strict`]. Use this instead of
    /// [`Self::list`] before copying or validating a directory. Each name is a single path component, so joining it
    /// cannot leave the directory.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidFile`] if a child cannot be identified by its name. Propagates other errors
    /// from [`FileSystem::list`], such as [`FileSystemError::Io`] for a missing directory.
    pub fn entries(&self) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let children = self.filesystem.list(&self.path, ListingMode::Strict)?;
        for entry in &children {
            if !is_child_name(entry.name()) {
                return Err(FileSystemError::InvalidFile {
                    path: self.to_string(),
                    message: format!("invalid child name `{}`", entry.name()),
                });
            }
        }
        Ok(children)
    }

    /// [Reads the whole file](FileSystem::read) into memory.
    #[inline]
    pub fn read(&self) -> Result<Vec<u8>, FileSystemError> {
        let bytes = self.filesystem.read(&self.path);
        if let Some(observer) = self.context.observer() {
            observer.record_read(&self.path, 1, bytes.as_ref().map_or(0, Vec::len) as u64);
        }
        bytes
    }

    /// Reads [exactly the requested bytes](FileSystem::read_range). The end of `range` is exclusive and may equal the
    /// file size.
    #[inline]
    pub fn read_range(&self, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
        let bytes = self.filesystem.read_range(&self.path, range);
        if let Some(observer) = self.context.observer() {
            observer.record_read(&self.path, 1, bytes.as_ref().map_or(0, Vec::len) as u64);
        }
        bytes
    }

    /// [Fills `buffer`](FileSystem::read_range_into) starting at byte `offset` of this file. An error can leave the
    /// buffer partially filled.
    #[inline]
    pub fn read_range_into(&self, offset: u64, buffer: &mut [u8]) -> Result<(), FileSystemError> {
        let result = self.filesystem.read_range_into(&self.path, offset, buffer, &self.context);
        if let Some(observer) = self.context.observer() {
            observer.record_read(&self.path, 1, if result.is_ok() { buffer.len() as u64 } else { 0 });
        }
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
    ) -> Result<(), FileSystemError> {
        if self.filesystem.maximum_extra_read_bytes() == 0 {
            return self.read_exact_ranges_into(ranges, buffer);
        }
        self.try_read_ranges_into(ranges.map(Ok), buffer)
    }

    /// Gathers ranges like [`Self::read_ranges_into`] from an iterator that can fail. The iterator always advances on
    /// the calling thread, so it does not have to be [`Send`]. For example, a file format can translate positions in an
    /// array to file offsets as it reads them and report an invalid position with its own error type.
    ///
    /// # Errors
    ///
    /// Returns the first error of the iterator, or converts an error of [`Self::read_ranges_into`]. Ranges that came
    /// before the error can already be in the buffer.
    pub fn try_read_ranges_into<E: From<FileSystemError>>(
        &self,
        ranges: impl Iterator<Item = Result<Range<u64>, E>>,
        buffer: &mut [u8],
    ) -> Result<(), E> {
        let mut remaining = self.filesystem.maximum_extra_read_bytes();
        let ranges = ranges.map(|range| {
            let range = range?;
            validate_range(&self.path, &range)?;
            Ok(range)
        });
        read_range_batches(ranges, buffer, |batch, destination| {
            self.context.validate_not_canceled()?;
            if batch.len() == 1 {
                Ok(self.read_range_into(batch[0].start, destination)?)
            } else if remaining == 0 {
                Ok(self.read_exact_ranges_into(&mut batch.iter().cloned(), destination)?)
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
    pub fn reader(&self) -> Result<FileReader, FileSystemError> {
        let size = self.size()?;
        Ok(FileReader { path: self.clone(), size, position: 0 })
    }

    /// [Creates this directory](FileSystem::create_directory) and any missing ancestors. On an object store, a new
    /// directory becomes visible once you write a file below it.
    pub fn create_directory(&self) -> Result<(), FileSystemError> {
        self.filesystem.create_directory(&self.path)
    }

    /// [Creates or replaces](FileSystem::write) this file with `bytes`. Create the parent directory first on a local
    /// file system.
    #[inline]
    pub fn write(&self, bytes: &[u8]) -> Result<(), FileSystemError> {
        let observer = self.context.observer();
        if let Some(observer) = observer {
            observer.record_write_started(&self.path);
        }

        self.filesystem.write(&self.path, bytes, &self.context)?;

        if let Some(observer) = observer {
            observer.record_write_finished(&self.path, bytes.len() as u64);
        }

        Ok(())
    }

    /// [Atomically replaces](FileSystem::compare_and_swap) this small file with `replacement` if its current bytes
    /// equal `expected`. Pass [`None`] to require that the file does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Conflict`] if the file differs from `expected` and [`FileSystemError::Unsupported`]
    /// if the file system does not support conditional writes. Propagates other errors from the file system.
    pub fn compare_and_swap(&self, expected: Option<&[u8]>, replacement: &[u8]) -> Result<(), FileSystemError> {
        let observer = self.context.observer();
        if let Some(observer) = observer {
            observer.record_write_started(&self.path);
        }

        self.filesystem.compare_and_swap(&self.path, expected, replacement)?;

        if let Some(observer) = observer {
            observer.record_write_finished(&self.path, replacement.len() as u64);
        }

        Ok(())
    }

    /// [Opens a writer](FileSystem::writer) to replace this file's contents. Call [`FileWriter::finish`] after the last
    /// write.
    #[inline]
    pub fn writer(&self) -> Result<Box<dyn FileWriter>, FileSystemError> {
        let Some(observer) = self.context.observer() else {
            return self.filesystem.writer(&self.path, &self.context);
        };
        observer.record_write_started(&self.path);
        let writer = self.filesystem.writer(&self.path, &self.context)?;
        Ok(Box::new(ObservedWriter::new(writer, observer.clone(), &self.path)))
    }

    /// Opens a [`SeekableFileWriter`] without truncating this file. See [`FileSystem::shared_writer`] for how to divide
    /// writes among processes.
    #[inline]
    pub fn shared_writer(&self) -> Result<Box<dyn SeekableFileWriter>, FileSystemError> {
        let Some(observer) = self.context.observer() else {
            return self.filesystem.shared_writer(&self.path, &self.context);
        };
        observer.record_write_started(&self.path);
        let writer = self.filesystem.shared_writer(&self.path, &self.context)?;
        Ok(Box::new(ObservedWriter::new(writer, observer.clone(), &self.path)))
    }

    /// Starts a [`Publication`] for the directory at this path.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Unsupported`] if the file system [does not support
    /// publications](FileSystem::supports_publications) and [`FileSystemError::InvalidArgument`]
    /// if a publication has to rename a directory, but this path has no final name or ends in the
    /// [reserved suffix](publications::PUBLICATION_SUFFIX). Returns [`FileSystemError::Io`] if the file system cannot
    /// prepare the directory or if something other than an interrupted publication exists under its temporary name.
    pub fn publication(&self) -> Result<Box<dyn Publication>, FileSystemError> {
        if self.filesystem.supports_atomic_renames() {
            Ok(Box::new(publications::RenamedDirectory::new(self.clone())?))
        } else {
            self.filesystem.publication(&self.path, &self.context)
        }
    }

    /// Returns whether `destination` lies strictly below this path in the same storage, even if neither exists yet. The
    /// paths can use separate file system handles, such as two clients with different prefixes of one object store. See
    /// [`FileSystem::storage_location`] for how a file system identifies its storage.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`FileSystem::storage_location`] if either location cannot be resolved.
    pub fn is_ancestor_of(&self, destination: &Self) -> Result<bool, FileSystemError> {
        let source = self.filesystem.storage_location(self.path())?;
        let target = destination.filesystem.storage_location(destination.path())?;
        Ok(source.is_ancestor_of(&target))
    }

    /// Moves this file or directory tree to an unused path `to` on the same file system instance.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] if the paths use different file system instances. Otherwise
    /// propagates errors from [`FileSystem::rename`].
    pub fn rename(&self, to: &FileSystemPath) -> Result<(), FileSystemError> {
        if !Arc::ptr_eq(&self.filesystem, &to.filesystem) {
            return Err(FileSystemError::InvalidArgument {
                message: format!("cannot rename `{self}` to `{to}` on another file system"),
            });
        }
        self.filesystem.rename(&self.path, &to.path)
    }

    /// [Removes](FileSystem::remove) this file or the entire directory tree.
    pub fn remove(&self) -> Result<(), FileSystemError> {
        self.filesystem.remove(&self.path)
    }

    /// Counts requests after any expansion so that the observer sees every gap fetched from storage.
    fn read_exact_ranges_into(
        &self,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
    ) -> Result<(), FileSystemError> {
        let Some(observer) = self.context.observer() else {
            return self.filesystem.read_ranges_into(&self.path, ranges, buffer, &self.context);
        };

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
        observer.record_read(&self.path, requests, if result.is_ok() { buffer.len() as u64 } else { 0 });
        result
    }
}

impl PartialEq for FileSystemPath {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.filesystem, &other.filesystem) && self.path == other.path
    }
}

impl Eq for FileSystemPath {}

impl Debug for FileSystemPath {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FileSystemPath")
            .field("filesystem", &self.filesystem)
            .field("path", &self.path)
            .finish()
    }
}

impl Display for FileSystemPath {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.path.display())
    }
}

impl From<&Path> for FileSystemPath {
    #[inline]
    fn from(path: &Path) -> Self {
        Self::local(path)
    }
}

impl From<PathBuf> for FileSystemPath {
    #[inline]
    fn from(path: PathBuf) -> Self {
        Self::local(path)
    }
}

impl From<&PathBuf> for FileSystemPath {
    #[inline]
    fn from(path: &PathBuf) -> Self {
        Self::local(path.as_path())
    }
}

impl From<&str> for FileSystemPath {
    #[inline]
    fn from(path: &str) -> Self {
        Self::local(path)
    }
}

impl From<&FileSystemPath> for FileSystemPath {
    #[inline]
    fn from(path: &FileSystemPath) -> Self {
        path.clone()
    }
}

/// Shared instance for local [`FileSystemPath`] conversions. Using one instance lets paths from different conversions
/// compare equal and participate in the same rename.
static LOCAL_FILE_SYSTEM: LazyLock<Arc<dyn FileSystem>> = LazyLock::new(|| Arc::new(LocalFileSystem));

/// Accumulates bytes accepted by an open writer. The last part of an upload can still fail during `finish`.
struct ObservedWriter<W: ?Sized> {
    /// File system writer, including any seek support.
    writer: Box<W>,

    /// Observer of the operation that opened this writer, even if another thread finishes it.
    observer: Arc<dyn TransferObserver>,

    /// Path to report when the file is complete.
    path: PathBuf,

    /// Successful writes to this handle, including any repeated writes after a seek.
    bytes: u64,
}

impl<W: ?Sized> ObservedWriter<W> {
    /// Counts the bytes written to `path` without retaining its file system.
    fn new(writer: Box<W>, observer: Arc<dyn TransferObserver>, path: &Path) -> Self {
        Self { writer, observer, path: path.to_path_buf(), bytes: 0 }
    }
}

impl<W: ?Sized + Write> Write for ObservedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let count = self.writer.write(bytes)?;
        self.bytes += count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

impl<W: ?Sized + Seek> Seek for ObservedWriter<W> {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.writer.seek(position)
    }
}

impl<W: ?Sized + FileWriter> FileWriter for ObservedWriter<W> {
    fn finish(self: Box<Self>) -> Result<(), FileSystemError> {
        self.writer.finish()?;
        self.observer.record_write_finished(&self.path, self.bytes);
        Ok(())
    }
}

/// Returns whether `name` identifies exactly one normal child on local and object storage. Names with a separator of
/// any platform, a null byte or a special meaning such as `..` do not.
///
/// Check a name that comes from outside the program (e.g., from an index file) before joining it to a
/// [`FileSystemPath`], so that the result cannot leave the directory.
pub fn is_child_name(name: &str) -> bool {
    !name.contains(['/', '\\', '\0']) && matches!(Path::new(name).components().next(), Some(Component::Normal(_)))
}

/// Returns the names of the directories and the file that lead to `path` from the root of a remote file system. Ignores
/// the root and `.`, so that an absolute path has the same names as a relative one. Rejects `..`, platform prefixes and
/// names that are not valid Unicode.
#[cfg(any(feature = "hugging-face", feature = "object-store"))]
fn child_names(path: &Path) -> Result<Vec<&str>, FileSystemError> {
    let error = |message: &str| FileSystemError::Io { path: path.display().to_string(), message: message.to_string() };
    path.components()
        .filter(|component| !matches!(component, Component::RootDir | Component::CurDir))
        .map(|component| match component {
            Component::Normal(name) => name.to_str().ok_or_else(|| error("path is not valid Unicode")),
            _ => Err(error("path has a component that the file system cannot represent")),
        })
        .collect()
}

/// Passes bounded batches of file ranges and their exact output slices to `read`. The iterator advances between calls
/// to `read`, so `read` can hold a lock on the file without blocking the code that computes the ranges.
///
/// [`FileSystemPath::try_read_ranges_into`] reads from a path in the same way. Use this function for other sources,
/// such as an open file. Each range must satisfy `start <= end`.
///
/// # Errors
///
/// Returns the first error of the iterator or of `read`. Returns [`FileSystemError::InvalidArgument`] if the ranges do
/// not exactly fill `bytes`.
pub fn read_range_batches<E: From<FileSystemError>>(
    ranges: impl Iterator<Item = Result<Range<u64>, E>>,
    mut bytes: &mut [u8],
    mut read: impl FnMut(&[Range<u64>], &mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    let mut batch = [const { 0..0 }; RANGE_BATCH_SIZE];
    let mut ranges = ranges.fuse();
    loop {
        let mut count = 0;
        let mut length = 0;
        for range in ranges.by_ref().take(batch.len()) {
            let range = range?;

            length += (range.end - range.start) as usize;
            if length > bytes.len() {
                return Err(E::from(FileSystemError::InvalidArgument {
                    message: "the byte ranges must exactly fill the destination".to_string(),
                }));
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
        return Err(E::from(FileSystemError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        }));
    }

    Ok(())
}

/// Extends each eligible range back to the end of the previous one. The file system combines adjacent ranges and
/// counts the actual requests and bytes, including gaps. Later batches share what remains of the limit.
fn read_nearby_ranges(
    path: &FileSystemPath,
    ranges: &[Range<u64>],
    bytes: &mut [u8],
    remaining: usize,
) -> Result<usize, FileSystemError> {
    let context = path.context();
    let capacity = MemoryBudget::Read.limit(context).min(isize::MAX as usize);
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
        && let Some(_reservation) = MemoryBudget::Read.try_reserve(context, bytes.len() + extra)?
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

/// Pairs file ranges with disjoint slices of `buffer`. Merging adjacent ranges as they arrive lets a reader process
/// a strided shard without collecting all its rows. The iterator stops after the first error.
///
/// Implementations of [`FileSystem::read_ranges_into`] can use this to issue one request per item. The `path` only
/// identifies the file in errors.
///
/// # Errors
///
/// The iterator returns [`FileSystemError::Io`] for a reversed range and [`FileSystemError::InvalidArgument`] if the
/// ranges do not exactly fill `buffer`.
pub fn read_ranges<'o>(
    path: &Path,
    ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
    buffer: &'o mut [u8],
) -> impl Iterator<Item = Result<(Range<u64>, &'o mut [u8]), FileSystemError>> {
    let mut ranges = ranges.peekable();
    let mut remaining = Some(buffer);
    std::iter::from_fn(move || {
        let buffer = remaining.take()?;
        let Some(mut range) = ranges.next() else {
            return (!buffer.is_empty()).then(|| {
                Err(FileSystemError::InvalidArgument {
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
            let (bytes, rest) = buffer.split_at_mut_checked(count).ok_or_else(|| FileSystemError::InvalidArgument {
                message: "the byte ranges must exactly fill the destination".to_string(),
            })?;
            remaining = Some(rest);
            Ok((range, bytes))
        }))
    })
}

/// Allocates a zeroed buffer of `length` bytes to read from `source`, which only identifies the data in errors. Use
/// this for sizes that come from a file, where a corrupt size must not abort the process.
///
/// # Errors
///
/// Returns [`FileSystemError::Allocation`] if the memory is not available. A caller that can read from another replica
/// after a storage error can tell that a retry would not help.
pub fn read_buffer(source: impl Display, length: usize) -> Result<Vec<u8>, FileSystemError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|error| FileSystemError::Allocation {
        path: source.to_string(),
        bytes: length,
        source: error,
    })?;
    bytes.resize(length, 0);
    Ok(bytes)
}

/// Computes the half-open range for a read at `offset`. Reports an error if its end would overflow `u64`.
fn buffer_range(path: &Path, offset: u64, length: usize) -> Result<Range<u64>, FileSystemError> {
    let end = offset.checked_add(length as u64).ok_or_else(|| FileSystemError::Io {
        path: path.display().to_string(),
        message: format!("reading {length} bytes at offset {offset} overflows `u64`"),
    })?;
    Ok(offset..end)
}

/// Returns the range length in bytes. Rejects reversed bounds and lengths greater than `isize::MAX` before allocating
/// a buffer.
fn validate_range(path: &Path, range: &Range<u64>) -> Result<usize, FileSystemError> {
    match range.end.checked_sub(range.start) {
        Some(length) if length <= isize::MAX as u64 => Ok(length as usize),
        _ => Err(FileSystemError::Io {
            path: path.display().to_string(),
            message: format!("invalid byte range {}..{}", range.start, range.end),
        }),
    }
}

/// Rejects a range read that returned a different number of bytes than requested.
fn validate_read_length(path: &Path, expected: usize, actual: usize) -> Result<(), FileSystemError> {
    if actual != expected {
        return Err(FileSystemError::Io {
            path: path.display().to_string(),
            message: format!("expected to read {expected} bytes but received {actual}"),
        });
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::error::Error as _;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Barrier, Mutex};
    use std::thread;

    use pretty_assertions::assert_eq;

    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;

    use super::*;

    /// Records range reads and inherits every optional function of [`FileSystem`], including the default rejection of
    /// conditional writes.
    #[derive(Debug, Default)]
    struct RecordingFileSystem {
        /// Byte ranges in the order the file system received the requests.
        reads: Mutex<Vec<(PathBuf, Range<u64>)>>,
    }

    impl RecordingFileSystem {
        /// Drains the log of byte range requests, including the path of each file.
        fn take_reads(&self) -> Vec<(PathBuf, Range<u64>)> {
            std::mem::take(&mut *self.reads.lock().unwrap())
        }
    }

    impl FileSystem for RecordingFileSystem {
        fn supports_atomic_renames(&self) -> bool {
            true
        }

        fn supports_shared_writes(&self) -> bool {
            true
        }

        fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
            LocalFileSystem.storage_location(path)
        }

        fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.exists(path)
        }

        fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.is_directory(path)
        }

        fn is_symlink(&self, path: &Path) -> Result<bool, FileSystemError> {
            LocalFileSystem.is_symlink(path)
        }

        fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
            LocalFileSystem.list(path, mode)
        }

        fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
            LocalFileSystem.create_directory(path)
        }

        fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
            LocalFileSystem.remove(path)
        }

        fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
            LocalFileSystem.rename(from, to)
        }

        fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
            LocalFileSystem.read(path)
        }

        fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
            self.reads.lock().unwrap().push((path.to_path_buf(), range.clone()));
            LocalFileSystem.read_range(path, range)
        }

        fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
            LocalFileSystem.size(path)
        }

        fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
            LocalFileSystem.write(path, bytes, context)
        }

        fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
            LocalFileSystem.writer(path, context)
        }

        fn shared_writer(
            &self,
            path: &Path,
            context: &TransferContext,
        ) -> Result<Box<dyn SeekableFileWriter>, FileSystemError> {
            LocalFileSystem.shared_writer(path, context)
        }
    }

    /// Counts the transfers of one operation and tracks its temporary memory.
    #[derive(Debug, Default)]
    pub(crate) struct RecordingObserver {
        /// Number of read requests, including failed ones.
        read_requests: AtomicU64,

        /// Number of bytes that callers received.
        bytes_read: AtomicU64,

        /// Paths of all attempted writes.
        started_writes: Mutex<Vec<PathBuf>>,

        /// Path and size of each completed write.
        finished_writes: Mutex<Vec<(PathBuf, u64)>>,

        /// Size of all live buffers.
        reserved_bytes: AtomicUsize,

        /// Largest value of the live buffer size so far.
        peak_reserved_bytes: AtomicUsize,
    }

    impl RecordingObserver {
        /// Returns the size of all live buffers.
        pub(crate) fn reserved_bytes(&self) -> usize {
            self.reserved_bytes.load(Ordering::Relaxed)
        }
    }

    impl TransferObserver for RecordingObserver {
        fn record_read(&self, path: &Path, requests: u64, bytes: u64) {
            let _ = path;
            self.read_requests.fetch_add(requests, Ordering::Relaxed);
            self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
        }

        fn record_write_started(&self, path: &Path) {
            self.started_writes.lock().unwrap().push(path.to_path_buf());
        }

        fn record_write_finished(&self, path: &Path, bytes: u64) {
            self.finished_writes.lock().unwrap().push((path.to_path_buf(), bytes));
        }

        fn record_memory_reserved(&self, bytes: usize) {
            let reserved = self.reserved_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
            self.peak_reserved_bytes.fetch_max(reserved, Ordering::Relaxed);
        }

        fn record_memory_released(&self, bytes: usize) {
            self.reserved_bytes.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// Checks that joining each listed name reopens the original child, including names that resemble percent escapes.
    pub(super) fn check_file_system_list(root: &FileSystemPath) {
        let missing = root.join("absent");
        assert_eq!(missing.list(), Ok(Vec::new()));
        assert!(matches!(missing.entries(), Err(FileSystemError::Io { path, .. }) if path == missing.to_string()));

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
    pub(super) fn check_file_system_rename(root: &FileSystemPath) {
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
            Err(FileSystemError::Io { path: file.to_string(), message: "the destination already exists".to_string() }),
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
    pub(super) fn check_file_system_read_range(path: &FileSystemPath) {
        path.write(b"0123").unwrap();
        assert_eq!(path.size(), Ok(4));
        assert_eq!(path.read_range(1..3), Ok(b"12".to_vec()));
        assert_eq!(path.read_range(4..4), Ok(Vec::new()));

        assert_eq!(
            path.read_range(Range { start: 3, end: 1 }),
            Err(FileSystemError::Io { path: path.to_string(), message: "invalid byte range 3..1".to_string() }),
        );
        assert_eq!(
            path.read_range(0..u64::MAX),
            Err(FileSystemError::Io { path: path.to_string(), message: format!("invalid byte range 0..{}", u64::MAX) }),
        );
    }

    /// Checks that a read into an existing buffer honors the offset and rejects an overflowing end.
    pub(super) fn check_file_system_read_range_into(path: &FileSystemPath) {
        path.write(b"0123").unwrap();
        let mut buffer = [0; 2];
        assert_eq!(path.read_range_into(2, &mut buffer), Ok(()));
        assert_eq!(&buffer, b"23");
        assert_eq!(path.read_range_into(4, &mut []), Ok(()));

        assert_eq!(
            path.read_range_into(u64::MAX, &mut buffer),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: format!("reading 2 bytes at offset {} overflows `u64`", u64::MAX),
            }),
        );
    }

    /// Checks that a batch preserves the requested order, including repeated, overlapping and empty ranges.
    pub(super) fn check_file_system_read_ranges_into(path: &FileSystemPath) {
        path.write(b"012345").unwrap();
        let mut bytes = [0; 8];
        let mut ranges = [3..5, 6..6, 0..1, 1..3, 2..3, 3..5].into_iter();
        assert_eq!(path.read_ranges_into(&mut ranges, &mut bytes), Ok(()));
        assert_eq!(&bytes, b"34012234");
        assert_eq!(path.read_ranges_into(&mut std::iter::empty(), &mut []), Ok(()));
        assert!(matches!(
            path.read_ranges_into(&mut std::iter::once(7..7), &mut []),
            Err(FileSystemError::Io { path: file, .. }) if file == path.to_string(),
        ));

        // Joining two ranges must never hide a reversed one.
        let mut reversed = [Range { start: 4, end: 1 }, 1..5].into_iter();
        assert_eq!(
            path.read_ranges_into(&mut reversed, &mut [0]),
            Err(FileSystemError::Io { path: path.to_string(), message: "invalid byte range 4..1".to_string() }),
        );
        let mismatch = Err(FileSystemError::InvalidArgument {
            message: "the byte ranges must exactly fill the destination".to_string(),
        });
        assert_eq!(path.read_ranges_into(&mut [1..3, 4..5].into_iter(), &mut [0; 2]), mismatch);
        assert_eq!(path.read_ranges_into(&mut [1..3, 4..5].into_iter(), &mut [0; 4]), mismatch);
    }

    /// Two writers start with the same published record. Exactly one can replace it.
    pub(super) fn check_file_system_compare_and_swap(path: &FileSystemPath) {
        let conflict = Err(FileSystemError::Conflict { path: path.to_string() });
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
    fn test_file_system_error_from_io_error() {
        let error = IoError::other(FileSystemError::Canceled);
        assert_eq!(FileSystemError::from_io_error("weights", error), FileSystemError::Canceled);
        assert_eq!(
            FileSystemError::from_io_error("weights", IoError::other("write failed")),
            FileSystemError::Io { path: "weights".to_string(), message: "write failed".to_string() },
        );
    }

    #[cfg(any(feature = "hugging-face", feature = "object-store"))]
    #[test]
    fn test_file_system_error_from_worker_panic() {
        let error = FileSystemError::from_worker_panic(Box::new("borrowed"));
        assert_eq!(error, FileSystemError::WorkerPanicked { message: "borrowed".to_string() });
        assert_eq!(error.to_string(), "file system worker panicked: borrowed");
        assert_eq!(
            FileSystemError::from_worker_panic(Box::new("owned".to_string())),
            FileSystemError::WorkerPanicked { message: "owned".to_string() },
        );
        assert_eq!(
            FileSystemError::from_worker_panic(Box::new(42)),
            FileSystemError::WorkerPanicked { message: "unknown panic payload".to_string() },
        );
    }

    #[test]
    fn test_file_system_error_with_recovery() {
        let source = FileSystemError::Io { path: "state".to_string(), message: "write failed".to_string() };
        assert_eq!(source.clone().with_recovery(Ok(())), source);

        let recovery = FileSystemError::Io { path: "state".to_string(), message: "cleanup failed".to_string() };
        let error = source.clone().with_recovery(Err(recovery.clone()));
        assert_eq!(error.source().unwrap().to_string(), source.to_string());
        assert_eq!(error, FileSystemError::Recovery { source: Box::new(source), recovery: Box::new(recovery) });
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
        filesystem.write(&path, b"0123", &TransferContext::default()).unwrap();
        let mut reader = FileSystemPath::new(filesystem.clone(), &path).reader().unwrap();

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
        let path = FileSystemPath::from(directory.path()).join("file");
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
    fn test_file_system_path_new() {
        let filesystem: Arc<dyn FileSystem> = Arc::new(LocalFileSystem);
        let path = FileSystemPath::new(filesystem.clone(), "root/1");
        assert!(Arc::ptr_eq(path.filesystem(), &filesystem));
        assert_eq!(path.path(), Path::new("root/1"));

        assert_ne!(path, FileSystemPath::local("root/1"));
        assert_ne!(path, FileSystemPath::new(filesystem, "root/2"));
        assert_eq!(FileSystemPath::from(&path), path);
        assert_eq!(path.to_string(), "root/1");
        assert_eq!(
            format!("{path:?}"),
            r#"FileSystemPath { filesystem: LocalFileSystem { synchronization: Files }, path: "root/1" }"#,
        );
    }

    #[test]
    fn test_file_system_path_local() {
        let path = FileSystemPath::local("root/1");
        let buffer = PathBuf::from("root/1");
        assert_eq!(FileSystemPath::from("root/1"), path);
        assert_eq!(FileSystemPath::from(buffer.as_path()), path);
        assert_eq!(FileSystemPath::from(&buffer), path);
        assert_eq!(FileSystemPath::from(buffer), path);
    }

    #[test]
    fn test_file_system_path_parse() {
        assert_eq!(FileSystemPath::parse("root/1"), Ok(FileSystemPath::local("root/1")));
        assert_eq!(FileSystemPath::parse("C:/root"), Ok(FileSystemPath::local("C:/root")));
        assert_eq!(
            FileSystemPath::parse("ftp://host/root"),
            Err(FileSystemError::InvalidArgument {
                message: "`ftp://host/root` is not a supported URL. Use `hf://` with the feature `hugging-face` or \
                          `s3://` with the feature `s3`"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_file_system_path_context() {
        let path = FileSystemPath::local("root/1");
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(4));
        let child = path.clone().with_context(&context).join("state");
        let parent = child.parent().unwrap();
        assert_eq!(child.context().memory_limits().write_bytes(), 4);
        assert_eq!(parent.context().memory_limits().write_bytes(), 4);
        assert_eq!(path.context().memory_limits().write_bytes(), usize::MAX);
        assert_eq!(parent, path);
        assert_eq!(format!("{parent:?}"), format!("{path:?}"));
    }

    #[test]
    fn test_file_system_path_file_name() {
        assert_eq!(FileSystemPath::local("root/1/item").file_name(), Some("item"));
        assert_eq!(FileSystemPath::local("root/1/").file_name(), Some("1"));
        assert_eq!(FileSystemPath::local("").file_name(), None);
    }

    #[test]
    fn test_file_system_path_parent() {
        let filesystem: Arc<dyn FileSystem> = Arc::new(LocalFileSystem);
        let root = FileSystemPath::new(filesystem.clone(), "root");
        let empty = FileSystemPath::new(filesystem.clone(), "");
        assert_eq!(FileSystemPath::new(filesystem, "root/1").parent(), Some(root.clone()));
        assert_eq!(root.parent(), Some(empty.clone()));
        assert_eq!(empty.parent(), None);
    }

    #[test]
    fn test_file_system_path_join() {
        let root = FileSystemPath::new(Arc::new(LocalFileSystem), "root");
        let path = root.join("1").join("item");
        assert_eq!(path, FileSystemPath::new(root.filesystem().clone(), "root/1/item"));
    }

    #[test]
    fn test_file_system_path_with_name_suffix() {
        assert_eq!(FileSystemPath::local("root/7").with_name_suffix(".old"), FileSystemPath::local("root/7.old"));
        assert_eq!(FileSystemPath::local("root/7/.").with_name_suffix(".old"), FileSystemPath::local("root/7.old"));
    }

    #[test]
    fn test_file_system_path_size() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("file"));
        path.write("λ".as_bytes()).unwrap();
        assert_eq!(path.size(), Ok(2));
        path.write(b"").unwrap();
        assert_eq!(path.size(), Ok(0));
    }

    #[test]
    fn test_file_system_path_read_ranges_into() {
        let directory = tempfile::tempdir().unwrap();
        let filesystem = Arc::new(RecordingFileSystem::default());
        let file = directory.path().join("file");
        let path = FileSystemPath::new(filesystem.clone(), &file);
        path.write(b"012345").unwrap();

        // The default implementation joins adjacent ranges without fetching the gap.
        let mut bytes = [0; 5];
        assert_eq!(path.read_ranges_into(&mut [0..1, 1..3, 4..6].into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"01245");
        assert_eq!(filesystem.take_reads(), vec![(file.clone(), 0..3), (file, 4..6)]);
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_file_system_path_read_ranges_into_nearby() {
        let store = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_maximum_extra_read_bytes(1);
        let file = FileSystemPath::new(Arc::new(store), "values");
        file.write(b"abcd").unwrap();
        let observer = Arc::new(RecordingObserver::default());
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(RANGE_BATCH_SIZE + 1))
            .with_observer(observer.clone());

        // Both batches contain gaps. Only the first can spend the one-byte allowance.
        let mut ranges = [0..1, 2..3].into_iter().cycle().take(RANGE_BATCH_SIZE + 2);
        let mut bytes = [0; RANGE_BATCH_SIZE + 2];
        assert_eq!(file.clone().with_context(&context).read_ranges_into(&mut ranges, &mut bytes), Ok(()));
        assert_eq!(bytes.as_slice(), b"ac".repeat(RANGE_BATCH_SIZE / 2 + 1));
        assert_eq!(observer.read_requests.load(Ordering::Relaxed), (RANGE_BATCH_SIZE + 1) as u64);
        assert_eq!(observer.bytes_read.load(Ordering::Relaxed), (RANGE_BATCH_SIZE + 3) as u64);
        assert_eq!(observer.peak_reserved_bytes.load(Ordering::Relaxed), RANGE_BATCH_SIZE + 1);
        assert_eq!(observer.reserved_bytes(), 0);

        // Empty ranges beyond the file still fail even though they add no bytes to the destination.
        assert_eq!(
            file.read_ranges_into(&mut [0..1, 5..5].into_iter(), &mut [0]),
            Err(FileSystemError::Io {
                path: file.to_string(),
                message: "empty range at offset 5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_file_system_path_try_read_ranges_into() {
        /// Error of a file format that computes byte ranges.
        #[derive(Debug, PartialEq, Error)]
        enum FormatError {
            #[error("invalid row `{0}`")]
            InvalidRow(usize),

            #[error(transparent)]
            FileSystem(#[from] FileSystemError),
        }

        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("file"));
        path.write(b"0123").unwrap();
        let mut bytes = [0; 2];
        let ranges = [Ok::<_, FormatError>(0..1), Ok(3..4)];
        assert_eq!(path.try_read_ranges_into(ranges.into_iter(), &mut bytes), Ok(()));
        assert_eq!(&bytes, b"03");

        // Errors of the iterator and the file system both reach the caller through its own error type.
        let ranges = [Ok(0..1), Err(FormatError::InvalidRow(7))];
        assert_eq!(path.try_read_ranges_into(ranges.into_iter(), &mut bytes), Err(FormatError::InvalidRow(7)));
        let ranges = [Ok::<_, FormatError>(Range { start: 3, end: 1 })];
        assert_eq!(
            path.try_read_ranges_into(ranges.into_iter(), &mut bytes),
            Err(FormatError::FileSystem(FileSystemError::Io {
                path: path.to_string(),
                message: "invalid byte range 3..1".to_string(),
            })),
        );
    }

    #[test]
    fn test_file_system_path_write_observed() {
        let directory = tempfile::tempdir().unwrap();
        let observer = Arc::new(RecordingObserver::default());
        let context = TransferContext::default().with_observer(observer.clone());
        let root = FileSystemPath::local(directory.path()).with_context(&context);
        let whole = root.join("whole");
        whole.write(b"123").unwrap();

        // A streamed write counts each byte that it writes, including those written again after a seek.
        let shared = root.join("shared");
        let mut writer = shared.shared_writer().unwrap();
        writer.write_all(b"0123").unwrap();
        writer.seek(SeekFrom::Start(1)).unwrap();
        writer.write_all(b"4").unwrap();
        writer.finish().unwrap();

        // Neither an abandoned writer nor a failed write counts as finished.
        let abandoned = root.join("abandoned");
        abandoned.writer().unwrap().write_all(b"5").unwrap();
        let failed = root.join("missing/failed");
        assert!(failed.write(b"6").is_err());

        let paths = [&whole, &shared, &abandoned, &failed].map(|path| path.path().to_path_buf());
        assert_eq!(*observer.started_writes.lock().unwrap(), paths);
        let [whole, shared, ..] = paths;
        assert_eq!(*observer.finished_writes.lock().unwrap(), vec![(whole, 3), (shared, 5)]);
    }

    #[test]
    fn test_file_system_path_reader() {
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::local(directory.path().join("file"));
        assert!(matches!(
            path.reader(),
            Err(FileSystemError::Io { path: missing, .. }) if missing == path.to_string(),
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
    fn test_file_system_path_compare_and_swap() {
        // Shared writers and atomic directory renames alone do not guarantee conditional replacement.
        let directory = tempfile::tempdir().unwrap();
        let path = FileSystemPath::new(Arc::new(RecordingFileSystem::default()), directory.path().join("record"));
        path.write(b"old").unwrap();
        assert_eq!(
            path.compare_and_swap(Some(b"old"), b"new"),
            Err(FileSystemError::Unsupported {
                path: path.to_string(),
                message: "the file system does not support conditional writes".to_string(),
            }),
        );
        assert_eq!(path.read(), Ok(b"old".to_vec()));
    }

    #[test]
    fn test_file_system_path_is_ancestor_of() {
        let directory = tempfile::tempdir().unwrap();
        let source = FileSystemPath::local(directory.path());
        let nested = FileSystemPath::new(Arc::new(RecordingFileSystem::default()), directory.path().join("step"));
        // A wrapper can delegate location resolution even though the paths have different file system handles.
        assert_ne!(source.join("step"), nested);
        assert_eq!(source.is_ancestor_of(&nested), Ok(true));
    }

    #[test]
    fn test_file_system_path_rename() {
        // Even two local paths cannot be renamed across distinct file system instances.
        let from = FileSystemPath::local("a");
        let other = FileSystemPath::new(Arc::new(LocalFileSystem), "b");
        assert_eq!(
            from.rename(&other),
            Err(FileSystemError::InvalidArgument {
                message: "cannot rename `a` to `b` on another file system".to_string(),
            }),
        );
    }

    #[test]
    fn test_is_child_name() {
        assert!(is_child_name("model.weights"));
        assert!(!is_child_name(""));
        assert!(!is_child_name("."));
        assert!(!is_child_name(".."));
        assert!(!is_child_name("/config"));
        assert!(!is_child_name("../config"));
        assert!(!is_child_name("a/b"));
        assert!(!is_child_name(r"a\b"));
        assert!(!is_child_name("a\0b"));
    }

    #[test]
    fn test_read_buffer() {
        assert_eq!(read_buffer("weights", 3), Ok(vec![0; 3]));

        // An impossible capacity fails deterministically without consuming any memory for the buffer.
        let source = Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let error = FileSystemError::Allocation { path: "weights".to_string(), bytes: usize::MAX, source };
        assert_eq!(read_buffer("weights", usize::MAX), Err(error.clone()));
        assert_eq!(FileSystemError::from_io_error("replica", IoError::other(error.clone())), error);
    }
}
