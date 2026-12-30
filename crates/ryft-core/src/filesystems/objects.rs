//! Use [`ObjectStoreFileSystem`] to read and write files through an [`ObjectStore`]. Enable the `object-store` feature
//! and the feature for your provider on [`object_store`] (e.g., `aws` for Amazon S3, `gcp` for Google Cloud Storage or
//! `azure` for Azure Blob Storage). With the `s3` feature of Ryft,
//! [`FileSystemPath::parse`](crate::FileSystemPath::parse) opens URLs such as `s3://bucket/runs`.
//!
//! # Paths and Publication
//!
//! Each file becomes one object. [`ObjectStoreFileSystem::with_prefix`] lets you keep a run under a key such as
//! `team/runs`. Each path component adds one percent-encoded segment, so `1/a%b` becomes `team/runs/1/a%25b`. Listings
//! decode names and skip keys that cannot be reopened as a single child.
//!
//! Creating a directory only checks the path. The root always exists. For other paths, [`FileSystem::is_directory`]
//! stops at the first object below the prefix. [`FileSystem::list`] returns only immediate children. With
//! [`ListingMode::Strict`], it rejects keys that cannot round-trip through a child name and objects that share a key
//! with a directory. This keeps copies from silently dropping files.
//!
//! Before removing or renaming a path, Ryft checks for an object at that exact key and collects all descendant keys,
//! including those that listings skip. A failed listing leaves the store untouched. Ryft passes the keys to the store
//! together so it can delete them in batches.
//!
//! A rename copies several objects concurrently and deletes the originals only after every copy succeeds.
//! A failed copy can leave a partial destination, and a failed deletion can leave part of the source behind.
//!
//! Because a rename spans many requests, readers can see part of it. To publish a directory, write its files in place
//! and add a marker file last. Readers can then skip a directory without the marker even if other files are already
//! visible.
//!
//! [`FileSystem::compare_and_swap`] passes the version and `ETag` from the same response that supplied the current
//! bytes. If the provider cannot enforce that condition, the write fails.
//!
//! Ryft compares storage handles and key prefixes to detect nested destinations. For separate clients of one store,
//! set the same [storage identifier](ObjectStoreFileSystem::with_storage_id) on both views.
//!
//! # Concurrent Reads and Copies
//!
//! [`FileSystem::read_ranges_into`] combines adjacent ranges and streams each response into its part of the buffer.
//! By default, each batch can issue up to eight read requests at once and each rename can copy up to eight objects at
//! once. As soon as one request finishes, the next can start. Use [`ObjectStoreFileSystem::with_concurrency`] to set
//! the limit. Each call has its own limit, even when several calls share the same store.
//!
//! A [`FileSystemPath`](crate::filesystems::FileSystemPath) can combine nearby ranges when the cost of another request
//! outweighs the cost of fetching a few extra bytes. Set [`ObjectStoreFileSystem::with_maximum_extra_read_bytes`] to
//! limit the total size of the gaps it can read in one call. Leave it at zero for sparse reads.
//!
//! # Completing an Upload
//!
//! A [`FileWriter`] buffers up to 64 MiB. If the whole file fits, [`FileWriter::finish`] sends it in one request.
//! For a larger file, the writer starts a [`MultipartUpload`] and waits for each part before buffering the next.
//! Only `finish` publishes the object. Dropping an unfinished writer attempts to abort any multipart upload.
//!
//! A [write budget](crate::filesystems::memory::MemoryLimits) limits the writer's part size to half the budget, leaving
//! room for a concurrent transfer or layout conversion. Writing a file in one call uses its existing source bytes and
//! can use the remaining budget for one part. Choose a budget that allows the provider's minimum part size. For
//! example, a store with a 5 MiB minimum needs a budget of at least 10 MiB for streamed multipart uploads. Encoding a
//! storage object can require additional space while the input buffer and upload are both live.
//!
//! # Calling From Async Code
//!
//! [`FileSystem`] calls are synchronous. The file system drives the asynchronous object store on a private
//! single-threaded [Tokio](https://tokio.rs) runtime shared with its writers. Each operation enters that runtime at
//! most once, even when it needs several requests. Inside another Tokio runtime, one scoped helper thread runs the
//! whole operation to avoid nesting blocking runtime calls, which could panic. The caller waits for that thread. In
//! async code, move file system calls to a blocking task so other tasks can keep running. A panic while polling the
//! operation becomes [`FileSystemError::WorkerPanicked`] on either thread.

use std::fmt::{Debug, Formatter};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures_util::{StreamExt, TryStreamExt, future, stream};
use object_store::path::{Path as ObjectPath, PathPart};
use object_store::{
    Error as ObjectStoreError, GetOptions, MultipartUpload, ObjectStore, ObjectStoreExt, PutMode, PutPayload,
    PutPayloadMut, UpdateVersion,
};

#[cfg(feature = "s3")]
use object_store::aws::AmazonS3Builder;

use crate::filesystems::memory::{MemoryBudget, MemoryReservation};
use crate::filesystems::runtimes::BlockingRuntime;
use crate::filesystems::transfers::TransferContext;
use crate::filesystems::{
    DirectoryEntry, FileSystem, FileSystemError, FileWriter, ListingMode, StorageLocation, buffer_range, child_names,
    read_ranges, validate_range, validate_read_length,
};

/// Adapts an [`ObjectStore`] to [`FileSystem`]. Clones share the store and runtime but can use different key prefixes
/// and concurrency limits. See the [module documentation](self) for how paths map to keys, how to publish a directory
/// and when calls block.
#[derive(Clone)]
pub struct ObjectStoreFileSystem {
    /// Shared client for all object requests, including uploads that outlive the original file system handle.
    store: Arc<dyn ObjectStore>,

    /// Identifies the store across clients that do not share an allocation.
    storage_id: Option<Arc<str>>,

    /// Base key for all paths. Defaults to the store root.
    prefix: ObjectPath,

    /// Maximum number of simultaneous range reads per batch or object copies per rename.
    concurrency: usize,

    /// Total size of the gaps a path can include in a single gather.
    maximum_extra_read_bytes: usize,

    /// Clones and writers share this runtime.
    runtime: BlockingRuntime,
}

impl ObjectStoreFileSystem {
    /// Creates an [`ObjectStoreFileSystem`] rooted at `store` with a private runtime and no key prefix.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::Io`] if the runtime cannot be created.
    pub fn new(store: Arc<dyn ObjectStore>) -> Result<Self, FileSystemError> {
        let runtime = BlockingRuntime::new()
            .map_err(|error| FileSystemError::Io { path: store.to_string(), message: error.to_string() })?;
        Ok(Self {
            store,
            storage_id: None,
            prefix: ObjectPath::ROOT,
            concurrency: 8,
            maximum_extra_read_bytes: 0,
            runtime,
        })
    }

    /// Opens the bucket in a `location` that starts with `s3://`. Also returns the path within the bucket. All file
    /// systems for the same bucket have the same [storage identifier](Self::with_storage_id).
    #[cfg(feature = "s3")]
    pub(super) fn parse(location: &str) -> Result<(Self, PathBuf), FileSystemError> {
        let invalid_location = |message: &str| FileSystemError::InvalidArgument {
            message: format!("cannot open `{location}` on Amazon S3: {message}"),
        };

        let path = location.strip_prefix("s3://").unwrap_or(location);
        let (bucket, path) = path.split_once('/').unwrap_or((path, ""));
        if bucket.is_empty() {
            return Err(invalid_location("the name of the bucket is missing"));
        }

        let store = AmazonS3Builder::from_env().with_bucket_name(bucket).build();
        let store = store.map_err(|error| invalid_location(&error.to_string()))?;
        let filesystem = Self::new(Arc::new(store))?.with_storage_id(format!("s3://{bucket}"));
        Ok((filesystem, PathBuf::from(path)))
    }

    /// Lets Ryft recognize nested destinations across independently opened clients of the same store. Use a
    /// unique identifier for the root, such as `s3://my-bucket`, excluding the [key prefix](Self::with_prefix).
    /// Include the endpoint when bucket names can repeat. Ryft compares identifiers literally.
    ///
    /// Clones and clients sharing a store handle already share an identity. This setting only affects containment
    /// checks. It does not change the keys used for requests.
    #[inline]
    pub fn with_storage_id(mut self, id: impl Into<Arc<str>>) -> Self {
        self.storage_id = Some(id.into());
        self
    }

    /// Replaces the key prefix. For example, with prefix `team/runs`, writing `1/state` creates the object
    /// `team/runs/1/state`.
    ///
    /// # Errors
    ///
    /// Returns [`FileSystemError::InvalidArgument`] for an invalid key prefix, such as `a//b` with an empty segment.
    pub fn with_prefix(mut self, prefix: &str) -> Result<Self, FileSystemError> {
        self.prefix = ObjectPath::parse(prefix).map_err(|error| FileSystemError::InvalidArgument {
            message: format!("`{prefix}` is not a valid object key prefix: {error}"),
        })?;
        Ok(self)
    }

    /// Limits the number of concurrent read requests in [`FileSystem::read_ranges_into`] and object copies in
    /// [`FileSystem::rename`]. The limit applies separately to each call and defaults to eight. Set it to one for
    /// sequential reads and copies. Zero also selects one.
    #[inline]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency.max(1);
        self
    }

    /// Lets a path fetch up to `bytes` in gaps between successive ranges in a single
    /// [`read_ranges_into`](crate::filesystems::FileSystemPath::read_ranges_into) call. For example, a limit of two
    /// lets it read `0..4` and `6..10` in one request for `0..10`. The default of zero reads only the requested bytes.
    ///
    /// The combined buffer counts against the [read budget](crate::filesystems::memory::MemoryLimits). When space is
    /// tight, the reader can combine fewer ranges or read directly into the destination.
    #[inline]
    pub fn with_maximum_extra_read_bytes(mut self, bytes: usize) -> Self {
        self.maximum_extra_read_bytes = bytes;
        self
    }

    /// Returns the underlying store. Direct requests to the store must include the prefix themselves.
    #[inline]
    pub fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// Returns the key prefix, or the empty string for the store root.
    #[inline]
    pub fn prefix(&self) -> &str {
        self.prefix.as_ref()
    }

    /// Returns the maximum number of simultaneous range reads per batch or object copies per rename.
    #[inline]
    pub fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// Appends one encoded segment to the prefix per normal path component. Ignore the root and `.` so that an absolute
    /// path still starts below the prefix. Reject `..`, platform prefixes and names that are not valid Unicode.
    fn key(&self, path: &Path) -> Result<ObjectPath, FileSystemError> {
        Ok(child_names(path)?.into_iter().fold(self.prefix.clone(), ObjectPath::join))
    }

    /// Checks the exact key. The store root is a directory and cannot hold an object.
    async fn object_exists(&self, key: &ObjectPath) -> Result<bool, ObjectStoreError> {
        if key.is_root() {
            return Ok(false);
        }
        match self.store.head(key).await {
            Ok(_) => Ok(true),
            Err(ObjectStoreError::NotFound { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Returns whether the key is the root or has a descendant, even one that [`FileSystem::list`] cannot decode.
    async fn directory_exists(&self, key: &ObjectPath) -> Result<bool, ObjectStoreError> {
        Ok(key.is_root() || self.store.list(Some(key)).try_next().await?.is_some())
    }

    /// Checks for a file first so an exact match needs no listing.
    async fn path_exists(&self, key: &ObjectPath) -> Result<bool, ObjectStoreError> {
        Ok(self.object_exists(key).await? || self.directory_exists(key).await?)
    }

    /// Collects raw keys before removal or rename so a listing error leaves the store untouched. An object such as
    /// `run` can coexist with `run/state`, but the recursive listing only returns descendants.
    async fn keys_for_path(&self, path: &Path, key: &ObjectPath) -> Result<Vec<ObjectPath>, FileSystemError> {
        let prefix = (!key.is_root()).then_some(key);
        let descendants = self.store.list(prefix).map_ok(|object| object.location).try_collect::<Vec<_>>();

        let (exists, mut keys) = future::try_join(self.object_exists(key), descendants)
            .await
            .map_err(|error| self.error(path, error))?;

        if exists {
            keys.push(key.clone());
        }

        if keys.is_empty() {
            return Err(self.error(path, "no such file or directory"));
        }

        Ok(keys)
    }

    /// Lets the store batch deletes and checks every result without collecting the returned keys.
    async fn delete_keys(&self, path: &Path, keys: Vec<ObjectPath>) -> Result<(), FileSystemError> {
        let keys = stream::iter(keys.into_iter().map(Ok)).boxed();
        self.store
            .delete_stream(keys)
            .map_ok(drop)
            .try_collect()
            .await
            .map_err(|error| self.error(path, error))
    }

    /// Checks an empty range against the object size because the store rejects empty requests.
    async fn validate_empty_range(&self, path: &Path, key: &ObjectPath, offset: u64) -> Result<(), FileSystemError> {
        let size = self.store.head(key).await.map_err(|error| self.error(path, error))?.size;
        if offset > size {
            return Err(
                self.error(path, format!("empty range at offset {offset} exceeds the file size of {size} bytes"))
            );
        }
        Ok(())
    }

    /// Streams a range directly into its destination. Some stores return a short response for a range past the end.
    async fn read_into(
        &self,
        path: &Path,
        key: &ObjectPath,
        range: Range<u64>,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        context.validate_not_canceled()?;
        if buffer.is_empty() {
            return self.validate_empty_range(path, key, range.start).await;
        }

        let options = GetOptions::default().with_range(Some(range));
        let response = self.store.get_opts(key, options).await.map_err(|error| self.error(path, error))?;
        let mut stream = response.into_stream();
        let mut written = 0;
        while let Some(part) = stream.try_next().await.map_err(|error| self.error(path, error))? {
            context.validate_not_canceled()?;
            let end = written + part.len();
            if end > buffer.len() {
                return validate_read_length(path, buffer.len(), end);
            }

            buffer[written..end].copy_from_slice(&part);
            written = end;
        }

        validate_read_length(path, buffer.len(), written)
    }

    /// Attaches `path` to a storage failure as [`FileSystemError::Io`].
    fn error<M: ToString>(&self, path: &Path, message: M) -> FileSystemError {
        FileSystemError::Io { path: path.display().to_string(), message: message.to_string() }
    }
}

impl Debug for ObjectStoreFileSystem {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ObjectStoreFileSystem")
            .field("store", &self.store)
            .field("storage_id", &self.storage_id)
            .field("prefix", &self.prefix)
            .field("concurrency", &self.concurrency)
            .field("maximum_extra_read_bytes", &self.maximum_extra_read_bytes)
            .finish()
    }
}

impl FileSystem for ObjectStoreFileSystem {
    #[inline]
    fn supports_atomic_renames(&self) -> bool {
        false
    }

    #[inline]
    fn maximum_extra_read_bytes(&self) -> usize {
        self.maximum_extra_read_bytes
    }

    #[inline]
    fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
        let location = StorageLocation::new(self.store.clone(), self.key(path)?.as_ref());
        Ok(match &self.storage_id {
            Some(id) => location.with_storage_id(id.clone()),
            None => location,
        })
    }

    fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
        let key = self.key(path)?;
        self.runtime
            .block_on(async { self.path_exists(&key).await.map_err(|error| self.error(path, error)) })
    }

    fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
        let key = self.key(path)?;
        self.runtime
            .block_on(async { self.directory_exists(&key).await.map_err(|error| self.error(path, error)) })
    }

    fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
        let key = self.key(path)?;
        let listing = self.runtime.block_on(async {
            if mode == ListingMode::Strict && self.object_exists(&key).await.map_err(|error| self.error(path, error))? {
                return Err(FileSystemError::InvalidFile {
                    path: path.display().to_string(),
                    message: "an object and a directory share the same key".to_string(),
                });
            }

            let prefix = (!key.is_root()).then_some(&key);
            self.store.list_with_delimiter(prefix).await.map_err(|error| self.error(path, error))
        })?;

        if mode == ListingMode::Strict
            && !key.is_root()
            && listing.common_prefixes.is_empty()
            && listing.objects.is_empty()
        {
            return Err(self.error(path, "no such file or directory"));
        }

        // One listing supplies the sizes of all chunks in this directory. Avoid a separate request for each chunk.
        let directories = listing.common_prefixes.iter().map(|key| (key, None));
        let files = listing.objects.iter().map(|object| (&object.location, Some(object.size)));
        let mut children = Vec::with_capacity(listing.common_prefixes.len() + listing.objects.len());
        for (location, size) in directories.chain(files) {
            match location.filename().and_then(decode_name) {
                Some(name) => children.push(DirectoryEntry::new(name, size)),
                None if mode == ListingMode::Discovery => continue,
                None => {
                    return Err(FileSystemError::InvalidFile {
                        path: path.display().to_string(),
                        message: "an object key cannot be represented as a child name".to_string(),
                    });
                }
            }
        }

        children.sort_by(|left, right| left.name().cmp(right.name()));

        match mode {
            ListingMode::Discovery => children.dedup_by(|left, right| left.name() == right.name()),
            ListingMode::Strict => {
                if let Some(pair) = children.windows(2).find(|pair| pair[0].name() == pair[1].name()) {
                    return Err(FileSystemError::InvalidFile {
                        path: path.join(pair[0].name()).display().to_string(),
                        message: "an object and a directory share the same key".to_string(),
                    });
                }
            }
        }

        Ok(children)
    }

    fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
        // Validate the path even though only a later write can create the prefix in the store.
        self.key(path).map(|_| ())
    }

    fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
        let key = self.key(path)?;
        self.runtime.block_on(async {
            let keys = self.keys_for_path(path, &key).await?;
            self.delete_keys(path, keys).await
        })
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
        let from_key = self.key(from)?;
        let to_key = self.key(to)?;
        self.runtime.block_on(async {
            if self.path_exists(&to_key).await.map_err(|error| self.error(to, error))? {
                return Err(self.error(to, "the destination already exists"));
            }

            // A failed copy must leave the source complete. Defer all deletes until the last copy succeeds.
            let keys = self.keys_for_path(from, &from_key).await?;
            stream::iter(keys.iter().map(Ok))
                .try_for_each_concurrent(self.concurrency, |source| {
                    let destination = source.prefix_match(&from_key).unwrap().fold(to_key.clone(), ObjectPath::join);
                    async move { self.store.copy(source, &destination).await }
                })
                .await
                .map_err(|error| self.error(to, error))?;

            self.delete_keys(from, keys).await
        })
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
        let key = self.key(path)?;
        self.runtime.block_on(async {
            let response = self.store.get(&key).await.map_err(|error| self.error(path, error))?;
            let bytes = response.bytes().await.map_err(|error| self.error(path, error))?;
            Ok(bytes.into())
        })
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
        let length = validate_range(path, &range)?;
        let key = self.key(path)?;

        if length == 0 {
            self.runtime.block_on(self.validate_empty_range(path, &key, range.start))?;
            return Ok(Vec::new());
        }

        let bytes = self
            .runtime
            .block_on(async { self.store.get_range(&key, range).await.map_err(|error| self.error(path, error)) })?;
        validate_read_length(path, length, bytes.len())?;
        Ok(bytes.into())
    }

    fn read_range_into(
        &self,
        path: &Path,
        offset: u64,
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let range = buffer_range(path, offset, buffer.len())?;
        let key = self.key(path)?;
        self.runtime.block_on(self.read_into(path, &key, range, buffer, context))
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut (dyn Iterator<Item = Range<u64>> + Send),
        buffer: &mut [u8],
        context: &TransferContext,
    ) -> Result<(), FileSystemError> {
        let key = self.key(path)?;
        let requests = stream::iter(read_ranges(path, ranges, buffer))
            .try_for_each_concurrent(self.concurrency, |(range, bytes)| {
                self.read_into(path, &key, range, bytes, context)
            });
        self.runtime.block_on(requests)
    }

    fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
        let key = self.key(path)?;
        self.runtime
            .block_on(async { Ok(self.store.head(&key).await.map_err(|error| self.error(path, error))?.size) })
    }

    fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
        let key = self.key(path)?;
        let part_size = MemoryBudget::Write.limit(context).clamp(1, ObjectWriter::PART_BYTE_SIZE);

        // Each upload copies at most one part at a time. Hold that space until the last request finishes.
        let reservation = MemoryBudget::Write.reserve(context, bytes.len().min(part_size))?;
        self.runtime.block_on(async {
            if bytes.len() <= part_size {
                return self
                    .store
                    .put(&key, bytes.to_vec().into())
                    .await
                    .map(drop)
                    .map_err(|error| self.error(path, error));
            }

            let mut writer = ObjectWriter::new(self, path, key, part_size, reservation, context);
            let mut parts = bytes.chunks(part_size);
            while let Some(part) = parts.next() {
                writer.upload_part(part.to_vec().into(), parts.len() == 0).await?;
            }

            Ok(())
        })
    }

    fn compare_and_swap(
        &self,
        path: &Path,
        expected: Option<&[u8]>,
        replacement: &[u8],
    ) -> Result<(), FileSystemError> {
        let key = self.key(path)?;
        self.runtime.block_on(async {
            let mode = if let Some(expected) = expected {
                let mut response = self.store.get(&key).await.map_err(|error| match error {
                    ObjectStoreError::NotFound { .. } => FileSystemError::Conflict { path: path.display().to_string() },
                    error => self.error(path, error),
                })?;

                let version =
                    UpdateVersion { e_tag: response.meta.e_tag.take(), version: response.meta.version.take() };
                if version.e_tag.is_none() && version.version.is_none() {
                    return Err(FileSystemError::Unsupported {
                        path: path.display().to_string(),
                        message: "the object store returned neither an ETag nor a version".to_string(),
                    });
                }

                if response.meta.size != expected.len() as u64
                    || response.bytes().await.map_err(|error| self.error(path, error))?.as_ref() != expected
                {
                    return Err(FileSystemError::Conflict { path: path.display().to_string() });
                }

                PutMode::Update(version)
            } else {
                PutMode::Create
            };

            self.store
                .put_opts(&key, replacement.to_vec().into(), mode.into())
                .await
                .map(drop)
                .map_err(|error| match error {
                    ObjectStoreError::AlreadyExists { .. } | ObjectStoreError::Precondition { .. } => {
                        FileSystemError::Conflict { path: path.display().to_string() }
                    }
                    ObjectStoreError::NotFound { .. } if expected.is_some() => {
                        FileSystemError::Conflict { path: path.display().to_string() }
                    }
                    ObjectStoreError::NotSupported { .. } | ObjectStoreError::NotImplemented { .. } => {
                        FileSystemError::Unsupported { path: path.display().to_string(), message: error.to_string() }
                    }
                    error => self.error(path, error),
                })
        })
    }

    fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
        let part_size = MemoryBudget::Write
            .capacity(context)
            .div_ceil(2)
            .min(MemoryBudget::Write.limit(context))
            .clamp(1, ObjectWriter::PART_BYTE_SIZE);

        // The writer keeps one part buffered between calls and releases its reservation when it closes.
        let reservation = MemoryBudget::Write.reserve(context, part_size)?;
        Ok(Box::new(ObjectWriter::new(self, path, self.key(path)?, part_size, reservation, context)))
    }
}

/// Streams one object with a [`FileWriter`]. Keep a full part buffered until another byte arrives so a file of exactly
/// one part can still use a single request.
struct ObjectWriter {
    /// Keeps the store and its runtime alive through publication or abort.
    filesystem: ObjectStoreFileSystem,

    /// Check the original operation for cancellation before sending each part, even on a runtime thread.
    context: TransferContext,

    /// Original path for diagnostics, before prefixing and encoding.
    path: PathBuf,

    /// Encoded key for the destination object.
    key: ObjectPath,

    /// Pending part, or the entire file if one request suffices.
    bytes: PutPayloadMut,

    /// Maximum number of bytes buffered before starting another part.
    part_size: usize,

    /// Upload to complete or abort once the file outgrows the first part.
    upload: Option<Box<dyn MultipartUpload>>,

    /// Remember the first failure so neither a later write nor `finish` can publish an incomplete object.
    failure: Option<FileSystemError>,

    /// Keep this guard last so the buffer and upload are dropped before their space returns to the write budget.
    _reservation: MemoryReservation,
}

impl ObjectWriter {
    /// Default size of each non-final part. This exceeds the 5 MiB minimum that many stores impose.
    const PART_BYTE_SIZE: usize = 64 << 20;

    /// Keeps the original path for diagnostics and the encoded key for requests.
    fn new(
        filesystem: &ObjectStoreFileSystem,
        path: &Path,
        key: ObjectPath,
        part_size: usize,
        reservation: MemoryReservation,
        context: &TransferContext,
    ) -> Self {
        Self {
            filesystem: filesystem.clone(),
            context: context.clone(),
            path: path.to_path_buf(),
            key,
            bytes: Self::buffer(context),
            part_size,
            upload: None,
            failure: None,
            _reservation: reservation,
        }
    }

    /// Creates a payload buffer that fits its reservation. With a finite limit, allocate exactly the bytes supplied
    /// by the caller because the default builder reserves at least 8 KiB per block.
    fn buffer(context: &TransferContext) -> PutPayloadMut {
        if MemoryBudget::Write.capacity(context) == usize::MAX {
            PutPayloadMut::new()
        } else {
            PutPayloadMut::new().with_block_size(0)
        }
    }

    /// Sends one part and publishes the object only after the last part succeeds. On failure, take the upload before
    /// aborting it so dropping the writer cannot attempt a second abort.
    async fn upload_part(&mut self, part: PutPayload, last: bool) -> Result<(), FileSystemError> {
        if let Err(error) = self.context.validate_not_canceled() {
            return Err(error.with_recovery(self.abort().await));
        }

        let (filesystem, path) = (&self.filesystem, &self.path);
        let store = filesystem.store();
        if self.upload.is_none() {
            if last {
                return store.put(&self.key, part).await.map(drop).map_err(|error| filesystem.error(path, error));
            }
            self.upload = Some(store.put_multipart(&self.key).await.map_err(|error| filesystem.error(path, error))?);
        }

        let upload = self.upload.as_mut().unwrap();
        let result = match upload.put_part(part).await {
            Ok(()) if last => upload.complete().await.map(drop),
            result => result,
        };

        if let Err(source) = result {
            return Err(filesystem.error(path, source).with_recovery(self.abort().await));
        }

        if last {
            self.upload = None;
        }

        Ok(())
    }

    /// Aborts on the same runtime that sent the part, even when cancellation interrupts a write.
    async fn abort(&mut self) -> Result<(), FileSystemError> {
        if let Some(mut upload) = self.upload.take() {
            upload.abort().await.map_err(|error| self.filesystem.error(&self.path, error))?;
        }
        Ok(())
    }
}

impl Write for ObjectWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if let Some(error) = &self.failure {
            return Err(std::io::Error::other(error.clone()));
        }

        // Wait for the full part to upload before buffering the next byte. Even a large `write_all`
        // then needs only one part in the writer's buffer.
        if !bytes.is_empty() && self.bytes.content_length() == self.part_size {
            let part = std::mem::replace(&mut self.bytes, Self::buffer(&self.context)).freeze();
            if let Err(error) = self.filesystem.clone().runtime.block_on(self.upload_part(part, false)) {
                self.failure = Some(error.clone());
                return Err(std::io::Error::other(error));
            }
        }

        let count = bytes.len().min(self.part_size - self.bytes.content_length());
        self.bytes.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // A short part can only end an upload. Keep it buffered until `finish` confirms that no more bytes will arrive.
        Ok(())
    }
}

impl FileWriter for ObjectWriter {
    fn finish(mut self: Box<Self>) -> Result<(), FileSystemError> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }

        let part = std::mem::take(&mut self.bytes).freeze();
        self.filesystem.clone().runtime.block_on(self.upload_part(part, true))
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        // A writer can be dropped while unwinding, so report a cleanup failure without panicking.
        if self.upload.is_some()
            && let Err(error) = self.filesystem.clone().runtime.block_on(self.abort())
        {
            // A closed stderr leaves no way to report the failure from this destructor.
            drop(writeln!(std::io::stderr(), "failed to abort a multipart upload: {error}"));
        }
    }
}

/// Decodes a [`PathPart`] only if the result is one child name that encodes back to exactly `segment`.
/// A key written by another client might encode a separator or use a different spelling for the same name.
fn decode_name(segment: &str) -> Option<String> {
    let mut parts = segment.split('%');
    let mut bytes = parts.next()?.as_bytes().to_vec();
    for part in parts {
        let (digits, suffix) = part.split_at_checked(2)?;
        bytes.push(u8::from_str_radix(digits, 16).ok()?);
        bytes.extend_from_slice(suffix.as_bytes());
    }
    let name = String::from_utf8(bytes).ok()?;
    (Path::new(&name).file_name()? == name.as_str() && PathPart::from(name.as_str()).as_ref() == segment)
        .then_some(name)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::mpsc::sync_channel;
    use std::thread;
    use std::time::Duration;

    use object_store::memory::InMemory;
    use pretty_assertions::assert_eq;
    use tokio::runtime::Builder;

    use crate::filesystems::FileSystemPath;
    use crate::filesystems::memory::MemoryLimits;
    use crate::filesystems::tests::{
        check_file_system_compare_and_swap, check_file_system_list, check_file_system_read_range,
        check_file_system_read_range_into, check_file_system_read_ranges_into, check_file_system_rename,
    };

    use super::*;

    /// Returns the path `run` under the `files` prefix of a fresh in-memory store.
    pub(crate) fn test_object_store_root() -> FileSystemPath {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("files").unwrap();
        FileSystemPath::new(Arc::new(filesystem), "run")
    }

    #[test]
    fn test_object_store_file_system_new() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let filesystem = ObjectStoreFileSystem::new(store.clone()).unwrap();
        assert_eq!(filesystem.prefix(), "");
        assert_eq!(filesystem.concurrency(), 8);
        assert_eq!(filesystem.maximum_extra_read_bytes(), 0);
        assert_eq!(
            format!("{filesystem:?}"),
            format!(
                "ObjectStoreFileSystem {{ store: {store:?}, storage_id: None, prefix: {:?}, concurrency: 8, \
                 maximum_extra_read_bytes: 0 }}",
                ObjectPath::ROOT,
            ),
        );
    }

    #[cfg(feature = "s3")]
    #[test]
    fn test_object_store_file_system_parse() {
        let path = FileSystemPath::parse("s3://bucket/runs/1").unwrap();
        assert_eq!(path.path(), Path::new("runs/1"));
        assert_eq!(FileSystemPath::parse("s3://bucket").unwrap().path(), Path::new(""));

        // Separate file systems recognize the same bucket.
        let is_ancestor = |location| path.is_ancestor_of(&FileSystemPath::parse(location).unwrap());
        assert_eq!(is_ancestor("s3://bucket/runs/1/state"), Ok(true));
        assert_eq!(is_ancestor("s3://other/runs/1/state"), Ok(false));

        assert_eq!(
            FileSystemPath::parse("s3:///runs"),
            Err(FileSystemError::InvalidArgument {
                message: "cannot open `s3:///runs` on Amazon S3: the name of the bucket is missing".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_with_storage_id() {
        let first = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_storage_id("bucket");
        let second = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("run").unwrap();
        let source = first.storage_location(Path::new("run/1")).unwrap();
        let path = Path::new("1/state");
        assert!(!source.is_ancestor_of(&second.storage_location(path).unwrap()));
        assert!(source.is_ancestor_of(&second.with_storage_id("bucket").storage_location(path).unwrap()));
    }

    #[test]
    fn test_object_store_file_system_with_prefix() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("a/b").unwrap();
        assert_eq!(filesystem.prefix(), "a/b");
        assert_eq!(filesystem.key(Path::new("/./a%b")).unwrap().as_ref(), "a/b/a%25b");

        let error = ObjectPath::parse("a//b").unwrap_err();
        assert!(matches!(
            filesystem.with_prefix("a//b"),
            Err(FileSystemError::InvalidArgument { message })
                if message == format!("`a//b` is not a valid object key prefix: {error}"),
        ));
    }

    #[test]
    fn test_object_store_file_system_with_concurrency() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_concurrency(4);
        assert_eq!(filesystem.clone().with_concurrency(0).concurrency(), 1);
        assert_eq!(filesystem.concurrency(), 4);
    }

    #[test]
    fn test_object_store_file_system_with_maximum_extra_read_bytes() {
        let filesystem =
            ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_maximum_extra_read_bytes(64);
        assert_eq!(filesystem.maximum_extra_read_bytes(), 64);
        assert_eq!(filesystem.with_maximum_extra_read_bytes(0).maximum_extra_read_bytes(), 0);
    }

    #[test]
    fn test_object_store_file_system_store() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let filesystem = ObjectStoreFileSystem::new(store.clone()).unwrap().with_prefix("run").unwrap();
        assert!(Arc::ptr_eq(filesystem.store(), &store));
    }

    #[test]
    fn test_object_store_file_system_prefix() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let prefixed = filesystem.clone().with_prefix("team/run").unwrap();
        assert_eq!(prefixed.prefix(), "team/run");
        assert_eq!(filesystem.prefix(), "");
    }

    #[test]
    fn test_object_store_file_system_concurrency() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        assert_eq!(filesystem.clone().with_concurrency(1).concurrency(), 1);
        assert_eq!(filesystem.concurrency(), 8);
    }

    #[test]
    fn test_object_store_file_system_supports_atomic_renames() {
        assert!(!test_object_store_root().filesystem().supports_atomic_renames());
    }

    #[test]
    fn test_object_store_file_system_maximum_extra_read_bytes() {
        let filesystem =
            ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_maximum_extra_read_bytes(3);
        let path = FileSystemPath::new(Arc::new(filesystem), "data");
        assert_eq!(path.filesystem().maximum_extra_read_bytes(), 3);
    }

    #[test]
    fn test_object_store_file_system_storage_location() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let prefixed = filesystem.clone().with_prefix("run").unwrap();
        let other = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let source = filesystem.storage_location(Path::new("run/1")).unwrap();
        assert!(source.is_ancestor_of(&prefixed.storage_location(Path::new("/1/state")).unwrap()));
        assert!(!source.is_ancestor_of(&other.storage_location(Path::new("run/1/state")).unwrap()));
    }

    #[test]
    fn test_object_store_file_system_exists() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        assert_eq!(filesystem.exists(Path::new("")), Ok(true));
        let prefix = FileSystemPath::new(Arc::new(filesystem), "run");
        assert_eq!(prefix.exists(), Ok(false));

        let file = prefix.join("item");
        file.write(b"").unwrap();
        assert_eq!(file.exists(), Ok(true));
        assert_eq!(prefix.exists(), Ok(true));
        file.remove().unwrap();
        assert_eq!(prefix.exists(), Ok(false));
    }

    #[test]
    fn test_object_store_file_system_is_directory() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        assert_eq!(filesystem.is_directory(Path::new("")), Ok(true));
        let path = FileSystemPath::new(Arc::new(filesystem), "run");
        path.write(b"record").unwrap();
        assert_eq!(path.is_directory(), Ok(false));

        // An exact object at the prefix does not hide its descendants.
        path.join("state").write(b"").unwrap();
        assert_eq!(path.is_directory(), Ok(true));
    }

    #[test]
    fn test_object_store_file_system_list() {
        check_file_system_list(&test_object_store_root());
    }

    #[test]
    fn test_object_store_file_system_list_unrepresentable_keys() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let directory = Path::new("run");

        // Another client can write keys that cannot round-trip through a child name. Cleanup still removes them.
        let runtime = Builder::new_current_thread().build().unwrap();
        let key = ObjectPath::parse("run/a%2Fb").unwrap();
        runtime.block_on(filesystem.store().put(&key, PutPayload::default())).unwrap();
        let parent = ObjectPath::parse("run/%2E%2E").unwrap();
        runtime.block_on(filesystem.store().put(&parent, PutPayload::default())).unwrap();
        assert_eq!(filesystem.is_directory(directory), Ok(true));
        assert_eq!(filesystem.list(directory, ListingMode::Discovery), Ok(Vec::new()));
        assert_eq!(
            filesystem.list(directory, ListingMode::Strict),
            Err(FileSystemError::InvalidFile {
                path: "run".to_string(),
                message: "an object key cannot be represented as a child name".to_string(),
            }),
        );

        // Recursive operations use the original keys even when a listing hides both names.
        let moved = Path::new("moved");
        assert_eq!(filesystem.rename(directory, moved), Ok(()));
        assert_eq!(filesystem.exists(directory), Ok(false));
        let listing = filesystem.store().list(None).map_ok(|object| object.location.to_string());
        let mut keys = runtime.block_on(listing.try_collect::<Vec<_>>()).unwrap();
        keys.sort();
        assert_eq!(keys, ["moved/%2E%2E", "moved/a%2Fb"]);
        assert_eq!(filesystem.remove(moved), Ok(()));
        assert_eq!(filesystem.exists(moved), Ok(false));
    }

    #[test]
    fn test_object_store_file_system_list_ambiguous_prefix() {
        let root = test_object_store_root();
        let step = root.join("step");
        step.write(b"object").unwrap();
        step.join("state").write(b"value").unwrap();
        assert_eq!(root.list(), Ok(vec!["step".to_string()]));
        let error = FileSystemError::InvalidFile {
            path: step.to_string(),
            message: "an object and a directory share the same key".to_string(),
        };
        assert_eq!(root.entries(), Err(error.clone()));
        assert_eq!(step.entries(), Err(error));
    }

    #[test]
    fn test_object_store_file_system_create_directory() {
        let path = test_object_store_root().join("1");
        assert_eq!(path.create_directory(), Ok(()));
        assert_eq!(path.exists(), Ok(false));

        path.join("item").write(b"x").unwrap();
        assert_eq!(path.exists(), Ok(true));
        assert_eq!(path.is_directory(), Ok(true));
    }

    #[test]
    fn test_object_store_file_system_remove() {
        let root = test_object_store_root();
        let step = root.join("2");
        step.write(b"data").unwrap();
        step.join("state").write(b"item").unwrap();
        root.join("20").write(b"other").unwrap();

        // An object and a directory can have the same name. Both must disappear, leaving adjacent keys intact.
        assert_eq!(root.list(), Ok(vec!["2".to_string(), "20".to_string()]));
        assert_eq!(step.remove(), Ok(()));
        assert_eq!(root.list(), Ok(vec!["20".to_string()]));
        assert_eq!(
            step.remove(),
            Err(FileSystemError::Io { path: step.to_string(), message: "no such file or directory".to_string() }),
        );
    }

    #[test]
    fn test_object_store_file_system_remove_root() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let root = Path::new("");
        let prefixed = filesystem.clone().with_prefix("run").unwrap();
        let context = TransferContext::default();
        prefixed.write(Path::new("step/model/weights"), b"weights", &context).unwrap();
        filesystem.write(Path::new("other"), b"keep", &context).unwrap();

        assert_eq!(prefixed.remove(root), Ok(()));
        assert_eq!(prefixed.exists(root), Ok(false));
        assert_eq!(filesystem.list(root, ListingMode::Discovery), Ok(vec![DirectoryEntry::new("other", Some(4))]));
        assert_eq!(filesystem.remove(root), Ok(()));
        assert_eq!(filesystem.list(root, ListingMode::Discovery), Ok(Vec::new()));
        assert_eq!(filesystem.is_directory(root), Ok(true));
    }

    #[test]
    fn test_object_store_file_system_rename() {
        let root = test_object_store_root();
        check_file_system_rename(&root);

        let missing = root.join("missing");
        assert_eq!(
            missing.rename(&root.join("new")),
            Err(FileSystemError::Io { path: missing.to_string(), message: "no such file or directory".to_string() }),
        );
    }

    #[test]
    fn test_object_store_file_system_rename_overlapping_names() {
        let concurrency = 2;
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_concurrency(concurrency);
        let root = FileSystemPath::new(Arc::new(filesystem), "run");
        let source = root.join("step");
        let destination = root.join("saved");
        source.write(b"metadata").unwrap();
        root.join("step2").write(b"other").unwrap();
        destination.join("nested/file").write(b"occupied").unwrap();

        // A descendant alone makes the destination unavailable.
        assert_eq!(
            source.rename(&destination),
            Err(FileSystemError::Io {
                path: destination.to_string(),
                message: "the destination already exists".to_string()
            }),
        );
        assert_eq!(source.read(), Ok(b"metadata".to_vec()));
        assert_eq!(destination.join("nested/file").read(), Ok(b"occupied".to_vec()));
        destination.remove().unwrap();

        // Move the exact key and more descendants than can be copied at once.
        for index in 0..=concurrency {
            source.join(format!("weights/{index}")).write(&index.to_le_bytes()).unwrap();
        }
        assert_eq!(source.rename(&destination), Ok(()));
        assert_eq!(source.exists(), Ok(false));
        assert_eq!(root.join("step2").read(), Ok(b"other".to_vec()));
        assert_eq!(destination.read(), Ok(b"metadata".to_vec()));
        for index in 0..=concurrency {
            assert_eq!(destination.join(format!("weights/{index}")).read(), Ok(index.to_le_bytes().to_vec()));
        }
    }

    #[test]
    fn test_object_store_file_system_read() {
        let file = test_object_store_root().join("data");
        file.join("nested").write(b"other").unwrap();
        assert!(matches!(
            file.read(),
            Err(FileSystemError::Io { path, .. }) if path == file.to_string(),
        ));
        file.write(b"data").unwrap();
        assert_eq!(file.read(), Ok(b"data".to_vec()));
    }

    #[test]
    fn test_object_store_file_system_read_parent_directory() {
        let parent = test_object_store_root().join("..");
        assert_eq!(
            parent.read(),
            Err(FileSystemError::Io {
                path: parent.to_string(),
                message: "path has a component that the file system cannot represent".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_range() {
        let path = test_object_store_root().join("file");
        check_file_system_read_range(&path);

        assert_eq!(
            path.read_range(3..5),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
        assert_eq!(
            path.read_range(5..5),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "empty range at offset 5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_range_into() {
        let path = test_object_store_root().join("file");
        check_file_system_read_range_into(&path);

        // The store can return a truncated range when the requested end exceeds the object size.
        assert_eq!(
            path.read_range_into(3, &mut [0; 2]),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
        assert_eq!(
            path.read_range_into(5, &mut []),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "empty range at offset 5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_ranges_into() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_concurrency(2);
        let path = FileSystemPath::new(Arc::new(filesystem), "file");
        check_file_system_read_ranges_into(&path);

        // The third request reaches past the end of the object after the first two reads succeed.
        assert_eq!(
            path.read_ranges_into(&mut [0..1, 2..3, 5..7].into_iter(), &mut [0; 4]),
            Err(FileSystemError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_ranges_into_canceled() {
        let file = test_object_store_root().join("model");
        file.write(b"0123").unwrap();
        let context = TransferContext::default();
        let interrupted = file.clone().with_context(&context);
        assert!(context.cancel());

        // The helper thread checks the caller's operation. Another operation can still read the same file.
        let runtime = Builder::new_current_thread().build().unwrap();
        runtime.block_on(async {
            let mut bytes = [0; 2];
            assert_eq!(
                interrupted.read_ranges_into(&mut [0..1, 2..3].into_iter(), &mut bytes),
                Err(FileSystemError::Canceled),
            );
            assert_eq!(file.read_ranges_into(&mut [0..1, 2..3].into_iter(), &mut bytes), Ok(()));
            assert_eq!(&bytes, b"02");
        });
    }

    #[test]
    fn test_object_store_file_system_read_ranges_into_inside_tokio() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_concurrency(2);
        let path = FileSystemPath::new(Arc::new(filesystem), "file");
        path.write(b"01234567").unwrap();

        // An outer runtime requires a helper thread. Refilling the window must keep using the same one.
        let mut worker = None;
        let mut ranges = [0..1, 2..3, 4..5, 6..7].into_iter().inspect(|_| {
            let current = thread::current().id();
            assert_eq!(*worker.get_or_insert(current), current);
        });
        let mut bytes = [0; 4];
        let runtime = Builder::new_current_thread().build().unwrap();
        assert_eq!(runtime.block_on(async { path.read_ranges_into(&mut ranges, &mut bytes) }), Ok(()));
        assert_ne!(worker.unwrap(), thread::current().id());
        assert_eq!(&bytes, b"0246");
    }

    #[test]
    fn test_object_store_file_system_read_ranges_into_panic() {
        let file = test_object_store_root().join("data");
        file.write(b"123").unwrap();
        let error = Err(FileSystemError::WorkerPanicked { message: "range failed".to_string() });

        // The runtime polls the range iterator on the caller's thread, or on a scoped worker inside Tokio.
        let mut ranges = std::iter::from_fn(|| panic!("range failed"));
        let runtime = Builder::new_current_thread().build().unwrap();
        assert_eq!(runtime.block_on(async { file.read_ranges_into(&mut ranges, &mut [0]) }), error);
        assert_eq!(file.read_ranges_into(&mut ranges, &mut [0]), error);
        assert_eq!(file.read(), Ok(b"123".to_vec()));
    }

    #[test]
    fn test_object_store_file_system_size() {
        let file = test_object_store_root().join("item");
        file.write(b"abc").unwrap();
        file.join("child").write(b"defg").unwrap();
        assert_eq!(file.size(), Ok(3));
    }

    #[test]
    fn test_object_store_file_system_write() {
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(3));
        let file = test_object_store_root().with_context(&context).join("model");
        assert_eq!(file.write(b""), Ok(()));
        assert_eq!(file.read(), Ok(Vec::new()));

        // The fourth byte needs a second part. Both must be visible before returning to the outer runtime.
        let runtime = Builder::new_current_thread().build().unwrap();
        assert_eq!(runtime.block_on(async { file.write(b"abcd") }), Ok(()));
        assert_eq!(file.read(), Ok(b"abcd".to_vec()));
    }

    #[test]
    fn test_object_store_file_system_compare_and_swap() {
        check_file_system_compare_and_swap(&test_object_store_root().join("record"));
    }

    #[test]
    fn test_object_store_file_system_writer() {
        // Exercise both a blocking request and the last owner's shutdown inside an outer Tokio future.
        let runtime = Builder::new_current_thread().build().unwrap();
        runtime.block_on(async {
            let file = test_object_store_root().join("streamed");
            let mut writer = file.writer().unwrap();
            writer.write_all(b"abc").unwrap();
            assert_eq!(file.exists(), Ok(false));

            assert_eq!(writer.finish(), Ok(()));
            assert_eq!(file.read(), Ok(b"abc".to_vec()));

            let mut replacement = file.writer().unwrap();
            replacement.write_all(b"d").unwrap();

            // Abandon the replacement without calling `finish` to verify that the published object stays intact.
            drop(replacement);
            assert_eq!(file.read(), Ok(b"abc".to_vec()));
        });
    }

    #[test]
    fn test_object_store_file_system_writer_multipart() {
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(6));
        let file = test_object_store_root().with_context(&context).join("streamed");
        let mut writer = file.writer().unwrap();
        writer.write_all(b"a").unwrap();
        assert_eq!(writer.write(b"bbb").unwrap(), 2);

        // This write sends the first part. Even an explicit flush must leave the object unpublished until the upload
        // completes.
        writer.write_all(b"cd").unwrap();
        writer.flush().unwrap();
        assert_eq!(file.exists(), Ok(false));
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(file.read(), Ok(b"abbcd".to_vec()));
    }

    #[test]
    fn test_object_store_file_system_writer_with_memory_limit() {
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(6));
        let file = test_object_store_root().with_context(&context).join("model");
        let runtime = Builder::new_current_thread().build().unwrap();
        runtime.block_on(async {
            // A streaming writer must leave space for its input even when a direct write can use the entire budget.
            assert_eq!(file.write(b"original"), Ok(()));
            assert_eq!(file.read(), Ok(b"original".to_vec()));
            let mut writer = file.writer().unwrap();
            assert_eq!(MemoryBudget::Write.limit(&context), 3);
            assert_eq!(writer.write(b"abcdefgh").unwrap(), 3);
            writer.write_all(b"defgh").unwrap();
            assert_eq!(writer.finish(), Ok(()));
            assert_eq!(MemoryBudget::Write.limit(&context), 6);
            assert_eq!(file.read(), Ok(b"abcdefgh".to_vec()));
        });
    }

    #[test]
    fn test_object_store_file_system_writer_canceled() {
        let file = test_object_store_root().join("model");
        let context = TransferContext::from(MemoryLimits::new().with_write_bytes(6));
        let (started, ready) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        let output = file.clone().with_context(&context);
        let worker_context = context.clone();
        let worker = thread::spawn(move || {
            let mut writer = output.writer().unwrap();
            writer.write_all(b"four").unwrap();
            started.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(10)).unwrap();
            let result = writer.finish();
            assert_eq!(MemoryBudget::Write.limit(&worker_context), 6);
            result
        });

        // The first part reached the store. Cancellation must still abort the upload before completing the object.
        ready.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(context.cancel());
        release.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), Err(FileSystemError::Canceled));
        assert_eq!(file.exists(), Ok(false));
    }

    #[test]
    fn test_object_store_file_system_shared_writer() {
        let file = test_object_store_root().join("shared");
        assert!(!file.filesystem().supports_shared_writes());
        assert!(matches!(
            file.shared_writer(),
            Err(FileSystemError::Unsupported { path, message })
                if path == file.to_string() && message == "the file system does not support shared writes",
        ));
    }

    #[test]
    fn test_object_store_file_system_publication() {
        let directory = test_object_store_root().join("model");
        assert!(!directory.filesystem().supports_publications());
        assert!(matches!(
            directory.publication(),
            Err(FileSystemError::Unsupported { path, message })
                if path == directory.to_string() && message == "the file system cannot publish several files at once",
        ));
    }
}
