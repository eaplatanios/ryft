//! Use [`ObjectStoreFileSystem`] to save and load checkpoints through an [`ObjectStore`]. Enable `object-store` on
//! `ryft-checkpoints` and the feature for your provider on [`object_store`] (e.g., `aws` for Amazon S3, `gcp` for
//! Google Cloud Storage or `azure` for Azure Blob Storage).
//!
//! # Paths and Publication
//!
//! Each file becomes one object. [`ObjectStoreFileSystem::with_prefix`] lets you keep a run under a key
//! such as `team/checkpoints`. Each path component adds one percent-encoded segment, so `run/a%b` becomes
//! `team/checkpoints/run/a%25b`. Listings decode names and skip keys that cannot be reopened as a single child.
//!
//! Creating a directory only checks the path. A directory appears when an object exists below its prefix. The store
//! root always exists. Removing a directory deletes all objects below it, including keys that listings skip. Renaming
//! copies each object before deleting the originals. A failed copy can leave a partial destination, and a failed
//! deletion can leave part of the source behind.
//!
//! Because a rename spans many requests, Ryft uses [`Atomicity::CommitFile`](crate::Atomicity::CommitFile) to publish
//! a checkpoint. Readers skip the unfinished checkpoint even if individual files are already visible.
//!
//! # Reading Multiple Ranges
//!
//! [`FileSystem::read_ranges_into`] combines adjacent ranges and streams each response into its part of the buffer. By
//! default, each call runs up to eight requests at once. As soon as one finishes, the next can start even if an earlier
//! request is still in progress. Use [`ObjectStoreFileSystem::with_read_concurrency`] to change the limit.
//!
//! # Completing an Upload
//!
//! A [`FileWriter`] buffers up to 64 MiB. If the whole file fits, [`FileWriter::finish`] sends it in one request.
//! For a larger file, the writer starts a [`MultipartUpload`] and waits for each part before buffering the next.
//! Only `finish` publishes the object. Dropping an unfinished writer attempts to abort any multipart upload.
//!
//! # Calling From Async Code
//!
//! [`FileSystem`] calls are synchronous. The file system drives the asynchronous object store on a private
//! single-threaded [Tokio](https://tokio.rs) runtime shared with its writers. Inside another Tokio runtime it uses a
//! scoped helper thread to avoid nesting blocking runtime calls, which could panic. The caller still waits for that
//! thread. In async code, move checkpointing to a blocking task so other tasks can keep running.

use std::fmt::{Debug, Formatter};
use std::future::poll_fn;
use std::io::Write;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use object_store::path::{Path as ObjectPath, PathPart};
use object_store::{
    Error as ObjectStoreError, GetOptions, MultipartUpload, ObjectStore, ObjectStoreExt, PutPayload, PutPayloadMut,
};
use tokio::runtime::{Builder, Handle, Runtime};

use crate::CheckpointError;
use crate::filesystems::{FileSystem, FileWriter, buffer_range, read_ranges, validate_range, validate_read_length};

/// Adapts an [`ObjectStore`] to [`FileSystem`]. Clones share the store and runtime but can use different key prefixes
/// and read concurrency limits. See the [module documentation](self) for how paths map to keys, how readers recognize
/// a complete checkpoint and when calls block.
#[derive(Clone)]
pub struct ObjectStoreFileSystem {
    /// Shared client for all object requests, including uploads that outlive the original file system handle.
    store: Arc<dyn ObjectStore>,

    /// Base key for checkpoint paths. Defaults to the store root.
    prefix: ObjectPath,

    /// Maximum number of simultaneous requests per call to [`FileSystem::read_ranges_into`].
    read_concurrency: usize,

    /// Clones and writers share this runtime. The last owner takes it during shutdown.
    runtime: Option<Arc<Runtime>>,
}

impl ObjectStoreFileSystem {
    /// Creates an [`ObjectStoreFileSystem`] rooted at `store` with a private runtime and no key prefix.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the runtime cannot be created.
    pub fn new(store: Arc<dyn ObjectStore>) -> Result<Self, CheckpointError> {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| CheckpointError::Io { path: store.to_string(), message: error.to_string() })?;
        Ok(Self { store, prefix: ObjectPath::ROOT, read_concurrency: 8, runtime: Some(Arc::new(runtime)) })
    }

    /// Replaces the key prefix. For example, with prefix `team/checkpoints`, writing `run/1/state` creates the object
    /// `team/checkpoints/run/1/state`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid key prefix, such as `a//b` with an empty segment.
    pub fn with_prefix(mut self, prefix: &str) -> Result<Self, CheckpointError> {
        self.prefix = ObjectPath::parse(prefix).map_err(|error| CheckpointError::InvalidArgument {
            message: format!("`{prefix}` is not a valid object key prefix: {error}"),
        })?;
        Ok(self)
    }

    /// Limits how many requests each call to [`FileSystem::read_ranges_into`] can issue at once. The default is eight.
    /// Set this to one to read sequentially. Zero also selects one.
    #[inline]
    pub fn with_read_concurrency(mut self, read_concurrency: usize) -> Self {
        self.read_concurrency = read_concurrency.max(1);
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

    /// Returns the maximum number of concurrent requests per call to [`FileSystem::read_ranges_into`].
    #[inline]
    pub fn read_concurrency(&self) -> usize {
        self.read_concurrency
    }

    /// Appends one encoded segment to the prefix per normal path component. Ignore the root and `.` so that an absolute
    /// path still starts below the prefix. Reject `..`, platform prefixes and names that are not valid Unicode.
    fn key(&self, path: &Path) -> Result<ObjectPath, CheckpointError> {
        let mut key = self.prefix.clone();
        for component in path.components() {
            match component {
                Component::Normal(name) => {
                    let name = name.to_str().ok_or_else(|| self.error(path, "path is not valid Unicode"))?;
                    key = key.join(name);
                }
                Component::RootDir | Component::CurDir => {}
                Component::Prefix(_) | Component::ParentDir => {
                    return Err(self.error(path, "path has a component that object keys cannot represent"));
                }
            }
        }
        Ok(key)
    }

    /// The store rejects empty requests, so check their offset with a size query.
    async fn validate_empty_range(&self, path: &Path, key: &ObjectPath, offset: u64) -> Result<(), CheckpointError> {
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
    ) -> Result<(), CheckpointError> {
        if buffer.is_empty() {
            return self.validate_empty_range(path, key, range.start).await;
        }

        let options = GetOptions::default().with_range(Some(range));
        let response = self.store.get_opts(key, options).await.map_err(|error| self.error(path, error))?;
        let mut stream = response.into_stream();
        let mut written = 0;
        while let Some(part) = poll_fn(|context| stream.as_mut().poll_next(context)).await {
            let part = part.map_err(|error| self.error(path, error))?;
            let end = written + part.len();
            if end > buffer.len() {
                return validate_read_length(path, buffer.len(), end);
            }

            buffer[written..end].copy_from_slice(&part);
            written = end;
        }

        validate_read_length(path, buffer.len(), written)
    }

    /// Keeps up to [`Self::read_concurrency`] requests in flight. The range iterator stays on the calling thread,
    /// so only the reads themselves need to be [`Send`].
    fn read_concurrently<'a, F: Send + Future<Output = Result<(), CheckpointError>>>(
        &self,
        path: &Path,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        buffer: &'a mut [u8],
        mut read: impl FnMut(Range<u64>, &'a mut [u8]) -> F,
    ) -> Result<(), CheckpointError> {
        let mut pending = Vec::new();
        read_ranges(path, ranges, buffer, |range, bytes| {
            pending.push(Box::pin(read(range, bytes)));
            if pending.len() == self.read_concurrency {
                self.block_on(wait_for_reads(&mut pending, self.read_concurrency - 1))?;
            }
            Ok(())
        })?;

        if !pending.is_empty() {
            self.block_on(wait_for_reads(&mut pending, 0))?;
        }

        Ok(())
    }

    /// Walks the directory tree to collect every key strictly below `key`. Removal and rename need even the keys that
    /// cannot be decoded as checkpoint names.
    fn keys_below(&self, key: &ObjectPath) -> Result<Vec<ObjectPath>, ObjectStoreError> {
        let mut keys = Vec::new();
        let mut pending = vec![key.clone()];
        while let Some(directory) = pending.pop() {
            let prefix = (!directory.is_root()).then_some(&directory);
            let listing = self.block_on(self.store.list_with_delimiter(prefix))?;
            keys.extend(listing.objects.into_iter().map(|object| object.location));
            pending.extend(listing.common_prefixes);
        }
        Ok(keys)
    }

    /// Runs `future` to completion. If the caller already has a Tokio runtime, a scoped thread drives our runtime so
    /// the two runtimes never nest on one thread.
    fn block_on<F: Send + Future<Output: Send>>(&self, future: F) -> F::Output {
        let runtime = self.runtime.as_ref().unwrap();
        if Handle::try_current().is_ok() {
            std::thread::scope(|scope| {
                scope.spawn(|| runtime.block_on(future)).join().expect("an object store operation panicked")
            })
        } else {
            runtime.block_on(future)
        }
    }

    /// Attaches `path` to a storage failure as [`CheckpointError::Io`].
    fn error<M: ToString>(&self, path: &Path, message: M) -> CheckpointError {
        CheckpointError::Io { path: path.display().to_string(), message: message.to_string() }
    }
}

impl Drop for ObjectStoreFileSystem {
    fn drop(&mut self) {
        // `Arc::into_inner` gives exactly one owner the runtime even if writers finish concurrently.
        // Blocking shutdown would panic if that owner dropped inside a Tokio future.
        if let Some(runtime) = Arc::into_inner(self.runtime.take().unwrap()) {
            runtime.shutdown_background();
        }
    }
}

impl Debug for ObjectStoreFileSystem {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ObjectStoreFileSystem")
            .field("store", &self.store)
            .field("prefix", &self.prefix)
            .field("read_concurrency", &self.read_concurrency)
            .finish()
    }
}

impl FileSystem for ObjectStoreFileSystem {
    #[inline]
    fn supports_atomic_renames(&self) -> bool {
        false
    }

    fn exists(&self, path: &Path) -> Result<bool, CheckpointError> {
        let key = self.key(path)?;
        if key.is_root() {
            return Ok(true);
        }

        match self.block_on(self.store.head(&key)) {
            Ok(_) => Ok(true),
            Err(ObjectStoreError::NotFound { .. }) => self.is_directory(path),
            Err(error) => Err(self.error(path, error)),
        }
    }

    fn is_directory(&self, path: &Path) -> Result<bool, CheckpointError> {
        let key = self.key(path)?;
        if key.is_root() {
            return Ok(true);
        }
        let listing =
            self.block_on(self.store.list_with_delimiter(Some(&key))).map_err(|error| self.error(path, error))?;
        Ok(!listing.objects.is_empty() || !listing.common_prefixes.is_empty())
    }

    fn list(&self, path: &Path) -> Result<Vec<String>, CheckpointError> {
        let key = self.key(path)?;
        let prefix = (!key.is_root()).then_some(&key);
        let listing = self.block_on(self.store.list_with_delimiter(prefix)).map_err(|error| self.error(path, error))?;
        let mut names = listing
            .common_prefixes
            .iter()
            .chain(listing.objects.iter().map(|object| &object.location))
            .filter_map(|location| decode_name(location.filename()?))
            .collect::<Vec<_>>();
        names.sort();
        names.dedup();
        Ok(names)
    }

    fn create_directory(&self, path: &Path) -> Result<(), CheckpointError> {
        // Validate the path even though only a later write can create the prefix in the store.
        self.key(path).map(|_| ())
    }

    fn remove(&self, path: &Path) -> Result<(), CheckpointError> {
        let key = self.key(path)?;
        let mut keys = self.keys_below(&key).map_err(|error| self.error(path, error))?;

        // Keys such as `run` and `run/state` can coexist. The listing only covers descendants.
        if !key.is_root() {
            match self.block_on(self.store.head(&key)) {
                Ok(_) => keys.push(key),
                Err(ObjectStoreError::NotFound { .. }) => {}
                Err(error) => return Err(self.error(path, error)),
            }
        }

        if keys.is_empty() {
            return Err(self.error(path, "no such file or directory"));
        }

        for key in keys {
            self.block_on(self.store.delete(&key)).map_err(|error| self.error(path, error))?;
        }

        Ok(())
    }

    fn rename(&self, from: &Path, to: &Path) -> Result<(), CheckpointError> {
        let from_key = self.key(from)?;
        let to_key = self.key(to)?;
        if self.exists(to)? {
            return Err(self.error(to, "the destination already exists"));
        }

        let mut moves = Vec::new();
        match self.block_on(self.store.head(&from_key)) {
            Ok(_) => moves.push((from_key.clone(), to_key.clone())),
            Err(ObjectStoreError::NotFound { .. }) => {}
            Err(error) => return Err(self.error(from, error)),
        }

        for key in self.keys_below(&from_key).map_err(|error| self.error(from, error))? {
            let destination = key.prefix_match(&from_key).unwrap().fold(to_key.clone(), ObjectPath::join);
            moves.push((key, destination));
        }

        if moves.is_empty() {
            return Err(self.error(from, "no such file or directory"));
        }

        // A failed copy must leave the source complete. Defer all deletes until the last copy succeeds.
        for (source, destination) in &moves {
            self.block_on(self.store.copy(source, destination)).map_err(|error| self.error(to, error))?;
        }

        for (source, _) in &moves {
            self.block_on(self.store.delete(source)).map_err(|error| self.error(from, error))?;
        }

        Ok(())
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CheckpointError> {
        let key = self.key(path)?;
        let bytes = self
            .block_on(async { self.store.get(&key).await?.bytes().await })
            .map_err(|error| self.error(path, error))?;
        Ok(bytes.into())
    }

    fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
        let length = validate_range(path, &range)?;
        let key = self.key(path)?;

        if length == 0 {
            self.block_on(self.validate_empty_range(path, &key, range.start))?;
            return Ok(Vec::new());
        }

        let bytes = self.block_on(self.store.get_range(&key, range)).map_err(|error| self.error(path, error))?;
        validate_read_length(path, length, bytes.len())?;
        Ok(bytes.into())
    }

    fn read_range_into(&self, path: &Path, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        let range = buffer_range(path, offset, buffer.len())?;
        let key = self.key(path)?;
        self.block_on(self.read_into(path, &key, range, buffer))
    }

    fn read_ranges_into(
        &self,
        path: &Path,
        ranges: &mut dyn Iterator<Item = Range<u64>>,
        buffer: &mut [u8],
    ) -> Result<(), CheckpointError> {
        let key = self.key(path)?;
        self.read_concurrently(path, ranges, buffer, |range, bytes| self.read_into(path, &key, range, bytes))
    }

    fn size(&self, path: &Path) -> Result<u64, CheckpointError> {
        let key = self.key(path)?;
        Ok(self.block_on(self.store.head(&key)).map_err(|error| self.error(path, error))?.size)
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> Result<(), CheckpointError> {
        if bytes.len() > ObjectWriter::PART_BYTE_SIZE {
            let mut writer = self.writer(path)?;
            writer.write_all(bytes).map_err(|error| CheckpointError::from_io_error(path, error))?;
            return writer.finish();
        }

        let key = self.key(path)?;
        self.block_on(self.store.put(&key, PutPayload::from(bytes.to_vec())))
            .map_err(|error| self.error(path, error))?;

        Ok(())
    }

    fn writer(&self, path: &Path) -> Result<Box<dyn FileWriter>, CheckpointError> {
        let key = self.key(path)?;
        Ok(Box::new(ObjectWriter {
            filesystem: self.clone(),
            path: path.to_path_buf(),
            key,
            bytes: PutPayloadMut::new(),
            upload: None,
            failure: None,
        }))
    }
}

/// Streams one object with a [`FileWriter`]. Keep a full part buffered until another byte arrives so a file of exactly
/// one part can still use a single request.
struct ObjectWriter {
    /// Keeps the store and its runtime alive through publication or abort.
    filesystem: ObjectStoreFileSystem,

    /// Original path for diagnostics, before prefixing and encoding.
    path: PathBuf,

    /// Encoded key for the destination object.
    key: ObjectPath,

    /// Pending part, or the entire file if one request suffices.
    bytes: PutPayloadMut,

    /// Upload to complete or abort once the file outgrows the first part.
    upload: Option<Box<dyn MultipartUpload>>,

    /// Remember the first failure so neither a later write nor `finish` can publish an incomplete object.
    failure: Option<CheckpointError>,
}

impl ObjectWriter {
    /// Size of each nonfinal part. This exceeds the 5 MiB minimum that many stores impose.
    const PART_BYTE_SIZE: usize = 64 << 20;

    /// Requests cleanup of uploaded parts after a write failure or an unfinished drop. Taking the upload first prevents
    /// a second abort attempt during drop if the request fails.
    fn abort(&mut self) -> Result<(), CheckpointError> {
        if let Some(mut upload) = self.upload.take() {
            self.filesystem.block_on(upload.abort()).map_err(|error| self.filesystem.error(&self.path, error))?;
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
        if !bytes.is_empty() && self.bytes.content_length() == Self::PART_BYTE_SIZE {
            let result = self.filesystem.block_on(async {
                if self.upload.is_none() {
                    self.upload = Some(self.filesystem.store.put_multipart(&self.key).await?);
                }
                self.upload.as_mut().unwrap().put_part(std::mem::take(&mut self.bytes).into()).await
            });
            if let Err(error) = result {
                let error = self.filesystem.error(&self.path, error).with_recovery(self.abort());
                self.failure = Some(error.clone());
                return Err(std::io::Error::other(error));
            }
        }

        let count = bytes.len().min(Self::PART_BYTE_SIZE - self.bytes.content_length());
        self.bytes.extend_from_slice(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        // A short part can only end an upload. Keep it buffered until `finish` confirms that no more bytes will arrive.
        Ok(())
    }
}

impl FileWriter for ObjectWriter {
    fn finish(mut self: Box<Self>) -> Result<(), CheckpointError> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }

        let bytes = std::mem::take(&mut self.bytes).freeze();
        let result = match &mut self.upload {
            None => self.filesystem.block_on(self.filesystem.store.put(&self.key, bytes)),
            Some(upload) => self.filesystem.block_on(async {
                upload.put_part(bytes).await?;
                upload.complete().await
            }),
        };

        if let Err(error) = result {
            return Err(self.filesystem.error(&self.path, error).with_recovery(self.abort()));
        }

        self.upload = None;

        Ok(())
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        // A writer can be dropped while unwinding, so report a cleanup failure without panicking.
        if let Err(error) = self.abort() {
            eprintln!("failed to abort a multipart upload: {error}");
        }
    }
}

/// Polls all outstanding reads until at most `max_pending` remain. The caller can then replace every completed read.
/// On failure it drops the remaining requests before returning the borrowed buffer.
async fn wait_for_reads<F: Future<Output = Result<(), CheckpointError>>>(
    pending: &mut Vec<Pin<Box<F>>>,
    max_pending: usize,
) -> Result<(), CheckpointError> {
    poll_fn(|context| {
        let mut index = 0;
        while index < pending.len() {
            match pending[index].as_mut().poll(context) {
                Poll::Pending => index += 1,
                Poll::Ready(result) => {
                    result?;
                    drop(pending.swap_remove(index));
                }
            }
        }
        if pending.len() <= max_pending { Poll::Ready(Ok(())) } else { Poll::Pending }
    })
    .await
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
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    use object_store::memory::InMemory;
    use pretty_assertions::assert_eq;
    use tokio::task::yield_now;

    use crate::filesystems::CheckpointPath;
    use crate::filesystems::tests::{
        check_file_system_list, check_file_system_read_range, check_file_system_read_range_into,
        check_file_system_read_ranges_into, check_file_system_rename,
    };

    use super::*;

    /// Returns the path `run` under the `checkpoints` prefix of a fresh in-memory store.
    pub(crate) fn test_object_store_root() -> CheckpointPath {
        let filesystem =
            ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("checkpoints").unwrap();
        CheckpointPath::new(Arc::new(filesystem), "run")
    }

    #[test]
    fn test_object_store_file_system_new() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let filesystem = ObjectStoreFileSystem::new(store.clone()).unwrap();
        assert_eq!(filesystem.prefix(), "");
        assert_eq!(filesystem.read_concurrency(), 8);
        assert!(!filesystem.supports_atomic_renames());
        assert!(Arc::ptr_eq(filesystem.store(), &store));
        assert_eq!(
            format!("{filesystem:?}"),
            format!(
                "ObjectStoreFileSystem {{ store: {store:?}, prefix: {:?}, read_concurrency: 8 }}",
                ObjectPath::ROOT,
            ),
        );
        assert_eq!(filesystem.exists(Path::new("")), Ok(true));
        assert_eq!(filesystem.is_directory(Path::new("")), Ok(true));
    }

    #[test]
    fn test_object_store_file_system_with_prefix() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("a/b").unwrap();
        assert_eq!(filesystem.prefix(), "a/b");
        assert_eq!(filesystem.key(Path::new("/./a%b")).unwrap().as_ref(), "a/b/a%25b");

        let error = ObjectPath::parse("a//b").unwrap_err();
        assert!(matches!(
            filesystem.with_prefix("a//b"),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("`a//b` is not a valid object key prefix: {error}"),
        ));
    }

    #[test]
    fn test_object_store_file_system_with_read_concurrency() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_read_concurrency(4);
        assert_eq!(filesystem.clone().with_read_concurrency(0).read_concurrency(), 1);
        assert_eq!(filesystem.read_concurrency(), 4);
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
        let key = ObjectPath::parse("run/a%2Fb").unwrap();
        filesystem.block_on(filesystem.store().put(&key, PutPayload::default())).unwrap();
        let parent = ObjectPath::parse("run/%2E%2E").unwrap();
        filesystem.block_on(filesystem.store().put(&parent, PutPayload::default())).unwrap();
        assert_eq!(filesystem.is_directory(directory), Ok(true));
        assert_eq!(filesystem.list(directory), Ok(Vec::new()));
        assert_eq!(filesystem.remove(directory), Ok(()));
        assert_eq!(filesystem.exists(directory), Ok(false));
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
            Err(CheckpointError::Io { path: step.to_string(), message: "no such file or directory".to_string() }),
        );
    }

    #[test]
    fn test_object_store_file_system_rename() {
        let root = test_object_store_root();
        check_file_system_rename(&root);

        let missing = root.join("missing");
        assert_eq!(
            missing.rename(&root.join("new")),
            Err(CheckpointError::Io { path: missing.to_string(), message: "no such file or directory".to_string() }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_parent_directory() {
        let parent = test_object_store_root().join("..");
        assert_eq!(
            parent.read(),
            Err(CheckpointError::Io {
                path: parent.to_string(),
                message: "path has a component that object keys cannot represent".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_range() {
        let path = test_object_store_root().join("file");
        check_file_system_read_range(&path);

        assert_eq!(
            path.read_range(3..5),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
        assert_eq!(
            path.read_range(5..5),
            Err(CheckpointError::Io {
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
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
        assert_eq!(
            path.read_range_into(5, &mut []),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "empty range at offset 5 exceeds the file size of 4 bytes".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_ranges_into() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_read_concurrency(2);
        let path = CheckpointPath::new(Arc::new(filesystem), "file");
        check_file_system_read_ranges_into(&path);

        // The third request reaches past the end of the object after the first two reads succeed.
        assert_eq!(
            path.read_ranges_into(&mut [0..1, 2..3, 5..7].into_iter(), &mut [0; 4]),
            Err(CheckpointError::Io {
                path: path.to_string(),
                message: "expected to read 2 bytes but received 1".to_string(),
            }),
        );
    }

    #[test]
    fn test_object_store_file_system_read_concurrently() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        for (limit, expected_peak) in [(1, 1), (2, 2), (usize::MAX, 3)] {
            let filesystem = filesystem.clone().with_read_concurrency(limit);

            // Pairing either small read with the middle one exceeds 8 MiB. Only the request count limits concurrency.
            let length = 8 << 20;
            let mut bytes = vec![0; length + 2];
            let mut ranges = [1..2, 5..5 + length as u64, 3..4].into_iter();
            let active = &AtomicUsize::new(0);
            let peak = &AtomicUsize::new(0);
            filesystem
                .read_concurrently(Path::new("file"), &mut ranges, &mut bytes, |range, buffer| async move {
                    let current = active.fetch_add(1, Ordering::Relaxed) + 1;
                    peak.fetch_max(current, Ordering::Relaxed);

                    // Keep each request active long enough to measure how many can overlap.
                    yield_now().await;
                    buffer[0] = range.start as u8;
                    active.fetch_sub(1, Ordering::Relaxed);
                    Ok(())
                })
                .unwrap();
            assert_eq!(peak.load(Ordering::Relaxed), expected_peak);
            assert_eq!(active.load(Ordering::Relaxed), 0);
            assert_eq!([bytes[0], bytes[1], bytes[length + 1]], [1, 5, 3]);
        }
    }

    #[test]
    fn test_object_store_file_system_read_concurrently_refills_window() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_read_concurrency(2);
        let mut ranges = [0..1, 2..3, 4..5].into_iter();
        let mut bytes = [0; 3];
        let completion = &AtomicU8::new(1);
        filesystem
            .read_concurrently(Path::new("file"), &mut ranges, &mut bytes, |range, buffer| async move {
                // Keep the first read pending while the second finishes and the third takes its place.
                if range.start == 0 {
                    yield_now().await;
                    yield_now().await;
                }
                buffer[0] = completion.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
        assert_eq!(bytes, [3, 1, 2]);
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

            // Dropping an unfinished replacement leaves the published object intact.
            let mut replacement = file.writer().unwrap();
            replacement.write_all(b"d").unwrap();
            drop(replacement);
            assert_eq!(file.read(), Ok(b"abc".to_vec()));
        });
    }

    #[test]
    fn test_object_store_file_system_writer_multipart() {
        let file = test_object_store_root().join("streamed");
        let size = ObjectWriter::PART_BYTE_SIZE;
        let mut writer = file.writer().unwrap();
        writer.write_all(b"a").unwrap();
        assert_eq!(writer.write(&vec![b'b'; size]).unwrap(), size - 1);

        // This write sends the first part. Even an explicit flush must leave the object unpublished until the upload
        // completes.
        writer.write_all(b"cd").unwrap();
        writer.flush().unwrap();
        assert_eq!(file.exists(), Ok(false));
        assert_eq!(writer.finish(), Ok(()));
        let end = size as u64 + 2;
        assert_eq!(file.size(), Ok(end));
        assert_eq!(file.read_range(0..2), Ok(b"ab".to_vec()));
        assert_eq!(file.read_range(end - 3..end), Ok(b"bcd".to_vec()));
    }

    #[test]
    fn test_object_store_file_system_shared_writer() {
        let file = test_object_store_root().join("shared");
        assert!(!file.filesystem().supports_shared_writes());
        assert!(matches!(
            file.shared_writer(),
            Err(CheckpointError::Io { path, message })
                if path == file.to_string() && message == "the file system does not support shared writes",
        ));
    }
}
