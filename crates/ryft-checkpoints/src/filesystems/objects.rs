//! Object stores, which store checkpoints through the [`object_store`] crate and are available with the `object-store`
//! feature.
//!
//! [`ObjectStoreFileSystem`] adapts any [`ObjectStore`] (e.g., Amazon S3, Google Cloud Storage, or Azure Blob Storage,
//! which downstream crates enable through the `aws`, `gcp`, and `azure` features of `object_store`) to the
//! [`FileSystem`] contract. Each component of a path becomes one percent-encoded key segment below an optional prefix.
//! Listings decode these segments and skip keys that cannot be addressed through a single child name.
//!
//! A directory exists when an object exists below it. Creating a directory does nothing, and removing or renaming a
//! directory removes or copies every object below it. Renames are therefore not atomic, and checkpoints in object
//! stores are finalized with commit files (see [`Atomicity::CommitFile`](crate::Atomicity::CommitFile)).
//!
//! A [`FileWriter`] buffers up to 64 MiB. It uploads smaller files in a single request and larger files through
//! [`MultipartUpload`], waiting for each part before buffering the next one. Only [`FileWriter::finish`] publishes the
//! object. Dropping an unfinished writer attempts to abort its upload.
//!
//! The `object_store` API is asynchronous, while the API of this crate is synchronous. Every file system owns a private
//! single threaded [Tokio](https://tokio.rs) runtime that it runs each operation on to completion. A call made from
//! within the asynchronous context of another Tokio runtime (where blocking that runtime would panic) runs the
//! operation on a scoped helper thread instead, so the file system can be used from anywhere, but callers inside an
//! asynchronous context should still prefer to move checkpointing to a blocking task, because the call blocks its
//! thread until the operation completes.

use std::fmt::{Debug, Formatter};
use std::future::{Future, poll_fn};
use std::io::Write;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use object_store::path::{Path as ObjectPath, PathPart};
use object_store::{
    Error as ObjectStoreError, GetOptions, MultipartUpload, ObjectStore, ObjectStoreExt, PutPayload, PutPayloadMut,
};
use tokio::runtime::{Builder, Handle, Runtime};

use crate::CheckpointError;
use crate::filesystems::{FileSystem, FileWriter, buffer_range, validate_range, validate_read_length};

// TODO(eaplatanios): Review this module.

/// [`FileSystem`] over an [`ObjectStore`], which stores every file as one object. Refer to the
/// [module documentation](self) for how paths map to keys, what is not atomic, and how the asynchronous object store is
/// driven.
#[derive(Clone)]
pub struct ObjectStoreFileSystem {
    /// Object store that holds the objects.
    store: Arc<dyn ObjectStore>,

    /// Key prefix of every object, which is the root key when there is no prefix.
    prefix: ObjectPath,

    /// Runtime shared with writers until the last owner takes it for shutdown.
    runtime: Option<Arc<Runtime>>,
}

impl ObjectStoreFileSystem {
    /// Creates a new [`ObjectStoreFileSystem`] over `store` without a key prefix.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the runtime that drives the object store cannot be created.
    pub fn new(store: Arc<dyn ObjectStore>) -> Result<Self, CheckpointError> {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| CheckpointError::Io { path: store.to_string(), message: error.to_string() })?;
        Ok(Self { store, prefix: ObjectPath::ROOT, runtime: Some(Arc::new(runtime)) })
    }

    /// Returns this file system with every key below `prefix` (e.g., `team/checkpoints`).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `prefix` is not a valid object key (e.g., because it has empty
    /// segments).
    pub fn with_prefix(mut self, prefix: &str) -> Result<Self, CheckpointError> {
        self.prefix = ObjectPath::parse(prefix).map_err(|error| CheckpointError::InvalidArgument {
            message: format!("`{prefix}` is not a valid object key prefix: {error}"),
        })?;
        Ok(self)
    }

    /// Returns the object store that holds the objects.
    #[inline]
    pub fn store(&self) -> &Arc<dyn ObjectStore> {
        &self.store
    }

    /// Returns the key prefix of every object, which is empty when there is no prefix.
    #[inline]
    pub fn prefix(&self) -> &str {
        self.prefix.as_ref()
    }

    /// Returns the key of the object at `path`, which appends one key segment per normal path component to the prefix.
    /// Root and current directory components are ignored.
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

    /// Returns the keys of every object strictly below the directory key `key`, found by walking the listing of every
    /// directory level.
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

    /// Runs `future` to completion on the runtime of this file system. Within the asynchronous context of another Tokio
    /// runtime, the runtime runs on a scoped helper thread, because blocking that context would panic.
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

    /// Returns the [`CheckpointError::Io`] for a failed access of `path` with the provided message.
    fn error<M: ToString>(&self, path: &Path, message: M) -> CheckpointError {
        CheckpointError::Io { path: path.display().to_string(), message: message.to_string() }
    }
}

impl Drop for ObjectStoreFileSystem {
    fn drop(&mut self) {
        // Exactly one owner takes the runtime, even if several writers finish concurrently. Blocking shutdown would
        // panic if that last owner were dropped inside a Tokio future.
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
            .finish()
    }
}

impl FileSystem for ObjectStoreFileSystem {
    #[inline]
    fn supports_atomic_rename(&self) -> bool {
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
        // Directories are implied by the keys of the objects below them, but the path must still map to a key.
        self.key(path).map(|_| ())
    }

    fn remove(&self, path: &Path) -> Result<(), CheckpointError> {
        let key = self.key(path)?;
        let mut keys = self.keys_below(&key).map_err(|error| self.error(path, error))?;

        // An object can exist at the prefix itself as well as below it.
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
            let destination = key.prefix_match(&from_key).unwrap().fold(to_key.clone(), |key, part| key.join(part));
            moves.push((key, destination));
        }
        if moves.is_empty() {
            return Err(self.error(from, "no such file or directory"));
        }

        // Copy every object before deleting any of them so a failed copy leaves the source complete.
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

        // The store rejects empty requests and can truncate a read that extends beyond the end of the object. Only an
        // empty request needs a separate size query.
        if length == 0 {
            let size = self.block_on(self.store.head(&key)).map_err(|error| self.error(path, error))?.size;
            if range.end > size {
                return Err(self.error(
                    path,
                    format!("empty range at offset {} exceeds the file size of {size} bytes", range.start),
                ));
            }
            return Ok(Vec::new());
        }

        let bytes = self.block_on(self.store.get_range(&key, range)).map_err(|error| self.error(path, error))?;
        validate_read_length(path, length, bytes.len())?;
        Ok(bytes.into())
    }

    fn read_range_into(&self, path: &Path, offset: u64, buffer: &mut [u8]) -> Result<(), CheckpointError> {
        let range = buffer_range(path, offset, buffer.len())?;
        if buffer.is_empty() {
            return self.read_range(path, range).map(drop);
        }

        // Stream the response into the destination so a large range does not need a second contiguous buffer.
        let key = self.key(path)?;
        let options = GetOptions::default().with_range(Some(range));
        self.block_on(async {
            let response = self.store.get_opts(&key, options).await.map_err(|error| self.error(path, error))?;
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
        })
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

/// [`FileWriter`] of one object. A full part stays buffered until the next write so an object of exactly one part
/// still takes a single request.
struct ObjectWriter {
    /// File system that uploads the object.
    filesystem: ObjectStoreFileSystem,

    /// Path of the file, which is used in diagnostics.
    path: PathBuf,

    /// Key of the object.
    key: ObjectPath,

    /// Bytes of the next part, or of the whole object for a small file.
    bytes: PutPayloadMut,

    /// Multipart upload once the first part has been sent.
    upload: Option<Box<dyn MultipartUpload>>,

    /// First write failure, which prevents subsequent writes or publication of an incomplete object.
    failure: Option<CheckpointError>,
}

impl ObjectWriter {
    /// All parts except the last have the same size, above the 5 MiB minimum of many stores.
    const PART_BYTE_SIZE: usize = 64 << 20;

    /// Discards previously uploaded parts, including when producing the next part failed.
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

        // Complete the previous part before accepting any bytes of this write. Even a single large `write_all`
        // only needs one part in memory at a time.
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

/// Reverses the percent encoding of one [`PathPart`]. A key written by another client may encode several path
/// components or use a different encoding for the same name. Only list names that reopen the original key.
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
    use object_store::memory::InMemory;
    use pretty_assertions::assert_eq;

    use crate::filesystems::CheckpointPath;
    use crate::filesystems::tests::{
        check_file_system_list, check_file_system_read_range, check_file_system_read_range_into,
        check_file_system_rename,
    };

    use super::*;

    /// Returns the root of an empty in-memory object store whose keys are below the prefix `checkpoints`.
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
        assert!(!filesystem.supports_atomic_rename());
        assert!(Arc::ptr_eq(filesystem.store(), &store));
    }

    #[test]
    fn test_object_store_file_system_with_prefix() {
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap().with_prefix("a/b").unwrap();
        assert_eq!(filesystem.prefix(), "a/b");
        assert_eq!(filesystem.key(Path::new("a%b")).unwrap().as_ref(), "a/b/a%25b");

        assert!(matches!(
            filesystem.with_prefix("a//b"),
            Err(CheckpointError::InvalidArgument { message })
                if message.starts_with("`a//b` is not a valid object key prefix: "),
        ));
    }

    #[test]
    fn test_object_store_file_system_list() {
        check_file_system_list(&test_object_store_root());

        // A foreign key containing an encoded slash cannot be joined as one child.
        assert_eq!(decode_name("a%2Fb"), None);
        assert_eq!(decode_name("%2E%2E"), None);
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
    fn test_object_store_file_system_remove_missing() {
        assert_eq!(
            test_object_store_root().join("2").remove(),
            Err(CheckpointError::Io { path: "run/2".to_string(), message: "no such file or directory".to_string() }),
        );
    }

    #[test]
    fn test_object_store_file_system_rename() {
        check_file_system_rename(&test_object_store_root());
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
    }

    #[test]
    fn test_object_store_file_system_writer() {
        // The last owner of the private runtime also drops inside the outer future.
        let runtime = Builder::new_current_thread().build().unwrap();
        runtime.block_on(async {
            let file = test_object_store_root().join("streamed");
            let mut writer = file.writer().unwrap();
            writer.write_all(b"abc").unwrap();
            assert_eq!(file.exists(), Ok(false));

            assert_eq!(writer.finish(), Ok(()));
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

        // The next write sends the first part, but the file is only visible after completing the upload.
        writer.write_all(b"cd").unwrap();
        writer.flush().unwrap();
        assert_eq!(file.exists(), Ok(false));
        assert_eq!(writer.finish(), Ok(()));
        let end = size as u64 + 2;
        assert_eq!(file.size(), Ok(end));
        assert_eq!(file.read_range(0..2), Ok(b"ab".to_vec()));
        assert_eq!(file.read_range(end - 3..end), Ok(b"bcd".to_vec()));
    }
}
