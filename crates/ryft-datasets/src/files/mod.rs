//! Read examples from files and write them.
//!
//! Each dataset in this module reads the files of one format as one [`IndexedDataset`](crate::IndexedDataset). It
//! decodes every example into a type that implements `serde::Deserialize`, so the same type works for all formats.
//!
//! | Dataset              | Files                                                   | Feature   |
//! | -------------------- | ------------------------------------------------------- | --------- |
//! | [`JsonLinesDataset`] | Text files with one JSON value per line                 | –         |
//! | `ParquetDataset`     | Parquet files, which the Hugging Face Hub recommends    | `parquet` |
//! | `ArrowDataset`       | Directories that `save_to_disk` of `datasets` wrote     | `parquet` |
//!
//! With the `hugging-face` feature, `HuggingFaceDataset` finds the files of a dataset on the Hugging Face Hub and reads
//! them in one of the first two formats.
//!
//! The `compression` feature adds `CompressedJsonLinesDataset` for JSON Lines files that are compressed with gzip or
//! Zstandard. Such files provide no random access. The dataset therefore only implements [`Dataset`](crate::Dataset),
//! with one shard per file, and has none of the blocks that the next section describes.
//!
//! `ParquetWriter` writes the splits of any dataset as Parquet files, to a directory or to a dataset on the Hub.
//!
//! The files can be on a local disk or on any other [`FileSystem`](ryft_core::FileSystem). They must not change while
//! a dataset uses them.
//!
//! # Blocks
//!
//! Opening a dataset divides its files into blocks of consecutive examples. Reading an example loads the whole block
//! that contains it, and a cache keeps the blocks that were used last. Threads that need the same block share one read.
//!
//! Shuffling all examples of a large dataset therefore loads a block for almost every example. This is fine for a local
//! disk. For remote files, use [`Order::BlockShuffled`](crate::Order::BlockShuffled) with the block lengths of the
//! dataset. If the blocks of a window fit into the cache, an epoch loads each block once. The following example reads
//! four examples in blocks of about 32 bytes:
//!
//! ```rust
//! # use serde::Deserialize;
//! # use ryft_datasets::{FileOptions, IndexedDataset, JsonLinesDataset, Order};
//! #[derive(Debug, PartialEq, Deserialize)]
//! struct Example {
//!     text: String,
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let directory = tempfile::tempdir()?;
//! # let path = directory.path().join("examples.jsonl");
//! let lines = ["one", "two", "three", "four"].map(|text| format!("{{\"text\": \"{text}\"}}\n"));
//! std::fs::write(&path, lines.concat())?;
//!
//! let examples = JsonLinesDataset::<Example>::open([&path], FileOptions::new().with_block_size(32))?;
//! assert_eq!(examples.len(), 4);
//! assert_eq!(examples.get(2)?, Example { text: "three".to_string() });
//! assert_eq!(*examples.block_lengths(), [2, 2]);
//!
//! // Pass this order to a planner.
//! let order = Order::BlockShuffled { seed: 42, block_lengths: examples.block_lengths(), window_block_count: 2 };
//! # assert_eq!(order.epoch(0, examples.len())?.len(), 4);
//! # Ok(())
//! # }
//! ```
//!
//! # Reusing the Index
//!
//! Finding the blocks can take long. It reads all JSON Lines files from start to end and at least the footer of each
//! Parquet file. [`FileOptions::with_index_path`] stores the result in a file, so that later runs and other processes
//! can skip this work. They still query the size of each file and find the blocks again if one of them has changed.

use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use ryft_core::{FileSystemError, FileSystemPath};

use crate::datasets::validate_index;
use crate::errors::DatasetError;
use crate::statistics::{load_or_compute_file, map_in_parallel};

pub mod json;

#[cfg(feature = "parquet")]
pub mod arrow;
#[cfg(feature = "compression")]
pub mod compressed;
#[cfg(feature = "hugging-face")]
pub mod hugging_face;
#[cfg(feature = "parquet")]
pub mod parquet;
#[cfg(feature = "parquet")]
pub mod writer;

mod cache;

pub use json::JsonLinesDataset;

#[cfg(feature = "parquet")]
pub use arrow::ArrowDataset;
#[cfg(feature = "compression")]
pub use compressed::{CompressedJsonLinesDataset, CompressedJsonLinesIterator};
#[cfg(feature = "hugging-face")]
pub use hugging_face::{HuggingFaceDataset, HuggingFaceOptions};
#[cfg(feature = "parquet")]
pub use parquet::ParquetDataset;
#[cfg(feature = "parquet")]
pub use writer::ParquetWriter;

use cache::Cache;

/// Default of [`FileOptions::with_block_size`].
const DEFAULT_BLOCK_SIZE: u64 = 256 << 10;

/// Default of [`FileOptions::with_cache_size`].
const DEFAULT_CACHE_SIZE: usize = 1 << 30;

/// Default of [`FileOptions::with_worker_count`]. It does not depend on the number of processors, because the threads
/// mostly wait for storage.
const DEFAULT_WORKER_COUNT: usize = 32;

/// Start of every index file, up to the version of its format.
const INDEX_PREFIX: &str = r#"{"format":"ryft-file-index","version":"#;

/// Settings for opening a dataset that is stored in files.
#[derive(Clone, Debug)]
pub struct FileOptions {
    /// File that stores the blocks of the dataset, if any.
    index_path: Option<FileSystemPath>,

    /// Key that identifies the contents of the files, if it is known. An index only applies to the key that it was
    /// created with.
    key: Option<String>,

    /// Smallest number of bytes in a block that does not end early.
    block_size: u64,

    /// Number of bytes that the cached blocks may take.
    cache_size: usize,

    /// Number of threads that find the blocks.
    worker_count: usize,
}

impl FileOptions {
    /// Creates options with blocks of 256 KiB, a cache of 1 GiB, 32 threads for finding blocks, and no index file.
    pub fn new() -> Self {
        Self {
            index_path: None,
            key: None,
            block_size: DEFAULT_BLOCK_SIZE,
            cache_size: DEFAULT_CACHE_SIZE,
            worker_count: DEFAULT_WORKER_COUNT,
        }
    }

    /// Loads the blocks of the dataset from the file at `path`. If the file does not exist or belongs to files with
    /// other names or sizes or to another block size, opening the dataset finds the blocks and creates the file.
    /// Opening fails if `path` holds something else.
    ///
    /// Several processes can use the same file. Delete it after changing a file of the dataset without changing its
    /// size.
    pub fn with_index_path<P: Into<FileSystemPath>>(mut self, path: P) -> Self {
        self.index_path = Some(path.into());
        self
    }

    /// Ends each block as soon as it has `block_size` stored bytes. The default is 256 KiB. Larger blocks need fewer
    /// requests to remote storage, and smaller ones read less data for a single example.
    ///
    /// A file can require larger blocks. For example, a block never holds a part of a line or of an Arrow record batch.
    pub fn with_block_size(mut self, block_size: u64) -> Self {
        self.block_size = block_size;
        self
    }

    /// Keeps up to `cache_size` bytes of blocks in memory after decompressing them. The default is 1 GiB. The block
    /// that was used last always stays in memory, even if it is larger. Blocks that threads are reading add to this
    /// size.
    pub fn with_cache_size(mut self, cache_size: usize) -> Self {
        self.cache_size = cache_size;
        self
    }

    /// Uses up to `worker_count` threads to find the blocks while opening the dataset. The default is 32. Values below
    /// one count as one.
    ///
    /// This does not affect the threads that read examples later. Refer to
    /// [`DataLoader::with_worker_count`](crate::DataLoader::with_worker_count) for those.
    pub fn with_worker_count(mut self, worker_count: usize) -> Self {
        self.worker_count = worker_count.max(1);
        self
    }
}

impl Default for FileOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// File of a dataset.
struct DataFile {
    /// Path of the file.
    path: FileSystemPath,

    /// Size of the file in bytes.
    size: u64,
}

impl DataFile {
    /// Returns an error that names this file.
    fn error<M: Into<String>>(&self, message: M) -> DatasetError {
        FileSystemError::InvalidFile { path: self.path.to_string(), message: message.into() }.into()
    }
}

/// Consecutive examples of one file that are read together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Block<L> {
    /// Index of the file.
    file: usize,

    /// Number of examples.
    len: usize,

    /// Location of the examples within the file.
    location: L,
}

/// Format of the files that a [`BlockReader`] reads.
trait FileFormat: Send + Sync {
    /// Location of a block within its file.
    type Location: Send + Sync + Serialize + DeserializeOwned;

    /// Examples of a block in memory.
    type Contents: Send + Sync;

    /// Returns a description of this format for index files. It must cover all settings that affect the blocks apart
    /// from their size.
    fn description(&self) -> String;

    /// Divides `files` into blocks. Uses the block size and the number of threads from `options`.
    fn find_blocks(
        &self,
        files: &[DataFile],
        options: &FileOptions,
    ) -> Result<Vec<Block<Self::Location>>, DatasetError>;

    /// Reads `block` from `file` and returns its examples along with their size in memory. Returns an error if it has
    /// another number of examples than expected.
    fn load(&self, file: &DataFile, block: &Block<Self::Location>) -> Result<(Self::Contents, usize), DatasetError>;

    /// Decodes the example at `position` within a block. Returns the reason if this fails.
    fn decode<T: DeserializeOwned>(contents: &Self::Contents, position: usize) -> Result<T, String>;

    /// Describes where the example at `position` within `block` is stored. `row` counts the examples of the file.
    fn describe(contents: &Self::Contents, block: &Block<Self::Location>, position: usize, row: usize) -> String {
        let _ = (contents, block, position);
        format!("row {row}")
    }
}

/// Provides random access to the examples in files of the format `F`.
struct BlockReader<F: FileFormat> {
    /// Format of the files.
    format: F,

    /// Files in the order of their examples.
    files: Vec<DataFile>,

    /// Blocks in the order of their examples.
    blocks: Vec<Block<F::Location>>,

    /// Index of the first example of each block, followed by the total number of examples.
    offsets: Vec<usize>,

    /// Contents of the blocks that were used last.
    cache: Cache<usize, F::Contents>,
}

impl<F: FileFormat> BlockReader<F> {
    /// Opens the files at `paths`.
    fn open(format: F, paths: Vec<FileSystemPath>, options: FileOptions) -> Result<Self, DatasetError> {
        let sizes = map_in_parallel(paths.len(), 1, options.worker_count, |index| Ok(paths[index].size()?))
            .map_err(|(_, error)| error)?;
        let files = paths.into_iter().zip(sizes).map(|(path, size)| DataFile { path, size }).collect::<Vec<_>>();

        let blocks = match &options.index_path {
            None => format.find_blocks(&files, &options)?,
            Some(path) => {
                let sizes = files.iter().map(|file| (file.path.to_string(), file.size)).collect::<Vec<_>>();
                let settings = serde_json::to_string(&(format.description(), &options.key, options.block_size, sizes))
                    .map_err(DatasetError::custom)?;
                let header = format!("{INDEX_PREFIX}1,\"settings\":{settings}}}\n");
                load_or_compute_file(
                    path,
                    INDEX_PREFIX,
                    "the index of a dataset",
                    |bytes| serde_json::from_slice(bytes.strip_prefix(header.as_bytes())?).ok(),
                    || {
                        let blocks = format.find_blocks(&files, &options)?;
                        let mut bytes = header.clone().into_bytes();
                        serde_json::to_writer(&mut bytes, &blocks).map_err(DatasetError::custom)?;
                        bytes.push(b'\n');
                        Ok((blocks, bytes))
                    },
                )?
            }
        };

        let mut offset = 0;
        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        offsets.push(offset);
        for block in &blocks {
            offset += block.len;
            offsets.push(offset);
        }

        Ok(Self { format, files, blocks, offsets, cache: Cache::new(options.cache_size) })
    }

    /// Returns the number of examples in all files.
    fn len(&self) -> usize {
        self.offsets[self.blocks.len()]
    }

    /// Returns the number of examples in each block.
    fn block_lengths(&self) -> Arc<[usize]> {
        self.blocks.iter().map(|block| block.len).collect()
    }

    /// Reads the example at `index`.
    fn get<T: DeserializeOwned>(&self, index: usize) -> Result<T, DatasetError> {
        validate_index(index, self.len())?;
        let block_index = self.offsets.partition_point(|offset| *offset <= index) - 1;
        let block = &self.blocks[block_index];
        let file = &self.files[block.file];
        let contents = self.cache.get_or_load(block_index, || self.format.load(file, block))?;
        let position = index - self.offsets[block_index];
        F::decode(&contents, position).map_err(|message| {
            let first_block = self.blocks.partition_point(|other| other.file < block.file);
            let location = F::describe(&contents, block, position, index - self.offsets[first_block]);
            file.error(format!("cannot decode {location}: {message}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::Mutex;

    use pretty_assertions::assert_eq;

    use ryft_core::{TransferContext, TransferObserver};

    use crate::datasets::IndexedDataset;

    use super::*;

    /// Counts the reads of the paths that [`Self::path`] returns.
    #[derive(Clone, Debug, Default)]
    pub(super) struct RequestCounter(Arc<Mutex<(u64, u64)>>);

    impl RequestCounter {
        /// Returns the local file at `path` and counts all reads through it.
        pub(super) fn path(&self, path: &Path) -> FileSystemPath {
            let context = TransferContext::default().with_observer(Arc::new(self.clone()));
            FileSystemPath::from(path).with_context(&context)
        }

        /// Returns the numbers of requests and bytes since the last call.
        pub(super) fn take(&self) -> (u64, u64) {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }

    impl TransferObserver for RequestCounter {
        fn record_read(&self, _path: &Path, requests: u64, bytes: u64) {
            let mut state = self.0.lock().unwrap();
            state.0 += requests;
            state.1 += bytes;
        }

        fn record_write_started(&self, _path: &Path) {}

        fn record_write_finished(&self, _path: &Path, _bytes: u64) {}

        fn record_memory_reserved(&self, _bytes: usize) {}

        fn record_memory_released(&self, _bytes: usize) {}
    }

    /// Returns all examples of `dataset`.
    pub(super) fn collect<D: IndexedDataset>(dataset: &D) -> Vec<D::Example> {
        (0..dataset.len()).map(|index| dataset.get(index).unwrap()).collect()
    }

    #[test]
    fn test_file_options_with_index_path() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        let index_path = directory.path().join("indexes").join("examples.json");
        fs::write(&path, "1\n22\n333\n").unwrap();

        let counter = RequestCounter::default();
        let open = |block_size| {
            let options = FileOptions::new().with_index_path(&index_path).with_block_size(block_size);
            JsonLinesDataset::<u32>::open([counter.path(&path)], options)
        };

        // Only the first call reads the file.
        assert_eq!(collect(&open(4).unwrap()), [1, 22, 333]);
        assert_eq!(counter.take().0, 3);
        let index = fs::read(&index_path).unwrap();
        let dataset = open(4).unwrap();
        assert_eq!(counter.take(), (0, 0));
        assert_eq!(*dataset.block_lengths(), [2, 1]);
        assert_eq!(collect(&dataset), [1, 22, 333]);

        // An index for another block size or another version of the file does not apply, and neither does an incomplete
        // one.
        assert_eq!(*open(1).unwrap().block_lengths(), [1, 1, 1]);
        fs::write(&index_path, &index[..index.len() / 2]).unwrap();
        assert_eq!(*open(4).unwrap().block_lengths(), [2, 1]);
        assert_eq!(fs::read(&index_path).unwrap(), index);
        fs::write(&path, "1\n22\n333\n4\n").unwrap();
        assert_eq!(collect(&open(4).unwrap()), [1, 22, 333, 4]);

        // Never replace an unrelated file.
        fs::write(&index_path, "[]").unwrap();
        assert_eq!(
            open(4).err(),
            Some(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: index_path.display().to_string(),
                message: "the file does not contain the index of a dataset".to_string(),
            })),
        );
        assert_eq!(fs::read(&index_path).unwrap(), b"[]");
    }
}
