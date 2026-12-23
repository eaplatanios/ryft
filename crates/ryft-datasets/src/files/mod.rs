//! Read examples from files and write datasets to Parquet.
//!
//! Each of the following datasets reads files of one format as one [`IndexedDataset`](crate::IndexedDataset). The same
//! example type can work for all formats because each dataset decodes its examples with `serde::Deserialize`.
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
//! The `parquet` feature also adds `ParquetWriter`, which writes the splits of a dataset to a directory or to the Hub.
//!
//! Files can be on a local disk or any other [`FileSystem`](ryft_core::FileSystem). Keep them unchanged while a dataset
//! uses them.
//!
//! # Blocks
//!
//! Opening an indexed dataset divides its files into blocks of consecutive examples. Reading an example loads its whole
//! block. Threads share a cache of the most recently used blocks and a single read for each missing block.
//!
//! Shuffling all examples of a large dataset therefore loads a block for almost every example. This is fine for a local
//! disk. For remote files, use [`Order::BlockShuffled`](crate::Order::BlockShuffled) with the block lengths of the
//! dataset. If the blocks of a window fit into the cache, an epoch loads each block once. The following example reads
//! four examples in blocks of about 32 bytes:
//!
//! ```rust
//! # use std::fs;
//! # use serde::Deserialize;
//! # use tempfile::tempdir;
//! # use ryft_datasets::{FileOptions, IndexedDataset, JsonLinesDataset, Order};
//!
//! #[derive(Debug, PartialEq, Deserialize)]
//! struct Example {
//!     text: String,
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! # let directory = tempdir()?;
//! # let path = directory.path().join("examples.jsonl");
//! let lines = ["one", "two", "three", "four"].map(|text| format!("{{\"text\": \"{text}\"}}\n"));
//! fs::write(&path, lines.concat())?;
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
//! Finding the blocks reads all JSON Lines files from start to end and at least the footer of each Parquet file.
//! [`FileOptions::with_index_path`] stores the result in a file so later runs can skip this work. They still query the
//! size of each file and find the blocks again if any size has changed.

use std::ops::Range;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{from_slice, to_string, to_writer};

use ryft_core::filesystems::read_buffer;
use ryft_core::{FileSystemError, FileSystemPath};

use crate::DatasetError;
use crate::datasets::validate_index;
use crate::files::cache::Cache;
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
    /// Opening fails if `path` holds something else. Keep it separate from the files of the dataset.
    ///
    /// Use a separate index for each storage location. Delete the index after changing a file without changing its
    /// size. Several processes can create or update the same index if its file system supports
    /// [conditional writes](FileSystemPath::compare_and_swap).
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
    /// Opens the files at `paths` in parallel, keeping them in the order in which they were given.
    fn open(paths: Vec<FileSystemPath>, worker_count: usize) -> Result<Vec<Self>, DatasetError> {
        let sizes = map_in_parallel(paths.len(), 1, worker_count, |index| Ok(paths[index].size()?))
            .map_err(|(_, error)| error)?;
        Ok(paths.into_iter().zip(sizes).map(|(path, size)| Self { path, size }).collect())
    }

    /// Reads the parts of one block. Check offsets from the index or the file itself before allocating the buffer.
    fn read_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<u8>, DatasetError> {
        let mut size = 0u64;
        for range in ranges {
            if range.is_empty() || range.end > self.size || range.end - range.start > self.size - size {
                return Err(self.error("the block has invalid byte ranges"));
            }
            size += range.end - range.start;
        }

        let size = usize::try_from(size).map_err(|_| self.error("the block is too large to read"))?;
        let mut bytes = read_buffer(&self.path, size)?;
        self.path.read_ranges_into(&mut ranges.iter().cloned(), &mut bytes)?;
        Ok(bytes)
    }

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
    #[serde(rename = "len")]
    length: usize,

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
    cache: Cache<F::Contents>,
}

impl<F: FileFormat> BlockReader<F> {
    /// Opens the files at `paths`.
    fn open(format: F, paths: Vec<FileSystemPath>, options: FileOptions) -> Result<Self, DatasetError> {
        let files = DataFile::open(paths, options.worker_count)?;

        let blocks = match &options.index_path {
            None => format.find_blocks(&files, &options)?,
            Some(path) => Self::load_or_compute_index(path, &format, &files, &options)?,
        };

        let mut offset = 0usize;
        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        offsets.push(offset);
        for block in &blocks {
            offset = offset
                .checked_add(block.length)
                .ok_or_else(|| files[block.file].error("the total number of examples exceeds `usize::MAX`"))?;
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
        self.blocks.iter().map(|block| block.length).collect()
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

    /// Reuses an index for the same files and settings, or replaces it after finding the blocks.
    fn load_or_compute_index(
        path: &FileSystemPath,
        format: &F,
        files: &[DataFile],
        options: &FileOptions,
    ) -> Result<Vec<Block<F::Location>>, DatasetError> {
        let sizes = files.iter().map(|file| (file.path.to_string(), file.size)).collect::<Vec<_>>();
        let settings = to_string(&(format.description(), &options.key, options.block_size, sizes))
            .map_err(DatasetError::custom)?;
        let header = format!("{INDEX_PREFIX}1,\"settings\":{settings}}}\n");

        load_or_compute_file(
            path,
            INDEX_PREFIX,
            "the index of a dataset",
            |bytes| {
                let bytes = bytes.strip_prefix(header.as_bytes())?;
                let blocks = from_slice::<Vec<Block<F::Location>>>(bytes).ok()?;
                if blocks.iter().any(|block| block.file >= files.len() || block.length == 0)
                    || !blocks.is_sorted_by_key(|block| block.file)
                {
                    return None;
                }

                Some(blocks)
            },
            || {
                // An empty input can look like an interrupted index write, even under another name.
                if path.exists()? {
                    let size = path.size()?;
                    let index = path.filesystem().storage_location(path.path())?;
                    for file in files.iter().filter(|file| file.size == size) {
                        let location = file.path.filesystem().storage_location(file.path.path())?;
                        if index.contains(&location) {
                            return Err(file.error("the index path is also a file of the dataset"));
                        }
                    }
                }

                let blocks = format.find_blocks(files, options)?;
                let mut bytes = header.clone().into_bytes();
                to_writer(&mut bytes, &blocks).map_err(DatasetError::custom)?;
                bytes.push(b'\n');
                Ok((blocks, bytes))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Mutex;
    use std::{fs, mem};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{TransferContext, TransferObserver};

    use crate::IndexedDataset;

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
            mem::take(&mut self.0.lock().unwrap())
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
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        let index_path = directory.path().join("indexes").join("examples.json");
        fs::write(&path, "1\n22\n333\n").unwrap();

        let counter = RequestCounter::default();
        let open = |block_size| {
            let options = FileOptions::new().with_index_path(&index_path).with_block_size(block_size);
            JsonLinesDataset::<u32>::open([counter.path(&path)], options)
        };

        // The second open reads only the index.
        assert_eq!(collect(&open(4).unwrap()), [1, 22, 333]);
        assert_eq!(counter.take().0, 3);
        let index = fs::read(&index_path).unwrap();

        let dataset = open(4).unwrap();
        assert_eq!(counter.take(), (0, 0));
        assert_eq!(*dataset.block_lengths(), [2, 1]);
        assert_eq!(collect(&dataset), [1, 22, 333]);

        // Rebuild the index if the block size differs, the index is incomplete or it refers to a missing file.
        assert_eq!(*open(1).unwrap().block_lengths(), [1, 1, 1]);
        fs::write(&index_path, &index[..index.len() / 2]).unwrap();
        assert_eq!(*open(4).unwrap().block_lengths(), [2, 1]);
        assert_eq!(fs::read(&index_path).unwrap(), index);

        let damaged = String::from_utf8(index.clone()).unwrap().replace("\"file\":0", "\"file\":1");
        fs::write(&index_path, damaged).unwrap();
        assert_eq!(collect(&open(4).unwrap()), [1, 22, 333]);
        assert_eq!(fs::read(&index_path).unwrap(), index);

        // Appending examples invalidates the index.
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

    #[test]
    fn test_file_options_with_index_path_input_file() {
        // An empty input would otherwise look like an interrupted index write.
        let directory = tempdir().unwrap();
        let path = directory.path().join("empty.jsonl");
        fs::write(&path, "").unwrap();

        let alias = directory.path().join("subdirectory");
        fs::create_dir(&alias).unwrap();
        let options = FileOptions::new().with_index_path(alias.join("../empty.jsonl"));
        assert_eq!(
            JsonLinesDataset::<u32>::open([&path], options).err(),
            Some(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: path.display().to_string(),
                message: "the index path is also a file of the dataset".to_string(),
            })),
        );
        assert_eq!(fs::read(path).unwrap(), b"");
    }

    #[test]
    fn test_file_options_with_cache_size() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        fs::write(&path, "1\n2\n").unwrap();

        // Both lines fit in four bytes on disk. Their offsets put the two blocks over the cache limit in memory.
        let counter = RequestCounter::default();
        let options = FileOptions::default().with_block_size(1).with_cache_size(4);
        let dataset = JsonLinesDataset::<u32>::open([counter.path(&path)], options).unwrap();
        counter.take();

        assert_eq!(collect(&dataset), [1, 2]);
        assert_eq!(dataset.get(1), Ok(2));
        assert_eq!(dataset.get(0), Ok(1));
        assert_eq!(counter.take(), (3, 6));
    }

    #[test]
    fn test_data_file_read_ranges() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples");
        fs::write(&path, b"12345").unwrap();
        let file = DataFile { path: path.into(), size: 5 };

        assert_eq!(file.read_ranges(&[0..2, 3..5]), Ok(b"1245".to_vec()));

        // Neither an individual range nor the whole block can be larger than the file.
        let error = Err(file.error("the block has invalid byte ranges"));
        assert_eq!(file.read_ranges(&[0..1, 3..u64::MAX]), error);
        assert_eq!(file.read_ranges(&[0..4, 2..5]), error);
    }
}
