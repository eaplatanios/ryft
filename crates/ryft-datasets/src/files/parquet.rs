//! Read selected columns of Parquet files, using the page index to limit the data needed for each block.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;
use std::{iter, mem};

use bytes::Bytes;
use bytes::buf::{Buf, Reader};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
};
use parquet::errors::ParquetError;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
use parquet::file::page_index::offset_index::PageLocation;
use parquet::file::reader::{ChunkReader, Length};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use ryft_core::FileSystemPath;

use crate::files::arrow::{Columns, Records};
use crate::files::cache::Cache;
use crate::files::{Block, BlockReader, DataFile, FileFormat, FileOptions};
use crate::statistics::map_in_parallel;
use crate::{Dataset, DatasetError, IndexedDataset, IndexedIterator};

/// Number of bytes to read from the end of a file at first. This usually includes the whole footer and the page index.
const FOOTER_READ_SIZE: u64 = 64 << 10;

/// Total size of the footers that a dataset keeps in memory.
const FOOTER_CACHE_SIZE: usize = 64 << 20;

/// Rows of Parquet files as examples of type `T`.
///
/// Each top-level column provides the field of `T` with the same name, and `serde` attributes such as `rename` apply.
/// If `T` is a struct, the dataset only reads the columns that it has fields for. A type that accepts any field, such
/// as a map or a struct with a flattened field, reads all columns. The files can have different schemas, as long as
/// each of their rows is a valid `T`.
///
/// # Page Indexes
///
/// A Parquet file consists of row groups, which often take more than 100 MB. Reading one row from a file without a page
/// index requires decoding the whole row group. With a page index, the [blocks](crate::files#blocks) of the dataset
/// contain only a few pages of each column. Write files with a page index if you can, for example with the argument
/// `write_page_index=True` of `pyarrow.parquet.write_table`. Otherwise, choose a
/// [cache](FileOptions::with_cache_size) that is large enough for several row groups.
///
/// The footers of the files take up to 64 MiB of memory in addition to this cache.
pub struct ParquetDataset<T> {
    /// Reader of the files.
    reader: BlockReader<Parquet>,

    /// The examples are only decoded when they are read.
    marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> ParquetDataset<T> {
    /// Opens the files at `paths` as one dataset. Its examples have the order of the files and of the rows within them.
    ///
    /// This function reads the footer of every file, unless `options` name an
    /// [index file](FileOptions::with_index_path) that already describes them. It does not decode any example. Reading
    /// an example that is not a valid `T` returns an error that names the file and the row, counted from zero.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::FileSystem`] if a file cannot be read or is not a Parquet file.
    pub fn open<P: Into<FileSystemPath>, I: IntoIterator<Item = P>>(
        paths: I,
        options: FileOptions,
    ) -> Result<Self, DatasetError> {
        let paths = paths.into_iter().map(Into::into).collect();
        let format = Parquet { columns: Columns::of::<T>(), footers: Cache::new(FOOTER_CACHE_SIZE) };
        Ok(Self { reader: BlockReader::open(format, paths, options)?, marker: PhantomData })
    }

    /// Returns the number of examples in each [block](crate::files#blocks).
    pub fn block_lengths(&self) -> Arc<[usize]> {
        self.reader.block_lengths()
    }
}

impl<T: Send + DeserializeOwned> Dataset for ParquetDataset<T> {
    type Example = T;
    type Position = usize;
    type Iterator<'o>
        = IndexedIterator<'o, Self>
    where
        Self: 'o;

    fn iterate(&self, shard: usize, position: Option<usize>) -> Result<Self::Iterator<'_>, DatasetError> {
        IndexedIterator::new(self, shard, position)
    }
}

impl<T: Send + DeserializeOwned> IndexedDataset for ParquetDataset<T> {
    fn len(&self) -> usize {
        self.reader.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        self.reader.get(index)
    }
}

/// Format of the files of a [`ParquetDataset`].
struct Parquet {
    /// Columns to read.
    columns: Columns,

    /// Footers that were used last by the index of their file.
    footers: Cache<ArrowReaderMetadata>,
}

impl Parquet {
    /// Returns the footer of `file`, including the locations of the pages if the file has a page index.
    fn footer(&self, index: usize, file: &DataFile) -> Result<Arc<ArrowReaderMetadata>, DatasetError> {
        self.footers.get_or_load(index, || {
            let mut size = FOOTER_READ_SIZE.min(file.size);
            let metadata = loop {
                let bytes = Bytes::from(file.path.read_range(file.size - size..file.size)?);
                let mut reader = ParquetMetaDataReader::new().with_offset_index_policy(PageIndexPolicy::Optional);
                match reader.try_parse_sized(&bytes, file.size).and_then(|()| reader.finish()) {
                    Ok(metadata) => break metadata,
                    Err(ParquetError::NeedMoreData(needed)) if needed as u64 > size => size = needed as u64,
                    Err(error) => return Err(file.error(error.to_string())),
                }
            };

            let size = metadata.memory_size();
            let footer = ArrowReaderMetadata::try_new(Arc::new(metadata), ArrowReaderOptions::new())
                .map_err(|error| file.error(error.to_string()))?;
            Ok((footer, size))
        })
    }

    /// Returns the columns to read from the file with the given `footer`.
    fn projection(&self, footer: &ArrowReaderMetadata) -> ProjectionMask {
        ProjectionMask::roots(footer.parquet_schema(), self.columns.indices(footer.schema()))
    }
}

impl FileFormat for Parquet {
    type Location = RowRange;
    type Contents = Records;

    fn description(&self) -> String {
        format!("parquet {:?}", self.columns.names())
    }

    fn find_blocks(&self, files: &[DataFile], options: &FileOptions) -> Result<Vec<Block<RowRange>>, DatasetError> {
        let blocks = map_in_parallel(files.len(), 1, options.worker_count, |index| {
            let footer = self.footer(index, &files[index])?;
            let projection = self.projection(&footer);

            let mut blocks = Vec::new();
            for (row_group, metadata) in footer.metadata().row_groups().iter().enumerate() {
                // Cut the row group between pages of its largest column. The other columns can have pages that belong
                // to several blocks, but their pages contribute less.
                let column = (0..metadata.num_columns())
                    .filter(|column| projection.leaf_included(*column))
                    .max_by_key(|column| metadata.column(*column).compressed_size());
                let pages = column.and_then(|column| page_locations(&footer, row_group, column)).unwrap_or(&[]);

                let mut start = 0;
                let mut size = 0;
                let row_count = usize::try_from(metadata.num_rows())
                    .map_err(|_| files[index].error("the row group has an invalid row count"))?;
                for (page, end) in pages.iter().zip(pages.iter().skip(1).map(|page| page.first_row_index as usize)) {
                    if end > row_count || page.compressed_page_size < 0 {
                        return Err(files[index].error("the row group has an invalid page index"));
                    }

                    size += page.compressed_page_size as u64;
                    if size >= options.block_size && end > start {
                        let location = RowRange { row_group, start };
                        blocks.push(Block { file: index, length: end - start, location });
                        (start, size) = (end, 0);
                    }
                }

                if row_count > start {
                    let location = RowRange { row_group, start };
                    blocks.push(Block { file: index, length: row_count - start, location });
                }
            }

            Ok(blocks)
        })
        .map_err(|(_, error)| error)?;

        Ok(blocks.into_iter().flatten().collect())
    }

    fn load(&self, file: &DataFile, block: &Block<RowRange>) -> Result<(Records, usize), DatasetError> {
        let footer = self.footer(block.file, file)?;
        let projection = self.projection(&footer);

        let RowRange { row_group, start } = block.location;
        let changed = || file.error("the file has changed since it was indexed");
        let metadata = footer.metadata().row_groups().get(row_group).ok_or_else(changed)?;
        let row_count = usize::try_from(metadata.num_rows()).map_err(|_| changed())?;
        if block.length > row_count.saturating_sub(start) {
            return Err(changed());
        }

        // Read all parts of the file at once, so that the file system can combine or parallelize the requests.
        let rows = start..start + block.length;
        let mut ranges = Vec::new();
        for column in (0..metadata.num_columns()).filter(|column| projection.leaf_included(*column)) {
            let chunk = metadata.column(column);
            let offset = chunk.dictionary_page_offset().unwrap_or_else(|| chunk.data_page_offset());
            if offset < 0 || chunk.compressed_size() < 0 {
                return Err(file.error("the column has an invalid byte range"));
            }

            let offset = offset as u64;
            let Some(pages) = page_locations(&footer, row_group, column) else {
                ranges.push(offset..offset + chunk.compressed_size() as u64);
                continue;
            };

            // The dictionary comes before the first page and does not appear in the page index.
            let mut range = offset..pages.first().map_or(offset, |page| page.offset as u64);
            for (index, page) in pages.iter().enumerate() {
                let end = pages.get(index + 1).map_or(row_count, |page| page.first_row_index as usize);
                if page.first_row_index as usize >= rows.end || end <= rows.start {
                    continue;
                }

                if page.offset < 0 || page.compressed_page_size < 0 {
                    return Err(file.error("the page has an invalid byte range"));
                }

                let page = page.offset as u64..page.offset as u64 + page.compressed_page_size as u64;
                if page.start == range.end {
                    range.end = page.end;
                } else {
                    ranges.push(mem::replace(&mut range, page));
                }
            }

            ranges.push(range);
        }

        ranges.retain(|range| !range.is_empty());

        let bytes = file.read_ranges(&ranges)?;
        let parts = FileParts { size: file.size, ranges, bytes: bytes.into() };

        let batches = ParquetRecordBatchReaderBuilder::new_with_metadata(parts, (*footer).clone())
            .with_row_groups(vec![row_group])
            .with_projection(projection)
            .with_row_selection(RowSelection::from_consecutive_ranges(iter::once(rows), row_count))
            .with_batch_size(block.length)
            .build()
            .and_then(|reader| Ok(reader.collect::<Result<Vec<_>, _>>()?))
            .map_err(|error| file.error(error.to_string()))?;
        let records = Records::new(batches);
        if records.len() != block.length {
            return Err(changed());
        }

        let size = records.size();
        Ok((records, size))
    }

    fn decode<T: DeserializeOwned>(contents: &Records, position: usize) -> Result<T, String> {
        contents.decode(position)
    }
}

/// Location of consecutive rows in a file. Their number is the length of the [`Block`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RowRange {
    /// Index of the row group.
    row_group: usize,

    /// Index of the first row within the row group.
    start: usize,
}

/// Parts of a file that were read in advance.
struct FileParts {
    /// Size of the file.
    size: u64,

    /// Ranges of the file that are available.
    ranges: Vec<Range<u64>>,

    /// Bytes of all `ranges` in the same order.
    bytes: Bytes,
}

impl Length for FileParts {
    fn len(&self) -> u64 {
        self.size
    }
}

impl ChunkReader for FileParts {
    type T = Reader<Bytes>;

    fn get_read(&self, start: u64) -> Result<Self::T, ParquetError> {
        let mut position = 0;
        for range in &self.ranges {
            let length = (range.end - range.start) as usize;
            if range.contains(&start) {
                return Ok(self.bytes.slice(position + (start - range.start) as usize..position + length).reader());
            }
            position += length;
        }
        Err(ParquetError::EOF(format!("the pages at offset {start} do not match the page index")))
    }

    fn get_bytes(&self, start: u64, length: usize) -> Result<Bytes, ParquetError> {
        let bytes = self.get_read(start)?.into_inner();
        if length > bytes.len() {
            return Err(ParquetError::EOF(format!("the pages at offset {start} do not match the page index")));
        }
        Ok(bytes.slice(..length))
    }
}

/// Returns the pages of a column within a row group, or [`None`] if the file has no page index for them.
fn page_locations(footer: &ArrowReaderMetadata, row_group: usize, column: usize) -> Option<&[PageLocation]> {
    Some(footer.metadata().page_index()?.offset_index(row_group, column)?.page_locations())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::{fs, thread};

    use arrow_array::types::Int32Type;
    use arrow_array::{ArrayRef, DictionaryArray, Int32Array, Int64Array, RecordBatch, StringArray};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{BrotliLevel, Compression, GzipLevel, ZstdLevel};
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterPropertiesBuilder};
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::FileSystemError;

    use crate::files::tests::{RequestCounter, collect};

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    struct Example {
        id: u32,
        text: String,
    }

    /// Returns the example that [`write`] stores at `index`.
    fn example(index: usize) -> Example {
        Example { id: index as u32, text: format!("text {index:04}") }
    }

    /// Writes 1,000 examples with an additional column to `path`. There are four row groups with 300, 300, 300 and 100
    /// rows. Each page has 50 rows, and each column takes a few hundred bytes per page.
    fn write(path: &Path, properties: WriterPropertiesBuilder) {
        let texts = StringArray::from_iter_values((0..1000).map(|index| example(index).text));
        let batch = RecordBatch::try_from_iter([
            ("other", Arc::new(texts.clone()) as ArrayRef),
            ("id", Arc::new(Int64Array::from_iter_values(0..1000))),
            ("text", Arc::new(texts)),
        ])
        .unwrap();

        let properties = properties
            .set_max_row_group_row_count(Some(300))
            .set_data_page_row_count_limit(50)
            .set_write_batch_size(50)
            .build();
        let mut writer =
            ArrowWriter::try_new(fs::File::create(path).unwrap(), batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    #[test]
    fn test_parquet_dataset_open() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.parquet");
        let expected = (0..1000).map(example).collect::<Vec<_>>();

        // The dictionary of a column is separate from its pages.
        let compressions = [
            Compression::UNCOMPRESSED,
            Compression::SNAPPY,
            Compression::GZIP(GzipLevel::default()),
            Compression::BROTLI(BrotliLevel::default()),
            Compression::LZ4_RAW,
            Compression::ZSTD(ZstdLevel::default()),
        ];
        for (index, compression) in compressions.into_iter().enumerate() {
            write(
                &path,
                WriterProperties::builder().set_compression(compression).set_dictionary_enabled(index % 2 == 0),
            );

            for block_size in [0, 1000, u64::MAX] {
                let options = FileOptions::new().with_block_size(block_size);
                let dataset = ParquetDataset::<Example>::open([&path], options).unwrap();
                assert_eq!(collect(&dataset), expected);
            }
        }

        // A footer that exceeds the first read.
        let properties = WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new("key".to_string(), "value".repeat(100_000))]));
        write(&path, properties);
        let dataset = ParquetDataset::<Example>::open([&path, &path], FileOptions::new()).unwrap();
        assert_eq!(dataset.len(), 2000);
        assert_eq!(dataset.get(1999), Ok(example(999)));
    }

    #[test]
    fn test_parquet_dataset_open_different_schemas() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Example {
            id: i64,
            #[serde(default)]
            label: Option<String>,
        }

        // The type of a column can differ as well as the set of columns.
        let directory = tempdir().unwrap();
        let labels = DictionaryArray::<Int32Type>::from_iter([Some("a"), None]);
        let columns = [
            vec![("id", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef)],
            vec![("label", Arc::new(labels)), ("id", Arc::new(Int64Array::from(vec![3, 4])))],
            vec![("other", Arc::new(Int64Array::from(vec![5])))],
        ];
        let paths = ["a", "b", "c"].map(|name| directory.path().join(name));
        for (path, columns) in paths.iter().zip(columns) {
            let batch = RecordBatch::try_from_iter_with_nullable(
                columns.into_iter().map(|(name, column)| (name, column, true)),
            )
            .unwrap();
            let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), batch.schema(), None).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }

        let dataset = ParquetDataset::<Example>::open(&paths, FileOptions::new()).unwrap();
        assert_eq!(dataset.len(), 5);
        assert_eq!(dataset.get(1), Ok(Example { id: 2, label: None }));
        assert_eq!(dataset.get(2), Ok(Example { id: 3, label: Some("a".to_string()) }));
        assert_eq!(dataset.get(3), Ok(Example { id: 4, label: None }));
        assert_eq!(
            dataset.get(4),
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: paths[2].display().to_string(),
                message: "cannot decode row 0: deserialization failed: missing field `id` (data_type: \"Struct\", \
                          field: \"$\")"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_parquet_dataset_open_invalid_files() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.parquet");
        for contents in ["", "text", "a text that is longer than the footer"] {
            fs::write(&path, contents).unwrap();
            assert!(matches!(
                ParquetDataset::<Example>::open([&path], FileOptions::new()),
                Err(DatasetError::FileSystem(FileSystemError::InvalidFile { path: invalid, .. }))
                    if invalid == path.display().to_string(),
            ));
        }
    }

    #[test]
    fn test_parquet_dataset_block_lengths() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.parquet");
        write(&path, WriterProperties::builder().set_dictionary_enabled(false));

        // A page of the text column has 50 rows and about 700 bytes.
        let block_lengths = |block_size| {
            let options = FileOptions::new().with_block_size(block_size);
            ParquetDataset::<Example>::open([&path], options).unwrap().block_lengths()
        };
        assert_eq!(*block_lengths(0), [50; 20]);
        assert_eq!(*block_lengths(1000), [100; 10]);
        assert_eq!(*block_lengths(2500), [200, 100, 200, 100, 200, 100, 100]);
        assert_eq!(*block_lengths(u64::MAX), [300, 300, 300, 100]);

        // Without a page index, each row group is a block.
        let properties = WriterProperties::builder()
            .set_offset_index_disabled(true)
            .set_statistics_enabled(EnabledStatistics::Chunk);
        write(&path, properties);
        assert_eq!(*block_lengths(0), [300, 300, 300, 100]);
    }

    #[test]
    fn test_parquet_dataset_get() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.parquet");
        let counter = RequestCounter::default();
        let open = || {
            let options = FileOptions::new().with_block_size(0);
            let dataset = ParquetDataset::<Example>::open([counter.path(&path)], options).unwrap();
            assert_eq!(counter.take().0, 1);
            dataset
        };

        // Read one page of each of the two columns. Threads that need the same pages share the requests.
        write(&path, WriterProperties::builder().set_dictionary_enabled(false));
        let dataset = open();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert_eq!(dataset.get(420), Ok(example(420))));
            }
        });

        let (requests, page_bytes) = counter.take();
        assert_eq!(requests, 2);
        assert_eq!(dataset.get(449), Ok(example(449)));
        assert_eq!(counter.take(), (0, 0));

        // Without a page index, read both columns of the whole row group. They are adjacent.
        let properties = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_offset_index_disabled(true)
            .set_statistics_enabled(EnabledStatistics::Chunk);
        write(&path, properties);
        let dataset = open();
        assert_eq!(dataset.get(420), Ok(example(420)));
        let (requests, bytes) = counter.take();
        assert_eq!(requests, 1);
        assert!(bytes > 5 * page_bytes, "{bytes} {page_bytes}");
    }
}
