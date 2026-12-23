use std::io::{BufReader, Error as IoError, ErrorKind, Read};
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, RecordBatch};
use arrow_buffer::Buffer;
use arrow_ipc::reader::StreamDecoder;
use arrow_ipc::{MessageHeader, root_as_message};
use arrow_schema::Schema;
use serde::de::value::Error as ValueError;
use serde::de::{DeserializeOwned, Deserializer, Error as _, Visitor};
use serde::{Deserialize, forward_to_deserialize_any};

use ryft_core::{FileSystemError, FileSystemPath};

use crate::datasets::{Dataset, IndexedDataset, IndexedIterator};
use crate::errors::DatasetError;
use crate::files::{Block, BlockReader, DataFile, FileFormat, FileOptions};
use crate::statistics::map_in_parallel;

/// Number of bytes to read at once while searching for record batches. This usually includes all metadata of a message.
const MESSAGE_READ_SIZE: usize = 16 << 10;

/// Rows of a dataset that the function `save_to_disk` of the Hugging Face `datasets` library wrote,
/// as examples of type `T`.
///
/// Each column provides the field of `T` with the same name, and `serde` attributes such as `rename` apply. Columns
/// without a field are ignored.
///
/// The files contain record batches, which have 1,000 rows by default. The dataset always reads whole record batches.
pub struct ArrowDataset<T> {
    /// Reader of the files.
    reader: BlockReader<Arrow>,

    /// The examples are only decoded when they are read.
    marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> ArrowDataset<T> {
    /// Opens the dataset in `directory`. If `save_to_disk` was called on a `DatasetDict`, pass the subdirectory of one
    /// of its splits.
    ///
    /// This function searches all files for record batches, unless `options` name an
    /// [index file](FileOptions::with_index_path) that already describes them. It does not decode any example. Reading
    /// an example that is not a valid `T` returns an error that names the file and the row, counted from zero.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::FileSystem`] if `directory` does not hold such a dataset or a file cannot be read.
    /// The files must use the streaming format of Arrow and not its file format, which has a footer.
    pub fn open<P: Into<FileSystemPath>>(directory: P, options: FileOptions) -> Result<Self, DatasetError> {
        /// Contents of `state.json` that matter for reading the dataset.
        #[derive(Deserialize)]
        struct State {
            #[serde(rename = "_data_files")]
            data_files: Vec<StateFile>,
        }

        /// Entry for a file in `state.json`.
        #[derive(Deserialize)]
        struct StateFile {
            filename: String,
        }

        let directory = directory.into();
        if directory.join("dataset_dict.json").exists()? {
            return Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: directory.to_string(),
                message: "the directory holds several splits, so open one of its subdirectories instead".to_string(),
            }));
        }

        let path = directory.join("state.json");
        let state = serde_json::from_slice::<State>(&path.read()?).map_err(|error| {
            DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: path.to_string(),
                message: error.to_string(),
            })
        })?;

        let paths = state.data_files.iter().map(|file| directory.join(&file.filename)).collect();
        let format = Arrow { columns: Columns::of::<T>() };

        Ok(Self { reader: BlockReader::open(format, paths, options)?, marker: PhantomData })
    }

    /// Returns the number of examples in each [block](crate::files#blocks).
    pub fn block_lengths(&self) -> Arc<[usize]> {
        self.reader.block_lengths()
    }
}

impl<T: Send + DeserializeOwned> Dataset for ArrowDataset<T> {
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

impl<T: Send + DeserializeOwned> IndexedDataset for ArrowDataset<T> {
    fn len(&self) -> usize {
        self.reader.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        self.reader.get(index)
    }
}

/// Format of the files of an [`ArrowDataset`].
struct Arrow {
    /// Columns to decode.
    columns: Columns,
}

impl FileFormat for Arrow {
    /// Parts of a file that form a complete stream. They start with the schema and all dictionaries from before the
    /// record batches of the block.
    type Location = Vec<Range<u64>>;
    type Contents = Records;

    fn description(&self) -> String {
        "arrow".to_string()
    }

    fn find_blocks(
        &self,
        files: &[DataFile],
        options: &FileOptions,
    ) -> Result<Vec<Block<Self::Location>>, DatasetError> {
        let blocks = map_in_parallel(files.len(), 1, options.worker_count, |index| {
            find_record_batches(index, &files[index], options.block_size)
        })
        .map_err(|(_, error)| error)?;
        Ok(blocks.into_iter().flatten().collect())
    }

    fn load(&self, file: &DataFile, block: &Block<Self::Location>) -> Result<(Records, usize), DatasetError> {
        let mut bytes = vec![0; block.location.iter().map(|range| range.end - range.start).sum::<u64>() as usize];
        file.path.read_ranges_into(&mut block.location.iter().cloned(), &mut bytes)?;

        // The arrays refer to this buffer unless they are compressed.
        let mut buffer = Buffer::from_vec(bytes);
        let size = buffer.len();
        let mut batches = Vec::new();
        let mut decoder = StreamDecoder::new();
        while !buffer.is_empty() {
            let batch = decoder.decode(&mut buffer).map_err(|error| file.error(error.to_string()))?;
            if let Some(batch) = batch {
                let columns = self.columns.indices(&batch.schema());
                batches.push(batch.project(&columns).map_err(|error| file.error(error.to_string()))?);
            }
        }

        let records = Records::new(batches);
        if records.len() != block.len {
            return Err(file.error("the file has changed since it was indexed"));
        }

        let size = size.max(records.size());
        Ok((records, size))
    }

    fn decode<T: DeserializeOwned>(contents: &Records, position: usize) -> Result<T, String> {
        contents.decode(position)
    }
}

/// Divides the record batches of `file` into blocks. Reads only the metadata of each message.
fn find_record_batches(
    file_index: usize,
    file: &DataFile,
    block_size: u64,
) -> Result<Vec<Block<Vec<Range<u64>>>>, DatasetError> {
    let io_error = |error: IoError| match error.kind() {
        ErrorKind::UnexpectedEof => file.error("the file ends in the middle of a message"),
        _ => FileSystemError::from_io_error(&file.path, error).into(),
    };

    let mut blocks = Vec::new();

    // Schema and dictionaries from before the current block, and dictionaries from within it.
    let mut prefix = Vec::new();
    let mut dictionaries = Vec::new();

    // Range and number of rows of the current block.
    let mut block = 0..0;
    let mut len = 0;

    let mut offset = 0;
    let mut reader = BufReader::with_capacity(MESSAGE_READ_SIZE, file.path.reader()?);
    while offset < file.size {
        let mut word = [0; 4];
        let mut header_size = 4;
        reader.read_exact(&mut word).map_err(io_error)?;
        if offset == 0 && word == *b"ARRO" {
            return Err(file.error("the file uses the file format of Arrow instead of the streaming format"));
        }

        // Versions of Arrow before 0.15 do not write this marker before the size of the metadata.
        if word == [0xff; 4] {
            header_size = 8;
            reader.read_exact(&mut word).map_err(io_error)?;
        }

        // A message without metadata ends the stream.
        let metadata_size = u32::from_le_bytes(word) as u64;
        if metadata_size == 0 {
            break;
        }

        let remaining = file.size - offset;
        if metadata_size > remaining {
            return Err(file.error("the file is not an Arrow stream"));
        }

        let mut metadata = vec![0; metadata_size as usize];
        reader.read_exact(&mut metadata).map_err(io_error)?;
        let message = root_as_message(&metadata).map_err(|error| file.error(error.to_string()))?;
        let body_size = message.bodyLength();
        let message_size = (header_size + metadata_size).saturating_add_signed(body_size);
        if body_size < 0 || message_size > remaining {
            return Err(file.error("the file ends in the middle of a message"));
        }

        reader.seek_relative(body_size).map_err(io_error)?;
        let start = offset;
        offset += message_size;
        match (message.header_type(), message.header_as_record_batch()) {
            (MessageHeader::RecordBatch, Some(batch)) => {
                len += batch.length() as usize;
                block.end = offset;
                if len > 0 && block.end - block.start >= block_size {
                    blocks.push(Block { file: file_index, len, location: append_range(&prefix, block) });
                    prefix = dictionaries.drain(..).fold(prefix, |prefix, range| append_range(&prefix, range));
                    (block, len) = (offset..offset, 0);
                }
            }
            (MessageHeader::DictionaryBatch, _) if len > 0 => dictionaries.push(start..offset),
            (MessageHeader::Schema | MessageHeader::DictionaryBatch, _) => {
                prefix = append_range(&prefix, start..offset);
                block = offset..offset;
            }
            (kind, _) => return Err(file.error(format!("the file has an unexpected message of type {kind:?}"))),
        }
    }

    if prefix.is_empty() {
        return Err(file.error("the file has no schema"));
    }

    if len > 0 {
        blocks.push(Block { file: file_index, len, location: append_range(&prefix, block) });
    }

    Ok(blocks)
}

/// Returns `ranges` followed by `range`. Combines the last two if they are adjacent.
fn append_range(ranges: &[Range<u64>], range: Range<u64>) -> Vec<Range<u64>> {
    let mut ranges = ranges.to_vec();
    match ranges.last_mut() {
        Some(last) if last.end == range.start => last.end = range.end,
        _ => ranges.push(range),
    }
    ranges
}

/// Rows of a block.
pub(super) struct Records {
    /// Batches in the order of their rows.
    batches: Vec<RecordBatch>,
}

impl Records {
    /// Creates the rows of `batches`.
    pub(super) fn new(batches: Vec<RecordBatch>) -> Self {
        Self { batches }
    }

    /// Returns the number of rows.
    pub(super) fn len(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }

    /// Returns the size of the values in memory. Unused parts of shared buffers do not count.
    pub(super) fn size(&self) -> usize {
        let columns = self.batches.iter().flat_map(RecordBatch::columns);
        columns.map(|column| column.to_data().get_slice_memory_size().unwrap_or(0)).sum()
    }

    /// Decodes the row at `position`. Returns the reason if this fails.
    pub(super) fn decode<T: DeserializeOwned>(&self, mut position: usize) -> Result<T, String> {
        let mut batches = self.batches.iter();
        let batch = loop {
            let batch = batches.next().unwrap();
            if position < batch.num_rows() {
                break batch;
            }
            position -= batch.num_rows();
        };

        let message = |error: serde_arrow::Error| {
            let message = error.to_string();
            message.strip_prefix("Error: ").unwrap_or(&message).to_string()
        };

        let deserializer = serde_arrow::Deserializer::from_record_batch(batch).map_err(message)?;
        T::deserialize(deserializer.get(position).unwrap()).map_err(message)
    }
}

/// Columns that a dataset decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Columns {
    /// Names of the fields of the example type, or [`None`] if it can take any field.
    names: Option<&'static [&'static str]>,
}

impl Columns {
    /// Returns the columns with the names that `T` accepts. This includes the names that attributes of `serde` assign.
    pub(super) fn of<T: DeserializeOwned>() -> Self {
        let mut names = None;

        // The deserializer always fails, but a struct first passes the names of its fields.
        drop(T::deserialize(FieldNameDeserializer { names: &mut names }));
        Self { names }
    }

    /// Returns the names, or [`None`] if every column is needed.
    pub(super) fn names(&self) -> Option<&'static [&'static str]> {
        self.names
    }

    /// Returns the indices of these columns in `schema`. If there are none, returns all indices, because a batch
    /// without columns has no rows to decode.
    pub(super) fn indices(&self, schema: &Schema) -> Vec<usize> {
        let fields = schema.fields().iter().enumerate();
        let indices = fields
            .filter(|(_, field)| self.names.is_none_or(|names| names.contains(&field.name().as_str())))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        if indices.is_empty() { (0..schema.fields().len()).collect() } else { indices }
    }
}

/// Deserializer that records the field names of a struct and then fails.
struct FieldNameDeserializer<'o> {
    /// Receives the names.
    names: &'o mut Option<&'static [&'static str]>,
}

impl<'de> Deserializer<'de> for FieldNameDeserializer<'_> {
    type Error = ValueError;

    fn deserialize_any<V: Visitor<'de>>(self, _visitor: V) -> Result<V::Value, ValueError> {
        Err(ValueError::custom("there is no value"))
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, ValueError> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, ValueError> {
        *self.names = Some(fields);
        self.deserialize_any(visitor)
    }

    forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit unit_struct
        seq tuple tuple_struct map enum identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use arrow_array::types::{Int32Type, Int64Type};
    use arrow_array::{
        ArrayRef, BinaryArray, DictionaryArray, Float32Array, Int64Array, LargeStringArray, ListArray, StringArray,
        StringViewArray, StructArray,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_ipc::writer::{DictionaryHandling, FileWriter, IpcWriteOptions, StreamWriter};
    use arrow_ipc::{CompressionType, MetadataVersion};
    use arrow_schema::{DataType, Field, Fields};
    use pretty_assertions::assert_eq;

    use crate::files::tests::{RequestCounter, collect};

    use super::*;

    #[derive(Debug, PartialEq, Deserialize)]
    struct Example {
        id: u32,
        label: String,
    }

    /// Returns `len` examples starting at the index `start`, which use the values of one dictionary.
    fn batch(start: usize, len: usize) -> RecordBatch {
        let labels = (start..start + len).map(|index| example(index).label).collect::<Vec<_>>();
        let labels = DictionaryArray::<Int32Type>::from_iter(labels.iter().map(String::as_str));
        let ids = Int64Array::from_iter_values(start as i64..(start + len) as i64);
        RecordBatch::try_from_iter([
            ("id", Arc::new(ids.clone()) as ArrayRef),
            ("other", Arc::new(ids)),
            ("label", Arc::new(labels)),
        ])
        .unwrap()
    }

    /// Returns the example of [`batch`] at `index`.
    fn example(index: usize) -> Example {
        Example { id: index as u32, label: format!("label {}", index / 3) }
    }

    /// Writes `batches` to the file at `path`.
    fn write_stream(path: &Path, options: IpcWriteOptions, batches: &[RecordBatch]) {
        let file = fs::File::create(path).unwrap();
        let mut writer = StreamWriter::try_new_with_options(file, &batches[0].schema(), options).unwrap();
        for batch in batches {
            writer.write(batch).unwrap();
        }
        writer.finish().unwrap();
    }

    /// Writes a `state.json` for the given files to `directory`.
    fn write_state(directory: &Path, files: &[&str]) {
        let files = files.iter().map(|file| serde_json::json!({ "filename": file })).collect::<Vec<_>>();
        let state = serde_json::json!({ "_data_files": files, "_fingerprint": "0123", "_split": "train" });
        fs::write(directory.join("state.json"), state.to_string()).unwrap();
    }

    #[test]
    fn test_arrow_dataset_open() {
        let directory = tempfile::tempdir().unwrap();
        let (first, second) = (directory.path().join("a.arrow"), directory.path().join("b.arrow"));
        write_state(directory.path(), &["a.arrow", "b.arrow"]);

        // The first file has a new dictionary before almost every record batch. The last options omit the continuation
        // markers, as versions of Arrow before 0.15 did.
        let expected = (0..40).map(example).collect::<Vec<_>>();
        let batches = [batch(0, 10), batch(10, 0), batch(10, 5), batch(15, 10)];
        let options = IpcWriteOptions::default();
        let options = [
            options.clone(),
            options.clone().try_with_compression(Some(CompressionType::LZ4_FRAME)).unwrap(),
            options.try_with_compression(Some(CompressionType::ZSTD)).unwrap(),
            IpcWriteOptions::try_new(8, true, MetadataVersion::V4).unwrap(),
        ];
        for options in options {
            write_stream(&first, options.clone(), &batches);
            write_stream(&second, options, &[batch(25, 15)]);
            for block_size in [0, 700, 1500, u64::MAX] {
                let options = FileOptions::new().with_block_size(block_size);
                let dataset = ArrowDataset::<Example>::open(directory.path(), options).unwrap();
                assert_eq!(collect(&dataset), expected);
            }
        }

        // The dictionaries of the later batches only contain the values that the earlier ones lack.
        let options = IpcWriteOptions::default().with_dictionary_handling(DictionaryHandling::Delta);
        write_stream(&first, options, &[batch(0, 10), batch(0, 20), batch(0, 40)]);
        write_state(directory.path(), &["a.arrow"]);
        for block_size in [0, u64::MAX] {
            let options = FileOptions::new().with_block_size(block_size);
            let dataset = ArrowDataset::<Example>::open(directory.path(), options).unwrap();
            assert_eq!(dataset.len(), 70);
            assert_eq!(dataset.get(9), Ok(example(9)));
            assert_eq!(dataset.get(29), Ok(example(19)));
            assert_eq!(dataset.get(69), Ok(example(39)));
        }
    }

    #[test]
    fn test_arrow_dataset_open_invalid_files() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("a.arrow");
        let open = || ArrowDataset::<Example>::open(directory.path(), FileOptions::new());
        let invalid = |message: &str| {
            let (path, message) = (path.display().to_string(), message.to_string());
            Some(DatasetError::FileSystem(FileSystemError::InvalidFile { path, message }))
        };
        assert!(matches!(open(), Err(DatasetError::FileSystem(FileSystemError::Io { .. }))));

        write_state(directory.path(), &["a.arrow"]);
        let batch = batch(0, 10);
        let mut writer = FileWriter::try_new(fs::File::create(&path).unwrap(), &batch.schema()).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        assert_eq!(open().err(), invalid("the file uses the file format of Arrow instead of the streaming format"));

        fs::write(&path, "").unwrap();
        assert_eq!(open().err(), invalid("the file has no schema"));
        fs::write(&path, "some other text").unwrap();
        assert_eq!(open().err(), invalid("the file is not an Arrow stream"));

        // A file without an end marker is complete, but every other missing part is an error.
        write_stream(&path, IpcWriteOptions::default(), std::slice::from_ref(&batch));
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 8]).unwrap();
        assert_eq!(open().unwrap().len(), 10);
        for size in [bytes.len() - 10, 10, 6] {
            fs::write(&path, &bytes[..size]).unwrap();
            assert!(matches!(
                open(),
                Err(DatasetError::FileSystem(FileSystemError::InvalidFile { path: invalid, .. }))
                    if invalid == path.display().to_string(),
            ));
        }

        fs::write(directory.path().join("dataset_dict.json"), "{\"splits\": [\"train\"]}").unwrap();
        assert_eq!(
            open().err(),
            Some(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: directory.path().display().to_string(),
                message: "the directory holds several splits, so open one of its subdirectories instead".to_string(),
            })),
        );
    }

    #[test]
    fn test_arrow_dataset_block_lengths() {
        let directory = tempfile::tempdir().unwrap();
        write_state(directory.path(), &["a.arrow"]);
        let batches = [batch(0, 10), batch(10, 10), batch(20, 10), batch(30, 5)];
        write_stream(&directory.path().join("a.arrow"), IpcWriteOptions::default(), &batches);
        let block_lengths = |block_size| {
            let options = FileOptions::new().with_block_size(block_size);
            ArrowDataset::<Example>::open(directory.path(), options).unwrap().block_lengths()
        };
        assert_eq!(*block_lengths(0), [10, 10, 10, 5]);
        assert_eq!(*block_lengths(1000), [20, 15]);
        assert_eq!(*block_lengths(u64::MAX), [35]);
    }

    #[test]
    fn test_arrow_dataset_get_requests() {
        let directory = tempfile::tempdir().unwrap();
        write_state(directory.path(), &["a.arrow"]);
        let batches = [batch(0, 10), batch(10, 10), batch(20, 10)];
        write_stream(&directory.path().join("a.arrow"), IpcWriteOptions::default(), &batches);

        let counter = RequestCounter::default();
        let options = FileOptions::new().with_block_size(0);
        let dataset = ArrowDataset::<Example>::open(counter.path(directory.path()), options).unwrap();
        counter.take();

        // The first batch follows the schema and its dictionary. The last one also needs the two earlier dictionaries.
        assert_eq!(dataset.get(3), Ok(example(3)));
        assert_eq!(dataset.get(9), Ok(example(9)));
        assert_eq!(counter.take().0, 1);
        assert_eq!(dataset.get(23), Ok(example(23)));
        assert_eq!(counter.take().0, 3);
    }

    #[test]
    fn test_records_decode() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Message {
            role: String,
            content: String,
        }

        #[derive(Debug, PartialEq, Deserialize)]
        #[serde(rename_all = "lowercase")]
        enum Label {
            Even,
            Odd,
        }

        #[derive(Debug, PartialEq, Deserialize)]
        struct Example {
            id: u32,
            title: Option<String>,
            score: f64,
            label: Label,
            image: Vec<u8>,
            tokens: Vec<u32>,
            messages: Vec<Message>,
            #[serde(default)]
            language: Option<String>,
        }

        let messages = StructArray::new(
            Fields::from(vec![
                Field::new("role", DataType::Utf8, false),
                Field::new("content", DataType::LargeUtf8, false),
            ]),
            vec![
                Arc::new(StringArray::from(vec!["user", "assistant"])),
                Arc::new(LargeStringArray::from(vec!["Hi!", "Hello."])),
            ],
            None,
        );
        let messages = ListArray::new(
            Arc::new(Field::new("item", messages.data_type().clone(), false)),
            OffsetBuffer::from_lengths([2, 0]),
            Arc::new(messages),
            None,
        );
        let tokens = [Some(vec![Some(1), Some(2)]), Some(vec![Some(3)])];
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![7, 8])) as ArrayRef),
            ("title", Arc::new(StringViewArray::from(vec![None, Some("A title longer than twelve bytes")]))),
            ("score", Arc::new(Float32Array::from(vec![0.5, 1.5]))),
            ("label", Arc::new(DictionaryArray::<Int32Type>::from_iter(["odd", "even"]))),
            ("image", Arc::new(BinaryArray::from(vec![b"\x00\xff".as_slice(), b""]))),
            ("tokens", Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(tokens))),
            ("messages", Arc::new(messages)),
        ])
        .unwrap();

        // Rows count across batches, which can start in the middle of an array.
        let records = Records::new(vec![batch.slice(1, 1), batch.slice(0, 0), batch]);
        assert_eq!(records.len(), 3);
        let first = Example {
            id: 8,
            title: Some("A title longer than twelve bytes".to_string()),
            score: 1.5,
            label: Label::Even,
            image: vec![],
            tokens: vec![3],
            messages: vec![],
            language: None,
        };
        assert_eq!(records.decode(0), Ok(first));
        let second = Example {
            id: 7,
            title: None,
            score: 0.5,
            label: Label::Odd,
            image: vec![0, 255],
            tokens: vec![1, 2],
            messages: vec![
                Message { role: "user".to_string(), content: "Hi!".to_string() },
                Message { role: "assistant".to_string(), content: "Hello.".to_string() },
            ],
            language: None,
        };
        assert_eq!(records.decode(1), Ok(second));
        assert_eq!(records.decode::<Example>(2).unwrap().id, 8);
    }

    #[test]
    fn test_records_decode_failures() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Example {
            title: String,
        }

        let titles = StringArray::from(vec![Some("a"), None]);
        let records =
            Records::new(vec![RecordBatch::try_from_iter([("title", Arc::new(titles) as ArrayRef)]).unwrap()]);
        assert_eq!(records.decode(0), Ok(Example { title: "a".to_string() }));
        assert_eq!(
            records.decode::<Example>(1),
            Err("required array value is null (data_type: \"Utf8\", field: \"$.title\")".to_string()),
        );
        assert_eq!(
            records.decode::<BTreeMap<String, u32>>(0),
            Err("deserializer does not implement deserialize_u32_at (data_type: \"Utf8\", field: \"$.title\")"
                .to_string()),
        );
    }

    #[test]
    fn test_columns_of() {
        #[derive(Deserialize)]
        #[expect(dead_code, reason = "The test only inspects the names of the fields.")]
        struct Example {
            id: u32,
            #[serde(rename = "body", alias = "text")]
            content: String,
            #[serde(skip)]
            cached: String,
        }

        #[derive(Deserialize)]
        #[expect(dead_code, reason = "The test only inspects the names of the fields.")]
        struct Wrapper(Example);

        #[derive(Deserialize)]
        #[expect(dead_code, reason = "The test only inspects the names of the fields.")]
        struct Flattened {
            id: u32,
            #[serde(flatten)]
            other: BTreeMap<String, u32>,
        }

        assert_eq!(Columns::of::<Example>().names(), Some(["id", "body", "text"].as_slice()));
        assert_eq!(Columns::of::<Wrapper>().names(), Some(["id", "body", "text"].as_slice()));
        assert_eq!(Columns::of::<Flattened>().names(), None);
        assert_eq!(Columns::of::<BTreeMap<String, u32>>().names(), None);
    }

    #[test]
    fn test_columns_indices() {
        let schema = ["a", "b", "c"].map(|name| Field::new(name, DataType::Int32, false));
        let schema = Schema::new(schema.to_vec());
        assert_eq!(Columns { names: Some(&["c", "a", "d"]) }.indices(&schema), [0, 2]);
        assert_eq!(Columns { names: Some(&["d"]) }.indices(&schema), [0, 1, 2]);
        assert_eq!(Columns { names: None }.indices(&schema), [0, 1, 2]);
    }
}
