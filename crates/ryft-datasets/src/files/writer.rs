//! Write the splits of a dataset to Parquet files with [`ParquetWriter`].

use std::io::Error as IoError;

use arrow_schema::{FieldRef, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::errors::ParquetError;
use parquet::file::properties::{CdcOptions, WriterProperties};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_arrow::schema::{SchemaLike, TracingOptions};
use serde_arrow::{Error as ArrowError, to_record_batch};

#[cfg(feature = "hugging-face")]
use serde_json::{Map, Value};

use ryft_core::{FileSystemError, FileSystemPath, FileWriter, Publication};

#[cfg(feature = "hugging-face")]
use ryft_core::HuggingFaceFileSystem;

use crate::{Dataset, DatasetError};

#[cfg(feature = "hugging-face")]
use crate::files::hugging_face::update_card;

/// Default of [`ParquetWriter::with_file_size`].
const DEFAULT_FILE_SIZE: usize = 500 << 20;

/// Size of the row groups. The writer keeps one of them in memory.
const ROW_GROUP_SIZE: usize = 64 << 20;

/// Number of examples to convert at once. It is small because an example can be an image.
const BATCH_LENGTH: usize = 128;

/// Writes the splits of a dataset as Parquet files.
///
/// Each split gets one or more files whose names start with the name of the split. On a local disk or the Hugging Face
/// Hub, [`Self::finish`] makes all files visible together. Dropping the writer before then discards them.
///
/// ```rust
/// # use serde::{Deserialize, Serialize};
/// # use ryft_datasets::{FileOptions, IndexedDataset, ParquetDataset, ParquetWriter};
/// #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
/// struct Example {
///     text: String,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let root = tempfile::tempdir()?;
/// # let directory = root.path().join("data");
/// let examples = ["one", "two", "three"].map(|text| Example { text: text.to_string() });
/// ParquetWriter::new(&directory)?
///     .write("train", &examples[..2])?
///     .write("test", &examples[2..])?
///     .finish()?;
///
/// let path = directory.join("train-00000.parquet");
/// let train = ParquetDataset::<Example>::open([path.as_path()], FileOptions::new())?;
/// assert_eq!(train.len(), 2);
/// assert_eq!(train.get(1)?, examples[1]);
/// # Ok(())
/// # }
/// ```
///
/// With the `hugging-face` feature, `ParquetWriter::for_repository` writes one configuration of a dataset to the Hub.
///
/// # Columns
///
/// Each field of an example becomes a column. If the type does not determine its fields, as with a map, the first 128
/// examples of each split do. A later example must not have other fields, and must not contain a value in a field that
/// was empty in all of these examples.
///
/// # Files
///
/// The files are compressed with Zstandard and have a [page index](crate::ParquetDataset#page-indexes), so that reading
/// one example is cheap. The boundaries of their pages depend on the contents. After a small change to a dataset, most
/// pages therefore stay the same, and an upload to the Hub only transfers the others.
///
/// Object stores cannot publish several files together. There, each file becomes visible as soon as it is complete,
/// and the files stay in place after a failure.
pub struct ParquetWriter {
    /// Files that nobody else can see yet, or [`None`] if the file system does not support this.
    publication: Option<Box<dyn Publication>>,

    /// Directory that receives the files.
    directory: FileSystemPath,

    /// Size in bytes after which a file ends.
    file_size: usize,

    /// Names of the splits so far.
    splits: Vec<String>,

    /// Metadata of the dataset card to update, along with the name of the configuration.
    #[cfg(feature = "hugging-face")]
    card: Option<(Map<String, Value>, String)>,
}

impl ParquetWriter {
    /// Starts to write the files of a dataset to `directory`, which must not exist yet.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::FileSystem`] if the directory exists or cannot be created.
    pub fn new<P: Into<FileSystemPath>>(directory: P) -> Result<Self, DatasetError> {
        let directory = directory.into();
        if directory.exists()? {
            let message = "the directory for the new dataset already exists".to_string();
            return Err(FileSystemError::Io { path: directory.to_string(), message }.into());
        }

        let (directory, publication) = if directory.filesystem().supports_publications() {
            let publication = directory.publication()?;
            (publication.directory().clone(), Some(publication))
        } else {
            directory.create_directory()?;
            (directory, None)
        };

        Ok(Self {
            publication,
            directory,
            file_size: DEFAULT_FILE_SIZE,
            splits: Vec::new(),
            #[cfg(feature = "hugging-face")]
            card: None,
        })
    }

    /// Starts to write a configuration of the dataset in `repository` on the Hugging Face Hub. The name of the only
    /// configuration of a dataset is usually `default`.
    ///
    /// [`Self::finish`] creates one commit. It replaces the whole directory of the configuration, which is `data` for
    /// `default` and has the name of the configuration otherwise. The commit also updates the `configs` entry in the
    /// metadata of the dataset card, which tells [`HuggingFaceDataset`](crate::HuggingFaceDataset) and other libraries
    /// where the files are. It removes the `dataset_info` entry of the configuration, which would describe the old
    /// files, and preserves the rest of the card.
    ///
    /// ```rust,no_run
    /// # use serde::{Deserialize, Serialize};
    /// # use ryft_core::{HuggingFaceFileSystem, RepositoryVisibility};
    /// # use ryft_datasets::{HuggingFaceDataset, HuggingFaceOptions, ParquetWriter};
    /// # #[derive(Clone, Serialize, Deserialize)]
    /// # struct Example {
    /// #     text: String,
    /// # }
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let train = vec![Example { text: "one".to_string() }];
    /// let repository = HuggingFaceFileSystem::dataset("team/numbers")?.with_token_from_environment()?;
    /// repository.create_repository(RepositoryVisibility::Private)?;
    /// ParquetWriter::for_repository(repository.clone(), "default")?.write("train", &train)?.finish()?;
    ///
    /// // This reads the new commit.
    /// let options = HuggingFaceOptions::new("default", "train");
    /// let dataset = HuggingFaceDataset::<Example>::open(repository, options)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the name is invalid, reserved for the default configuration or
    /// would replace a file. Returns [`DatasetError::FileSystem`] if the repository cannot be accessed or changed.
    #[cfg(feature = "hugging-face")]
    pub fn for_repository(repository: HuggingFaceFileSystem, configuration: &str) -> Result<Self, DatasetError> {
        // The directory also becomes part of the file patterns in the card, so a name cannot contain wildcards.
        if matches!(configuration, "" | "." | ".." | "data" | "README.md")
            || configuration.contains(['<', '>', ':', '/', '\\', '|', '?', '*', '"', '[', ']'])
            || configuration.chars().any(char::is_control)
        {
            let message = format!("`{configuration}` is not a valid name for a configuration");
            return Err(DatasetError::InvalidArgument { message });
        }

        // A clone can publish between opening the commit and reading the parsed metadata from the Hub.
        let parent = repository.commit()?;
        let publication = repository.begin_commit(format!("Update dataset configuration `{configuration}`"))?;
        let metadata = repository.card()?.unwrap_or_default();
        if repository.commit()? != parent {
            return Err(FileSystemError::Conflict { path: repository.name().to_string() }.into());
        }

        let name = if configuration == "default" { "data" } else { configuration };
        let directory = publication.directory().join(name);
        if directory.exists()? {
            if !directory.is_directory()? {
                let message = format!("the configuration `{configuration}` would replace the file `{directory}`");
                return Err(DatasetError::InvalidArgument { message });
            }
            directory.remove()?;
        }

        Ok(Self {
            publication: Some(publication),
            directory,
            file_size: DEFAULT_FILE_SIZE,
            splits: Vec::new(),
            card: Some((metadata, configuration.to_string())),
        })
    }

    /// Starts a new file as soon as the current one has about `file_size` bytes. The default is 500 MiB.
    pub fn with_file_size(mut self, file_size: usize) -> Self {
        self.file_size = file_size;
        self
    }

    /// Writes all `examples` as the split with the given name. The examples of all shards follow each other.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if the name is not valid or if this writer already has a split with
    /// that name. Each part of the name between periods must contain one or more letters, digits or underscores. The
    /// same error reports examples that do not have the same [columns](Self#columns). Returns the errors of the dataset
    /// and [`DatasetError::FileSystem`] if the files cannot be written.
    pub fn write<D: ?Sized + Dataset>(mut self, split: &str, examples: &D) -> Result<Self, DatasetError>
    where
        D::Example: Serialize + DeserializeOwned,
    {
        let valid = split.split('.').all(|part| {
            !part.is_empty() && part.chars().all(|character| character.is_alphanumeric() || character == '_')
        });
        if !valid || self.splits.iter().any(|other| other == split) {
            let message = format!("`{split}` is not a valid name for another split");
            return Err(DatasetError::InvalidArgument { message });
        }

        self.splits.push(split.to_string());

        let schema = Vec::<FieldRef>::from_type::<D::Example>(tracing_options()).ok().map(Schema::new);
        let mut files = SplitWriter {
            directory: &self.directory,
            split,
            file_size: self.file_size,
            file_count: 0,
            infer_schema: schema.is_none(),
            schema,
            file: None,
        };

        let mut batch = Vec::with_capacity(BATCH_LENGTH);
        for shard in 0..examples.shard_count() {
            for example in examples.iterate(shard, None)? {
                batch.push(example?);
                if batch.len() == BATCH_LENGTH {
                    files.write(&batch)?;
                    batch.clear();
                }
            }
        }

        // An empty split still needs a file.
        if !batch.is_empty() || files.file_count == 0 {
            files.write(&batch)?;
        }
        files.finish_file()?;

        Ok(self)
    }

    /// Makes all files visible.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if no split has been written. Returns [`DatasetError::FileSystem`] if
    /// publication fails, for example because the repository on the Hub has changed since this writer was created.
    pub fn finish(self) -> Result<(), DatasetError> {
        if self.splits.is_empty() {
            return Err(DatasetError::InvalidArgument { message: "the dataset needs at least one split".to_string() });
        }

        #[cfg(feature = "hugging-face")]
        if let Some((metadata, configuration)) = self.card {
            let path = self.directory.parent().unwrap().join("README.md");
            let card = if path.exists()? { path.read()? } else { Vec::new() };
            let card = String::from_utf8(card)
                .map_err(|error| FileSystemError::InvalidFile { path: path.to_string(), message: error.to_string() })?;

            let directory = self.directory.path().display();
            let patterns = self.splits.iter().map(|split| (split.as_str(), format!("{directory}/{split}-*.parquet")));
            path.write(update_card(&card, metadata, &configuration, patterns.collect())?.as_bytes())?;
        }

        self.publication.map_or(Ok(()), |publication| publication.finish()).map_err(DatasetError::from)
    }
}

/// Writes the files of one split.
struct SplitWriter<'o> {
    /// Directory that receives the files.
    directory: &'o FileSystemPath,

    /// Name of the split.
    split: &'o str,

    /// Size in bytes after which a file ends.
    file_size: usize,

    /// Number of files so far.
    file_count: usize,

    /// Whether the examples determine the columns because their type leaves them open, as with a map.
    infer_schema: bool,

    /// Columns of all files. The first batch determines them if they are unknown.
    schema: Option<Schema>,

    /// Current file, if any.
    file: Option<(FileSystemPath, ArrowWriter<Box<dyn FileWriter>>)>,
}

impl SplitWriter<'_> {
    /// Writes `examples` to the current file and finishes it if it is large enough.
    fn write<T: Serialize>(&mut self, examples: &[T]) -> Result<(), DatasetError> {
        if self.infer_schema {
            // `serde_arrow` ignores fields outside the schema. Reject a new field before losing its values, including
            // when it appears inside a nested map.
            let fields = Vec::<FieldRef>::from_samples(examples, tracing_options())
                .map_err(|error| self.columns_error(error))?;
            let schema = Schema::new(fields);
            if let Some(first) = &self.schema {
                if !Schema::try_merge([first.clone(), schema]).is_ok_and(|merged| merged == *first) {
                    let message = format!("the columns of the split `{}` changed after the first batch", self.split);
                    return Err(DatasetError::InvalidArgument { message });
                }
            } else {
                self.schema = Some(schema);
            }
        }

        let columns = self.schema.as_ref().unwrap().fields();
        let batch = to_record_batch(columns, &examples).map_err(|error| self.columns_error(error))?;

        let (path, writer) = match &mut self.file {
            Some(file) => file,
            None => {
                let path = self.directory.join(format!("{}-{:05}.parquet", self.split, self.file_count));
                let properties = WriterProperties::builder()
                    .set_compression(Compression::ZSTD(ZstdLevel::default()))
                    .set_content_defined_chunking(Some(CdcOptions::default()))
                    .build();
                let writer = ArrowWriter::try_new(path.writer()?, batch.schema(), Some(properties))
                    .map_err(|error| write_error(&path, error))?;
                self.file_count += 1;
                self.file.insert((path, writer))
            }
        };

        writer.write(&batch).map_err(|error| write_error(path, error))?;

        if writer.in_progress_size() >= ROW_GROUP_SIZE {
            writer.flush().map_err(|error| write_error(path, error))?;
        }

        if writer.bytes_written() + writer.in_progress_size() >= self.file_size {
            self.finish_file()?;
        }

        Ok(())
    }

    /// Finishes the current file, if any.
    fn finish_file(&mut self) -> Result<(), DatasetError> {
        if let Some((path, writer)) = self.file.take() {
            writer.into_inner().map_err(|error| write_error(&path, error))?.finish()?;
        }
        Ok(())
    }

    /// Returns the error for examples that do not fit into the same columns.
    fn columns_error(&self, error: ArrowError) -> DatasetError {
        let message = format!("cannot write the examples of the split `{}` as columns: {error}", self.split);
        DatasetError::InvalidArgument { message }
    }
}

/// Chooses the column types that other libraries use by default when several types can store a field.
fn tracing_options() -> TracingOptions {
    TracingOptions::default()
        .allow_null_fields(true)
        .bytes_as_large_binary(false)
        .enums_without_data_as_strings(true)
        .sequence_as_large_list(false)
        .strings_as_large_utf8(false)
}

/// Returns the error for a failure to write the file at `path`.
fn write_error(path: &FileSystemPath, error: ParquetError) -> DatasetError {
    let error = match error {
        ParquetError::External(error) => match error.downcast::<IoError>() {
            Ok(error) => return FileSystemError::from_io_error(path, *error).into(),
            Err(error) => ParquetError::External(error),
        },
        error => error,
    };
    FileSystemError::Io { path: path.to_string(), message: error.to_string() }.into()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    #[cfg(any(feature = "object-store", feature = "hugging-face"))]
    use std::sync::Arc;

    use parquet::file::reader::{FileReader, SerializedFileReader};
    use pretty_assertions::assert_eq;
    use serde::Deserialize;

    #[cfg(feature = "hugging-face")]
    use indoc::indoc;
    #[cfg(feature = "object-store")]
    use object_store::memory::InMemory;
    #[cfg(feature = "hugging-face")]
    use serde_json::json;

    #[cfg(feature = "object-store")]
    use ryft_core::ObjectStoreFileSystem;

    use crate::IndexedDataset;
    use crate::files::FileOptions;
    use crate::files::parquet::ParquetDataset;
    use crate::files::tests::collect;

    #[cfg(feature = "hugging-face")]
    use crate::files::hugging_face::tests::start_repository;
    #[cfg(feature = "hugging-face")]
    use crate::files::hugging_face::{HuggingFaceDataset, HuggingFaceOptions};

    use super::*;

    /// Example with a field of each kind that needs a decision about its column.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct Example {
        id: usize,
        label: Option<Label>,
        scores: Vec<f32>,
    }

    /// Label of an [`Example`].
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    enum Label {
        Positive,
        Negative,
    }

    /// Returns `count` examples. Only the last one has a label and scores.
    fn examples(count: usize) -> Vec<Example> {
        let mut examples = (0..count).map(|id| Example { id, label: None, scores: Vec::new() }).collect::<Vec<_>>();
        examples[count - 1].label = Some(Label::Negative);
        examples[count - 1].scores = vec![0.5, -1.0];
        examples
    }

    #[test]
    fn test_parquet_writer_new() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(
            ParquetWriter::new(root.path()).err(),
            Some(DatasetError::FileSystem(FileSystemError::Io {
                path: root.path().display().to_string(),
                message: "the directory for the new dataset already exists".to_string(),
            })),
        );
    }

    #[cfg(feature = "hugging-face")]
    #[test]
    fn test_parquet_writer_for_repository() {
        let card = b"---\nlicense: mit\n---\n# Numbers\n".to_vec();
        let files = vec![("README.md", card), ("data/old.parquet", Vec::new()), ("other/file", Vec::new())];
        let (repository, _server) = start_repository(json!({ "license": "mit" }), files, Vec::new());
        let (train, test) = (examples(2), examples(1));

        let writer = ParquetWriter::for_repository(repository.clone(), "default").unwrap();
        writer.write("train", &train).unwrap().write("test", &test).unwrap().finish().unwrap();
        assert_eq!(repository.commit(), Ok("published".to_string()));
        assert_eq!(
            repository.files().unwrap(),
            ["README.md", "data/test-00000.parquet", "data/train-00000.parquet", "other/file"],
        );

        let path = FileSystemPath::new(Arc::new(repository.clone()), "README.md");
        assert_eq!(
            String::from_utf8(path.read().unwrap()).unwrap(),
            indoc! {"
                ---
                license: mit
                configs:
                - config_name: default
                  data_files:
                  - path: data/train-*.parquet
                    split: train
                  - path: data/test-*.parquet
                    split: test
                ---
                # Numbers
            "},
        );

        for (split, examples) in [("train", train), ("test", test)] {
            let options = HuggingFaceOptions::new("default", split);
            let dataset = HuggingFaceDataset::<Example>::open(repository.clone(), options).unwrap();
            assert_eq!(collect(&dataset), examples);
        }
    }

    #[cfg(feature = "hugging-face")]
    #[test]
    fn test_parquet_writer_for_repository_invalid_configuration() {
        let (repository, _server) = start_repository(Value::Null, vec![("LICENSE", b"MIT".to_vec())], Vec::new());
        for name in ["", "data", "..", "a/b", "a[bc]", "README.md"] {
            let message = format!("`{name}` is not a valid name for a configuration");
            let error = DatasetError::InvalidArgument { message };
            assert_eq!(ParquetWriter::for_repository(repository.clone(), name).err(), Some(error));
        }

        assert_eq!(
            ParquetWriter::for_repository(repository, "LICENSE").err(),
            Some(DatasetError::InvalidArgument {
                message: "the configuration `LICENSE` would replace the file `LICENSE`".to_string(),
            }),
        );
    }

    #[test]
    fn test_parquet_writer_with_file_size() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("data");
        let train = examples(2 * BATCH_LENGTH + 1);
        let writer = ParquetWriter::new(&directory).unwrap().with_file_size(1);
        writer.write("train", &train[..]).unwrap().finish().unwrap();

        let names = ["train-00000", "train-00001", "train-00002"].map(|name| format!("{name}.parquet"));
        assert_eq!(FileSystemPath::from(&directory).list().unwrap(), names);
        let paths = names.iter().map(|name| directory.join(name));
        let dataset = ParquetDataset::<Example>::open(paths, FileOptions::new()).unwrap();
        assert_eq!(collect(&dataset), train);
    }

    #[test]
    fn test_parquet_writer_write() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("data");
        let writer = ParquetWriter::new(&directory).unwrap();
        writer.write("train", &examples(2)).unwrap().finish().unwrap();

        // Other libraries see common types.
        let file = fs::File::open(directory.join("train-00000.parquet")).unwrap();
        let file = SerializedFileReader::new(file).unwrap();
        let schema = file.metadata().file_metadata().schema_descr();
        let types = schema.columns().iter().map(|column| (column.path().string(), column.logical_type_ref()));
        let types = types.map(|(path, logical_type)| format!("{path}: {logical_type:?}")).collect::<Vec<_>>();
        assert_eq!(
            types,
            [
                "id: Some(Integer(IntType { bit_width: 64, is_signed: false }))",
                "label: Some(String)",
                "scores.list.element: None",
            ],
        );
    }

    #[test]
    fn test_parquet_writer_write_maps() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("data");
        let example = BTreeMap::from([("a".to_string(), "0".to_string()), ("b".to_string(), "1".to_string())]);
        let mut train = vec![example; BATCH_LENGTH + 1];
        let writer = ParquetWriter::new(&directory).unwrap();
        writer.write("train", &train).unwrap().finish().unwrap();

        let path = directory.join("train-00000.parquet");
        let dataset = ParquetDataset::<BTreeMap<String, String>>::open([path], FileOptions::new()).unwrap();
        assert_eq!(collect(&dataset), train);

        // A new key after the first batch would otherwise disappear from the file.
        train[BATCH_LENGTH].insert("c".to_string(), "2".to_string());
        let directory = root.path().join("other");
        let writer = ParquetWriter::new(&directory).unwrap();
        assert_eq!(
            writer.write("train", &train).err(),
            Some(DatasetError::InvalidArgument {
                message: "the columns of the split `train` changed after the first batch".to_string(),
            }),
        );

        // A missing non-nullable key also fails and discards all files.
        train[BATCH_LENGTH] = BTreeMap::from([("a".to_string(), "0".to_string())]);
        let writer = ParquetWriter::new(&directory).unwrap();
        let error = writer.write("train", &train).err().unwrap();
        assert!(matches!(
            &error,
            DatasetError::InvalidArgument { message }
                if message.starts_with("cannot write the examples of the split `train` as columns: "),
        ));
        assert_eq!(FileSystemPath::from(root.path()).list().unwrap(), ["data"]);
    }

    #[test]
    fn test_parquet_writer_write_invalid_split() {
        let root = tempfile::tempdir().unwrap();
        let train = examples(1);
        for split in ["", "a-b", "a..b", "../a", "train.x"] {
            let writer = ParquetWriter::new(root.path().join("data")).unwrap().write("train.x", &train).unwrap();
            let message = format!("`{split}` is not a valid name for another split");
            assert_eq!(writer.write(split, &train).err(), Some(DatasetError::InvalidArgument { message }));
        }
    }

    #[cfg(feature = "object-store")]
    #[test]
    fn test_parquet_writer_write_object_store() {
        // Without publications, a file becomes visible as soon as its split is complete.
        let filesystem = ObjectStoreFileSystem::new(Arc::new(InMemory::new())).unwrap();
        let directory = FileSystemPath::new(Arc::new(filesystem), "data");
        let train = examples(3);
        let writer = ParquetWriter::new(directory.clone()).unwrap().write("train", &train).unwrap();
        let dataset = ParquetDataset::<Example>::open([directory.join("train-00000.parquet")], FileOptions::new());
        assert_eq!(collect(&dataset.unwrap()), train);
        assert_eq!(writer.finish(), Ok(()));
        assert_eq!(
            ParquetWriter::new(directory).err(),
            Some(DatasetError::FileSystem(FileSystemError::Io {
                path: "data".to_string(),
                message: "the directory for the new dataset already exists".to_string(),
            })),
        );
    }

    #[test]
    fn test_parquet_writer_finish() {
        let root = tempfile::tempdir().unwrap();
        let directory = root.path().join("data");
        let writer = ParquetWriter::new(&directory).unwrap();
        assert_eq!(
            writer.finish(),
            Err(DatasetError::InvalidArgument { message: "the dataset needs at least one split".to_string() }),
        );
        assert!(!directory.exists());

        // A split can be empty if its type determines the schema.
        let writer = ParquetWriter::new(&directory).unwrap().write("empty", &[] as &[Example]).unwrap();
        assert!(!directory.exists());
        assert_eq!(writer.finish(), Ok(()));

        let path = directory.join("empty-00000.parquet");
        assert_eq!(ParquetDataset::<Example>::open([path], FileOptions::new()).unwrap().len(), 0);
    }
}
