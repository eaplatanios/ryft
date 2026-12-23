//! Compute a statistic of every example of a dataset once and keep the results in a file.
//!
//! Planning balanced batches requires the size of every example before the first step. Computing the sizes can take far
//! longer than reading them back, for example when each one requires tokenizing a document. Refer to
//! [`ExampleStatistics::load_or_compute`] for more information.

use std::num::NonZeroUsize;
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use std::thread;

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, from_slice, to_writer};

use ryft_core::{FileSystemError, FileSystemPath};

use crate::{DatasetError, IndexedDataset};

/// Start of every statistics file, up to the version of its format.
const HEADER_PREFIX: &str = r#"{"format":"ryft-example-statistics","version":"#;

/// Number of consecutive examples that a worker processes at a time.
const CHUNK_SIZE: usize = 64;

/// One statistic of type `S` for each example of an [`IndexedDataset`], such as its number of tokens or its cost.
///
/// Use it like a slice, where `statistics[index]` belongs to the example at `index`. Clones share the same values.
#[derive(Debug, PartialEq, Eq)]
pub struct ExampleStatistics<S> {
    /// Statistics in the order of the examples.
    values: Arc<[S]>,
}

impl<S> ExampleStatistics<S> {
    /// Wraps existing `values`, one per example. Use this for values that the caller already has. For example, they can
    /// come from a column of the stored data or from the statistics of the examples in a selection.
    pub fn new<V: Into<Arc<[S]>>>(values: V) -> Self {
        Self { values: values.into() }
    }

    /// Loads the statistics of `dataset` from the file at `path`. If the file does not exist yet, calls `function` on
    /// every example and creates the file along with any missing parent directories.
    ///
    /// `key` identifies everything apart from the length of the dataset that the results depend on, such as the version
    /// of the data and the name of a tokenizer. If the key or the length differs from the one in the file, all
    /// statistics are computed again and replace the file. The same happens if the file is incomplete or if its values
    /// cannot be decoded as `S`. Changing the examples or `function` without changing the key returns the old results.
    ///
    /// Up to `worker_count` threads call `function`. If this is [`None`], there is one for each available processor.
    /// Values below one count as one.
    ///
    /// Several processes can share a file on a file system with [conditional writes](FileSystemPath::compare_and_swap).
    /// If the file does not exist, each process computes the statistics and the first one to finish creates it. A local
    /// file system keeps a lock file next to it. On file systems without conditional writes, only one process should
    /// write the file.
    ///
    /// The file holds one JSON value per line. A statistic must therefore survive a round trip through JSON, which
    /// excludes non-finite floating-point numbers.
    ///
    /// ```rust
    /// # use ryft_datasets::{DatasetError, ExampleStatistics};
    /// # fn main() -> Result<(), DatasetError> {
    /// # let directory = tempfile::tempdir().unwrap();
    /// # let path = directory.path().join("lengths.jsonl");
    /// let documents = vec!["one", "two words"];
    /// let lengths = ExampleStatistics::load_or_compute(&path, "bytes", &documents, None, |text| Ok(text.len()))?;
    /// assert_eq!(*lengths, [3, 9]);
    ///
    /// // The second call reads the file, so it does not call the function.
    /// let loaded = ExampleStatistics::load_or_compute(&path, "bytes", &documents, None, |_| unreachable!())?;
    /// assert_eq!(loaded, lengths);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::Example`] with the lowest index for which reading the example or calling `function`
    /// fails. A panic counts as a failure with the source [`DatasetError::WorkerPanicked`]. Returns
    /// [`DatasetError::FileSystem`] if the file cannot be read or written, or if it starts with a different
    /// format. An empty file or a truncated prefix of the statistics header counts as an incomplete file.
    pub fn load_or_compute<P: Into<FileSystemPath>, D: ?Sized + IndexedDataset, F>(
        path: P,
        key: &str,
        dataset: &D,
        worker_count: Option<usize>,
        function: F,
    ) -> Result<Self, DatasetError>
    where
        S: Send + Serialize + DeserializeOwned,
        F: Fn(D::Example) -> Result<S, DatasetError> + Sync,
    {
        let path = path.into();
        let length = dataset.len();
        let header = format!(r#"{HEADER_PREFIX}1,"key":{},"length":{length}}}"#, Value::from(key));

        load_or_compute_file(
            &path,
            HEADER_PREFIX,
            "example statistics",
            |bytes| Self::decode(bytes, &header, length),
            || {
                let worker_count =
                    worker_count.unwrap_or_else(|| thread::available_parallelism().map_or(1, NonZeroUsize::get)).max(1);
                let values =
                    map_in_parallel(length, CHUNK_SIZE, worker_count, |index| dataset.get(index).and_then(&function))
                        .map_err(|(index, source)| DatasetError::Example { index, source: Box::new(source) })?;

                let statistics = Self::new(values);
                let bytes = statistics.encode(&header)?;
                Ok((statistics, bytes))
            },
        )
    }

    /// Returns the contents of a file with these statistics, which are the `header` followed by one line per value.
    fn encode(&self, header: &str) -> Result<Vec<u8>, DatasetError>
    where
        S: Serialize,
    {
        let mut bytes = header.as_bytes().to_vec();
        bytes.push(b'\n');
        for (index, value) in self.iter().enumerate() {
            to_writer(&mut bytes, value)
                .map_err(|error| DatasetError::Example { index, source: Box::new(DatasetError::custom(error)) })?;
            bytes.push(b'\n');
        }
        Ok(bytes)
    }

    /// Reads `length` statistics from a file. Returns [`None`] if the file has another header, is incomplete or has
    /// values of another type.
    fn decode(bytes: &[u8], header: &str, length: usize) -> Option<Self>
    where
        S: DeserializeOwned,
    {
        // Without its line break, the last value may have lost some of its digits.
        let mut lines = bytes.strip_suffix(b"\n")?.split(|byte| *byte == b'\n');
        if lines.next()? != header.as_bytes() {
            return None;
        }

        let values = lines.map(from_slice).collect::<Result<Vec<_>, _>>().ok()?;
        (values.len() == length).then(|| Self::new(values))
    }
}

impl<S> Clone for ExampleStatistics<S> {
    fn clone(&self) -> Self {
        Self { values: Arc::clone(&self.values) }
    }
}

impl<S> Deref for ExampleStatistics<S> {
    type Target = [S];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

/// Loads a result from the file at `path` with `decode`. If the file does not exist or `decode` returns [`None`], calls
/// `compute` and stores the bytes that it returns along with the result. Creates any missing parent directories.
///
/// Every version of the file starts with `prefix`. This function never replaces a file with another start and reports
/// that it does not contain `contents`.
pub(crate) fn load_or_compute_file<T>(
    path: &FileSystemPath,
    prefix: &str,
    contents: &str,
    decode: impl FnOnce(&[u8]) -> Option<T>,
    compute: impl FnOnce() -> Result<(T, Vec<u8>), DatasetError>,
) -> Result<T, DatasetError> {
    let existing = if path.exists()? { Some(path.read()?) } else { None };
    if let Some(bytes) = &existing {
        // A file that ends within the prefix can still be an incomplete version of the expected file.
        if !bytes.starts_with(&prefix.as_bytes()[..prefix.len().min(bytes.len())]) {
            return Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: path.to_string(),
                message: format!("the file does not contain {contents}"),
            }));
        }

        if let Some(result) = decode(bytes) {
            return Ok(result);
        }
    }

    // Create the directory first, so that an invalid path fails before the long computation.
    if let Some(directory) = path.parent() {
        directory.create_directory()?;
    }

    let (result, bytes) = compute()?;
    match path.compare_and_swap(existing.as_deref(), &bytes) {
        // After a conflict, the file holds the result of another process that finished first.
        Ok(()) | Err(FileSystemError::Conflict { .. }) => {}
        Err(FileSystemError::Unsupported { .. }) => path.write(&bytes)?,
        Err(error) => return Err(error.into()),
    }

    Ok(result)
}

/// Maps `function` over the integers below `length` and returns the results in order. Up to `worker_count` threads
/// process `chunk_size` consecutive integers at a time.
///
/// Returns the smallest integer for which `function` fails or panics along with the error.
pub(crate) fn map_in_parallel<T: Send, F: Fn(usize) -> Result<T, DatasetError> + Sync>(
    length: usize,
    chunk_size: usize,
    worker_count: usize,
    function: F,
) -> Result<Vec<T>, (usize, DatasetError)> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| (0, DatasetError::custom(error)))?;
    values.resize_with(length, || None);

    let worker_count = worker_count.min(length.div_ceil(chunk_size));
    let chunks = Mutex::new(values.chunks_mut(chunk_size).enumerate());
    let failure = Mutex::new(None::<(usize, DatasetError)>);
    thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                // Workers take the chunks in order and finish the ones that they took. After a failure, every earlier
                // chunk is therefore processed as well, which makes the reported index deterministic.
                while failure.lock().unwrap().is_none() {
                    let Some((chunk_index, chunk)) = chunks.lock().unwrap().next() else { break };
                    for (index, value) in (chunk_index * chunk_size..).zip(chunk) {
                        // A panic makes the whole computation fail, so nothing observes a partial result.
                        let result = catch_unwind(AssertUnwindSafe(|| function(index)))
                            .unwrap_or_else(|payload| Err(DatasetError::from_worker_panic(payload)));
                        match result {
                            Ok(result) => *value = Some(result),
                            Err(error) => {
                                let mut failure = failure.lock().unwrap();
                                if failure.as_ref().is_none_or(|(other, _)| index < *other) {
                                    *failure = Some((index, error));
                                }
                                break;
                            }
                        }
                    }
                }
            });
        }
    });

    match failure.into_inner().unwrap() {
        Some(failure) => Err(failure),
        None => {
            // Without a failure, the workers processed every integer.
            Ok(values.into_iter().map(Option::unwrap).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::ops::Range;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::{
        DirectoryEntry, FileSystem, FileWriter, ListingMode, LocalFileSystem, StorageLocation, TransferContext,
    };

    use crate::Dataset;

    use super::*;

    #[test]
    fn test_example_statistics_new() {
        let statistics = ExampleStatistics::new(vec![3, 5]);
        assert_eq!(statistics[1], 5);
        assert_eq!(statistics.len(), 2);
        assert_eq!(statistics.iter().sum::<i32>(), 8);
    }

    #[test]
    fn test_example_statistics_load_or_compute() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("statistics").join("lengths.jsonl");
        let call_count = AtomicUsize::new(0);
        let count_bytes = |document: &str| {
            call_count.fetch_add(1, Ordering::Relaxed);
            Ok(document.len())
        };

        // The first call creates the missing directory and the file. The second one only reads the file.
        let documents = vec!["one", "two words"];
        let lengths = ExampleStatistics::load_or_compute(&path, "bytes \"1\"", &documents, None, count_bytes).unwrap();
        assert_eq!(*lengths, [3, 9]);
        assert_eq!(call_count.load(Ordering::Relaxed), 2);
        let contents = indoc! {r#"
            {"format":"ryft-example-statistics","version":1,"key":"bytes \"1\"","length":2}
            3
            9
        "#};
        assert_eq!(fs::read_to_string(&path).unwrap(), contents);
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "bytes \"1\"", &documents, None, count_bytes),
            Ok(lengths),
        );
        assert_eq!(call_count.load(Ordering::Relaxed), 2);

        // Changing the key or the length replaces the file.
        ExampleStatistics::load_or_compute(&path, "bytes 2", &documents, Some(0), count_bytes).unwrap();
        assert_eq!(call_count.load(Ordering::Relaxed), 4);
        let documents = vec!["one", "two words", "three"];
        let lengths = ExampleStatistics::load_or_compute(&path, "bytes 2", &documents, None, count_bytes).unwrap();
        assert_eq!(*lengths, [3, 9, 5]);
        assert_eq!(call_count.load(Ordering::Relaxed), 7);
        assert_eq!(ExampleStatistics::load_or_compute(&path, "bytes 2", &documents, None, count_bytes), Ok(lengths));
        assert_eq!(call_count.load(Ordering::Relaxed), 7);

        // An empty dataset has a file without values.
        let path = directory.path().join("empty.jsonl");
        for _ in 0..2 {
            let lengths = ExampleStatistics::load_or_compute(&path, "bytes", &Vec::new(), None, count_bytes).unwrap();
            assert!(lengths.is_empty());
        }
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "{\"format\":\"ryft-example-statistics\",\"version\":1,\"key\":\"bytes\",\"length\":0}\n",
        );
    }

    #[test]
    fn test_example_statistics_load_or_compute_incomplete_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("lengths.jsonl");
        let documents = vec!["a".repeat(12), "a".repeat(345)];
        let lengths =
            ExampleStatistics::load_or_compute(&path, "bytes", &documents, None, |text| Ok(text.len())).unwrap();

        // Cut the file at every byte, including within the header and within the last number.
        let contents = fs::read(&path).unwrap();
        for length in 0..contents.len() {
            fs::write(&path, &contents[..length]).unwrap();
            assert_eq!(
                ExampleStatistics::load_or_compute(&path, "bytes", &documents, None, |text| Ok(text.len())),
                Ok(lengths.clone()),
            );
            assert_eq!(fs::read(&path).unwrap(), contents);
        }

        // Values of another type do not match the requested statistics either.
        let names =
            ExampleStatistics::load_or_compute(&path, "bytes", &documents, None, |text| Ok(text.len().to_string()));
        assert_eq!(names, Ok(ExampleStatistics::new(["12".to_string(), "345".to_string()])));
    }

    #[test]
    fn test_example_statistics_load_or_compute_unrelated_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("documents.jsonl");
        fs::write(&path, "\"one\"\n").unwrap();
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "bytes", &vec!["one"], None, |document| Ok(document.len())),
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile {
                path: path.display().to_string(),
                message: "the file does not contain example statistics".to_string(),
            })),
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "\"one\"\n");
    }

    #[test]
    fn test_example_statistics_load_or_compute_failures() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("statistics.jsonl");
        let error = DatasetError::InvalidArgument { message: "unexpected example".to_string() };

        // Several chunks contain a failure, but only the first failure counts. It can come from the dataset, from the
        // function or from a panic.
        let examples = (0..10 * CHUNK_SIZE).collect::<Vec<_>>();
        let dataset = (&examples).map(|example| if example >= 200 { Err(error.clone()) } else { Ok(example) });
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "key", &dataset, None, Ok),
            Err(DatasetError::Example { index: 200, source: Box::new(error.clone()) }),
        );
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "key", &dataset, None, |example| {
                if example % 100 == 99 { Err(error.clone()) } else { Ok(example) }
            }),
            Err(DatasetError::Example { index: 99, source: Box::new(error.clone()) }),
        );
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "key", &dataset, None, |example| {
                assert!(example < 70, "large example");
                Ok(example)
            }),
            Err(DatasetError::Example {
                index: 70,
                source: Box::new(DatasetError::WorkerPanicked { message: "large example".to_string() }),
            }),
        );
        assert!(!path.exists());

        // The same number of examples succeeds without failures and keeps their order.
        assert_eq!(
            ExampleStatistics::load_or_compute(&path, "key", &examples, None, Ok),
            Ok(ExampleStatistics::new(examples.clone())),
        );
    }

    #[test]
    fn test_example_statistics_load_or_compute_without_conditional_writes() {
        /// Local file system whose conditional writes fail with the given error.
        #[derive(Debug)]
        struct TestFileSystem(FileSystemError);

        impl FileSystem for TestFileSystem {
            fn supports_atomic_renames(&self) -> bool {
                LocalFileSystem::default().supports_atomic_renames()
            }

            fn storage_location(&self, path: &Path) -> Result<StorageLocation, FileSystemError> {
                LocalFileSystem::default().storage_location(path)
            }

            fn exists(&self, path: &Path) -> Result<bool, FileSystemError> {
                LocalFileSystem::default().exists(path)
            }

            fn is_directory(&self, path: &Path) -> Result<bool, FileSystemError> {
                LocalFileSystem::default().is_directory(path)
            }

            fn list(&self, path: &Path, mode: ListingMode) -> Result<Vec<DirectoryEntry>, FileSystemError> {
                LocalFileSystem::default().list(path, mode)
            }

            fn create_directory(&self, path: &Path) -> Result<(), FileSystemError> {
                LocalFileSystem::default().create_directory(path)
            }

            fn remove(&self, path: &Path) -> Result<(), FileSystemError> {
                LocalFileSystem::default().remove(path)
            }

            fn rename(&self, from: &Path, to: &Path) -> Result<(), FileSystemError> {
                LocalFileSystem::default().rename(from, to)
            }

            fn read(&self, path: &Path) -> Result<Vec<u8>, FileSystemError> {
                LocalFileSystem::default().read(path)
            }

            fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Vec<u8>, FileSystemError> {
                LocalFileSystem::default().read_range(path, range)
            }

            fn size(&self, path: &Path) -> Result<u64, FileSystemError> {
                LocalFileSystem::default().size(path)
            }

            fn write(&self, path: &Path, bytes: &[u8], context: &TransferContext) -> Result<(), FileSystemError> {
                LocalFileSystem::default().write(path, bytes, context)
            }

            fn compare_and_swap(
                &self,
                path: &Path,
                expected: Option<&[u8]>,
                replacement: &[u8],
            ) -> Result<(), FileSystemError> {
                let _ = (path, expected, replacement);
                Err(self.0.clone())
            }

            fn writer(&self, path: &Path, context: &TransferContext) -> Result<Box<dyn FileWriter>, FileSystemError> {
                LocalFileSystem::default().writer(path, context)
            }
        }

        let directory = tempdir().unwrap();
        let documents = vec!["one", "two words"];

        // Fall back to an ordinary write if the file system does not support conditional writes.
        let file = directory.path().join("unsupported.jsonl");
        let error = FileSystemError::Unsupported { path: String::new(), message: String::new() };
        let path = FileSystemPath::new(Arc::new(TestFileSystem(error)), &file);
        let lengths =
            ExampleStatistics::load_or_compute(path, "bytes", &documents, None, |text| Ok(text.len())).unwrap();
        assert_eq!(*lengths, [3, 9]);
        assert_eq!(
            ExampleStatistics::load_or_compute(&file, "bytes", &documents, None, |_| unreachable!()),
            Ok(lengths.clone()),
        );

        // Leave the file alone if another process created it first.
        let file = directory.path().join("conflict.jsonl");
        let error = FileSystemError::Conflict { path: String::new() };
        let path = FileSystemPath::new(Arc::new(TestFileSystem(error)), &file);
        assert_eq!(
            ExampleStatistics::load_or_compute(path, "bytes", &documents, None, |text| Ok(text.len())),
            Ok(lengths),
        );
        assert!(!file.exists());

        // Report every other failure.
        let path = FileSystemPath::new(Arc::new(TestFileSystem(FileSystemError::Canceled)), &file);
        assert_eq!(
            ExampleStatistics::load_or_compute(path, "bytes", &documents, None, |text| Ok(text.len())),
            Err(DatasetError::FileSystem(FileSystemError::Canceled)),
        );
    }

    #[test]
    fn test_example_statistics_clone() {
        // The statistics can share the values even when they do not implement `Clone`.
        let statistics = ExampleStatistics::new([AtomicUsize::new(3)]);
        let other = statistics.clone();
        assert!(Arc::ptr_eq(&statistics.values, &other.values));
    }
}
