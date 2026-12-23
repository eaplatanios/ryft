//! Stream JSON Lines examples from gzip and Zstandard files, with a position for each line.

use std::io::{self, BufRead, BufReader, Error as IoError};
use std::marker::PhantomData;

use flate2::bufread::MultiGzDecoder;
use serde::de::DeserializeOwned;
use zstd::Decoder;
use zstd::zstd_safe::{FrameHeaderStatus, get_frame_header};

use ryft_core::{FileSystemError, FileSystemPath};

use crate::files::json::{decode_line, is_blank};
use crate::files::{DEFAULT_WORKER_COUNT, DataFile};
use crate::{Dataset, DatasetError, DatasetIterator};

/// Number of compressed bytes to read at once.
const READ_SIZE: usize = 1 << 20;

/// First bytes of every gzip file.
const GZIP_PREFIX: &[u8] = &[0x1f, 0x8b];

/// Base-2 logarithm of the largest window supported by the Zstandard decoder. Some published datasets require windows
/// larger than the default of 128 MiB.
const ZSTANDARD_WINDOW_LOG: u32 = if usize::BITS == 32 { 30 } else { 31 };

/// Examples of type `T` in JSON Lines files that are compressed with gzip or Zstandard. Each file is one shard.
///
/// Compressed files provide no random access, so this is not an [`IndexedDataset`](crate::IndexedDataset). Train on it
/// with a [`StreamLoader`](crate::StreamLoader), which needs at least one file for each row of a batch. A position is a
/// line number. Continuing from it decompresses the file from its start, but does not decode the earlier examples.
///
/// The contents of a file determine its compression, and its name does not matter. As in a
/// [`JsonLinesDataset`](crate::JsonLinesDataset), blank lines are not examples and the last line does not need a line
/// break.
///
/// ```rust
/// # use std::fs::File;
/// # use std::io::Write;
/// # use flate2::Compression;
/// # use flate2::write::GzEncoder;
/// # use tempfile::tempdir;
/// # use ryft_datasets::{CompressedJsonLinesDataset, Dataset};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let directory = tempdir()?;
/// # let paths = ["0.jsonl.gz", "1.jsonl.gz"].map(|name| directory.path().join(name));
/// # for (path, lines) in paths.iter().zip(["1\n2\n", "3\n4\n"]) {
/// #     let mut encoder = GzEncoder::new(File::create(path)?, Compression::default());
/// #     encoder.write_all(lines.as_bytes())?;
/// #     encoder.finish()?;
/// # }
/// // The files contain the lines `1`, `2` and `3`, `4`.
/// let numbers = CompressedJsonLinesDataset::<u32>::open(&paths)?;
/// assert_eq!(numbers.shard_count(), 2);
/// assert_eq!(numbers.iterate(1, None)?.collect::<Result<Vec<_>, _>>()?, [3, 4]);
/// # Ok(())
/// # }
/// ```
pub struct CompressedJsonLinesDataset<T> {
    /// File of each shard.
    files: Vec<DataFile>,

    /// The examples are only decoded when they are read.
    marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> CompressedJsonLinesDataset<T> {
    /// Opens the files at `paths` as the shards of one dataset. This checks that they exist but does not read them.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `paths` is empty and [`DatasetError::FileSystem`] if a file is
    /// missing or inaccessible.
    pub fn open<P: Into<FileSystemPath>, I: IntoIterator<Item = P>>(paths: I) -> Result<Self, DatasetError> {
        let paths = paths.into_iter().map(Into::into).collect::<Vec<_>>();
        if paths.is_empty() {
            return Err(DatasetError::InvalidArgument {
                message: "a compressed JSON Lines dataset needs at least one file".to_string(),
            });
        }

        let files = DataFile::open(paths, DEFAULT_WORKER_COUNT)?;
        Ok(Self { files, marker: PhantomData })
    }
}

impl<T: Send + DeserializeOwned> Dataset for CompressedJsonLinesDataset<T> {
    type Example = T;
    type Position = u64;
    type Iterator<'o>
        = CompressedJsonLinesIterator<'o, T>
    where
        Self: 'o;

    fn shard_count(&self) -> usize {
        self.files.len()
    }

    fn iterate(&self, shard: usize, position: Option<u64>) -> Result<Self::Iterator<'_>, DatasetError> {
        let file = self.files.get(shard).ok_or_else(|| DatasetError::InvalidArgument {
            message: format!("shard {shard} is out of bounds for a dataset with {} shards", self.files.len()),
        })?;

        let mut reader = decompress(file)?;
        let position = position.unwrap_or(0);
        for line_count in 0..position {
            if reader.skip_until(b'\n').map_err(|error| read_error(file, error))? == 0 {
                return Err(DatasetError::InvalidArgument {
                    message: format!("position {position} is out of bounds for a file with {line_count} lines"),
                });
            }
        }

        Ok(CompressedJsonLinesIterator { file, reader, position, line: Vec::new(), marker: PhantomData })
    }
}

/// Iterator over the examples in one file of a [`CompressedJsonLinesDataset`]. Its positions are the numbers of lines
/// before the next example.
///
/// The iterator moves past a line that is not a valid example. It ends after an error from reading or decompressing the
/// file, because nothing after that can be read.
pub struct CompressedJsonLinesIterator<'o, T> {
    /// File that contains the examples.
    file: &'o DataFile,

    /// Reader of the decompressed file.
    reader: Box<dyn BufRead + Send>,

    /// Number of lines that have been read, including blank ones.
    position: u64,

    /// Buffer for the current line.
    line: Vec<u8>,

    /// The examples are only decoded when they are read.
    marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> Iterator for CompressedJsonLinesIterator<'_, T> {
    type Item = Result<T, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.line.clear();
            match self.reader.read_until(b'\n', &mut self.line) {
                Ok(0) => return None,
                Ok(_) => self.position += 1,
                Err(error) => {
                    self.reader = Box::new(io::empty());
                    return Some(Err(read_error(self.file, error)));
                }
            }

            let line = self.line.strip_suffix(b"\n").unwrap_or(&self.line);
            if !is_blank(line) {
                let example = decode_line(line)
                    .map_err(|message| self.file.error(format!("cannot decode line {}: {message}", self.position)));
                return Some(example);
            }
        }
    }
}

impl<T: DeserializeOwned> DatasetIterator for CompressedJsonLinesIterator<'_, T> {
    type Example = T;
    type Position = u64;

    fn position(&self) -> u64 {
        self.position
    }
}

/// Opens `file` and returns a reader of its decompressed contents.
fn decompress(file: &DataFile) -> Result<Box<dyn BufRead + Send>, DatasetError> {
    let mut reader = BufReader::with_capacity(READ_SIZE, file.path.reader()?);
    let prefix = reader.fill_buf().map_err(|error| read_error(file, error))?;
    if prefix.starts_with(GZIP_PREFIX) {
        // Some tools compress parts of a file separately and concatenate the results.
        Ok(Box::new(BufReader::new(MultiGzDecoder::new(reader))))
    } else if matches!(get_frame_header(prefix), Ok(FrameHeaderStatus::Complete(_))) {
        let mut decoder = Decoder::with_buffer(reader).map_err(|error| read_error(file, error))?;
        decoder.window_log_max(ZSTANDARD_WINDOW_LOG).map_err(|error| read_error(file, error))?;
        Ok(Box::new(BufReader::new(decoder)))
    } else {
        Err(file.error("the file is not compressed with gzip or Zstandard"))
    }
}

/// Returns the error for a failure to read or decompress `file`.
fn read_error(file: &DataFile, error: IoError) -> DatasetError {
    FileSystemError::from_io_error(&file.path, error).into()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::Path;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use pretty_assertions::assert_eq;
    use tempfile::tempdir;
    use zstd::zstd_safe::MAGIC_SKIPPABLE_START;
    use zstd::{Encoder, encode_all};

    use super::*;

    /// Returns `contents` compressed with gzip.
    fn gzip(contents: &str) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(contents.as_bytes()).unwrap();
        encoder.finish().unwrap()
    }

    /// Returns `contents` compressed with Zstandard.
    fn zstandard(contents: &str) -> Vec<u8> {
        encode_all(contents.as_bytes(), 0).unwrap()
    }

    /// Writes a file with the given `bytes` and returns a dataset with this file as its only shard.
    fn dataset(directory: &Path, bytes: &[u8]) -> CompressedJsonLinesDataset<u32> {
        let path = directory.join("examples");
        fs::write(&path, bytes).unwrap();
        CompressedJsonLinesDataset::open([path]).unwrap()
    }

    #[test]
    fn test_compressed_json_lines_dataset_open() {
        // The names of the files do not matter. Each compressed part of a file continues the previous one.
        let directory = tempdir().unwrap();
        let paths = ["0", "1.json", "2.gz"].map(|name| directory.path().join(name));
        fs::write(&paths[0], [gzip("1\n2"), gzip("3\n4\n")].concat()).unwrap();

        // A Zstandard stream can start with a skippable frame.
        let prefix = [MAGIC_SKIPPABLE_START.to_le_bytes(), [0; 4]].concat();
        fs::write(&paths[1], [prefix, zstandard("5\n6"), zstandard("7\n8")].concat()).unwrap();
        fs::write(&paths[2], gzip("")).unwrap();

        let dataset = CompressedJsonLinesDataset::<u32>::open(&paths).unwrap();
        assert_eq!(dataset.shard_count(), 3);
        let shards =
            [0, 1, 2].map(|shard| dataset.iterate(shard, None).unwrap().collect::<Result<Vec<_>, _>>().unwrap());
        assert_eq!(shards, [vec![1, 23, 4], vec![5, 67, 8], vec![]]);

        assert_eq!(
            dataset.iterate(3, None).err(),
            Some(DatasetError::InvalidArgument {
                message: "shard 3 is out of bounds for a dataset with 3 shards".to_string(),
            }),
        );

        assert_eq!(
            CompressedJsonLinesDataset::<u32>::open([""; 0]).err(),
            Some(DatasetError::InvalidArgument {
                message: "a compressed JSON Lines dataset needs at least one file".to_string(),
            }),
        );

        let missing = directory.path().join("missing");
        assert!(matches!(
            CompressedJsonLinesDataset::<u32>::open([&missing]),
            Err(DatasetError::FileSystem(FileSystemError::Io { path, .. })) if path == missing.display().to_string(),
        ));
    }

    #[test]
    fn test_compressed_json_lines_dataset_iterate() {
        // Continue from every position, including those before blank lines and the one after the last line.
        let directory = tempdir().unwrap();
        let contents = "1\n\n \r\n2\r\nx\n3\n\n";
        for bytes in [gzip(contents), zstandard(contents)] {
            let dataset = dataset(directory.path(), &bytes);
            let mut iterator = dataset.iterate(0, None).unwrap();
            let expected = iterator.by_ref().collect::<Vec<_>>();
            assert_eq!(iterator.position(), 7);
            let error = dataset.files[0].error("cannot decode line 5: expected value at column 1");
            assert_eq!(expected, [Ok(1), Ok(2), Err(error), Ok(3)]);

            for (position, index) in [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (5, 3), (6, 4), (7, 4)] {
                let iterator = dataset.iterate(0, Some(position)).unwrap();
                assert_eq!(iterator.position(), position);
                assert_eq!(iterator.collect::<Vec<_>>(), expected[index..]);
            }

            assert_eq!(
                dataset.iterate(0, Some(8)).err(),
                Some(DatasetError::InvalidArgument {
                    message: "position 8 is out of bounds for a file with 7 lines".to_string(),
                }),
            );
        }
    }

    #[test]
    fn test_compressed_json_lines_dataset_iterate_invalid_files() {
        let directory = tempdir().unwrap();
        for bytes in [b"1\n2\n".as_slice(), b""] {
            let dataset = dataset(directory.path(), bytes);
            assert_eq!(
                dataset.iterate(0, None).err(),
                Some(dataset.files[0].error("the file is not compressed with gzip or Zstandard")),
            );
        }

        // A file that ends early returns an error instead of looking like a shorter one.
        let contents = (0..100_000).map(|number| format!("{number}\n")).collect::<String>();
        for bytes in [gzip(&contents), zstandard(&contents)] {
            let dataset = dataset(directory.path(), &bytes[..bytes.len() / 2]);
            let mut iterator = dataset.iterate(0, None).unwrap();
            let error = iterator.by_ref().find_map(Result::err).unwrap();
            assert!(matches!(
                error,
                DatasetError::FileSystem(FileSystemError::Io { path, .. }) if path == dataset.files[0].path.to_string(),
            ));
            assert_eq!(iterator.next(), None);
        }
    }

    #[test]
    fn test_compressed_json_lines_dataset_iterate_large_window() {
        let mut encoder = Encoder::new(Vec::new(), 1).unwrap();
        encoder.window_log(28).unwrap();
        encoder.write_all(b"1\n2\n").unwrap();

        let directory = tempdir().unwrap();
        let dataset = dataset(directory.path(), &encoder.finish().unwrap());
        assert_eq!(dataset.iterate(0, None).unwrap().collect::<Result<Vec<_>, _>>(), Ok(vec![1, 2]));
    }
}
