//! Index uncompressed JSON Lines files by byte range and decode individual examples on demand.

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;
use std::{mem, slice};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::from_slice;

use ryft_core::FileSystemPath;

use crate::files::{Block, BlockReader, DataFile, FileFormat, FileOptions};
use crate::statistics::map_in_parallel;
use crate::{Dataset, DatasetError, IndexedDataset, IndexedIterator};

/// Size of the parts of a file that different threads search for lines.
const SEGMENT_SIZE: u64 = 64 << 20;

/// Largest number of bytes to read at once while searching for lines.
const READ_SIZE: u64 = 4 << 20;

/// Largest number of bytes to read at once after the end of a segment, to find the end of its last line.
const TAIL_READ_SIZE: u64 = 64 << 10;

/// Examples of type `T` in JSON Lines files, with one JSON value per line.
///
/// Blank lines are not examples, and the last line does not need a line break. The files must be uncompressed. See the
/// [module documentation](crate::files) for an example and for more information on blocks and index files.
pub struct JsonLinesDataset<T> {
    /// Reader of the files.
    reader: BlockReader<JsonLines>,

    /// The examples are only decoded when they are read.
    marker: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned> JsonLinesDataset<T> {
    /// Opens the files at `paths` as one dataset. Its examples have the order of the files and of the lines within
    /// them.
    ///
    /// This function reads the files to find their lines, unless `options` name an
    /// [index file](FileOptions::with_index_path) that already has them. It does not decode any example. Reading an
    /// example that is not a valid `T` returns an error that names the file and the line.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::FileSystem`] if a file cannot be read.
    pub fn open<P: Into<FileSystemPath>, I: IntoIterator<Item = P>>(
        paths: I,
        options: FileOptions,
    ) -> Result<Self, DatasetError> {
        let paths = paths.into_iter().map(Into::into).collect();
        Ok(Self { reader: BlockReader::open(JsonLines, paths, options)?, marker: PhantomData })
    }

    /// Returns the number of examples in each [block](crate::files#blocks).
    pub fn block_lengths(&self) -> Arc<[usize]> {
        self.reader.block_lengths()
    }
}

impl<T: Send + DeserializeOwned> Dataset for JsonLinesDataset<T> {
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

impl<T: Send + DeserializeOwned> IndexedDataset for JsonLinesDataset<T> {
    fn len(&self) -> usize {
        self.reader.len()
    }

    fn get(&self, index: usize) -> Result<T, DatasetError> {
        self.reader.get(index)
    }
}

/// Format of the files of a [`JsonLinesDataset`].
struct JsonLines;

impl FileFormat for JsonLines {
    type Location = LineRange;
    type Contents = Lines;

    fn description(&self) -> String {
        "json-lines".to_string()
    }

    fn find_blocks(&self, files: &[DataFile], options: &FileOptions) -> Result<Vec<Block<LineRange>>, DatasetError> {
        let segments = files
            .iter()
            .enumerate()
            .flat_map(|(index, file)| {
                let starts = (0..file.size).step_by(SEGMENT_SIZE as usize);
                starts.map(move |start| (index, start..file.size.min(start.saturating_add(SEGMENT_SIZE))))
            })
            .collect::<Vec<_>>();

        let results = map_in_parallel(segments.len(), 1, options.worker_count, |index| {
            let (file, segment) = &segments[index];
            find_lines(*file, &files[*file], segment.clone(), options.block_size)
        })
        .map_err(|(_, error)| error)?;

        // The line numbers count from the start of a segment until the earlier segments of the file are known.
        let mut blocks = Vec::new();
        let mut first_line = 0;
        for ((_, segment), (segment_blocks, line_count)) in segments.iter().zip(results) {
            if segment.start == 0 {
                first_line = 0;
            }
            blocks.extend(segment_blocks.into_iter().map(|mut block| {
                block.location.first_line += first_line;
                block
            }));
            first_line += line_count;
        }

        Ok(blocks)
    }

    fn load(&self, file: &DataFile, block: &Block<LineRange>) -> Result<(Lines, usize), DatasetError> {
        let range = block.location.start..block.location.end;
        let bytes = file.read_ranges(slice::from_ref(&range))?;
        if block.length > bytes.len() || block.location.first_line as u64 > range.start {
            return Err(file.error("the file has changed since it was indexed"));
        }

        let mut start = 0;
        let mut ranges = Vec::with_capacity(block.length);
        for line in bytes.split(|byte| *byte == b'\n') {
            if !is_blank(line) {
                ranges.push(start..start + line.len());
            }
            start += line.len() + 1;
        }

        if ranges.len() != block.length {
            return Err(file.error("the file has changed since it was indexed"));
        }

        let size = bytes.len() + size_of_val(ranges.as_slice());
        Ok((Lines { bytes, ranges }, size))
    }

    fn decode<T: DeserializeOwned>(contents: &Lines, position: usize) -> Result<T, String> {
        decode_line(&contents.bytes[contents.ranges[position].clone()])
    }

    fn describe(contents: &Lines, block: &Block<LineRange>, position: usize, row: usize) -> String {
        let _ = row;
        let earlier = &contents.bytes[..contents.ranges[position].start];
        let line = block.location.first_line + earlier.iter().filter(|byte| **byte == b'\n').count();
        format!("line {}", line + 1)
    }
}

/// Location of consecutive lines in a file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LineRange {
    /// Offset of the first line.
    start: u64,

    /// Offset after the last line.
    end: u64,

    /// Number of lines before the first line, including blank ones.
    first_line: usize,
}

/// Lines of a block.
struct Lines {
    /// Bytes of all lines, including blank ones and line breaks.
    bytes: Vec<u8>,

    /// Range of each line that is not blank.
    ranges: Vec<Range<usize>>,
}

/// Divides the lines that start within `segment` into blocks. Also returns their number, including blank lines. The
/// line numbers of the blocks count from the first of these lines.
fn find_lines(
    file_index: usize,
    file: &DataFile,
    segment: Range<u64>,
    block_size: u64,
) -> Result<(Vec<Block<LineRange>>, usize), DatasetError> {
    let empty_block = |start, first_line| Block {
        file: file_index,
        length: 0,
        location: LineRange { start, end: start, first_line },
    };

    let mut blocks = Vec::new();
    let mut block = empty_block(segment.start, 0);
    let mut line_count = 0;
    let mut is_line_blank = true;

    // Skip the end of a line that starts in an earlier segment. If the byte before this segment is a line break, there
    // is no such line.
    let mut is_skipping = segment.start > 0;
    let mut offset = segment.start.saturating_sub(1);
    let mut buffer = Vec::new();
    'segment: while offset < file.size && !(is_skipping && offset >= segment.end) {
        let read_size = if offset < segment.end { READ_SIZE.min(segment.end - offset) } else { TAIL_READ_SIZE };
        buffer.resize(read_size.min(file.size - offset) as usize, 0);
        file.path.read_range_into(offset, &mut buffer)?;

        for line in buffer.split_inclusive(|byte| *byte == b'\n') {
            offset += line.len() as u64;
            is_line_blank &= is_blank(line);
            if !line.ends_with(b"\n") && offset < file.size {
                // The next read continues this line.
                break;
            }

            if is_skipping {
                block = empty_block(offset, 0);
                is_skipping = false;
            } else {
                line_count += 1;
                if !is_line_blank {
                    block.length += 1;
                    block.location.end = offset;
                    if offset - block.location.start >= block_size {
                        blocks.push(mem::replace(&mut block, empty_block(offset, line_count)));
                    }
                }
            }

            if offset >= segment.end {
                break 'segment;
            }
            is_line_blank = true;
        }
    }

    if block.length > 0 {
        blocks.push(block);
    }

    Ok((blocks, line_count))
}

/// Decodes the example in `line`. Returns the reason if this fails.
pub(super) fn decode_line<T: DeserializeOwned>(line: &[u8]) -> Result<T, String> {
    // The parser counts lines within the value, which has only one.
    from_slice(line).map_err(|error| error.to_string().replace(" at line 1 column ", " at column "))
}

/// Returns `true` if `line` contains only whitespace, as defined by JSON.
pub(super) fn is_blank(line: &[u8]) -> bool {
    line.iter().all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
}

#[cfg(test)]
mod tests {
    use std::{fs, thread};

    use pretty_assertions::assert_eq;
    use tempfile::tempdir;

    use ryft_core::FileSystemError;

    use crate::files::tests::{RequestCounter, collect};

    use super::*;

    #[test]
    fn test_json_lines_dataset_open() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Message {
            role: String,
            #[serde(default)]
            tokens: Vec<u32>,
        }

        // The first file has blank lines, Windows line breaks and an unknown field. The last one ends without a line
        // break.
        let directory = tempdir().unwrap();
        let paths = ["a", "b", "c", "d"].map(|name| directory.path().join(name));
        fs::write(&paths[0], "\n{\"role\": \"user\", \"tokens\": [1, 2]}\r\n \t\n{\"role\": \"tool\", \"id\": 3}\n\n")
            .unwrap();
        fs::write(&paths[1], "").unwrap();
        fs::write(&paths[2], " \n\n").unwrap();
        fs::write(&paths[3], "{\"role\": \"ü\\n\"}").unwrap();

        // The blocks do not affect the examples.
        for block_size in [0, 1, 40, 1000] {
            let options = FileOptions::new().with_block_size(block_size);
            let dataset = JsonLinesDataset::<Message>::open(&paths, options).unwrap();
            assert_eq!(dataset.len(), 3);
            assert_eq!(
                collect(&dataset),
                [
                    Message { role: "user".to_string(), tokens: vec![1, 2] },
                    Message { role: "tool".to_string(), tokens: vec![] },
                    Message { role: "ü\n".to_string(), tokens: vec![] },
                ],
            );
        }

        assert!(JsonLinesDataset::<Message>::open([&paths[1]], FileOptions::new()).unwrap().is_empty());
        assert!(JsonLinesDataset::<Message>::open([""; 0], FileOptions::new()).unwrap().is_empty());
        assert!(matches!(
            JsonLinesDataset::<Message>::open([directory.path().join("e")], FileOptions::new()),
            Err(DatasetError::FileSystem(FileSystemError::Io { .. })),
        ));
    }

    #[test]
    fn test_json_lines_dataset_block_lengths() {
        // Every line has 10 bytes including its line break.
        let directory = tempdir().unwrap();
        let paths = ["a", "b"].map(|name| directory.path().join(name));
        fs::write(&paths[0], "123456789\n".repeat(5)).unwrap();
        fs::write(&paths[1], "123456789\n".repeat(2)).unwrap();

        for (block_size, lengths) in [(0, vec![1; 7]), (10, vec![1; 7]), (11, vec![2, 2, 1, 2]), (100, vec![5, 2])] {
            let options = FileOptions::new().with_block_size(block_size);
            assert_eq!(*JsonLinesDataset::<u32>::open(&paths, options).unwrap().block_lengths(), lengths);
        }
    }

    #[test]
    fn test_json_lines_dataset_get() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        fs::write(&path, "1\n\n2\n\"three\"\n\n[4\n5\n").unwrap();

        let invalid = |message: &str| {
            let (path, message) = (path.display().to_string(), message.to_string());
            Err(DatasetError::FileSystem(FileSystemError::InvalidFile { path, message }))
        };

        // The line numbers include blank lines and do not depend on the blocks.
        for block_size in [0, 3, 1000] {
            let options = FileOptions::new().with_block_size(block_size);
            let dataset = JsonLinesDataset::<u32>::open([&path], options).unwrap();
            assert_eq!(dataset.len(), 5);
            assert_eq!(dataset.get(1), Ok(2));

            let message = "cannot decode line 4: invalid type: string \"three\", expected u32 at column 7";
            assert_eq!(dataset.get(2), invalid(message));
            assert_eq!(
                dataset.get(3),
                invalid("cannot decode line 6: invalid type: sequence, expected u32 at column 0"),
            );
            assert_eq!(dataset.get(4), Ok(5));
            assert!(matches!(
                dataset.get(5),
                Err(DatasetError::InvalidArgument { message })
                    if message == "example index 5 is out of bounds for a dataset of length 5",
            ));
        }

        // A changed file cannot return other examples unnoticed.
        let dataset = JsonLinesDataset::<u32>::open([&path], FileOptions::new()).unwrap();
        fs::write(&path, "1\n\n2\n\"three\"\n\n\n\n\n5\n").unwrap();
        assert_eq!(dataset.get(0), invalid("the file has changed since it was indexed"));
    }

    #[test]
    fn test_json_lines_dataset_get_requests() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        fs::write(&path, "123456789\n".repeat(100)).unwrap();

        let counter = RequestCounter::default();
        let options = FileOptions::new().with_block_size(100).with_worker_count(0);
        let dataset = JsonLinesDataset::<u32>::open([counter.path(&path)], options).unwrap();
        assert_eq!(counter.take(), (1, 1000));

        // Each block is read once, even if several threads ask for its examples.
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert_eq!(dataset.get(42), Ok(123456789)));
            }
        });
        assert_eq!(counter.take(), (1, 100));
        assert_eq!(collect(&dataset).len(), 100);
        assert_eq!(counter.take().0, 9);
    }

    #[test]
    fn test_find_lines() {
        // Compare every pair of a segment and a block size with a search of the whole text.
        let text = "ab\n\nc\n  \n\ndefghi\n\nj";
        let directory = tempdir().unwrap();
        let path = directory.path().join("examples.jsonl");
        fs::write(&path, text).unwrap();
        let file = DataFile { path: path.into(), size: text.len() as u64 };

        let mut start = 0;
        let mut lines = Vec::new();
        for line in text.split_inclusive('\n') {
            lines.push((start, line));
            start += line.len();
        }

        for start in 0..text.len() {
            for end in start + 1..=text.len() {
                for block_size in [0, 4, 100] {
                    let (blocks, line_count) = find_lines(0, &file, start as u64..end as u64, block_size).unwrap();
                    let expected = lines.iter().filter(|(line_start, _)| (start..end).contains(line_start));
                    assert_eq!(line_count, expected.clone().count());

                    let mut actual = Vec::new();
                    let first_line = lines.iter().position(|(line_start, _)| *line_start >= start).unwrap_or(0);
                    for block in &blocks {
                        let (contents, _) = JsonLines.load(&file, block).unwrap();
                        for (position, range) in contents.ranges.iter().enumerate() {
                            let line = JsonLines::describe(&contents, block, position, 0);
                            let line = line.strip_prefix("line ").unwrap().parse::<usize>().unwrap() - 1 + first_line;
                            actual.push((line, String::from_utf8(contents.bytes[range.clone()].to_vec()).unwrap()));
                        }
                    }

                    let expected = expected
                        .filter(|(_, line)| !line.trim().is_empty())
                        .map(|line| (lines.iter().position(|other| other == line).unwrap(), line.1.trim().to_string()))
                        .collect::<Vec<_>>();
                    assert_eq!(actual, expected);
                    if block_size == 0 {
                        assert_eq!(blocks.len(), expected.len());
                    }
                }
            }
        }
    }
}
