//! Choose how to store the named arrays of a checkpointable.
//!
//! The default `safetensors` feature provides `SafetensorsFormat`, which keeps all arrays in one file. Enable `zarr`
//! to use `ZarrFormat`, which splits arrays into chunks in a Zarr v3 group with one array per parameter.
//!
//! Select an [`ArrayFormat`] at runtime with [`Context::with_array_format`](crate::Context::with_array_format).
//! The [`ParameterizedHandler`](crate::ParameterizedHandler) borrows the format from
//! [`Context::array_format`](crate::Context::array_format) for both saving and loading.
//!
//! On save, [`ArrayFormat::write`] receives all names and types up front so it can write a header. It then requests one
//! host [`Array`] at a time. On load, [`ArrayFormat::open`] returns an [`ArrayCheckpoint`] that lists the arrays and
//! reads their contents on demand.
//!
//! A distributed save can avoid collecting entire arrays on one process. Each process asks
//! [`ArrayFormat::shard_writer`] for a writer and fills the ranges it owns. If the format cannot accept these writes,
//! the processes stage their tiles in temporary files. [`ArrayFormat::write_from_checkpoint`] can then read the tiles
//! as one checkpoint and stream them into the chosen format.

use std::borrow::Cow;

#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla", test))]
use std::ops::Range;

use ryft_core::Array;

#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
use ryft_core::{ArrayAddressing, ArrayType, DataType};

use crate::{
    ArrayCheckpoint, ArrayDescriptor, ArraySpecification, CheckpointError, CheckpointPath, MultiprocessingOptions,
};

#[cfg(any(feature = "zarr", feature = "xla"))]
use crate::arrays::array_byte_count;

// TODO(eaplatanios): Are the functions of this trait defined in a sensible order that is consistent with our established conventions?
//  Also, are they named in a manner consistent with our established conventions?
/// Writes the named arrays of one checkpointable to a directory and opens them for reading.
///
/// A [`Context`](crate::Context) can share the format with a background save because every format implements [`Send`]
/// and [`Sync`]. See the [module documentation](self) for how to select a format and how distributed saves use it.
pub trait ArrayFormat: Send + Sync {
    /// Returns the name that [`ParameterizedMetadata`](crate::ParameterizedMetadata) records for this format.
    fn name(&self) -> &'static str;

    /// Returns the key that processes compare before writing their shards. The default is [`Self::name`]. Include any
    /// options that affect the file layout or the assignment of files to processes so peers detect a mismatch.
    #[inline]
    fn distributed_write_key(&self) -> String {
        self.name().to_string()
    }

    /// Opens a writer for this process's share of a new checkpoint. All processes receive the same dense `arrays` in
    /// the same order. Only the primary writes headers and metadata. Wait for every process to open its writer before
    /// calling [`ShardWriter::write_at`].
    ///
    /// On sequential storage, a writer can require one process to write each complete chunk by returning a shape from
    /// [`ShardWriter::chunk_shape`]. For each array index, `shard_shape` suggests a regular grid with one chunk per
    /// distinct shard. Edge shards can be smaller. The callback returns [`None`] if there is no such split.
    ///
    /// All processes must agree on whether to use a writer. The default returns `Ok(None)` without writing anything.
    /// In that case the caller stages all tiles before calling [`Self::write_from_checkpoint`].
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the format cannot store the arrays or prepare the files.
    #[inline]
    fn shard_writer(
        &self,
        directory: &CheckpointPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        let _ = (directory, arrays, shard_shape, primary);
        Ok(None)
    }

    /// Writes the arrays to `directory` in specification order.
    ///
    /// The format can inspect all names and types before requesting any data. On a successful write, it calls `produce`
    /// exactly once per index, in order, and drops each result before requesting the next. This lets the caller reuse
    /// host memory when copying parameters from a device.
    ///
    /// # Parameters
    ///
    ///   - `directory`: Destination for this checkpointable. On file systems with real directories it already exists.
    ///   - `specifications`: Name and type of each array, in order.
    ///   - `produce`: Returns the borrowed or owned host array for the requested index in `specifications`.
    ///
    /// # Errors
    ///
    /// Propagates the first error from `produce`. Returns [`CheckpointError::InvalidArray`] for an unsupported
    /// specification or an array whose type differs from its specification, [`CheckpointError::Program`] for invalid
    /// element encodings and [`CheckpointError::Io`] if writing fails.
    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError>;

    /// Copies `checkpoint` into `directory` using source reads of at most `chunk_byte_size` bytes. An output chunk can
    /// be larger than this limit if the writer fills it in several reads.
    ///
    /// Every participating process calls this function with the same source. The format assigns each output file to one
    /// writer. By default, only the primary writes. It checks that every array fits in a single read before calling
    /// [`Self::write`]. Override this function to stream larger arrays with [`ArrayCheckpoint::read_bytes`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::write`] and [`ArrayCheckpoint::read`], including [`ArrayCheckpoint::read_bytes`]
    /// failures. Returns [`CheckpointError::InvalidArgument`] if the format cannot write the arrays within the
    /// specified limit.
    fn write_from_checkpoint(
        &self,
        directory: &CheckpointPath,
        checkpoint: &dyn ArrayCheckpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        if !multiprocessing.is_primary() {
            return Ok(());
        }

        if checkpoint.arrays().iter().any(|array| array.byte_count() > chunk_byte_size as u64) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("the `{}` format cannot write arrays larger than one chunk", self.name()),
            });
        }

        let specifications = checkpoint.arrays().iter().map(ArraySpecification::from).collect::<Vec<_>>();

        self.write(directory, &specifications, &mut |index| {
            checkpoint.read(specifications[index].name()).map(Cow::Owned)
        })
    }

    /// Opens the arrays in `directory` for reading. The returned [`ArrayCheckpoint`] owns the descriptors and can read
    /// individual arrays without borrowing the format. Opening a checkpoint need not read the array contents.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if opening the files fails. Invalid metadata produces a validation error
    /// specific to the format. Missing or damaged array data can still cause a later read to fail.
    fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError>;
}

// TODO(eaplatanios): Are the functions of this trait defined in a sensible order that is consistent with our established conventions?
//  Also, are they named in a manner consistent with our established conventions?
/// Writes one process's share of the arrays passed to [`ArrayFormat::shard_writer`].
///
/// The callers must coordinate so their writes cover each logical byte exactly once across all processes. Check
/// [`Self::chunk_shape`] before assigning ranges and call [`Self::finish`] on every writer before publication.
pub trait ShardWriter {
    /// Returns [`None`] if callers can write arbitrary disjoint ranges of array `index`. Otherwise, the shape specifies
    /// the chunks that each require a single writer. Stream one complete chunk at a time in logical row-major order.
    /// The writer supplies any padding at the edges.
    ///
    /// Implementations must use the suggested shard shape or split only the leading dimension. Every chunk extent must
    /// be positive and the shape must remain fixed for the lifetime of the writer.
    #[inline]
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        let _ = index;
        None
    }

    /// Writes `bytes` in little-endian, row-major order. The byte `offset` starts at zero for each array `index` and
    /// excludes file headers and chunk padding.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for an invalid index, an out-of-bounds range or a sequential write
    /// out of order. Propagates file system errors.
    fn write_at(&mut self, index: usize, offset: u64, bytes: &[u8]) -> Result<(), CheckpointError>;

    /// Consumes the writer and finishes this process's writes. Other processes may still have writes in progress.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if a sequential chunk is incomplete or finishing a file fails.
    fn finish(self: Box<Self>) -> Result<(), CheckpointError>;
}

/// Checks the index and the entire range before a write spanning several files can modify the first one. A missing
/// `size` indicates an invalid index. A zero-length write at the end of an array is valid.
#[cfg(any(feature = "safetensors", feature = "zarr"))]
pub(crate) fn validate_shard_write(
    index: usize,
    offset: u64,
    bytes: &[u8],
    size: Option<u64>,
) -> Result<(), CheckpointError> {
    let size = size
        .ok_or_else(|| CheckpointError::InvalidArgument { message: format!("array index {index} is out of bounds") })?;
    if offset > size || bytes.len() as u64 > size - offset {
        return Err(CheckpointError::InvalidArgument {
            message: format!(
                "write of length {} at byte offset {} exceeds array {} of size {}",
                bytes.len(),
                offset,
                index,
                size,
            ),
        });
    }
    Ok(())
}

/// Streams the chunks of array `index` assigned to `process`. Each source read is at most `chunk_byte_size` bytes.
///
/// Supply one process index in `owners` per chunk, including chunks that other processes write. Reuse the iterator
/// across arrays to continue a round-robin assignment. Empty arrays consume no entries.
#[cfg(any(feature = "zarr", feature = "xla"))]
pub(crate) fn write_chunks(
    writer: &mut dyn ShardWriter,
    checkpoint: &dyn ArrayCheckpoint,
    index: usize,
    chunk_byte_size: usize,
    process: usize,
    owners: &mut impl Iterator<Item = usize>,
) -> Result<(), CheckpointError> {
    let array = &checkpoint.arrays()[index];
    if array.byte_count() == 0 {
        return Ok(());
    }

    // A chunk matching a shard goes straight to its owner. The only chunks left to assemble from staged tiles split
    // along the leading dimension, so each is one contiguous range in the logical array.
    let size = writer
        .chunk_shape(index)
        .filter(|shape| shape.get(1..) == array.shape().get(1..))
        .and_then(|shape| array_byte_count(array.data_type(), shape))
        .filter(|&size| size > 0)
        .ok_or_else(|| CheckpointError::InvalidArray {
            name: array.name().to_string(),
            message: "staged writes require contiguous chunks with a positive byte count".to_string(),
        })?;

    for (chunk, owner) in (0..array.byte_count().div_ceil(size)).zip(owners) {
        if owner == process {
            let start = chunk * size;
            let end = start.saturating_add(size).min(array.byte_count());
            read_array_range(checkpoint, array, start..end, chunk_byte_size, |offset, bytes| {
                writer.write_at(index, offset, bytes)
            })?;
        }
    }

    Ok(())
}

/// Reads `byte_range` in pieces of at most `chunk_byte_size` bytes. Checks each piece's length and encoding before
/// calling `write` with its offset relative to the array. An error stops the transfer after any earlier writes.
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
pub(crate) fn read_array_range(
    checkpoint: &dyn ArrayCheckpoint,
    array: &ArrayDescriptor,
    byte_range: Range<u64>,
    chunk_byte_size: usize,
    mut write: impl FnMut(u64, &[u8]) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    if chunk_byte_size == 0 {
        return Err(CheckpointError::InvalidArgument { message: "chunk byte size must be positive".to_string() });
    }

    let name = array.name();
    let mut start = byte_range.start;
    while start < byte_range.end {
        let end = start.saturating_add(chunk_byte_size as u64).min(byte_range.end);
        let bytes = checkpoint.read_bytes(name, start..end)?;
        if bytes.len() as u64 != end - start {
            return Err(CheckpointError::InvalidArray {
                name: name.to_string(),
                message: format!("read {} bytes for range {}..{}", bytes.len(), start, end),
            });
        }

        validate_chunk(array.data_type(), &bytes)?;
        write(start, &bytes)?;
        start = end;
    }

    Ok(())
}

/// Checks the raw bytes of Boolean and sub-byte elements. Each occupies a full byte in the checkpoint,
/// so a read can start or end at any byte. All bit patterns are valid for the other supported types.
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
pub(crate) fn validate_chunk(data_type: DataType, bytes: &[u8]) -> Result<(), CheckpointError> {
    if data_type == DataType::Boolean || data_type.bit_width() < 8 {
        let r#type = ArrayType::new_static(data_type, [bytes.len()]);
        ArrayAddressing::new(r#type)?.validate_storage_bytes(bytes)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;
    use serde::{Deserialize, Serialize};

    use ryft_core::Typed;

    use crate::arrays::{data_type_from_tag, data_type_tag, little_endian_bytes};
    use crate::metadata::{read_json, write_json};

    #[cfg(feature = "safetensors")]
    use crate::arrays::tests::{ShortReadCheckpoint, test_checkpoint};

    use super::*;

    /// Exercises [`ArrayFormat`] even when all optional formats are disabled. Each array has a separate file and
    /// [`Self::INDEX_FILE_NAME`] lists them in write order.
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub(crate) struct TestFormat;

    impl TestFormat {
        /// Name of the file that lists the stored arrays.
        const INDEX_FILE_NAME: &str = "arrays.json";
    }

    impl ArrayFormat for TestFormat {
        fn name(&self) -> &'static str {
            "test"
        }

        fn write<'o>(
            &self,
            directory: &CheckpointPath,
            specifications: &[ArraySpecification],
            produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
        ) -> Result<(), CheckpointError> {
            let mut entries = Vec::with_capacity(specifications.len());
            for (index, specification) in specifications.iter().enumerate() {
                let array = produce(index)?;
                let bytes = little_endian_bytes(&array)?;
                directory.join(format!("array_{index}")).write(&bytes)?;

                let r#type = array.r#type();
                entries.push(TestIndexEntry {
                    name: specification.name().to_string(),
                    data_type: data_type_tag(r#type.data_type()).unwrap().to_string(),
                    shape: r#type.static_dimensions().unwrap(),
                    byte_count: bytes.len() as u64,
                });
            }
            write_json(&directory.join(Self::INDEX_FILE_NAME), &entries)
        }

        fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
            let entries: Vec<TestIndexEntry> = read_json(&directory.join(Self::INDEX_FILE_NAME))?;
            let mut descriptors = Vec::with_capacity(entries.len());
            let mut start = 0;
            for entry in entries {
                let data_type = data_type_from_tag(&entry.data_type).unwrap();
                let end = start + entry.byte_count;
                descriptors.push(ArrayDescriptor::new(entry.name, data_type, entry.shape, start..end));
                start = end;
            }
            Ok(Box::new(TestCheckpoint { directory: directory.clone(), descriptors }))
        }
    }

    /// Describes one file in the [`TestFormat`] index. Its position in the index determines the file name.
    #[derive(Serialize, Deserialize)]
    struct TestIndexEntry {
        /// Name of the array.
        name: String,

        /// Tag used to recover the element type.
        data_type: String,

        /// Shape of the array.
        shape: Vec<usize>,

        /// File size in bytes, used to compute the next array's offset.
        byte_count: u64,
    }

    /// Reads the files in a [`TestFormat`] directory by logical array name.
    struct TestCheckpoint {
        /// Directory that holds the arrays.
        directory: CheckpointPath,

        /// Consecutive byte ranges in index order, as if all arrays occupied one file.
        descriptors: Vec<ArrayDescriptor>,
    }

    impl ArrayCheckpoint for TestCheckpoint {
        fn arrays(&self) -> &[ArrayDescriptor] {
            &self.descriptors
        }

        fn array(&self, name: &str) -> Option<&ArrayDescriptor> {
            self.descriptors.iter().find(|descriptor| descriptor.name() == name)
        }

        fn read_bytes(&self, name: &str, byte_range: Range<u64>) -> Result<Vec<u8>, CheckpointError> {
            let index = self
                .descriptors
                .iter()
                .position(|descriptor| descriptor.name() == name)
                .ok_or_else(|| CheckpointError::UnknownArray { name: name.to_string() })?;
            self.descriptors[index].validate_read_range(&byte_range)?;
            self.directory.join(format!("array_{index}")).read_range(byte_range)
        }
    }

    #[test]
    fn test_array_format_distributed_write_key() {
        assert_eq!(TestFormat.distributed_write_key(), TestFormat.name());
    }

    #[test]
    fn test_array_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = CheckpointPath::local(temporary.path());
        assert!(matches!(TestFormat.shard_writer(&directory, &[], &|_| None, true), Ok(None)));
        assert_eq!(directory.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_array_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let source = CheckpointPath::local(temporary.path());
        let arrays = [("step", Array::scalar(3u8).unwrap()), ("rows", Array::vector(vec![4u8, 5]).unwrap())];
        let specifications =
            arrays.each_ref().map(|(name, array)| ArraySpecification::new(*name, array.r#type().into_owned()));
        TestFormat
            .write(&source, &specifications, &mut |index| Ok(Cow::Borrowed(&arrays[index].1)))
            .unwrap();
        let checkpoint = TestFormat.open(&source).unwrap();
        let destination = source.join("copy");
        destination.create_directory().unwrap();

        // Only the primary checks the limit. An oversized second array must prevent even the first write.
        let peer = MultiprocessingOptions::new(1, 2).unwrap();
        let primary = MultiprocessingOptions::new(0, 2).unwrap();
        assert_eq!(TestFormat.write_from_checkpoint(&destination, checkpoint.as_ref(), 1, &peer), Ok(()));
        assert!(matches!(
            TestFormat.write_from_checkpoint(&destination, checkpoint.as_ref(), 1, &primary),
            Err(CheckpointError::InvalidArgument { message })
                if message == "the `test` format cannot write arrays larger than one chunk",
        ));
        assert_eq!(destination.list(), Ok(Vec::new()));

        assert_eq!(TestFormat.write_from_checkpoint(&destination, checkpoint.as_ref(), 2, &primary), Ok(()));
        let copy = TestFormat.open(&destination).unwrap();
        assert_eq!(copy.arrays(), checkpoint.arrays());
        assert_eq!(copy.read("step").as_ref(), Ok(&arrays[0].1));
        assert_eq!(copy.read("rows").as_ref(), Ok(&arrays[1].1));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_read_array_range() {
        let checkpoint = test_checkpoint();
        let array = checkpoint.array("stack").unwrap();
        let mut writes = Vec::new();
        assert_eq!(
            read_array_range(&checkpoint, array, 4..12, 5, |offset, bytes| {
                writes.push((offset, bytes.to_vec()));
                Ok(())
            }),
            Ok(()),
        );
        assert_eq!(writes, vec![(4, vec![0, 0, 128, 63, 0]), (9, vec![0, 0, 64])]);

        // A zero transfer limit or a short read must fail before the first write.
        assert!(matches!(
            read_array_range(&checkpoint, array, 4..12, 0, |_, _| panic!("unexpected write")),
            Err(CheckpointError::InvalidArgument { message }) if message == "chunk byte size must be positive",
        ));
        let short = ShortReadCheckpoint::new(array.clone());
        assert!(matches!(
            read_array_range(&short, array, 4..12, 5, |_, _| panic!("unexpected write")),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "stack" && message == "read 0 bytes for range 4..9",
        ));
    }
}
