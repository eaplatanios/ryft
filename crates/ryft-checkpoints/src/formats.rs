//! Choose how to store the named arrays of a checkpointable.
//!
//! The default `safetensors` feature provides `SafetensorsFormat` for one file and `IndexedSafetensorsFormat` for
//! whole arrays grouped into numbered files. Enable `zarr` to use `ZarrFormat`, which splits arrays into chunks
//! in a Zarr v3 group with one array per parameter.
//!
//! Pass a [`ParameterHandler`](crate::ParameterHandler) and an [`ArrayFormat`] to
//! [`ParameterizedHandler::new`](crate::ParameterizedHandler::new). The resulting handler uses the format for both
//! saving and loading. Pass the handler to [`Context::new`](crate::Context::new) to use it for `state`.
//!
//! On save, [`ArrayFormat::write`] receives all names and types up front so it can write a header. It then requests one
//! host [`Array`] at a time. On load, [`ArrayFormat::open`] returns an [`ArrayCheckpoint`] that lists the arrays and
//! reads their contents on demand.
//!
//! A distributed save can avoid collecting entire arrays on one process. A [`WholeArrayWriter`] lets each process
//! stream complete arrays into its own files. Other formats can return a [`ShardWriter`] so processes can fill
//! the ranges they own. If the format cannot accept these writes, the processes stage their tiles in temporary files.
//! [`ArrayFormat::write_from_checkpoint`] can then read the tiles as one checkpoint and stream them into the chosen
//! format.

use std::borrow::Cow;
use std::io::Write;

#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla", test))]
use std::ops::Range;

use ryft_core::{Array, FileSystemPath, MemoryBudget, ParameterPath};

#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla", test))]
use ryft_core::TransferContext;
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
use ryft_core::{ArrayAddressing, ArraySliceAxis, ArrayType, DataType};

use crate::{ArrayCheckpoint, ArrayDescriptor, ArraySpecification, CheckpointError, MultiprocessingOptions};

#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
use crate::arrays::array_byte_count;

/// Writes the named arrays of one checkpointable to a directory and opens them for reading.
///
/// To add a format, implement [`Self::name`], [`Self::open`] and [`Self::write`]. The default distributed save stages
/// shards in temporary files and asks the primary process to write the arrays. Override [`Self::shard_writer`] for
/// direct writes to disjoint ranges or [`Self::whole_array_writer`] for sequential files of complete arrays.
///
/// A [`ParameterizedHandler`](crate::ParameterizedHandler) can share its format with a background save because every
/// format implements [`Send`] and [`Sync`]. See the [module documentation](self) for how to select a format and how
/// distributed saves use it.
pub trait ArrayFormat: Send + Sync {
    /// Returns the name that [`ParameterizedMetadata`](crate::ParameterizedMetadata) records for this format.
    fn name(&self) -> &'static str;

    /// Opens the arrays in `directory` for reading. The returned [`ArrayCheckpoint`] owns the descriptors and can read
    /// individual arrays without borrowing the format. Opening a checkpoint need not read the array contents.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::FileSystem`] if opening the files fails. Invalid metadata produces a validation error
    /// specific to the format. Missing or damaged array data can still cause a later read to fail.
    fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError>;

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
    /// element encodings and [`CheckpointError::FileSystem`] if writing fails.
    fn write<'o>(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError>;

    /// Resolves name-based settings for a [staged subtree](crate::CheckpointSession::save_parameters).
    /// The subtree stores local names so it can be read independently. For example, with prefix `$.model` the
    /// local array `$.weights` uses settings for `$.model.weights`. Return `None` to reuse this format unchanged.
    #[inline]
    fn for_subtree(&self, prefix: &ParameterPath) -> Option<Box<dyn ArrayFormat>> {
        let _ = prefix;
        None
    }

    /// Returns the key that processes compare before writing their shards. The default is [`Self::name`]. Include any
    /// options that affect the file layout or the assignment of files to processes so peers detect a mismatch.
    #[inline]
    fn distributed_write_key(&self) -> String {
        self.name().to_string()
    }

    /// Returns a writer for formats that group complete arrays into sequential files. When present, distributed
    /// saves use this writer instead of [`Self::shard_writer`] so a process can stream its own arrays directly.
    #[inline]
    fn whole_array_writer(&self) -> Option<&dyn WholeArrayWriter> {
        None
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
    /// Without either kind of writer the caller stages all tiles before calling [`Self::write_from_checkpoint`].
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the format cannot store the arrays or prepare the files.
    #[inline]
    fn shard_writer(
        &self,
        directory: &FileSystemPath,
        arrays: &[ArrayDescriptor],
        shard_shape: &dyn Fn(usize) -> Option<Vec<usize>>,
        primary: bool,
    ) -> Result<Option<Box<dyn ShardWriter>>, CheckpointError> {
        let _ = (directory, arrays, shard_shape, primary);
        Ok(None)
    }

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
    /// specified limit or the largest array cannot fit the available [memory limits](ryft_core::MemoryLimits).
    fn write_from_checkpoint(
        &self,
        directory: &FileSystemPath,
        checkpoint: &dyn ArrayCheckpoint,
        chunk_byte_size: usize,
        multiprocessing: &MultiprocessingOptions,
    ) -> Result<(), CheckpointError> {
        if !multiprocessing.is_primary() {
            return Ok(());
        }

        let largest = checkpoint.arrays().iter().map(ArrayDescriptor::byte_count).max().unwrap_or(0);
        if largest > chunk_byte_size as u64 {
            return Err(CheckpointError::InvalidArgument {
                message: format!("the `{}` format cannot write arrays larger than one chunk", self.name()),
            });
        }

        // A format may keep an array until the next call. Hold space for the largest one until `write` returns.
        let _reservation = MemoryBudget::Staging.reserve(directory.context(), largest as usize)?;

        let specifications = checkpoint.arrays().iter().map(ArraySpecification::from).collect::<Vec<_>>();
        self.write(directory, &specifications, &mut |index| {
            directory.context().validate_not_canceled()?;
            checkpoint.read(specifications[index].name()).map(Cow::Owned)
        })
    }
}

/// Writes complete arrays to files owned by individual participants in a shared save.
pub trait WholeArrayWriter {
    /// Groups arrays by their assigned writer. Each entry in `owners` is the zero-based
    /// [participant index](MultiprocessingOptions::participant_index) for the corresponding specification. Every
    /// participant supplies the same format settings, specifications and assignments and calls this function, even
    /// writers without arrays. An independent writer owns every array at position zero.
    ///
    /// Call `stream` once per local array with its specification index and destination. The callback must supply
    /// exactly the dense little-endian bytes of that array in order. Finish all files before publishing any shared
    /// index. A peer can return before the primary finishes publishing the index. Callers must collect all
    /// participants' results before using the checkpoint.
    ///
    /// # Errors
    ///
    /// Propagates errors from streaming, storage and coordination. A failed write may leave unpublished files.
    fn write_assigned(
        &self,
        directory: &FileSystemPath,
        specifications: &[ArraySpecification],
        owners: &[usize],
        multiprocessing: &MultiprocessingOptions,
        stream: &mut dyn FnMut(usize, &mut dyn Write) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError>;
}

/// Writes one process's share of the arrays passed to [`ArrayFormat::shard_writer`].
///
/// The callers must coordinate so their writes cover each logical byte exactly once across all processes. Check
/// [`Self::chunk_shape`] before assigning ranges and call [`Self::finish`] on every writer before publication.
pub trait ShardWriter {
    /// Returns [`None`] if callers can write arbitrary disjoint ranges of array `index`. Otherwise, the shape specifies
    /// the chunks that each require a single writer. Stream one complete chunk at a time in logical row-major order.
    /// The writer supplies any padding at the edges.
    ///
    /// Chunks can split any number of dimensions. The shape must have one positive extent per array dimension and
    /// remain fixed for the lifetime of the writer. For example, the first `[2, 3]` chunk of a `[3, 5]` matrix contains
    /// elements `0..3` and `5..8`. Finish both rows before starting the next chunk at element `3`.
    #[inline]
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        let _ = index;
        None
    }

    /// Returns the temporary space the writer needs in addition to the source bytes of array `index`. Leave this much
    /// of the write budget available when sizing a transfer. A streaming writer needs no extra space by default.
    #[inline]
    fn write_scratch_bytes(&self, index: usize) -> usize {
        let _ = index;
        0
    }

    /// Returns more writers for the same arrays, so that the caller can write several chunks at once. Each of them can
    /// run on another thread and needs its own call of [`Self::finish`]. All ranges of one chunk must go to the same
    /// writer. The default returns no writers, so this one has to write all chunks.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if preparing a writer fails.
    #[inline]
    fn additional_writers(&self) -> Result<Vec<Box<dyn ShardWriter + Send>>, CheckpointError> {
        Ok(Vec::new())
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

/// Visits chunks in row-major order. For each chunk, passes its index and each contiguous logical byte range to `visit`
/// in row-major order, skipping padding at the edges. A scalar has one chunk. An empty array has none.
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
pub(crate) fn for_each_chunk_range(
    addressing: &ArrayAddressing,
    chunk_shape: &[usize],
    mut visit: impl FnMut(u64, Range<u64>) -> Result<(), CheckpointError>,
) -> Result<(), CheckpointError> {
    let shape = addressing.r#type().static_dimensions().unwrap();
    if shape.len() != chunk_shape.len() || chunk_shape.contains(&0) {
        return Err(CheckpointError::InvalidArgument {
            message: format!("chunk shape `{chunk_shape:?}` needs one positive extent per axis of `{shape:?}`"),
        });
    }

    if array_byte_count(addressing.r#type().data_type(), chunk_shape).is_none() {
        return Err(CheckpointError::InvalidArgument {
            message: format!("the byte count of a chunk with shape `{chunk_shape:?}` overflows"),
        });
    }

    if addressing.logical_byte_len() == 0 {
        return Ok(());
    }

    if shape == chunk_shape {
        return visit(0, 0..addressing.logical_byte_len() as u64);
    }

    let width = addressing.element_byte_width() as u64;
    let mut axes = shape
        .iter()
        .zip(chunk_shape)
        .map(|(&extent, &size)| ArraySliceAxis::new(0, extent.min(size), 1))
        .collect::<Vec<_>>();
    let mut chunk = 0;
    loop {
        for range in addressing.logical_element_ranges(&axes)? {
            visit(chunk, range.start as u64 * width..range.end as u64 * width)?;
        }

        // Advance the innermost axis that still has elements, then restart all axes to its right.
        let Some(axis) = (0..axes.len()).rev().find(|&index| axes[index].start() + axes[index].size() < shape[index])
        else {
            return Ok(());
        };

        for index in axis..axes.len() {
            let start = if index == axis { axes[index].start() + axes[index].size() } else { 0 };
            axes[index] = ArraySliceAxis::new(start, chunk_shape[index].min(shape[index] - start), 1);
        }

        chunk += 1;
    }
}

/// Reads `byte_range` in pieces of at most `chunk_byte_size` bytes. Checks each piece's length and encoding before
/// calling `write` with its offset relative to the array. An error stops the transfer after any earlier writes.
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
pub(crate) fn read_array_range(
    context: &TransferContext,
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
    let scratch = checkpoint.read_scratch_bytes(name);
    let read_limit = MemoryBudget::Read.limit(context).saturating_sub(scratch);
    let mut start = byte_range.start;
    while start < byte_range.end {
        // A multipart writer can acquire or release a part between chunks. Keep enough space for its active buffer.
        let size = chunk_byte_size.min(MemoryBudget::Staging.limit(context)).min(read_limit).max(1);
        let end = start.saturating_add(size as u64).min(byte_range.end);

        // Hold space in the read and write budgets until the writer consumes this chunk.
        let _reservation = MemoryBudget::Staging.reserve_with_read_scratch(context, (end - start) as usize, scratch)?;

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

/// Streams the chunks of array `index` assigned to `process`. Each source read is at most `chunk_byte_size` bytes.
///
/// Supply one process index in `owners` per chunk, including chunks that other processes write. Reuse the iterator
/// across arrays to continue a round-robin assignment. Empty arrays consume no entries.
#[cfg(any(feature = "zarr", feature = "xla"))]
pub(crate) fn write_chunks(
    context: &TransferContext,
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

    let addressing = ArrayAddressing::new(array.array_type())?;
    let chunk_shape = writer
        .chunk_shape(index)
        .ok_or_else(|| CheckpointError::InvalidArray {
            name: array.name().to_string(),
            message: "the writer did not specify a chunk shape".to_string(),
        })?
        .to_vec();

    let limit = MemoryBudget::Write.capacity(context).saturating_sub(writer.write_scratch_bytes(index));
    let chunk_byte_size = chunk_byte_size.min(limit.max(1));

    let mut previous = None;
    let mut assigned = false;
    for_each_chunk_range(&addressing, &chunk_shape, |chunk, range| {
        if previous != Some(chunk) {
            context.validate_not_canceled()?;
            let owner = owners.next().ok_or_else(|| CheckpointError::InvalidArray {
                name: array.name().to_string(),
                message: format!("chunk {chunk} has no assigned writer"),
            })?;
            assigned = owner == process;
            previous = Some(chunk);
        }
        if assigned {
            read_array_range(context, checkpoint, array, range, chunk_byte_size, |offset, bytes| {
                writer.write_at(index, offset, bytes)
            })?;
        }
        Ok(())
    })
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
    #[cfg(feature = "zarr")]
    use std::iter::once;

    use pretty_assertions::assert_eq;

    use ryft_core::{MemoryLimits, Typed};

    use crate::arrays::little_endian_bytes;
    use crate::metadata::{read_json, write_json};

    #[cfg(feature = "zarr")]
    use crate::ZarrFormat;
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

        fn open(&self, directory: &FileSystemPath) -> Result<Box<dyn ArrayCheckpoint>, CheckpointError> {
            let descriptors = read_json(&directory.join(Self::INDEX_FILE_NAME))?;
            Ok(Box::new(TestCheckpoint { directory: directory.clone(), descriptors }))
        }

        fn write<'o>(
            &self,
            directory: &FileSystemPath,
            specifications: &[ArraySpecification],
            produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
        ) -> Result<(), CheckpointError> {
            let mut descriptors = Vec::with_capacity(specifications.len());
            let mut start = 0;
            for (index, specification) in specifications.iter().enumerate() {
                let array = produce(index)?;
                let bytes = little_endian_bytes(&array)?;
                directory.join(format!("array_{index}")).write(&bytes)?;

                let r#type = array.r#type();
                let end = start + bytes.len() as u64;
                descriptors.push(ArrayDescriptor::new(
                    specification.name(),
                    r#type.data_type(),
                    r#type.static_dimensions().unwrap(),
                    start..end,
                ));
                start = end;
            }
            write_json(&directory.join(Self::INDEX_FILE_NAME), &descriptors)
        }
    }

    /// Reads the files in a [`TestFormat`] directory by logical array name.
    struct TestCheckpoint {
        /// Directory that holds the arrays.
        directory: FileSystemPath,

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
            Ok(self.directory.join(format!("array_{index}")).read_range(byte_range)?)
        }
    }

    /// Records the logical byte offset and contents of each write to a single chunked array.
    struct TestWriter(Vec<(u64, Vec<u8>)>);

    impl ShardWriter for TestWriter {
        fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
            assert_eq!(index, 0);
            Some(&[2, 3])
        }

        fn write_at(&mut self, index: usize, offset: u64, bytes: &[u8]) -> Result<(), CheckpointError> {
            assert_eq!(index, 0);
            self.0.push((offset, bytes.to_vec()));
            Ok(())
        }

        fn finish(self: Box<Self>) -> Result<(), CheckpointError> {
            Ok(())
        }
    }

    #[test]
    fn test_array_format_for_subtree() {
        assert!(TestFormat.for_subtree(&ParameterPath::root().tuple_index(1)).is_none());
    }

    #[test]
    fn test_array_format_distributed_write_key() {
        assert_eq!(TestFormat.distributed_write_key(), TestFormat.name());
    }

    #[test]
    fn test_array_format_shard_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        assert!(matches!(TestFormat.shard_writer(&directory, &[], &|_| None, true), Ok(None)));
        assert_eq!(directory.list(), Ok(Vec::new()));
    }

    #[test]
    fn test_array_format_write_from_checkpoint() {
        let temporary = tempfile::tempdir().unwrap();
        let source = FileSystemPath::local(temporary.path());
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

        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(1));
        let bounded = destination.clone().with_context(&context);
        let result = TestFormat.write_from_checkpoint(&bounded, checkpoint.as_ref(), 2, &primary);
        assert!(matches!(
            result,
            Err(CheckpointError::InvalidArgument { message })
                if message == "the buffer needs 2 bytes but its limit allows 1",
        ));
        assert_eq!(destination.list(), Ok(Vec::new()));

        assert_eq!(TestFormat.write_from_checkpoint(&destination, checkpoint.as_ref(), 2, &primary), Ok(()));
        let copy = TestFormat.open(&destination).unwrap();
        assert_eq!(copy.arrays(), checkpoint.arrays());
        assert_eq!(copy.read("step").as_ref(), Ok(&arrays[0].1));
        assert_eq!(copy.read("rows").as_ref(), Ok(&arrays[1].1));
    }

    #[test]
    fn test_shard_writer_write_scratch_bytes() {
        assert_eq!(TestWriter(Vec::new()).write_scratch_bytes(0), 0);
    }

    #[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
    #[test]
    fn test_for_each_chunk_range() {
        let array = ArrayAddressing::new(ArrayType::new_static(DataType::U8, [3, 5, 2])).unwrap();
        let mut ranges = Vec::new();
        for_each_chunk_range(&array, &[2, 3, 2], |chunk, range| {
            ranges.push((chunk, range));
            Ok(())
        })
        .unwrap();
        assert_eq!(ranges, vec![(0, 0..6), (0, 10..16), (1, 6..10), (1, 16..20), (2, 20..26), (3, 26..30)]);

        // A scalar has one element even though it has no axes. A zero extent leaves no elements to visit.
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::I32)).unwrap();
        ranges.clear();
        for_each_chunk_range(&scalar, &[], |chunk, range| {
            ranges.push((chunk, range));
            Ok(())
        })
        .unwrap();
        assert_eq!(ranges, vec![(0, 0..4)]);

        let empty = ArrayAddressing::new(ArrayType::new_static(DataType::U8, [0, 2])).unwrap();
        assert_eq!(for_each_chunk_range(&empty, &[2, 2], |_, _| panic!("unexpected range")), Ok(()));

        // Invalid chunk shapes fail even when there are no elements to visit.
        assert!(matches!(
            for_each_chunk_range(&empty, &[1], |_, _| panic!("unexpected range")),
            Err(CheckpointError::InvalidArgument { message })
                if message == "chunk shape `[1]` needs one positive extent per axis of `[0, 2]`",
        ));
        assert!(matches!(
            for_each_chunk_range(&empty, &[0, 2], |_, _| panic!("unexpected range")),
            Err(CheckpointError::InvalidArgument { message })
                if message == "chunk shape `[0, 2]` needs one positive extent per axis of `[0, 2]`",
        ));

        let shape = [usize::MAX, 2];
        assert!(matches!(
            for_each_chunk_range(&empty, &shape, |_, _| panic!("unexpected range")),
            Err(CheckpointError::InvalidArgument { message })
                if message == format!("the byte count of a chunk with shape `{shape:?}` overflows"),
        ));
    }

    #[cfg(feature = "safetensors")]
    #[test]
    fn test_read_array_range() {
        let context = TransferContext::default();
        let checkpoint = test_checkpoint();
        let array = checkpoint.array("stack").unwrap();
        let mut writes = Vec::new();
        assert_eq!(
            read_array_range(&context, &checkpoint, array, 4..12, 5, |offset, bytes| {
                writes.push((offset, bytes.to_vec()));
                Ok(())
            }),
            Ok(()),
        );
        assert_eq!(writes, vec![(4, vec![0, 0, 128, 63, 0]), (9, vec![0, 0, 64])]);

        {
            let context = TransferContext::from(MemoryLimits::new().with_write_bytes(5));

            // Hold two bytes for an active upload so the reader can stage at most three bytes at a time.
            let _upload = MemoryBudget::Write.reserve(&context, 2).unwrap();
            writes.clear();
            read_array_range(&context, &checkpoint, array, 4..9, 5, |offset, bytes| {
                writes.push((offset, bytes.to_vec()));
                Ok(())
            })
            .unwrap();
            assert_eq!(writes, vec![(4, vec![0, 0, 128]), (7, vec![63, 0])]);
            assert_eq!(MemoryBudget::Write.limit(&context), 3);
        }

        // A zero transfer limit or a short read must fail before the first write.
        assert!(matches!(
            read_array_range(&context, &checkpoint, array, 4..12, 0, |_, _| panic!("unexpected write")),
            Err(CheckpointError::InvalidArgument { message }) if message == "chunk byte size must be positive",
        ));
        let short = ShortReadCheckpoint::new(array.clone());
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(5));
        assert!(matches!(
            read_array_range(&context, &short, array, 4..12, 5, |_, _| panic!("unexpected write")),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "stack" && message == "read 0 bytes for range 4..9",
        ));
        assert_eq!(MemoryBudget::Read.limit(&context), 5);
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn test_write_chunks() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = FileSystemPath::local(temporary.path());
        let format = ZarrFormat::new().with_chunk_shape("a", [1, 2]).with_shard_shape("a", [2, 4]);
        let specification = ArraySpecification::new("a", ArrayType::new_static(DataType::U8, [3, 5]));
        let array = Array::new(specification.r#type().clone(), (0..15).collect()).unwrap();
        format.write(&directory, &[specification], &mut |_| Ok(Cow::Borrowed(&array))).unwrap();

        // Only two bytes can be staged at once while the decoder holds its buffers.
        let scratch = format.open(&directory).unwrap().read_scratch_bytes("a");
        let context = TransferContext::from(MemoryLimits::new().with_read_bytes(scratch + 2));
        let checkpoint = format.open(&directory.with_context(&context)).unwrap();
        let mut writer = TestWriter(Vec::new());
        let mut owners = [0, 1, 0, 1, 2].into_iter();
        assert_eq!(write_chunks(&context, &mut writer, checkpoint.as_ref(), 0, 8, 0, &mut owners), Ok(()));
        assert_eq!(
            writer.0,
            vec![(0, vec![0, 1]), (2, vec![2]), (5, vec![5, 6]), (7, vec![7]), (10, vec![10, 11]), (12, vec![12])],
        );
        assert_eq!(owners.next(), Some(2));
        assert_eq!(MemoryBudget::Read.limit(&context), scratch + 2);

        // Exhausting the assignment early must fail even on a process that owns none of the preceding chunks.
        assert!(matches!(
            write_chunks(&context, &mut writer, checkpoint.as_ref(), 0, 8, 1, &mut once(0)),
            Err(CheckpointError::InvalidArray { name, message })
                if name == "a" && message == "chunk 1 has no assigned writer",
        ));
    }
}
