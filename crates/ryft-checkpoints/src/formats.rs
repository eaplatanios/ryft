//! Storage formats for the named arrays of a checkpointable.
//!
//! An [`ArrayFormat`] writes named arrays into a directory and opens it as a [`Checkpoint`] that reads the arrays on
//! demand. The [`ParameterizedHandler`](crate::ParameterizedHandler) borrows the format selected at runtime by
//! [`Context::array_format`](crate::Context::array_format).
//!
//! The writer receives all names and types first so it can write a header. [`ArrayFormat::write`] then requests one
//! host [`Array`] at a time. Distributed saves write disjoint ranges with [`ArrayFormat::shard_writer`] or stream
//! staged tiles with [`ArrayFormat::write_from_checkpoint`]. The default `safetensors` feature provides
//! `SafetensorsFormat`, which writes a single file. The `zarr` feature provides `ZarrFormat`, which writes one Zarr
//! version 3 group with an array per leaf.

use std::borrow::Cow;
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla", test))]
use std::ops::Range;

use ryft_core::Array;
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
use ryft_core::{ArrayAddressing, ArrayType, DataType};

#[cfg(any(feature = "zarr", feature = "xla"))]
use crate::arrays::array_byte_count;
use crate::{ArrayDescriptor, ArraySpecification, Checkpoint, CheckpointError, CheckpointPath, MultiprocessingOptions};

// TODO(eaplatanios): Review this module.

/// Storage format of the arrays of one checkpointable. Refer to the [module documentation](self) for how formats are
/// used. Formats are [`Send`] and [`Sync`], so a [`Context`](crate::Context) that holds one can save on a background
/// thread.
pub trait ArrayFormat: Send + Sync {
    /// Returns the format name recorded in the [`ParameterizedMetadata`](crate::ParameterizedMetadata) of a saved
    /// parameter structure.
    fn name(&self) -> &'static str;

    /// Returns a key that must agree across processes saving shards together. Formats with options that affect how
    /// files are laid out or which process writes them must include those options in the key.
    fn distributed_write_key(&self) -> String {
        self.name().to_string()
    }

    /// Opens a writer for the disjoint ranges owned by this process in a new checkpoint. Every process sees the same
    /// dense `arrays` in order. Only the primary writes the headers and metadata. All processes must finish opening
    /// their writers before any of them calls [`ShardWriter::write_at`]. On sequential storage, a writer can require
    /// whole chunks with [`ShardWriter::chunk_shape`]. For each array index, `shard_shape` suggests the chunk shape for
    /// a regular grid with one chunk per distinct shard, or [`None`] when there is no such split. Shards at the edges
    /// of the grid can be smaller.
    ///
    /// Returning [`None`] without writing anything selects staging followed by [`Self::write_from_checkpoint`].
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if the arrays cannot be stored or preparing the files fails.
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

    /// Writes the arrays that `specifications` describe into `directory`, in order. Implementations may use the names
    /// and types of all arrays before they produce any of them, and then call `produce` with the index of every entry
    /// of `specifications` exactly once and in order, dropping each produced array before producing the next.
    ///
    /// # Parameters
    ///
    ///   - `directory`: Destination of the checkpointable. On file systems with real directories it already exists.
    ///   - `specifications`: Name and type of every array, in order.
    ///   - `produce`: Function that returns the array of the entry of `specifications` with the provided index.
    ///
    /// # Errors
    ///
    /// Returns the first error of `produce`, [`CheckpointError::InvalidArray`] if a specification cannot be stored in
    /// this format or a produced array does not have its specified type, [`CheckpointError::Program`] for invalid
    /// element encodings, and [`CheckpointError::Io`] if writing fails.
    fn write<'o>(
        &self,
        directory: &CheckpointPath,
        specifications: &[ArraySpecification],
        produce: &mut dyn FnMut(usize) -> Result<Cow<'o, Array>, CheckpointError>,
    ) -> Result<(), CheckpointError>;

    /// Writes the arrays of `checkpoint` into `directory` using reads of at most `chunk_byte_size` bytes. Every
    /// participating process calls this function with the same source. The format assigns each output file to one
    /// writer. The default implementation delegates to [`Self::write`] on the primary process when each array fits in
    /// one chunk. Formats that support larger arrays can stream them with [`Checkpoint::read_bytes`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::write`] and [`Checkpoint::read_bytes`], or [`CheckpointError::InvalidArgument`] if
    /// the format cannot write the arrays within the specified limit.
    fn write_from_checkpoint(
        &self,
        directory: &CheckpointPath,
        checkpoint: &dyn Checkpoint,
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

    /// Opens the arrays that [`Self::write`] wrote into `directory`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Io`] if the stored arrays cannot be read, and the validation errors of the format if
    /// they are not stored in it.
    fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn Checkpoint>, CheckpointError>;
}

/// Writes disjoint ranges of the arrays passed to [`ArrayFormat::shard_writer`]. Across all processes, the writes must
/// cover every byte of each array exactly once.
pub trait ShardWriter {
    /// Returns the shape of the chunks of array `index` that each require a single writer, or [`None`] for arbitrary
    /// ranges. Use either the suggested shard shape or chunks split only along the leading dimension. The shape must
    /// have a positive extent for each dimension and remain fixed for the lifetime of the writer. Each process streams
    /// one complete chunk at a time in logical row-major order. The writer supplies any padding at the edges.
    fn chunk_shape(&self, index: usize) -> Option<&[usize]> {
        let _ = index;
        None
    }

    /// Writes logical row-major, little-endian `bytes` at byte `offset` within array `index`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the index or range is out of bounds or a sequential write is out
    /// of order, or the error of the file system if the write fails.
    fn write_at(&mut self, index: usize, offset: u64, bytes: &[u8]) -> Result<(), CheckpointError>;

    /// Completes this process's writes before the checkpoint can be published.
    ///
    /// # Errors
    ///
    /// Returns a [`CheckpointError`] if finishing a file fails.
    fn finish(self: Box<Self>) -> Result<(), CheckpointError>;
}

/// Checks the entire range before the first byte is written, even if it spans several files.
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
                "write of length {} at byte offset {offset} exceeds array {index} of size {size}",
                bytes.len()
            ),
        });
    }
    Ok(())
}

/// Streams assigned chunks from an existing checkpoint in bounded reads. The caller can continue the assignment across
/// arrays by reusing the same iterator of process indices.
#[cfg(any(feature = "zarr", feature = "xla"))]
pub(crate) fn write_chunks(
    writer: &mut dyn ShardWriter,
    checkpoint: &dyn Checkpoint,
    index: usize,
    chunk_byte_size: usize,
    process: usize,
    owners: &mut impl Iterator<Item = usize>,
) -> Result<(), CheckpointError> {
    let array = &checkpoint.arrays()[index];
    if array.byte_count() == 0 {
        return Ok(());
    }

    // Only leading-axis chunks can require assembly from several shards.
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

/// Reads a logical byte range, validating each piece before handing it to the writer.
#[cfg(any(feature = "safetensors", feature = "zarr", feature = "xla"))]
pub(crate) fn read_array_range(
    checkpoint: &dyn Checkpoint,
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
                message: format!("read {} bytes for range {start}..{end}", bytes.len()),
            });
        }

        validate_chunk(array.data_type(), &bytes)?;
        write(start, &bytes)?;
        start = end;
    }

    Ok(())
}

/// Checks the encodings of elements read as raw bytes. Only booleans and sub-byte types have invalid byte encodings,
/// and each of their elements occupies a full byte in the checkpoint.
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
    use ryft_core::Typed;
    use serde::{Deserialize, Serialize};

    use crate::ArrayDescriptor;
    use crate::arrays::{data_type_from_tag, data_type_tag, little_endian_bytes};
    use crate::metadata::{read_json, write_json};

    use super::*;

    /// [`ArrayFormat`] that stores every array in a file of its own and lists the arrays in [`Self::INDEX_FILE_NAME`],
    /// which exercises the format abstraction in every feature configuration.
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub(crate) struct TestFormat;

    impl TestFormat {
        /// Name of the file that lists the stored arrays.
        pub(crate) const INDEX_FILE_NAME: &str = "arrays.json";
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

        fn open(&self, directory: &CheckpointPath) -> Result<Box<dyn Checkpoint>, CheckpointError> {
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

    /// Entry of the index file of a [`TestFormat`].
    #[derive(Serialize, Deserialize)]
    struct TestIndexEntry {
        /// Name of the array.
        name: String,

        /// Data type tag of the array.
        data_type: String,

        /// Shape of the array.
        shape: Vec<usize>,

        /// Number of bytes of the stored array.
        byte_count: u64,
    }

    /// Arrays that a [`TestFormat`] stored in one directory.
    struct TestCheckpoint {
        /// Directory that holds the arrays.
        directory: CheckpointPath,

        /// Descriptors of the arrays, whose byte ranges follow each other in the listed order.
        descriptors: Vec<ArrayDescriptor>,
    }

    impl Checkpoint for TestCheckpoint {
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
}
